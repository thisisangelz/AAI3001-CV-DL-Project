"""Explicit stages for the existing v3 trainer. Default: configuration only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "export", "smoke", "train"], default="prepare")
    parser.add_argument("--experiment", default="merged640_v3_runpod_v1")
    args = parser.parse_args()
    bundle = json.loads((ROOT / "bundle_manifest.json").read_text())
    # Every uploaded file is checked before it can influence a new experiment.
    for item in bundle["files"]:
        path = ROOT / item["path"]
        if path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]:
            raise ValueError(f"Uploaded file integrity mismatch: {item['path']}")
    import torch
    from video_pipeline import rfdetr_baseline as rf
    from video_pipeline import rfdetr_merged as training
    from video_pipeline import rfdetr_merged_data as data
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; setup is incomplete")
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the authorized single RTX 4090")
    pretrained = ROOT / bundle["pretrained"]
    reference = ROOT / bundle["historical_reference"]
    run_dir = training.artifact_dir(ROOT, args.experiment)
    build = data.resolve_build(ROOT, bundle["merged_build"], run_dir)
    rows, identity = data.select_frames(ROOT, build, run_dir,
        sources=tuple(bundle["sources"]), panaf_train_gap_seconds=.4,
        annotation_policy="native_benchmark")
    if identity["dataset_signature"] != bundle["expected_dataset_signature"]:
        raise ValueError("Linux frame selection differs from the reviewed local v3 experiment")
    run_dir, config = training.configure(ROOT, args.experiment, build, rows, identity,
        pretrained, reference, seed=42, balance="source")
    expected = bundle["expected_training_versions"]
    if config["versions"] != expected:
        raise ValueError(f"Training versions differ: expected {expected}, got {config['versions']}")
    if config["recipe"] != bundle["expected_recipe"] or config["stopping"] != bundle["expected_stopping"]:
        raise ValueError("Training recipe differs from the reviewed local v3 experiment")
    report = {"stage": args.stage, "experiment": args.experiment,
        "platform": platform.platform(), "python": sys.version,
        "gpu": torch.cuda.get_device_name(0), "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch_cuda": torch.version.cuda, "build": build.name, "dataset_signature": config["dataset"],
        "frames": {s: int(n) for s, n in rows.groupby("split").size().items()},
        "video_files": int(rows.video_id.nunique()), "test_holdout_frames": int(rows.split.isin(["test", "holdout"]).sum()),
        "uploaded_files_verified": len(bundle["files"]), "persistent_storage": False,
        "training_started": False, "run_directory": str(run_dir)}
    if args.stage == "prepare":
        data.preflight(rows, run_dir / "figures/preflight")
        rf.atomic_json(report, run_dir / "cloud_setup.json")
        print(json.dumps(report, indent=2), flush=True)
        print("SETUP_COMPLETE: no JPEG bulk export or training started", flush=True)
        return
    if args.stage == "export":
        data.export_data(rows, run_dir, config["dataset"])
    elif args.stage == "smoke":
        training.smoke_check(ROOT, config, rows, run_dir, pretrained, reference)
    else:
        # Export is a separate explicit stage; never silently start a long preprocessing job.
        rf.validate_export(rows, run_dir / "data", config["dataset"])
        training.train(training.make_run(run_dir / "models/rfdetr_small", config),
            rows, run_dir, pretrained)


if __name__ == "__main__":
    main()
