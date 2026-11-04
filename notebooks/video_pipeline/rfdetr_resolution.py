"""Isolated resolution experiments using the existing RF-DETR baseline machinery.

The baseline module stays unchanged so its saved code identities remain valid.
Only explicit notebook switches invoke preparation, smoke training or inference.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import rfdetr_baseline as rf
from .detection import sample_frames_across_videos
from .pilot import PilotRun, rf_pilot_callback


def configure(project_root, reference_dir, name, rows, dataset_signature, pretrained, resolution=640):
    """Freeze the reference recipe and reject unsafe destinations or a changed control."""
    root, reference_dir, pretrained = Path(project_root).resolve(), Path(reference_dir).resolve(), Path(pretrained)
    artifact_root = root / "notebooks/work/chimp_rfdetr_tuning_artifacts"
    if not name or any(not (c.isalnum() or c in "_-") for c in name):
        raise ValueError("Use a simple new experiment name containing letters, digits, '_' or '-'.")
    directory = (artifact_root / name).resolve()
    if directory == reference_dir or not directory.is_relative_to(artifact_root.resolve()):
        raise ValueError("The resolution experiment must have its own artifact subfolder.")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution <= 0 or resolution % 32:
        raise ValueError("RF-DETR Small resolution must be a positive multiple of 32.")
    baseline = json.loads((reference_dir / "run_config.json").read_text(encoding="utf-8"))
    if baseline["resolution"] != 512 or baseline["dataset"] != dataset_signature:
        raise ValueError("The 512 reference and current development data must match; rerun sections 2–3.")
    if set(rows.split) != {"train", "val"} or rows.sample_id.duplicated().any():
        raise ValueError("Use the complete, unique train/validation manifest from section 3.")
    current_counts = rows.groupby("split").agg(frames=("sample_id", "size"), boxes=("num_chimps", "sum"))
    if any(int(current_counts.loc[s, k]) != baseline["counts"][s][k]
           for s in ("train", "val") for k in ("frames", "boxes")):
        raise ValueError("The selected frames differ from the full-data reference.")
    if rf.versions() != baseline["versions"] or rf.code_identity() != baseline["code"]:
        raise ValueError("Reference dependencies or baseline helpers changed; restore them before a resolution-only comparison.")
    if not pretrained.is_file() or rf.file_hash(pretrained) != baseline["initialization_sha256"]:
        raise ValueError("Use the same released rf-detr-small.pth initialization as the 512 reference.")
    if baseline["recipe"]["run_test"] or baseline["recipe"]["epochs"] != baseline["stopping"]["max_epochs"]:
        raise ValueError("The reference must disable testing and have a consistent training budget.")
    settings = json.loads((reference_dir / "evaluation_settings.json").read_text(encoding="utf-8"))
    config = deepcopy(baseline)
    config.update(experiment=name, resolution=resolution,
                  reference_directory=str(reference_dir),
                  reference_config_sha256=rf.file_hash(reference_dir / "run_config.json"),
                  source_image_index_sha256=rf.file_hash(reference_dir / "data/image_index.json"),
                  resolution_helper_sha256=rf.file_hash(__file__),
                  evaluation={k: settings[k] for k in ("min_score", "max_detections", "operating_confidence")})
    rf.guard_config(directory / "run_config.json", config)
    rf.atomic_json(config["versions"], directory / "versions.json")
    rf.atomic_json({**config["evaluation"], "metric_units": "fractions in CSV/JSON; percentages in display"},
                   directory / "evaluation_settings.json")
    for folder in ("data", "models", "predictions", "metrics", "figures", "library_cache"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    return directory, config


def prepare_shared_data(rows, source_data, destination, source_signature, selected=None):
    """Write a new COCO index referring to verified, read-only reference JPEGs.

    No source JPEG, COCO file or metadata file is written. Empty images and the
    validation-only native test alias follow the original export conventions.
    """
    source_data, destination = Path(source_data).resolve(), Path(destination).resolve()
    if destination == source_data or destination.is_relative_to(source_data) or source_data.is_relative_to(destination):
        raise ValueError("Shared-data output must be separate from the reference data directory.")
    rf.validate_export(rows, source_data, source_signature)
    chosen = rows.copy() if selected is None else selected.copy()
    if set(chosen.split) != {"train", "val"} or chosen.sample_id.duplicated().any():
        raise ValueError("Shared export requires unique training and validation frames only.")
    original = rows.set_index("sample_id")
    if not set(chosen.sample_id).issubset(original.index):
        raise ValueError("Selected images must belong to the verified reference export.")
    expected = original.loc[chosen.sample_id].reset_index()[chosen.columns]
    if rf.digest(chosen.to_dict("records")) != rf.digest(expected.to_dict("records")):
        raise ValueError("Selected frame content or image paths changed from the reference.")
    signature = (source_signature if selected is None else
                 rf.digest({"parent": source_signature, "frames": chosen.drop(columns="image_path").to_dict("records")}))
    source_index = json.loads((source_data / "image_index.json").read_text())
    index = {s: source_index[s] for s in chosen.sample_id}
    rf.guard_config(destination / "shared_source.json", {
        "source_data": str(source_data), "source_dataset": source_signature,
        "source_image_index_sha256": rf.file_hash(source_data / "image_index.json"),
        "selected_pixels": rf.digest(index), "images_are_read_only_shared_inputs": True})
    rf.guard_config(destination / "export_identity.json", {"dataset": signature, "jpeg_quality": 95, "format": 1})
    rf.atomic_json(index, destination / "image_index.json")
    for folder, split in (("train", "train"), ("valid", "val"), ("test", "val")):
        target = destination / "coco" / folder
        records = chosen[chosen.split.eq(split)].to_dict("records")
        for record in records:
            record["file_name"] = Path(os.path.relpath(record["image_path"], target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records), target / "_annotations.coco.json")
    saved = chosen.copy()
    for column in ("gt_boxes", "gt_chimp_ids"):
        saved[column] = saved[column].map(json.dumps)
    saved.to_csv(destination.parent / "frame_manifest.csv", index=False)
    return chosen, signature


def make_run(directory, config):
    directory = Path(directory)
    return PilotRun(f"RF-DETR Small {config['resolution']} px", directory / "checkpoint_best_total.pth",
                    directory / "last.ckpt", config, config["stopping"], "val/ema_mAP_50_95", "EMA")


def time_estimate(history, max_epochs, finished=False):
    """First-three projection plus a rolling estimate from committed epochs, including resumes."""
    if len(history) < 3:
        return None
    times = np.array([float(r["train_seconds"]) + float(r["val_seconds"]) for r in history])
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Epoch timings must be finite and nonnegative.")
    remaining = max(0, max_epochs - len(history))
    recent = float(times[-3:].mean())
    return {"completed_epochs": len(history), "maximum_epochs": max_epochs,
            "seconds_per_epoch_first3": float(times[:3].mean()),
            "first3_budget_hours": float(times[:3].mean() * max_epochs / 3600),
            "seconds_per_epoch_recent3": recent,
            "recorded_train_validation_hours": float(times.sum() / 3600),
            "remaining_to_max_hours": recent * remaining / 3600,
            "projected_total_to_max_hours": float((times.sum() + recent * remaining) / 3600),
            "remaining_active_hours": 0.0 if finished else recent * remaining / 3600,
            "finished": bool(finished),
            "scope": "Committed training + validation only; excludes startup, checkpoint I/O, interrupted partial epochs and idle time. Early stopping can shorten the maximum budget."}


def update_estimate(run):
    estimate = time_estimate(run.history, run.progress.max_epochs, run.progress.finished)
    if estimate is not None:
        rf.atomic_json(estimate, run.directory / "time_estimate.json")
        print(f"First-three-epoch maximum-budget estimate: {estimate['first3_budget_hours']:.2f} h. "
              f"Recent-three mean: {estimate['seconds_per_epoch_recent3']/60:.1f} min/epoch; "
              f"remaining active budget: {estimate['remaining_active_hours']:.2f} h. "
              f"State: {run.progress.reason}.")
    return estimate


def train_resolution(run, rows, data_dir, pretrained, device="cuda"):
    """Same native fit/EMA/recovery recipe as the baseline, with an explicit model resolution."""
    config = run.identity
    if importlib.metadata.version("rfdetr") != "1.11.2":
        raise RuntimeError("Use the project's pinned rfdetr==1.11.2.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Select the existing CUDA cvdl kernel before training.")
    if rf.file_hash(__file__) != config["resolution_helper_sha256"]:
        raise ValueError("The resolution helper changed after configuration; rerun setup with a new experiment name.")
    source = Path(config["reference_directory"])
    if (rf.file_hash(source / "run_config.json") != config["reference_config_sha256"]
            or rf.file_hash(source / "data/image_index.json") != config["source_image_index_sha256"]
            or rf.versions() != config["versions"] or rf.code_identity() != config["code"]):
        raise ValueError("Reference data/configuration or implementation changed; refusing incompatible training/resume.")
    if rf.file_hash(pretrained) != config["initialization_sha256"]:
        raise ValueError("The pretrained initialization changed.")
    if not (Path(data_dir) / "export_identity.json").is_file():
        raise FileNotFoundError("Prepare this experiment's COCO index with R640_PREPARE_DATA=True first.")
    rf.validate_export(rows, data_dir, config["dataset"])
    action, payload = run.inspect()
    del payload
    print("Training action:", action, "| resolution:", config["resolution"])
    update_estimate(run)
    if action == "reuse":
        return
    from rfdetr import RFDETRSmall
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    library = run.directory.parents[1] / "library_cache"
    os.environ.update(RF_HOME=str(library / "rfdetr"), HF_HOME=str(library / "huggingface"),
                      WANDB_MODE="disabled")
    torch.hub.set_dir(str(library / "torch"))
    detector = RFDETRSmall(device=device, resolution=config["resolution"], pretrain_weights=str(pretrained))
    detector._align_num_classes_from_dataset(str(Path(data_dir) / "coco"))
    model_config = detector.model_config
    train_config = detector.get_train_config(dataset_dir=str(Path(data_dir) / "coco"),
        output_dir=str(run.directory), resume=str(run.latest) if action == "resume" else None,
        seed=config["seed"], **config["recipe"])
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    resolved = train_config.model_dump(mode="json")
    resolved.pop("resume", None)
    run.resolved({"train_config": resolved, "model_config": model_config.model_dump(mode="json"),
                  "metric": run.metric, "weights": run.weights})
    rf.atomic_json({"train_config": train_config.model_dump(mode="json"),
                    "model_config": model_config.model_dump(mode="json")}, run.directory / "training_config.json")
    native_csv = run.directory / "metrics.csv"
    if action == "resume" and native_csv.exists():
        native = pd.read_csv(native_csv)
        native[native.epoch < run.progress.completed_epochs].to_csv(native_csv, index=False)

    class ResolutionCheckpoint(type(rf_pilot_callback(run))):
        def on_train_epoch_end(self, trainer, module):
            super().on_train_epoch_end(trainer, module)
            update_estimate(run)

    module = RFDETRModelModule(model_config, train_config)
    data_module = RFDETRDataModule(model_config, train_config)
    trainer = build_trainer(train_config, model_config, accelerator="gpu", devices=1)
    trainer.callbacks = [c for c in trainer.callbacks if not isinstance(c, ModelCheckpoint)] + [ResolutionCheckpoint()]
    try:
        trainer.fit(module, data_module, ckpt_path=str(run.latest) if action == "resume" else None, weights_only=False)
    finally:
        del trainer, module, data_module
        gc.collect()
        torch.cuda.empty_cache()


def smoke_check(config, rows, directory, pretrained, device="cuda"):
    """Optional 16/8-frame native check, isolated from the full experiment and its recovery files."""
    directory = Path(directory) / "smoke"
    parts = []
    for split, n in (("train", 16), ("val", 8)):
        pool = rows[rows.split.eq(split)]
        selected = sample_frames_across_videos(pool, {split: n}, seed=config["seed"])
        parts.append(pd.concat([pool[pool.num_chimps.eq(0)].head(1), selected]).drop_duplicates("sample_id").head(n))
    chosen = pd.concat(parts).sort_values(["split", "video_id", "centre_frame"]).reset_index(drop=True)
    chosen, signature = prepare_shared_data(rows, Path(config["reference_directory"]) / "data",
                                           directory / "data", config["dataset"], selected=chosen)
    identity = deepcopy(config)
    identity.update(experiment=config["experiment"] + "/smoke", dataset=signature, selection="16/8-frame interface check",
                    recipe={**config["recipe"], "epochs": 1},
                    stopping=dict(max_epochs=1, first_eligible_epoch=1, patience=1, min_delta=.001))
    rf.guard_config(directory / "run_config.json", identity)
    run = make_run(directory / "models/rfdetr_small", identity)
    train_resolution(run, chosen, directory / "data", pretrained, device)
    action, checkpoint = run.inspect()
    if action != "reuse" or not {"optimizer_states", "lr_schedulers", "callbacks", "loops", "pilot", "rng"}.issubset(checkpoint):
        raise RuntimeError("The native smoke check did not commit complete recovery state.")
    del checkpoint
    from rfdetr import RFDETRSmall
    model = RFDETRSmall.from_checkpoint(str(run.best), trust_checkpoint=True, device=device)
    try:
        if model.model_config.resolution != config["resolution"]:
            raise RuntimeError("Reloaded checkpoint lost its training resolution.")
        model.predict(rf.read_rgb(chosen[chosen.split.eq("val")].iloc[0], Path(config["reference_directory"]).parents[3]), threshold=.01)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print("640 smoke passed: training, validation, resolution-preserving reload and full recovery fields. This is not a convergence test.")


def show_training(run, figure_path):
    if run.status_path.exists():
        run.load_state_dict(json.loads(run.status_path.read_text()))
    if not run.history:
        print("640 training history pending. Enable R640_RUN_TRAIN after data preparation/smoke review.")
        return pd.DataFrame()
    history = rf.show_training(run, figure_path)
    update_estimate(run)
    return history


def evaluate(config, rows, directory, checkpoint, device="cuda", run=False, rerun_reference=False, refresh=False):
    """Common full-validation metrics; old reference caches are read-only, reruns go to the new folder."""
    directory, reference = Path(directory), Path(config["reference_directory"])
    settings = config["evaluation"]
    provenance = dict(dataset=config["dataset"], versions=config["versions"], code=config["code"])
    kwargs = dict(device=device, min_score=settings["min_score"], max_detections=settings["max_detections"])
    reference_weights = reference / "models/rfdetr_small/checkpoint_best_total.pth"
    records512 = rf.cached_validation("reference_512", reference_weights, rows, directory / "predictions", provenance,
                                     run=rerun_reference, refresh=refresh or rerun_reference, **kwargs)
    reference_timing = "new-folder cache / rerun"
    if records512 is None and not rerun_reference:
        records512 = rf.cached_validation("full_baseline", reference_weights, rows, reference / "predictions", provenance,
                                         run=False, **kwargs)
        reference_timing = "historical validated cache; timing from its original session"
    records640 = rf.cached_validation("resolution_640", checkpoint, rows, directory / "predictions",
        {**provenance, "resolution": config["resolution"], "resolution_helper_sha256": config["resolution_helper_sha256"]},
        run=run, refresh=refresh, **kwargs)
    predictions = {name: records for name, records in (("reference_512", records512), ("resolution_640", records640))
                   if records is not None}
    if len(predictions) == 2 and [r["sample_id"] for r in records512] != [r["sample_id"] for r in records640]:
        raise ValueError("Resolution comparisons must use identical ordered validation frames.")
    status = pd.DataFrame([{"model": name, "status": "evaluated" if name in predictions else "pending",
                            "timing_source": reference_timing if name == "reference_512" else "640 native-resolution eager inference"}
                           for name in ("reference_512", "resolution_640")])
    status.to_csv(directory / "metrics/comparison_status.csv", index=False)
    table = rf.detector_report(predictions, settings["operating_confidence"])
    if not table.empty:
        table["resolution"] = table.model.map({"reference_512": 512, "resolution_640": config["resolution"]})
        table["mean_detector_call_ms"] = 1000 / table.detector_call_fps
        table.to_csv(directory / "metrics/resolution_comparison.csv", index=False)
    return predictions, table, status
