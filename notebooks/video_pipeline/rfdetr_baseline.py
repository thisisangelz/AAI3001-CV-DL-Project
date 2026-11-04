"""Full-data RF-DETR notebook support; no training or exports run on import.

Metrics and recovery remain in comparison.py and pilot.py. Saved scores are
fractions; percentages are a display concern. All writers take an explicit new
experiment directory, never the reference pilot directory.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm

from .chimpact import build_per_chimp_manifest, audit_manifest_splits, recording_group_from_video_id
from .comparison import coco_annotations, detection_ap, detection_counts, track_records, tracking_metrics, track_diagnostics
from .detection import build_frame_detection_manifest, box_iou_matrix, greedy_iou_match
from .pilot import PilotRun, atomic_json, atomic_write, rf_pilot_callback, plot_pilot
from .video import read_video_centered, crop_rgb_frames


def digest(value):
    """Stable identity for JSON-compatible configuration and manifest content."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    """Content hash for weights/annotations/images (streamed, not loaded into RAM)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_stamp(path):
    path = Path(path)
    stamp = path.stat()
    return {"path": str(path.resolve()), "bytes": stamp.st_size, "mtime_ns": stamp.st_mtime_ns}


def versions():
    packages = ["torch", "torchvision", "rfdetr", "ultralytics", "pytorch-lightning",
                "pycocotools", "trackeval", "lap", "numpy", "pandas", "Pillow", "opencv-python"]
    result = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "MISSING"
    return result


def code_identity():
    """Invalidate training/evaluation caches if any reused implementation changes."""
    return {name: file_hash(Path(__file__).with_name(name + ".py"))
            for name in ["rfdetr_baseline", "pilot", "comparison", "detection", "tracking", "chimpact", "video"]}


def guard_config(path, config):
    """Reject changed settings without overwriting an existing experiment identity."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Incompatible configuration at {path}. Choose a new EXPERIMENT_NAME.")
        return
    atomic_json(config, path)


def image_dimension(value):
    """Accept the dataset's singleton-list dimension typo, then require a positive integer."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0 or numeric != int(numeric):
        raise ValueError(f"Invalid annotation image dimension: {value!r}")
    return int(numeric)


def build_development_data(project_root, data_dir, seed=42):
    """Reuse the existing split/manifest and add only verified empty train/val frames.

    The shared manifest builder inspects partition assignments for leakage. Only
    train/val rows are returned, probed, visualized or exported by this module.
    Video lengths are OpenCV container counts, not exhaustive decode counts.
    """
    root, data_dir = Path(project_root), Path(data_dir)
    base = root / "data/ChimpACT_release_v1"
    split_paths = {s: base / "splits" / f"{s}.csv" for s in ["train", "val", "test"]}
    if not all(p.is_file() for p in split_paths.values()):
        raise FileNotFoundError("Full baseline requires the existing complete split CSVs; no new split is inferred.")
    result = build_per_chimp_manifest(base / "videos_full", base / "labels", base / "action_list.txt",
        split_csv_paths=split_paths, seed=seed, path_root=root)
    audit = audit_manifest_splits(result.manifest)
    if audit.query("unit in ['video', 'recording group']").overlap_count.ne(0).any():
        raise ValueError("Video/recording leakage in existing partitions.")
    positives = build_frame_detection_manifest(result.manifest).query("split in ['train', 'val']").copy()
    # Include entirely empty videos as well; they need not occur in the positive manifest.
    assignments = {}
    for split, path in split_paths.items():
        for value in pd.read_csv(path, header=None)[0].astype(str):
            video = Path(value.replace("\\", "/")).stem
            if video.lower() != "video_id":
                assignments[video] = split
    metadata, empties, issues, sources = [], [], [], []
    for video, split in tqdm(sorted(assignments.items()), desc="Annotation checks"):
        if split not in {"train", "val"}:
            continue
        label = base / "labels" / f"{video}.json"
        payload = json.loads(label.read_text(encoding="utf-8"))
        sources.append({"video_id": video, "annotation_sha256": file_hash(label)})
        annotated_ids = {a["image_id"] for a in payload["annotations"]}
        for a in payload["annotations"]:
            if not np.isfinite(np.asarray(a["bbox"], dtype=float)).all():
                raise ValueError(f"Non-finite raw box in {label}")
        for image in payload["images"]:
            frame = int(Path(image["file_name"].replace("\\", "/")).stem) * 10
            sample = f"{video}__f{frame:06d}"
            width, height = image_dimension(image["width"]), image_dimension(image["height"])
            if isinstance(image["width"], list) or isinstance(image["height"], list):
                issues.append({"sample_id": sample, "issue": "singleton dimension normalized; checked against video metadata"})
            metadata.append({"sample_id": sample, "width": width, "height": height})
            if image.get("box_cnt") == 0 and image["id"] in annotated_ids:
                issues.append({"sample_id": sample, "issue": "box_cnt=0 but annotated; positive retained"})
            elif image["id"] not in annotated_ids:
                if image.get("box_cnt") == 0:
                    empties.append({"sample_id": sample, "video_id": video,
                        "video_path": str((base / "videos_full" / f"{video}.mp4").relative_to(root)),
                        "centre_frame": frame, "split": split, "gt_boxes": [], "gt_chimp_ids": [], "num_chimps": 0})
                else:
                    issues.append({"sample_id": sample, "issue": "no annotations and not verified empty; excluded"})
    frames = pd.concat([positives, pd.DataFrame(empties)], ignore_index=True)
    frames = frames.merge(pd.DataFrame(metadata), on="sample_id", validate="one_to_one")
    frames["recording_group"] = frames.video_id.map(recording_group_from_video_id)
    frames = frames.sort_values(["split", "video_id", "centre_frame"]).reset_index(drop=True)
    if frames.sample_id.duplicated().any() or not frames.groupby("recording_group").split.nunique().eq(1).all():
        raise ValueError("Duplicate frames or recording leakage.")
    video_rows = []
    for video, rows in tqdm(frames.groupby("video_id"), desc="Video metadata"):
        path = root / rows.iloc[0].video_path
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open {path}")
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        if count <= rows.centre_frame.max() or rows.centre_frame.min() < 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video length/FPS/frame index: {path}")
        if not rows.width.eq(width).all() or not rows.height.eq(height).all():
            raise ValueError(f"Annotation/video dimensions disagree: {video}")
        if rows.iloc[0].split == "val" and len(rows) > 1 and not np.all(np.diff(rows.centre_frame) == 10):
            raise ValueError(f"Validation clip has missing annotation steps: {video}; do not thin tracking clips.")
        video_rows.append({"video_id": video, "split": rows.iloc[0].split, "fps": fps,
                           "source_frames_container": count, "annotated_frames": len(rows), **file_stamp(path)})
    video_table = pd.DataFrame(video_rows)
    frames["fps"] = frames.video_id.map(video_table.set_index("video_id").fps)
    frames["image_path"] = [str(data_dir / "images" / r.split / f"{i:06d}.jpg") for i, r in enumerate(frames.itertuples())]
    for row in frames.itertuples():
        boxes = np.asarray(row.gt_boxes, dtype=float).reshape(-1, 4)
        if (len(boxes) != len(row.gt_chimp_ids) or len(set(row.gt_chimp_ids)) != len(boxes)
            or not np.isfinite(boxes).all() or not (boxes[:, 2:] > boxes[:, :2]).all()
            or (boxes < 0).any() or (boxes[:, [0, 2]] > row.width).any() or (boxes[:, [1, 3]] > row.height).any()):
            raise ValueError(f"Invalid post-clipping boxes/IDs: {row.sample_id}")
    signature = digest({"frames": frames.drop(columns="image_path").to_dict("records"),
                        "annotations": sources, "videos": video_table.to_dict("records"), "stride": 10})
    return frames, audit, video_table, pd.DataFrame(issues, columns=["sample_id", "issue"]), signature


def read_rgb(row, project_root, cached=True):
    """Decode original frame or load the experiment's quality-95 JPEG."""
    if cached and Path(row.image_path).is_file():
        with Image.open(row.image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = read_video_centered(Path(project_root) / row.video_path, int(row.centre_frame), 1, 1)[0]
    if rgb.shape[:2] != (row.height, row.width):
        raise ValueError(f"Decoded dimensions disagree: {row.sample_id}")
    return rgb


def export_rf_data(rows, project_root, data_dir, signature):
    """Export train/valid COCO with a validation-only test alias; interrupted exports resume."""
    data_dir = Path(data_dir)
    if set(rows.split) != {"train", "val"}:
        raise ValueError("Exporter accepts train and validation only.")
    guard_config(data_dir / "export_identity.json", {"dataset": signature, "jpeg_quality": 95, "format": 1})
    index_path = data_dir / "image_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for i, row in enumerate(tqdm(rows.itertuples(), total=len(rows), desc="Export JPEGs"), 1):
        path = Path(row.image_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = index.get(row.sample_id)
        if path.exists() and expected is not None:
            if file_hash(path) != expected:
                raise ValueError(f"Exported JPEG changed: {path}; use a new experiment or restore the file.")
        else:
            rgb = read_rgb(row, project_root, cached=False)
            atomic_write(path, lambda p: Image.fromarray(rgb).save(p, format="JPEG", quality=95))
            index[row.sample_id] = file_hash(path)
        # Periodic ledger makes interrupted exports resumable without trusting orphan JPEGs.
        if i % 200 == 0:
            atomic_json(index, index_path)
    atomic_json(index, index_path)
    for folder, split in [("train", "train"), ("valid", "val"), ("test", "val")]:
        destination = data_dir / "coco" / folder
        records = rows[rows.split.eq(split)].to_dict("records")
        for record in records:
            record["file_name"] = Path(os.path.relpath(record["image_path"], destination)).as_posix()
        atomic_json(coco_annotations(records), destination / "_annotations.coco.json")
    validate_export(rows, data_dir, signature)


def validate_export(rows, data_dir, signature):
    """Verify exact COCO content, all image hashes, empties and validation alias before GPU work."""
    data_dir = Path(data_dir)
    identity = json.loads((data_dir / "export_identity.json").read_text())
    if identity != {"dataset": signature, "jpeg_quality": 95, "format": 1}:
        raise ValueError("Export identity changed; choose a new experiment.")
    index = json.loads((data_dir / "image_index.json").read_text())
    if set(index) != set(rows.sample_id):
        raise ValueError("Export is incomplete or contains a different frame selection.")
    for folder, split in [("train", "train"), ("valid", "val"), ("test", "val")]:
        destination = data_dir / "coco" / folder
        records = rows[rows.split.eq(split)].to_dict("records")
        for record in records:
            record["file_name"] = Path(os.path.relpath(record["image_path"], destination)).as_posix()
        if json.loads((destination / "_annotations.coco.json").read_text()) != coco_annotations(records):
            raise ValueError(f"COCO content mismatch: {folder}")
    for row in tqdm(rows.itertuples(), total=len(rows), desc="Verify exported pixels"):
        if file_hash(row.image_path) != index[row.sample_id]:
            raise ValueError(f"Changed image: {row.image_path}")
    return digest(index)


def epoch_estimate(history, max_epochs):
    """Simple first-three-completed-epoch estimate; no claim of early-stop time prediction."""
    if len(history) < 3:
        return None
    first = pd.DataFrame(history).iloc[:3]
    seconds = (first.train_seconds + first.val_seconds).mean()
    return {"seconds_per_epoch_first3": float(seconds), "budget_hours": float(seconds * max_epochs / 3600),
            "remaining_budget_hours": float(seconds * max(max_epochs - len(history), 0) / 3600)}


def make_run(directory, identity, stopping):
    directory = Path(directory)
    return PilotRun("RF-DETR Small full-data baseline", directory / "checkpoint_best_total.pth",
                    directory / "last.ckpt", identity, stopping, "val/ema_mAP_50_95", "EMA")


def train_rf(run, data_dir, pretrained, recipe, seed, device="cuda"):
    """Minimally adapt the reference's native Lightning fit and full checkpoint callback."""
    if importlib.metadata.version("rfdetr") != "1.11.2":
        raise RuntimeError("This native adapter requires the project's pinned rfdetr==1.11.2.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Select the existing CUDA cvdl kernel before training.")
    action, payload = run.inspect()
    del payload
    print("Training action:", action)
    if action == "reuse":
        return
    from rfdetr import RFDETRSmall
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from pytorch_lightning.callbacks import ModelCheckpoint
    if not Path(pretrained).is_file():
        raise FileNotFoundError("Reference released rf-detr-small.pth initialization is required.")
    detector = RFDETRSmall(device=device, resolution=512, pretrain_weights=str(pretrained))
    detector._align_num_classes_from_dataset(str(Path(data_dir) / "coco"))
    model_config = detector.model_config
    train_config = detector.get_train_config(dataset_dir=str(Path(data_dir) / "coco"),
        output_dir=str(run.directory), resume=str(run.latest) if action == "resume" else None,
        seed=seed, **recipe)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    resolved = train_config.model_dump(mode="json")
    resolved.pop("resume", None)
    run.resolved({"train_config": resolved, "model_config": model_config.model_dump(mode="json"),
                  "metric": run.metric, "weights": run.weights})
    atomic_json({"train_config": train_config.model_dump(mode="json"),
                 "model_config": model_config.model_dump(mode="json")}, run.directory / "training_config.json")
    native_csv = run.directory / "metrics.csv"
    if action == "resume" and native_csv.exists():
        native = pd.read_csv(native_csv)
        native[native.epoch < run.progress.completed_epochs].to_csv(native_csv, index=False)
    # Extend only presentation: the reference callback still owns all commits and stopping.
    class BaselineCheckpoint(type(rf_pilot_callback(run))):
        def on_train_epoch_end(self, trainer, module):
            super().on_train_epoch_end(trainer, module)
            estimate = epoch_estimate(run.history, run.progress.max_epochs)
            if estimate is not None:
                atomic_json(estimate, run.directory / "time_estimate.json")
                print(f"\nFirst 3 epochs: budget ~{estimate['budget_hours']:.2f} h; "
                      f"remaining to maximum ~{estimate['remaining_budget_hours']:.2f} h "
                      "(train + validation only; early stopping may shorten this).")
    module = RFDETRModelModule(model_config, train_config)
    data_module = RFDETRDataModule(model_config, train_config)
    trainer = build_trainer(train_config, model_config, accelerator="gpu", devices=1)
    trainer.callbacks = [c for c in trainer.callbacks if not isinstance(c, ModelCheckpoint)] + [BaselineCheckpoint()]
    try:
        trainer.fit(module, data_module, ckpt_path=str(run.latest) if action == "resume" else None, weights_only=False)
    finally:
        del trainer, module, data_module
        gc.collect()
        torch.cuda.empty_cache()


def show_training(run, figure_path):
    """Read compact history and reuse the reference's loss/AP/LR plotting helper."""
    if run.status_path.exists():
        run.load_state_dict(json.loads(run.status_path.read_text()))
    frame = pd.DataFrame(run.history)
    if not frame.empty:
        columns = ["epoch", "train_loss", "val_loss", "val_AP50_95", "best_epoch", "bad_checks", "train_seconds", "val_seconds"]
        from IPython.display import display
        display(frame[columns].tail(8).style.format({"val_AP50_95": "{:.1%}", "train_loss": "{:.3f}",
            "val_loss": "{:.3f}", "train_seconds": "{:.1f}", "val_seconds": "{:.1f}"}))
        plot_pilot(run, figure_path)
        estimate = epoch_estimate(run.history, run.progress.max_epochs)
        print("Completion:", run.progress.reason, "| selected epoch:", run.progress.best_epoch)
        if estimate:
            print("First-three-epoch estimate:", {k: round(v, 2) for k, v in estimate.items()})
    else:
        print("Training history pending. Enable RUN_BASELINE_TRAIN after export/smoke review.")
    return frame


def _predict(model, rgb, min_score, max_detections):
    output = model.predict(Image.fromarray(rgb), threshold=min_score)
    keep = np.asarray(output.class_id) == 0
    boxes = np.asarray(output.xyxy[keep], dtype=float).reshape(-1, 4)
    scores = np.asarray(output.confidence[keep], dtype=float)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, rgb.shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, rgb.shape[0])
    valid = np.isfinite(boxes).all(1) & np.isfinite(scores) & (scores >= min_score) & (scores <= 1)
    valid &= (boxes[:, 2:] > boxes[:, :2]).all(1)
    order = np.argsort(-scores[valid], kind="stable")[:max_detections]
    return boxes[valid][order].tolist(), scores[valid][order].tolist()


def cached_validation(name, checkpoint, rows, cache_dir, provenance, device="cuda", run=False, refresh=False,
                      min_score=.01, max_detections=100):
    """Never substitute a model or reuse predictions with stale weights/data/pixels/settings."""
    checkpoint, cache_dir = Path(checkpoint), Path(cache_dir)
    if set(rows.split) != {"val"}:
        raise ValueError("Only development validation is enabled.")
    if not checkpoint.is_file():
        print(f"{name}: checkpoint unavailable; comparison pending.")
        return None
    if not rows.image_path.map(lambda p: Path(p).is_file()).all():
        print(f"{name}: export validation JPEGs first; pending.")
        return None
    pixels = {r.sample_id: file_hash(r.image_path) for r in tqdm(rows.itertuples(), total=len(rows), desc=f"{name} pixel identity")}
    metadata = {"provenance": provenance, "checkpoint_sha256": file_hash(checkpoint), "pixels": digest(pixels),
                "frames": rows.sample_id.tolist(), "min_score": min_score, "max_detections": max_detections,
                "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                "adapter": "RFDETRSmall.from_checkpoint; native resolution; class0; rgb; eager; warmup3"}
    path = cache_dir / f"{name}_val.json"
    if path.exists() and not refresh:
        cached = json.loads(path.read_text())
        if cached["metadata"] == metadata and [r["sample_id"] for r in cached["records"]] == rows.sample_id.tolist():
            return cached["records"]
        print(f"{name}: incompatible prediction cache; inference must be enabled to regenerate it.")
    if not run:
        print(f"{name}: predictions pending (inference switch disabled).")
        return None
    from rfdetr import RFDETRSmall
    model = RFDETRSmall.from_checkpoint(str(checkpoint), trust_checkpoint=True, device=device)
    records = []
    try:
        with torch.inference_mode():
            with Image.open(rows.iloc[0].image_path) as image:
                warmup = np.asarray(image.convert("RGB"))
            for _ in range(3):
                _predict(model, warmup, min_score, max_detections)
            for row in tqdm(rows.itertuples(), total=len(rows), desc=f"{name} full validation"):
                started = time.perf_counter()
                with Image.open(row.image_path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                load_seconds = time.perf_counter() - started
                if device == "cuda":
                    torch.cuda.synchronize()
                started = time.perf_counter()
                boxes, scores = _predict(model, rgb, min_score, max_detections)
                if device == "cuda":
                    torch.cuda.synchronize()
                records.append({"sample_id": row.sample_id, "video_id": row.video_id, "frame": int(row.centre_frame),
                    "width": int(row.width), "height": int(row.height), "fps": float(row.fps),
                    "recording_group": row.recording_group, "gt_boxes": row.gt_boxes, "gt_chimp_ids": row.gt_chimp_ids,
                    "pred_boxes": boxes, "scores": scores, "inference_seconds": time.perf_counter() - started,
                    "image_load_seconds": load_seconds})
        atomic_json({"metadata": metadata, "records": records}, path)
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return records


def detector_report(predictions, threshold=.5):
    rows = []
    for name, records in predictions.items():
        rows.append({"model": name, "frames": len(records), **detection_ap(records), **detection_counts(records, threshold),
                     "detector_call_fps": len(records) / sum(r["inference_seconds"] for r in records)})
    return pd.DataFrame(rows)


def confidence_report(predictions, destination, threshold=.5):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows = [{"model": name, **detection_counts(records, float(t))} for name, records in predictions.items()
            for t in np.arange(.05, 1, .05)]
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("Confidence analysis pending predictions.")
        return frame
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for name, group in frame.groupby("model"):
        axes[0].plot(group.threshold, group.precision50, label=f"{name} precision")
        axes[0].plot(group.threshold, group.recall50, "--", label=f"{name} recall")
        axes[1].plot(group.threshold, group.F1_50, label=name)
    for ax in axes:
        ax.axvline(threshold, color="grey", linestyle=":", label="reference 0.50")
        ax.set(xlabel="Confidence threshold", ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Precision / recall @ IoU 0.50")
    axes[1].set_ylabel("F1 @ IoU 0.50")
    _save_figure(fig, destination)
    return frame


def evaluate_trackers(records, configs, run_dir, provenance):
    """Fixed trackers only; recording results are official recombinations, not video means."""
    run_dir = Path(run_dir)
    outputs, summary, recordings = {}, [], []
    atomic_json({"settings": configs, "provenance": provenance}, run_dir / "metrics/tracker_provenance.json")
    for kind, settings in tqdm(configs.items(), desc="Fixed trackers"):
        output = []
        # Preserve complete clips and reset per-video IDs via the shared adapter.
        by_video = pd.DataFrame([{"index": i, "video": r["video_id"]} for i, r in enumerate(records)])
        for _, group in tqdm(by_video.groupby("video"), desc=kind, leave=False):
            output.extend(track_records([records[i] for i in group["index"]], kind, settings))
        outputs[kind] = output
        scores, per_video = tracking_metrics(output)
        diagnostics, per_track = track_diagnostics(output)
        detector_seconds = sum(r["inference_seconds"] for r in records)
        cached_io_seconds = sum(r["image_load_seconds"] for r in records)
        tracker_seconds = sum(r["tracking_seconds"] for r in output)
        summary.append({"tracker": kind, **scores, **diagnostics,
            "cached_jpeg_pipeline_fps_estimate": len(records) / (detector_seconds + cached_io_seconds + tracker_seconds)})
        per_video.to_csv(run_dir / "metrics" / f"{kind}_per_video.csv", index=False)
        per_track.to_csv(run_dir / "metrics" / f"{kind}_track_diagnostics.csv", index=False)
        for recording in sorted({r["recording_group"] for r in output}):
            subset = [r for r in output if r["recording_group"] == recording]
            metrics, _ = tracking_metrics(subset)
            diag, _ = track_diagnostics(subset)
            recordings.append({"tracker": kind, "recording_group": recording, "frames": len(subset), **metrics, **diag})
        exports = [{"video_id": r["video_id"], "frame": r["frame"], "timestamp_seconds": r["frame"] / r["fps"],
                    "track_id": tid, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "score": score}
                   for r in output for box, tid, score in zip(r["track_boxes"], r["track_ids"], r["track_scores"], strict=True)]
        pd.DataFrame(exports, columns=["video_id", "frame", "timestamp_seconds", "track_id", "x1", "y1", "x2", "y2", "score"]).to_csv(
            run_dir / "tracks" / f"{kind}_val.csv", index=False)
    return outputs, pd.DataFrame(summary), pd.DataFrame(recordings)


def _save_figure(fig, path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _boxes(ax, boxes, labels=None, color="lime", linestyle="-"):
    from matplotlib.patches import Rectangle
    labels = labels if labels is not None else [""] * len(boxes)
    for (x1, y1, x2, y2), label in zip(boxes, labels, strict=True):
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color, lw=1.5, linestyle=linestyle))
        if label:
            ax.text(x1, max(y1 - 3, 0), str(label), color=color, fontsize=8,
                    bbox={"facecolor": "black", "alpha": .7, "pad": 1})


def _overlap(row):
    matrix = box_iou_matrix(row.gt_boxes, row.gt_boxes)
    np.fill_diagonal(matrix, 0)
    return float(matrix.max()) if matrix.size else 0.


def ground_truth_grid(frames, project_root, destination):
    """One 2x2 grid: empty, single, crowded and overlapping boxes (occlusion proxy)."""
    import matplotlib.pyplot as plt
    overlap = frames.apply(_overlap, axis=1)
    choices = [("verified empty", frames.query("num_chimps == 0").head(1)),
               ("single", frames.query("num_chimps == 1").head(1)),
               ("crowded", frames.nlargest(1, "num_chimps")),
               ("box overlap (inspect occlusion)", frames.loc[[overlap.idxmax()]] if overlap.max() > 0 else frames.iloc[:0])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (label, selected) in zip(axes.ravel(), choices):
        ax.axis("off")
        if selected.empty:
            ax.set_title(label + ": unavailable")
            continue
        row = next(selected.itertuples())
        ax.imshow(read_rgb(row, project_root))
        _boxes(ax, row.gt_boxes)
        ax.set_title(f"{label} | {row.video_id}\nf{row.centre_frame:06d}; {row.num_chimps} GT", fontsize=8)
    _save_figure(fig, destination)


def select_visual_frames(frames, video=None, source_frames=None, count=3):
    """One selector shared by detector, tracking and crop figures."""
    video = video or frames.groupby("video_id").num_chimps.mean().idxmax()
    rows = frames[frames.video_id.eq(video)].sort_values("centre_frame")
    if rows.empty:
        raise ValueError("Choose a video_id in the validation manifest.")
    if source_frames is not None:
        if not set(source_frames).issubset(set(rows.centre_frame)):
            raise ValueError("Requested frames must be actual annotated source-frame indices in this clip.")
        return rows[rows.centre_frame.isin(source_frames)].head(count)
    return rows.iloc[np.unique(np.linspace(0, len(rows)-1, min(count, len(rows)), dtype=int))]


def prediction_panel(predictions, shown, project_root, destination, threshold=.5):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not predictions:
        print("Same-frame prediction panel pending.")
        return
    fig, axes = plt.subplots(len(predictions), len(shown), figsize=(5*len(shown), 3.5*len(predictions)), squeeze=False)
    for line, (name, records) in zip(axes, predictions.items()):
        lookup = {r["sample_id"]: r for r in records}
        for ax, row in zip(line, shown.itertuples()):
            record = lookup[row.sample_id]
            ax.imshow(read_rgb(row, project_root)); ax.axis("off")
            _boxes(ax, row.gt_boxes, color="lime", linestyle="--")
            keep = [(b, s) for b, s in zip(record["pred_boxes"], record["scores"]) if s >= threshold]
            _boxes(ax, [b for b, _ in keep], [f"{s:.2f}" for _, s in keep], color="cyan")
            ax.set_title(f"{name} | {row.video_id}\nf{row.centre_frame:06d}", fontsize=8)
    fig.legend(handles=[Line2D([0], [0], color="lime", ls="--", label="ground truth"),
                        Line2D([0], [0], color="cyan", label="prediction + confidence")], loc="lower center", ncol=2)
    fig.subplots_adjust(bottom=.1)
    _save_figure(fig, destination)


def failure_gallery(records, frames, project_root, destination, threshold=.5, count=3):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    errors, lookup = [], {}
    for r in records:
        boxes = [b for b, s in zip(r["pred_boxes"], r["scores"]) if s >= threshold]
        matches, extra, missed = greedy_iou_match(boxes, r["gt_boxes"], min_iou=.5)
        errors.append({"sample_id": r["sample_id"], "video_id": r["video_id"], "recording_group": r["recording_group"],
                       "frame": r["frame"], "TP": len(matches), "FP": len(extra), "FN": len(missed),
                       "severity": 3*len(missed)+2*len(extra)})
        lookup[r["sample_id"]] = (r, boxes, extra, missed)
    table = pd.DataFrame(errors).sort_values("severity", ascending=False)
    selected = table.query("severity > 0").drop_duplicates("recording_group").head(count)
    if selected.empty:
        print("No unmatched boxes at the reference threshold/IoU in these results.")
        return table
    fig, axes = plt.subplots(1, len(selected), figsize=(5*len(selected), 3.8), squeeze=False)
    rows = frames.set_index("sample_id", drop=False)
    for ax, item in zip(axes.ravel(), selected.itertuples()):
        record, boxes, extra, missed = lookup[item.sample_id]
        ax.imshow(read_rgb(rows.loc[item.sample_id], project_root)); ax.axis("off")
        _boxes(ax, record["gt_boxes"], color="grey", linestyle="--")
        _boxes(ax, [record["gt_boxes"][i] for i in missed], ["missed GT"]*len(missed), "red")
        _boxes(ax, [boxes[i] for i in extra], ["unmatched pred"]*len(extra), "magenta")
        ax.set_title(f"{item.video_id}\nf{item.frame:06d}: FP {item.FP}, FN {item.FN}", fontsize=8)
    fig.legend(handles=[Line2D([0], [0], color=c, label=t) for c, t in
                        [("grey", "all GT"), ("red", "missed GT"), ("magenta", "unmatched prediction")]],
               loc="lower center", ncol=3)
    _save_figure(fig, destination)
    return table


def tracking_panel(outputs, shown, project_root, destination):
    import matplotlib.pyplot as plt
    if not outputs:
        print("Tracking panel pending fixed-tracker evaluation.")
        return
    fig, axes = plt.subplots(len(outputs), len(shown), figsize=(5*len(shown), 3*len(outputs)), squeeze=False)
    colors = plt.get_cmap("tab20")
    for line, (kind, records) in zip(axes, outputs.items()):
        lookup = {r["sample_id"]: r for r in records}
        for ax, row in zip(line, shown.itertuples()):
            r = lookup[row.sample_id]
            ax.imshow(read_rgb(row, project_root)); ax.axis("off")
            for box, tid, score in zip(r["track_boxes"], r["track_ids"], r["track_scores"], strict=True):
                _boxes(ax, [box], [f"ID {tid} / {score:.2f}"], colors(int(tid) % 20))
            ax.set_title(f"{kind} | {row.video_id}\nf{row.centre_frame:06d}", fontsize=8)
    _save_figure(fig, destination)


def crop_panel(records, shown, project_root, destination, threshold=.5, context_scale=1.15, max_crops=4):
    """Inspect predicted crops only; no ground truth is used to generate crop boxes."""
    import matplotlib.pyplot as plt
    r = {r["sample_id"]: r for r in records}[shown.iloc[0].sample_id]
    keep = [(b, s) for b, s in zip(r["pred_boxes"], r["scores"]) if s >= threshold][:max_crops]
    if not keep:
        print("No above-threshold crops on the first selected frame; choose another frame.")
        return
    rgb = read_rgb(shown.iloc[0], project_root)
    fig, axes = plt.subplots(1, len(keep), figsize=(3*len(keep), 3), squeeze=False)
    for ax, (box, score) in zip(axes.ravel(), keep):
        ax.imshow(crop_rgb_frames(rgb[None], box, context_scale)[0]); ax.axis("off")
        ax.set_title(f"f{r['frame']:06d} | {score:.2f}\ncontext {context_scale:g}x", fontsize=8)
    _save_figure(fig, destination)
