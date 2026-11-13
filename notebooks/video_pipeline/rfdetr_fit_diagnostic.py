"""Fixed-checkpoint fit/generalisation probe; never trains or changes frozen inputs.

The broad cohort covers every recording component. A second cohort has identical
frame-count distributions across source-specific GT size/crowding/overlap strata.
Matching is fixed before inference; it is descriptive, not a causal adjustment.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from . import rfdetr_baseline as rf
from . import rfdetr_merged_data as data
from .detection import greedy_iou_match


PROTOCOL = "fixed_ema_fit_gap_v1"
ADAPTER = "RFDETRSmall.from_checkpoint; native resolution; class0; rgb; eager; warmup3"
SIZE_BINS = ["<16", "16-32", "32-64", "64-128", "128+", "empty"]
CROWD_BINS = ["empty", "1", "2", "3-4", "5+"]


@dataclass
class FitPlan:
    run_dir: Path
    output_dir: Path
    checkpoint: Path
    config: dict
    metadata: dict
    selected: pd.DataFrame
    validation_records: list[dict]
    image_index: dict
    coverage: pd.DataFrame
    composition: pd.DataFrame
    runtime: dict


def _rank(seed, *parts):
    return hashlib.sha256(json.dumps([int(seed), *parts], separators=(",", ":")).encode()).hexdigest()


def _size_bin(value):
    return SIZE_BINS[int(np.searchsorted([16, 32, 64, 128], value, side="right"))]


def _box_features(boxes, width, height, resolution):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not len(boxes):
        return [], []
    wh = boxes[:, 2:] - boxes[:, :2]
    if not np.isfinite(boxes).all() or (wh <= 0).any():
        raise ValueError("Invalid ground-truth geometry in the frozen manifest")
    # RF-DETR's validation/prediction square resize scales the axes separately.
    short_sides = np.minimum(wh[:, 0] * resolution / width, wh[:, 1] * resolution / height)
    lo = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(2)
    areas = wh.prod(1)
    overlap = intersection / np.minimum(areas[:, None], areas[None, :])
    np.fill_diagonal(overlap, 0)
    return short_sides.tolist(), (overlap >= .30).any(1).tolist()


def describe_frames(rows, resolution):
    out = rows.copy()
    values = []
    for row in rows.itertuples():
        sizes, overlaps = _box_features(row.gt_boxes, row.width, row.height, resolution)
        n = len(sizes)
        crowd = "empty" if n == 0 else str(n) if n <= 2 else "3-4" if n <= 4 else "5+"
        size = _size_bin(min(sizes)) if sizes else "empty"
        overlap = bool(any(overlaps))
        values.append((size, crowd, overlap, f"{size}|{crowd}|{int(overlap)}"))
    out[["min_size_bin", "crowding_bin", "overlap_proxy", "frame_stratum"]] = pd.DataFrame(values, index=out.index)
    return out


def select_cohort(rows, *, per_source=1000, seed=42, temporal_bin_seconds=1.0):
    """Balance components, then GT strata and videos; no replacement or predictions.

    One candidate per video/time bin reduces adjacent-frame repetition. It is not
    a minimum time gap and does not make frames statistically independent.
    """
    if int(per_source) != per_source or per_source < 1 or temporal_bin_seconds <= 0:
        raise ValueError("Use a positive integer sample count and positive temporal bin size")
    parts = []
    for (source, split), pool in rows.groupby(["source_id", "split"], sort=True):
        if pool.component_uid.nunique() > per_source:
            raise ValueError(f"{source}/{split}: sample count must cover all {pool.component_uid.nunique()} blocks")
        pool = pool.copy()
        pool["_rank"] = [_rank(seed, source, split, s) for s in pool.sample_id]
        pool["_time_bin"] = np.floor(pool.timestamp_seconds.astype(float) / temporal_bin_seconds).astype(int)
        candidates = pool.sort_values("_rank").drop_duplicates(["video_id", "_time_bin"])
        # Each block's queue alternates strata, and alternates videos within each stratum.
        queues = {}
        for component, block in candidates.groupby("component_uid", sort=True):
            strata = []
            for stratum, group in block.groupby("frame_stratum", sort=True):
                videos = [deque(g.index.tolist()) for _, g in group.groupby("video_id", sort=True)]
                merged = []
                while videos:
                    for q in videos:
                        merged.append(q.popleft())
                    videos = [q for q in videos if q]
                strata.append((stratum, deque(merged)))
            strata.sort(key=lambda item: _rank(seed, component, item[0]))
            merged = []
            while strata:
                for _, q in strata:
                    merged.append(q.popleft())
                strata = [(s, q) for s, q in strata if q]
            queues[component] = deque(merged)
        order = sorted(queues, key=lambda c: _rank(seed, source, split, c))
        chosen = []
        target = min(int(per_source), len(candidates))
        while len(chosen) < target:
            for component in order:
                if queues[component]:
                    chosen.append(queues[component].popleft())
                    if len(chosen) == target:
                        break
        selected = pool.loc[chosen].drop(columns=["_rank", "_time_bin"])
        if set(selected.component_uid) != set(pool.component_uid):
            raise ValueError("Recording-block coverage failed")
        parts.append(selected)
    selected = pd.concat(parts).sort_values(["split", "source_id", "video_id", "centre_frame"]).reset_index(drop=True)
    selected["matched"] = False
    # Freeze common-support selection using GT only, before looking at any predictions.
    for (source, stratum), group in selected.groupby(["source_id", "frame_stratum"], sort=True):
        sides = {s: g for s, g in group.groupby("split")}
        if set(sides) != {"train", "val"}:
            continue
        n = min(len(sides["train"]), len(sides["val"]))
        for split, side in sides.items():
            ordered = sorted(side.index, key=lambda i: _rank(seed, "match", source, split, selected.loc[i, "sample_id"]))
            selected.loc[ordered[:n], "matched"] = True
    return selected


def _assert_record(row, record, *, min_score, max_detections):
    if (record["sample_id"] != row.sample_id or record["video_id"] != row.video_id
            or int(record["frame"]) != int(row.centre_frame)
            or int(record["width"]) != int(row.width) or int(record["height"]) != int(row.height)
            or rf.digest(record["gt_boxes"]) != rf.digest(row.gt_boxes)
            or rf.digest(record["gt_chimp_ids"]) != rf.digest(row.gt_chimp_ids)):
        raise ValueError(f"Prediction/ground-truth identity mismatch: {row.sample_id}")
    boxes = np.asarray(record["pred_boxes"], dtype=float).reshape(-1, 4)
    scores = np.asarray(record["scores"], dtype=float)
    if (len(boxes) != len(scores) or len(scores) > max_detections or not np.isfinite(boxes).all()
            or not np.isfinite(scores).all() or (scores < min_score).any() or (scores > 1).any()
            or (boxes[:, 2:] <= boxes[:, :2]).any()
            or (boxes[:, [0, 2]] < 0).any() or (boxes[:, [0, 2]] > row.width).any()
            or (boxes[:, [1, 3]] < 0).any() or (boxes[:, [1, 3]] > row.height).any()):
        raise ValueError(f"Invalid cached predictions: {row.sample_id}")


def _coverage(selected, full):
    result = []
    for (source, split), group in selected.groupby(["source_id", "split"], sort=True):
        pool = full.loc[full.source_id.eq(source) & full.split.eq(split)]
        matched = group.loc[group.matched]
        result.append(dict(source_id=source, split=split, frames=len(group), pool_frames=len(pool),
                           blocks=group.component_uid.nunique(), pool_blocks=pool.component_uid.nunique(),
                           videos=group.video_id.nunique(), matched_frames=len(matched),
                           matched_blocks=matched.component_uid.nunique()))
    return pd.DataFrame(result)


def prepare(run_dir, *, per_source=1000, seed=42, temporal_bin_seconds=1.0, expected_best_epoch=12):
    """Restore the saved run independently of earlier notebook cells; CPU/read-only inputs."""
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "run_config.json").read_text())
    integrity = json.loads((run_dir / "manifest_integrity.json").read_text())
    if (rf.file_hash(run_dir / "frame_manifest.csv") != integrity["frames"]
            or integrity["dataset"] != config["dataset"]
            or config["dataset_identity"]["schema_version"] != 3):
        raise ValueError("Expected an intact frozen v3 frame manifest")
    frames = data.load_manifest(run_dir / "frame_manifest.csv")
    if (set(frames.split) != {"train", "val"} or frames.sample_id.duplicated().any()
            or (frames.groupby("component_uid").split.nunique() != 1).any()
            or (frames.groupby("video_id").split.nunique() != 1).any()
            or rf.digest(frames.drop(columns=["image_path", "video_path"]).to_dict("records"))
            != config["dataset_identity"]["selected_frames_sha256"]):
        raise ValueError("Unsafe or changed frozen frame selection")
    checkpoint = run_dir / "models/rfdetr_small/checkpoint_best_total.pth"
    status = json.loads((run_dir / "models/rfdetr_small/pilot_status.json").read_text())
    if (status["progress"]["best_epoch"] != expected_best_epoch
            or status.get("best_file", {}).get("epoch") != expected_best_epoch
            or status.get("validation_weights") != "EMA"):
        raise ValueError(f"Expected selected EMA epoch {expected_best_epoch}; do not silently compare another checkpoint")
    # _predict is exactly the adapter used to make the complete validation cache.
    if rf.file_hash(Path(rf.__file__)) != config["code"]["rfdetr_baseline"]:
        raise ValueError("Inference helper differs from the saved run; preprocessing must be reconciled first")
    versions = rf.versions()
    for key in ["rfdetr", "torch", "torchvision", "Pillow", "pycocotools"]:
        if versions.get(key) != config["versions"].get(key):
            raise ValueError(f"{key} differs from the saved inference environment")
    frames = describe_frames(frames, config["resolution"])
    selected = select_cohort(frames, per_source=per_source, seed=seed, temporal_bin_seconds=temporal_bin_seconds)
    image_index = json.loads((run_dir / "data/image_index.json").read_text())
    validation = frames.loc[frames.split.eq("val")]
    full_cache = run_dir / f"predictions/merged_{config['resolution']}_val.json"
    print("Reading existing validation predictions; no validation inference is scheduled.")
    cached = json.loads(full_cache.read_text())
    meta = cached["metadata"]
    settings = config["evaluation"]
    expected_pixels = rf.digest({s: image_index[s] for s in validation.sample_id})
    if (meta["checkpoint_sha256"] != rf.file_hash(checkpoint)
            or meta["provenance"]["dataset"] != config["dataset"]
            or meta["provenance"].get("comparison_role") != "current_v3_experiment"
            or meta["frames"] != validation.sample_id.tolist()
            or [r["sample_id"] for r in cached["records"]] != validation.sample_id.tolist()
            or meta["pixels"] != expected_pixels or meta["adapter"] != ADAPTER
            or any(meta[k] != settings[k] for k in ["min_score", "max_detections"])):
        raise ValueError("Full validation cache does not match the selected checkpoint/data/inference adapter")
    wanted = set(selected.loc[selected.split.eq("val"), "sample_id"])
    val_records = [r for r in cached["records"] if r["sample_id"] in wanted]
    val_lookup = {r["sample_id"]: r for r in val_records}
    for row in selected.loc[selected.split.eq("val")].itertuples():
        _assert_record(row, val_lookup[row.sample_id], **{k: settings[k] for k in ["min_score", "max_detections"]})
    times = [r["inference_seconds"] + r.get("image_load_seconds", 0) for r in cached["records"]]
    params = dict(protocol=PROTOCOL, per_source=int(per_source), seed=int(seed),
                  temporal_bin_seconds=float(temporal_bin_seconds), expected_best_epoch=int(expected_best_epoch))
    metadata = dict(parameters=params, dataset=config["dataset"], frame_manifest_sha256=integrity["frames"],
                    checkpoint_sha256=meta["checkpoint_sha256"], resolution=config["resolution"],
                    evaluation=settings, adapter=ADAPTER, versions={k: versions[k] for k in ["rfdetr", "torch", "torchvision", "Pillow"]},
                    inference_helper_sha256=config["code"]["rfdetr_baseline"],
                    diagnostic_helper_sha256=rf.file_hash(Path(__file__)),
                    selection=rf.digest(selected[["sample_id", "split", "frame_stratum", "matched"]].to_dict("records")),
                    selected_pixels=rf.digest({s: image_index[s] for s in selected.sample_id}))
    output_dir = run_dir / "diagnostics/fit_gap" / rf.digest(metadata)[:16]
    output_dir.mkdir(parents=True, exist_ok=True)
    rf.guard_config(output_dir / "selection_identity.json", metadata)
    data.save_manifest(selected, output_dir / "selection_manifest.csv")
    coverage = _coverage(selected, frames)
    coverage.to_csv(output_dir / "coverage.csv", index=False)
    composition = selected.groupby(["source_id", "split", "frame_stratum"]).agg(
        frames=("sample_id", "size"), matched_frames=("matched", "sum")).reset_index()
    composition.to_csv(output_dir / "frame_composition.csv", index=False)
    runtime = dict(new_training_frames=int(selected.split.eq("train").sum()), validation_frames_reused=len(val_records),
                   original_gpu=meta.get("gpu"), original_device=meta.get("device"),
                   saved_mean_seconds_per_image=float(np.mean(times)),
                   estimated_inference_minutes=float(selected.split.eq("train").sum() * np.mean(times) / 60),
                   note="Past inference+JPEG-load timings only, not a runtime guarantee. Add setup, hashing and CPU scoring; live ETA appears during inference.")
    rf.atomic_json(runtime, output_dir / "runtime_estimate.json")
    del cached
    gc.collect()
    return FitPlan(run_dir, output_dir, checkpoint, config, metadata, selected, val_records, image_index,
                   coverage, composition, runtime)


def _verified_rgb(row, index):
    payload = Path(row.image_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != index[row.sample_id]:
        raise ValueError(f"Exported image pixels changed: {row.sample_id}")
    with Image.open(BytesIO(payload)) as im:
        rgb = np.asarray(im.convert("RGB"))
    if rgb.shape[:2] != (int(row.height), int(row.width)):
        raise ValueError(f"Image dimensions changed: {row.sample_id}")
    return rgb


def _load_model(checkpoint, device):
    from rfdetr import RFDETRSmall
    return RFDETRSmall.from_checkpoint(str(checkpoint), trust_checkpoint=True, device=device)


def infer(plan, *, run=False, device="cuda", checkpoint_every=25):
    """Single-image inference; resumable atomic chunks, including partial interrupted chunks."""
    import torch
    if checkpoint_every < 1 or int(checkpoint_every) != checkpoint_every:
        raise ValueError("checkpoint_every must be a positive integer")
    if rf.file_hash(plan.checkpoint) != plan.metadata["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed after the diagnostic was prepared")
    if plan.metadata["diagnostic_helper_sha256"] != rf.file_hash(Path(__file__)):
        raise ValueError("Diagnostic code changed; rerun the preparation cell")
    train = plan.selected.loc[plan.selected.split.eq("train")].reset_index(drop=True)
    directory = plan.output_dir / "train_predictions"
    directory.mkdir(exist_ok=True)
    identity = dict(selection_identity=rf.digest(plan.metadata), device=device, checkpoint_every=int(checkpoint_every))
    rf.guard_config(directory / "identity.json", identity)
    chunks = []
    settings = plan.config["evaluation"]
    for start in range(0, len(train), checkpoint_every):
        rows = list(train.iloc[start:start + checkpoint_every].itertuples())
        path = directory / f"chunk_{start // checkpoint_every:04d}.json"
        records = []
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved["identity"] != identity or len(saved["records"]) > len(rows):
                raise ValueError("Incompatible diagnostic prediction chunk")
            records = saved["records"]
            for row, record in zip(rows, records):
                _assert_record(row, record, **{k: settings[k] for k in ["min_score", "max_detections"]})
        chunks.append((path, rows, records))
    complete = sum(len(records) for _, _, records in chunks)
    print(f"Training predictions cached: {complete:,}/{len(train):,}; validation reused: {len(plan.validation_records):,}.")
    if complete < len(train) and not run:
        print("Set RUN_FIT_INFERENCE=True in this new section and rerun this cell to finish the probe. No training is needed.")
        return None
    # Verify selected JPEGs even when cached predictions are reused.
    for row in tqdm(plan.selected.itertuples(), total=len(plan.selected), desc="Verifying selected JPEGs"):
        _verified_rgb(row, plan.image_index)
    if complete < len(train):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select the cvdl GPU kernel; do not silently fall back to a long CPU run.")
        model = _load_model(plan.checkpoint, device)
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                warmup = _verified_rgb(train.iloc[0], plan.image_index)
                for _ in range(3):
                    rf._predict(model, warmup, settings["min_score"], settings["max_detections"])
                with tqdm(total=len(train), initial=complete, desc="Fixed EMA checkpoint: training probe") as bar:
                    for path, rows, records in chunks:
                        if len(records) == len(rows):
                            continue
                        try:
                            for row in rows[len(records):]:
                                tick = time.perf_counter()
                                rgb = _verified_rgb(row, plan.image_index)
                                load_seconds = time.perf_counter() - tick
                                if device == "cuda": torch.cuda.synchronize()
                                tick = time.perf_counter()
                                boxes, scores = rf._predict(model, rgb, settings["min_score"], settings["max_detections"])
                                if device == "cuda": torch.cuda.synchronize()
                                record = dict(sample_id=row.sample_id, video_id=row.video_id, frame=int(row.centre_frame),
                                              width=int(row.width), height=int(row.height), fps=float(row.fps),
                                              recording_group=row.recording_group, gt_boxes=row.gt_boxes,
                                              gt_chimp_ids=row.gt_chimp_ids, pred_boxes=boxes, scores=scores,
                                              inference_seconds=time.perf_counter() - tick, image_load_seconds=load_seconds)
                                _assert_record(row, record, **{k: settings[k] for k in ["min_score", "max_detections"]})
                                records.append(record)
                                bar.update(1)
                        finally:
                            # Preserve completed images on KeyboardInterrupt or a later image failure.
                            rf.atomic_json(dict(identity=identity, records=records), path)
        finally:
            del model
            gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
            rf.atomic_json(dict(seconds_this_invocation=time.perf_counter() - started,
                                training_frames_completed=sum(len(r) for _, _, r in chunks)),
                           plan.output_dir / "last_inference_invocation.json")
    return [r for _, _, records in chunks for r in records] + plan.validation_records


def _score(records, rows, threshold):
    counts = rf.detection_counts(records, threshold)
    gt = sum(len(r["gt_boxes"]) for r in records)
    ap = rf.detection_ap(records) if gt else {k: np.nan for k in ["AP50_95", "AP50", "AP75", "AP_small", "AR100"]}
    empties = [r for r in records if not r["gt_boxes"]]
    false_alarms = sum(any(s >= threshold for s in r["scores"]) for r in empties)
    return dict(frames=len(records), blocks=rows.component_uid.nunique(), GT=gt,
                empty_frames=len(empties), empty_false_alarm_frames=false_alarms,
                empty_false_alarm_rate=false_alarms / len(empties) if empties else np.nan,
                **counts, **ap)


def analyse(plan, records):
    """Metric tables and diagnostics, all on CPU. Full-set GT is kept during matching."""
    if records is None:
        raise ValueError("Complete the inference cell before generating diagnostic reports")
    lookup = {r["sample_id"]: r for r in records}
    if len(lookup) != len(records) or set(lookup) != set(plan.selected.sample_id):
        raise ValueError("Diagnostic predictions must cover the exact frozen selection once")
    threshold = plan.config["evaluation"]["operating_confidence"]
    resolution = plan.config["resolution"]
    errors, objects = [], []
    for row in plan.selected.itertuples():
        r = lookup[row.sample_id]
        _assert_record(row, r, **{k: plan.config["evaluation"][k] for k in ["min_score", "max_detections"]})
        boxes = [b for b, s in zip(r["pred_boxes"], r["scores"], strict=True) if s >= threshold]
        matches, fp, fn = greedy_iou_match(boxes, r["gt_boxes"], min_iou=.5)
        matches75, _, _ = greedy_iou_match(boxes, r["gt_boxes"], min_iou=.75)
        found = {gt: iou for _, gt, iou in matches}
        found75 = {gt for _, gt, _ in matches75}
        common = dict(sample_id=row.sample_id, source_id=row.source_id, split=row.split,
                      component_uid=row.component_uid, video_id=row.video_id, frame=int(row.centre_frame),
                      timestamp_seconds=float(row.timestamp_seconds), matched=bool(row.matched),
                      crowding_bin=row.crowding_bin)
        errors.append(dict(**common, GT=len(r["gt_boxes"]), TP=len(matches), FP=len(fp), FN=len(fn),
                           min_size_bin=row.min_size_bin, overlap_proxy=bool(row.overlap_proxy),
                           severity=3 * len(fn) + 2 * len(fp)))
        sizes, overlaps = _box_features(r["gt_boxes"], row.width, row.height, resolution)
        for index, (size, overlap) in enumerate(zip(sizes, overlaps, strict=True)):
            objects.append(dict(**common, gt_index=index, projected_short_side=size, size_bin=_size_bin(size),
                                overlap_proxy="overlap" if overlap else "no overlap", TP=int(index in found),
                                TP75=int(index in found75), matched_IoU=found.get(index, np.nan)))
    errors = pd.DataFrame(errors)
    objects = pd.DataFrame(objects)
    metrics, slices, distributions, by_recording = [], [], [], []
    for cohort, subset in [("broad", plan.selected), ("matched", plan.selected.loc[plan.selected.matched])]:
        sources = []
        for (source, split), rows in subset.groupby(["source_id", "split"], sort=True):
            selected_records = [lookup[s] for s in rows.sample_id]
            score = dict(cohort=cohort, source_id=source, split=split, **_score(selected_records, rows, threshold))
            metrics.append(score); sources.append(score)
            obj = objects.loc[objects.sample_id.isin(rows.sample_id)]
            for dimension in ["size_bin", "crowding_bin", "overlap_proxy"]:
                for value, group in obj.groupby(dimension, sort=True):
                    slices.append(dict(cohort=cohort, source_id=source, split=split, dimension=dimension, bin=value,
                                       GT=len(group), TP=int(group.TP.sum()), FN=int(len(group) - group.TP.sum()),
                                       recall50=float(group.TP.mean()), recall75=float(group.TP75.mean()),
                                       mean_matched_IoU=float(group.matched_IoU.mean()), low_support=len(group) < 30))
            for size, group in obj.groupby("size_bin", sort=True):
                distributions.append(dict(cohort=cohort, source_id=source, split=split, size_bin=size,
                                          GT=len(group), proportion=len(group) / max(len(obj), 1)))
        for split in ["train", "val"]:
            rows = [s for s in sources if s["split"] == split]
            if rows:
                metrics.append(dict(cohort=cohort, source_id="source_macro", split=split,
                                    **{k: float(np.mean([r[k] for r in rows])) for k in ["AP50_95", "AP50", "AP75"]}))
    for (source, split, component), rows in tqdm(plan.selected.groupby(["source_id", "split", "component_uid"]), desc="Recording-block metrics"):
        score = _score([lookup[s] for s in rows.sample_id], rows, threshold)
        by_recording.append(dict(source_id=source, split=split, component_uid=component,
                                 low_support=score["GT"] < 30, **score))
    metrics, slices = pd.DataFrame(metrics), pd.DataFrame(slices)
    by_recording = pd.DataFrame(by_recording)
    gaps = []
    for (cohort, source), group in metrics.groupby(["cohort", "source_id"], sort=True):
        sides = group.set_index("split")
        if not {"train", "val"} <= set(sides.index): continue
        for metric in ["AP50_95", "AP75", "recall50", "precision50", "empty_false_alarm_rate"]:
            a, b = sides.loc["train"].get(metric, np.nan), sides.loc["val"].get(metric, np.nan)
            gaps.append(dict(cohort=cohort, source_id=source, metric=metric, train=a, val=b, train_minus_val_pp=100 * (a - b)))
    tables = dict(metrics=metrics, gaps=pd.DataFrame(gaps), object_recall=slices,
                  object_size_distribution=pd.DataFrame(distributions), recording_metrics=by_recording,
                  frame_errors=errors.sort_values("severity", ascending=False), objects=objects)
    for name, table in tables.items(): table.to_csv(plan.output_dir / f"{name}.csv", index=False)
    return tables


def plot_report(plan, tables):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    metrics = tables["metrics"]
    colours = {"train": "#247ba0", "val": "#b14c39"}
    sources = sorted(plan.selected.source_id.unique())
    ax = axes[0, 0]
    labels = [(s, m) for s in sources for m in ["AP50_95", "AP75"]]
    for split, offset in [("train", -.18), ("val", .18)]:
        values = []
        for source, metric in labels:
            row = metrics.loc[metrics.cohort.eq("matched") & metrics.source_id.eq(source) & metrics.split.eq(split)]
            values.append(float(row.iloc[0][metric]) if len(row) else np.nan)
        ax.bar(np.arange(len(labels)) + offset, values, width=.34, color=colours[split], label=split)
    ax.set_xticks(range(len(labels)), [s.replace("panaf500_chimp", "PanAf").replace("chimpact", "ChimpACT") + "\n" + m for s, m in labels])
    ax.set(title="AP on matched frame strata (diagnostic samples)", ylim=(0, 1), ylabel="AP")
    ax.legend()
    for ax, source in zip(axes[0, 1:].tolist() + [axes[1, 0]], sources):
        selected = tables["object_recall"]
        selected = selected.loc[selected.cohort.eq("matched") & selected.source_id.eq(source) & selected.dimension.eq("size_bin")]
        for split, marker in [("train", "o"), ("val", "s")]:
            values, counts = [], []
            for size in SIZE_BINS[:-1]:
                row = selected.loc[selected.split.eq(split) & selected.bin.eq(size)]
                values.append(float(row.iloc[0].recall50) if len(row) else np.nan)
                counts.append(int(row.iloc[0].GT) if len(row) else 0)
            ax.plot(range(5), values, marker=marker, color=colours[split], label=split)
            for x, y, n in zip(range(5), values, counts):
                if np.isfinite(y): ax.annotate(str(n), (x, y), xytext=(0, 7 if split == "train" else -14), textcoords="offset points", ha="center", fontsize=8)
        ax.set(title=f"{source}: recall by object size; labels = GT counts", xticks=range(5), xticklabels=SIZE_BINS[:-1], ylim=(-.05, 1.12),
               xlabel=f"Projected box short side at {plan.config['resolution']} (pixels)", ylabel="Recall, confidence 0.5 / IoU 0.5")
        ax.legend()
    ax = axes[1, 1]
    for split, marker in [("train", "o"), ("val", "s")]:
        group = tables["recording_metrics"].loc[lambda x: x.split.eq(split)]
        ax.scatter(group.GT, group.AP50_95, label=split, marker=marker, color=colours[split], alpha=.6)
    ax.set(title="Broad sample: each point is a different recording block", xlabel="GT animals in sampled frames (log scale)", ylabel="AP50:95", xscale="log", ylim=(-.05, 1.05))
    ax.legend()
    for ax in axes.flat: ax.grid(alpha=.15)
    fig.suptitle(f"Same epoch-{plan.metadata['parameters']['expected_best_epoch']} EMA weights, resolution {plan.config['resolution']}, no training augmentation\n"
                 "Matching uses coarse GT frame bins; recordings and complete object-size distributions still differ. Small counts are uncertain.", fontsize=11)
    path = plan.output_dir / "fit_gap_diagnostics.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def review_gallery(plan, records, errors):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    lookup = {r["sample_id"]: r for r in records}
    rows = []
    for _, group in errors.groupby(["source_id", "split"], sort=True):
        rows.extend(group.sort_values(["FN", "FP"], ascending=False).head(2).sample_id)
    fig, axes = plt.subplots(len(rows) // 2 + len(rows) % 2, 2, figsize=(12, 3.4 * ((len(rows) + 1) // 2)), squeeze=False, constrained_layout=True)
    selected = plan.selected.set_index("sample_id", drop=False)
    for ax, sample_id in zip(axes.flat, rows):
        row, record = selected.loc[sample_id], lookup[sample_id]
        ax.imshow(_verified_rgb(row, plan.image_index))
        for box in record["gt_boxes"]:
            x, y, x2, y2 = box; ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor="lime", lw=1.4))
        for box, score in zip(record["pred_boxes"], record["scores"], strict=True):
            if score < plan.config["evaluation"]["operating_confidence"]: continue
            x, y, x2, y2 = box; ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor="cyan", lw=1.2))
            ax.text(x, y, f"{score:.2f}", color="black", fontsize=7, bbox=dict(facecolor="cyan", alpha=.6, pad=.4))
        ax.set_title(f"{row.source_id} / {row.split} / frame {int(row.centre_frame)}\n{str(row.native_video_id)[:52]}", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(rows):]: ax.axis("off")
    fig.suptitle("Selected high-error examples, not representative frequencies | green: native GT; cyan: predictions >= 0.5", fontsize=11)
    path = plan.output_dir / "review_gallery.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def report(plan, records):
    tables = analyse(plan, records)
    figures = [plot_report(plan, tables), review_gallery(plan, records, tables["frame_errors"])]
    guide = """# Fixed-checkpoint training/validation diagnostic

Both splits use the exact selected EMA checkpoint, native prediction preprocessing,
resolution and scoring. Training images receive no random augmentation. The broad
sample balances recordings and difficulty strata, so its scores are diagnostic,
not replacements for full-validation benchmark results. Selection precedes inference.

The matched sample has equal train/validation frame counts in each source-specific
joint bin: minimum GT box short-side size, crowding (0/1/2/3-4/5+ animals), and
box-overlap proxy (intersection/minimum box area >= 0.30). It does not match every
object's size or control background, lighting, visibility or annotation quality.
Inspect object_size_distribution.csv and counts in object_recall.csv for residual
composition differences. Matched samples can omit recording blocks; coverage.csv
shows this. Broad samples cover every block. One frame per one-second video bin
reduces repetition but does not establish frame independence or a minimum time gap.

Read metrics.csv for source-specific broad and matched AP50:95/AP75, recall,
precision and verified-against-native-GT empty-frame false alarms. gaps.csv is train
minus validation in percentage points; a positive AP gap indicates better fit on
seen images, but does not alone prove memorisation or its cause. The source_macro
row averages source AP only, not pooled counts. Empty-frame rates are undefined
when no empty frames were sampled; missing values must not be interpreted as zero.

Object recall matches predictions against ALL GT in a frame before slicing, so
other real animals are not incorrectly counted as background. Recall75 uses IoU
0.75 at the same operating confidence. Slices/recordings with fewer than 30 GT
instances are marked low_support (a review flag, not a significance threshold).
A larger localisation loss/AP gap is not automatically a confidence-calibration
problem. Postprocessed cached detections do not permit recomputation of the
training criterion loss, and this section does not claim to compare clean losses.

Decision guide:
- Strong training but weak comparable validation performance: investigate recording
  diversity, source/recording conditions and regularisation. Domain shift and
  memorisation are not distinguished by the gap alone.
- Weak small/overlapping-animal recall in BOTH splits: investigate visible detail,
  example/annotation quality and representation before increasing regularisation.
- Large gaps concentrated in recordings or lighting conditions: audit their
  representation; thousands of adjacent frames are not independent examples.
- High-confidence predictions on native-empty frames: inspect originals before
  declaring false alarms or using them as hard negatives. P3's opening frames are
  a known review priority; labels have not been corrected by this diagnostic.
- Compare AP75 and recall75 with recall50 to distinguish strict localisation from
  simple operating-threshold misses. Show per-source results alongside the average.

Neither training-set AP nor these sampled results select a replacement checkpoint.
The epoch-12 checkpoint was already selected on validation: these are development
diagnostics, not unbiased final-test performance or causal proof of overfitting.
No test/holdout footage is used. Original notebook cells, training artifacts,
labels, split and full-validation cache are not modified. GPU work is inference
only, one image at a time. Prediction chunks survive interruption; rerun the same
new cells/settings to resume. Report generation is CPU-only and can be rerun.
"""
    (plan.output_dir / "README.md").write_text(guide, encoding="utf-8")
    return {"tables": tables, "figures": figures, "directory": plan.output_dir}
