"""Quality-guided suppression, validation, portable exports and latency checks.

Suppression receives only boxes, class scores and PREDICTED quality. Ground truth
is confined to supervision in the trainer and metrics after prediction.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm

from . import box_quality_head as qh
from . import detector_soft_nms as soft
from .comparison import detection_ap, detection_counts
from .detection import box_iou_matrix


METHODS = ("native_hard_nms", "soft_linear", "quality_keep_score", "quality_cluster_score")
PRIMARY = "quality_cluster_score"
CUTOFFS = (.05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99, 1.000001)


def quality_nms(boxes, class_scores, predicted_quality, *, iou_threshold=.5,
                score_mode="cluster", max_detections=100):
    """Choose geometry by learned quality; keep or cluster the CLASS score.

    Cluster mode transfers the maximum original class score among boxes removed
    by the selected box. This follows IoU-guided NMS (IoU-Net, Algorithm 1).
    It does NOT use GT IoU. Process every cluster before sorting by final class
    score and applying the native detection cap; do not cap by quality order.
    """
    qh.bench.require(score_mode in {"keep", "cluster"} and 0 <= iou_threshold <= 1,
                     "Invalid quality suppression settings")
    qh.bench.require(isinstance(max_detections, int) and max_detections > 0, "Invalid detection cap")
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(class_scores, dtype=np.float64)
    quality = np.asarray(predicted_quality, dtype=np.float64)
    qh.bench.require(len(boxes) == len(scores) == len(quality), "Candidate lengths differ")
    qh.bench.require(np.isfinite(boxes).all() and np.isfinite(scores).all() and np.isfinite(quality).all(),
                     "Nonfinite box/class/quality value")
    qh.bench.require(((quality >= 0) & (quality <= 1)).all(), "Quality must be in [0,1]")
    qh.bench.require(((scores >= 0) & (scores <= 1)).all(), "Class scores must be in [0,1]")
    qh.bench.require((boxes[:, 2:] > boxes[:, :2]).all(), "Invalid candidate area")
    remaining = np.arange(len(boxes))
    selected, confidence = [], []
    while len(remaining):
        chosen = int(remaining[np.argmax(quality[remaining])])
        remaining = remaining[remaining != chosen]
        a, others = boxes[chosen], boxes[remaining]
        wh = np.maximum(0, np.minimum(a[2:], others[:, 2:]) - np.maximum(a[:2], others[:, :2]))
        intersection = wh[:, 0] * wh[:, 1]
        area = (a[2] - a[0]) * (a[3] - a[1])
        other_area = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
        overlap = intersection / (area + other_area - intersection)
        suppressed = overlap > iou_threshold
        score = float(scores[chosen])
        if score_mode == "cluster" and suppressed.any():
            score = max(score, float(scores[remaining[suppressed]].max()))
        selected.append(chosen); confidence.append(score)
        remaining = remaining[~suppressed]
    order = np.argsort(-np.asarray(confidence), kind="stable")[:max_detections]
    return [selected[i] for i in order], [confidence[i] for i in order]


def postprocess(record, predicted_quality, method, config):
    common = {key: record[key] for key in ("sample_id", "case_id", "source_id", "video_id",
        "component_uid", "centre_frame", "width", "height", "gt_boxes")}
    if method == "native_hard_nms":
        return common | dict(pred_boxes=record["native_boxes"], scores=record["native_scores"])
    boxes, scores = record["candidate_boxes"], record["class_scores"]
    if method == "soft_linear":
        indices, final_scores = soft.soft_nms(boxes, scores, method="linear", iou_threshold=.5,
            score_floor=config["min_score"], max_detections=config["max_detections"])
    else:
        qh.bench.require(method in METHODS, "Unknown quality-head comparison method")
        indices, final_scores = quality_nms(boxes, scores, predicted_quality,
            score_mode="cluster" if method == PRIMARY else "keep",
            iou_threshold=.5, max_detections=config["max_detections"])
    return common | dict(pred_boxes=[boxes[i] for i in indices], scores=final_scores,
        quality_scores=[float(predicted_quality[i]) for i in indices],
        original_scores=[float(scores[i]) for i in indices], candidate_indices=indices)


@torch.no_grad()
def head_values(head, features, device, batch=4096):
    result = [head(chunk.to(device)).cpu() for chunk in features.split(batch) if len(chunk)]
    return torch.cat(result).numpy() if result else np.empty(0, dtype=np.float32)


def _pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def predict_pool(context, head, name, methods=METHODS):
    outputs = {method: [] for method in methods}
    pool = context["pools"][name]
    errors, positives = [], []
    for index, _ in qh.pool_chunks(pool):
        data = qh.load_chunk(pool, index)
        qualities = head_values(head, data["features"], context["device"])
        target = data["targets"].numpy()
        for record in data["records"]:
            start, end = record["start"], record["end"]
            q = qualities[start:end]
            for method in methods:
                outputs[method].append(postprocess(record, q, method, context["config"]))
            if len(q):
                truth = target[start:end]
                errors.append(dict(source=record["source_id"], MAE=float(np.abs(q - truth).mean())))
                positives.extend((float(t), float(a), float(p)) for t, a, p in
                    zip(truth, q, record["class_scores"]) if t >= .5)
    source_mae = pd.DataFrame(errors).groupby("source").MAE.mean() if errors else pd.Series(dtype=float)
    positive = np.asarray(positives).reshape(-1, 3)
    diagnostic = dict(source_macro_MAE=float(source_mae.mean()),
        positive_quality_pearson=_pearson(positive[:, 0], positive[:, 1]),
        positive_class_pearson=_pearson(positive[:, 0], positive[:, 2]))
    return outputs, diagnostic


def _source_ap(records):
    result = []
    for source in sorted({r["source_id"] for r in records}):
        subset = [r for r in records if r["source_id"] == source]
        metrics = detection_ap(subset)
        result.append(dict(source=source, **{k: 100 * metrics[k] for k in ("AP50_95", "AP50", "AP75")}))
    return result


def monitor(context, head):
    """Validation-only selection metric; head inputs never contain its labels."""
    started = time.perf_counter()
    predictions, diagnostics = predict_pool(context, head, "monitor", methods=(PRIMARY,))
    per_source = _source_ap(predictions[PRIMARY])
    result = dict(source_macro_AP50_95=float(np.mean([r["AP50_95"] for r in per_source])),
        source_macro_AP75=float(np.mean([r["AP75"] for r in per_source])), **diagnostics)
    for row in per_source:
        result[row["source"] + "_AP50_95"] = row["AP50_95"]
    result["monitor_seconds"] = time.perf_counter() - started
    return result


def _identity(context, scope, pool_id):
    qh.check_implementation(context)
    checkpoint = qh.best_checkpoint(context)
    identity = dict(schema=1, run_id=context["run_id"], scope=scope, pool_id=pool_id,
        base_checkpoint_sha256=context["audit"]["best_sha256"],
        head_checkpoint_sha256=qh.bench.rf.file_hash(checkpoint), methods=list(METHODS),
        evaluator_sha256=qh.bench.rf.file_hash(__file__),
        metric_sha256={name: qh.bench.rf.file_hash(Path(__file__).with_name(name + ".py"))
                      for name in ("comparison", "detection")},
        cutoffs=list(CUTOFFS), FP_reference="native_hard_nms_at_0.90_equal_source_FP_per_frame")
    directory = context["run_dir"] / "evaluation" / (scope + "_" + qh.bench.rf.digest(identity)[:12])
    qh.bench.rf.guard_config(directory / "identity.json", identity)
    return directory, identity


def evaluate_pool(context, name="review", *, run=False):
    qh.bench.require(name in {"review", "monitor"}, "Choose review or monitor")
    directory, identity = _identity(context, name, context["pools"][name]["id"])
    if (directory / "status.json").is_file():
        return load_report(directory)
    if not run:
        raise FileNotFoundError("No saved evaluation. Enable the corresponding evaluation switch.")
    qh.extract_caches(context, (name,))
    head, _ = qh.load_head(context)
    try:
        predictions, diagnostic = predict_pool(context, head, name)
    finally:
        del head
    for method, records in predictions.items():
        qh.write_json(dict(metadata=dict(method=method, identity=identity, partial_frame_coverage=True,
            coordinates="original_pixel_xyxy", split="val"), records=records),
            directory / "predictions" / (method + ".json"))
    return _report(directory, identity, predictions, include_cases=name == "review", quality_diagnostic=diagnostic)


def _report(directory, identity, predictions, *, include_cases=False, quality_diagnostic=None):
    rows, counts = [], []
    for method, records in predictions.items():
        groups = [("source", source, [r for r in records if r["source_id"] == source])
                  for source in sorted({r["source_id"] for r in records})]
        if include_cases:
            groups += [("case", case, [r for r in records if r["case_id"] == case])
                       for case in dict.fromkeys(r["case_id"] for r in records)]
        for scope, group, subset in groups:
            ap = detection_ap(subset)
            rows.append(dict(method=method, scope=scope, group=group, frames=len(subset),
                GT=sum(len(r["gt_boxes"]) for r in subset),
                **{key: ap[key] * 100 for key in ("AP50_95", "AP50", "AP75", "AR100")}))
            if scope == "source":
                for cutoff in CUTOFFS:
                    c = detection_counts(subset, cutoff)
                    counts.append(dict(method=method, source=group,
                        **{key: c[key] for key in ("threshold", "TP", "FP", "FN", "FP_per_frame")},
                        recall50_pct=100*c["recall50"], precision50_pct=100*c["precision50"]))
        source_rows = [r for r in rows if r["method"] == method and r["scope"] == "source"]
        rows.append(dict(method=method, scope="source_macro", group=identity["scope"],
            frames=sum(r["frames"] for r in source_rows), GT=sum(r["GT"] for r in source_rows),
            **{key: float(np.mean([r[key] for r in source_rows]))
               for key in ("AP50_95", "AP50", "AP75", "AR100")}))
    frame, sweep = pd.DataFrame(rows), pd.DataFrame(counts)
    baseline = frame.loc[frame.method.eq("native_hard_nms")].set_index(["scope", "group"])
    for metric in ("AP50_95", "AP75"):
        frame["delta_" + metric] = [r[metric] - baseline.loc[(r["scope"], r["group"]), metric]
                                    for r in frame.to_dict("records")]
    macro_sweep = sweep.groupby(["method", "threshold"], sort=False).agg(
        recall50_pct=("recall50_pct", "mean"), FP_per_frame=("FP_per_frame", "mean")).reset_index()
    reference = macro_sweep.loc[macro_sweep.method.eq("native_hard_nms") & macro_sweep.threshold.eq(.9)]
    budget = float(reference.iloc[0].FP_per_frame)
    selected = []
    for method in METHODS:
        allowed = macro_sweep.loc[macro_sweep.method.eq(method) & (macro_sweep.FP_per_frame <= budget + 1e-12)]
        best = allowed.sort_values(["recall50_pct", "FP_per_frame", "threshold"],
                                   ascending=[False, True, False]).iloc[0]
        selected.append(dict(method=method, **best.drop(labels="method").to_dict(),
                             reference_FP_budget=budget, grid_based=True))
    operating = pd.DataFrame(selected)
    qh.stage._write_csv(frame, directory / "comparison.csv")
    qh.stage._write_csv(sweep, directory / "confidence_sweep_by_source.csv")
    qh.stage._write_csv(operating, directory / "matched_FP_operating_points.csv")
    status = dict(complete=True, scope=identity["scope"],
                  frames=len(next(iter(predictions.values()))), methods=list(predictions),
                  head_checkpoint_sha256=identity["head_checkpoint_sha256"])
    qh.write_json(status, directory / "status.json")
    if quality_diagnostic is not None:
        qh.write_json(quality_diagnostic, directory / "quality_diagnostics.json")
    return dict(directory=directory, comparison=frame, operating_points=operating,
                sweep=sweep, status=status, quality_diagnostic=quality_diagnostic)


def load_report(directory):
    directory = Path(directory)
    return dict(directory=directory,
        comparison=pd.read_csv(directory / "comparison.csv"),
        operating_points=pd.read_csv(directory / "matched_FP_operating_points.csv"),
        sweep=pd.read_csv(directory / "confidence_sweep_by_source.csv"),
        status=json.loads((directory / "status.json").read_text("utf-8")),
        quality_diagnostic=json.loads((directory / "quality_diagnostics.json").read_text("utf-8"))
            if (directory / "quality_diagnostics.json").is_file() else None)


def evaluate_full_validation(context, *, run=False):
    """Stream all frozen val frames. Save prediction shards, not a huge feature cache."""
    qh.bench.require(qh.compat.pool_fingerprint(context["frames"]) ==
        context["pin"]["dataset"]["selected_frames_sha256"], "Full-validation pool was changed or sliced")
    rows = context["frames"].loc[context["frames"].split.eq("val")].reset_index(drop=True).copy()
    rows["case_id"] = "full_validation"
    qh.bench.require(set(rows.component_uid).isdisjoint(
        context["frames"].loc[context["frames"].split.eq("train"), "component_uid"]), "Split leakage")
    directory, identity = _identity(context, "full_validation", qh.bench.rf.digest(qh._manifest(rows)))
    if (directory / "status.json").is_file():
        return load_report(directory)
    chunks = [(i // 32, rows.iloc[i:i + 32].reset_index(drop=True)) for i in range(0, len(rows), 32)]
    path_for = lambda i: directory / "shards" / f"chunk_{i:05d}.json"
    pending = [(i, r) for i, r in chunks if not path_for(i).is_file()]
    if pending and not run:
        raise FileNotFoundError(f"Full validation has {len(chunks)-len(pending)}/{len(chunks)} shards. Enable RUN_FULL_VALIDATION.")
    if pending:
        base = qh.load_base(context)
        head, _ = qh.load_head(context)
        ledger = json.loads((context["project"] / context["pin"]["reference"] / "data/image_index.json").read_text())
        try:
            for index, subset in tqdm(pending, desc="Full-val prediction shards", unit="shard"):
                dataset = qh.bench.Frames(subset, context["config"]["resolution"], flip=0.)
                output = {method: [] for method in METHODS}
                for j, row in enumerate(subset.to_dict("records")):
                    qh.bench.require(qh.bench.rf.file_hash(row["image_path"]) == ledger[row["sample_id"]], "JPEG changed")
                    x, _, record = qh.extract_frame(base, dataset[j][0], row)
                    qualities = head_values(head, x, context["device"])
                    for method in METHODS:
                        output[method].append(postprocess(record, qualities, method, context["config"]))
                qh.write_json(dict(identity=identity, predictions=output), path_for(index))
        finally:
            del base, head
            gc.collect()
            if context["device"].startswith("cuda"):
                torch.cuda.empty_cache()
    predictions = {method: [] for method in METHODS}
    for index, _ in chunks:
        data = json.loads(path_for(index).read_text("utf-8"))
        qh.bench.require(data["identity"] == identity, "Full-val shard identity differs")
        for method in METHODS:
            predictions[method].extend(data["predictions"][method])
    for method, values in predictions.items():
        qh.bench.require([r["sample_id"] for r in values] == rows.sample_id.tolist(), "Full-val frame coverage differs")
        qh.write_json(dict(metadata=dict(identity=identity, method=method, split="val",
            coordinates="original_pixel_xyxy", partial_frame_coverage=False), records=values),
            directory / "predictions" / (method + ".json"))
    return _report(directory, identity, predictions)


def benchmark(context, *, images_per_source=8, repetitions=3):
    """Same-machine batch-1 eager FP32 prototype latency; no GT supplied."""
    rows = qh.balanced_frames(context["frames"], "val", images_per_source, 901)
    base, (head, path) = qh.load_base(context), qh.load_head(context)
    cached = []
    for row in rows.to_dict("records"):
        with Image.open(row["image_path"]) as im:
            cached.append((im.convert("RGB").copy(), {k: v for k, v in row.items() if k != "gt_boxes"}))
    measured = []
    synchronize = lambda: torch.cuda.synchronize() if context["device"].startswith("cuda") else None

    def process(item, method):
        image, row = item
        size = context["config"]["resolution"]
        array = np.array(image.resize((size, size), Image.Resampling.BILINEAR), copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255
        if method == "native_hard_nms":
            base.predict(tensor[None])
        else:
            x, _, record = qh.extract_frame(base, tensor, row, verify_native=False)
            quality = head_values(head, x, context["device"])
            postprocess(record, quality, PRIMARY, context["config"])

    try:
        for method in ("native_hard_nms", PRIMARY):
            for item in cached[:3]:
                process(item, method)
        for rep in tqdm(range(repetitions), desc="Interleaved latency repetitions"):
            for i, item in enumerate(cached):
                order = ("native_hard_nms", PRIMARY) if (i + rep) % 2 == 0 else (PRIMARY, "native_hard_nms")
                for method in order:
                    synchronize(); started = time.perf_counter()
                    process(item, method); synchronize()
                    measured.append(dict(method=method, repetition=rep, sample_id=item[1]["sample_id"],
                                         milliseconds=(time.perf_counter() - started) * 1000))
    finally:
        del base, head
        gc.collect()
    frame = pd.DataFrame(measured)
    summary = frame.groupby("method").milliseconds.agg(p50_ms="median", mean_ms="mean",
        p95_ms=lambda values: np.percentile(values, 95)).reset_index()
    directory = context["run_dir"] / "latency" / qh.bench.rf.file_hash(path)[:12]
    directory.mkdir(parents=True, exist_ok=True)
    qh.stage._write_csv(frame, directory / "measurements.csv")
    qh.stage._write_csv(summary, directory / "summary.csv")
    qh.write_json(dict(device=context["device"], runtime=qh.bench.runtime(),
        protocol="PIL resize + RGB tensor + transfer + native forward + quality branch where enabled + suppression + D2H; JPEG decode excluded",
        prototype_note="Quality path retains native forward/postprocessing for feature hooks; includes that overhead.",
        includes_tracker=False, includes_behaviour=False, sample_ids=rows.sample_id.tolist()), directory / "protocol.json")
    return summary


def export_bundle(context):
    """Immutable portable weights: frozen detector + selected quality head + settings."""
    head, head_path = qh.load_head(context)
    base = qh.load_base(context)
    path = context["run_dir"] / "exports" / ("quality_detector_" + qh.bench.rf.file_hash(head_path)[:12] + ".pt")
    try:
        if not path.is_file():
            qh.save_tensor(dict(schema=1, base_model=qh._cpu_tree(base.model.state_dict()),
                quality_head=qh._cpu_tree(head.state_dict()), config=context["config"],
                head_config=context["head_config"], methods=list(METHODS), primary=PRIMARY,
                base_checkpoint_sha256=context["audit"]["best_sha256"],
                head_checkpoint_sha256=qh.bench.rf.file_hash(head_path), run_id=context["run_id"],
                class_names={1: "chimpanzee"}, foreground_label=1,
                feature_protocol="refined_box_roi_align_frozen_box_head1024_plus_geometry6"), path)
    finally:
        del head, base
        gc.collect()
    return path


class LoadedQualityDetector:
    """Single-image RGB interface for exported frozen-base + quality weights."""
    def __init__(self, base, head, config):
        self.base, self.head, self.config = base, head, config

    @torch.no_grad()
    def predict_rgb(self, rgb, *, confidence=.5, method=PRIMARY):
        array = np.asarray(rgb)
        qh.bench.require(array.ndim == 3 and array.shape[2] == 3 and array.dtype == np.uint8,
                         "Supply an HxWx3 uint8 RGB image")
        qh.bench.require(0 <= confidence <= 1 and method in METHODS, "Invalid confidence/method")
        height, width = array.shape[:2]
        size = self.config["resolution"]
        resized = np.array(Image.fromarray(array).resize((size, size), Image.Resampling.BILINEAR), copy=True)
        image = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
        row = dict(sample_id="inference", video_id="inference", source_id="inference", component_uid="inference",
                   centre_frame=0, width=width, height=height, split="inference")
        x, _, record = qh.extract_frame(self.base, image, row, verify_native=False)
        quality = head_values(self.head, x, str(self.base.device))
        predicted = postprocess(record, quality, method, self.config)
        selected = [i for i, score in enumerate(predicted["scores"]) if score >= confidence]
        return dict(boxes=[predicted["pred_boxes"][i] for i in selected],
                    scores=[predicted["scores"][i] for i in selected],
                    labels=[1] * len(selected), class_name="chimpanzee", method=method)


def load_bundle(path, *, device="cuda"):
    """Load local exported weights without datasets, feature caches or downloads."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    qh.bench.require(saved["schema"] == 1 and saved["primary"] == PRIMARY, "Unknown quality bundle")
    with torch.random.fork_rng(devices=[]):
        base = qh.bench.Adapter("fasterrcnn_mobile", saved["config"], pretrained=False, device=device)
        head = qh.QualityHead(saved["head_config"]["hidden"])
    base.model.load_state_dict(saved["base_model"], strict=True)
    base.model.eval().requires_grad_(False)
    head.load_state_dict(saved["quality_head"], strict=True)
    head = head.to(device).eval()
    return LoadedQualityDetector(base, head, saved["config"])
