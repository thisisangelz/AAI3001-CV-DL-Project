"""CPU-only suppression control using completed section 12C candidate traces.

No model loading, inference, training, or source-report edits. The native baseline
is its saved final output; Soft-NMS starts from the same pre-NMS candidate pool.
"""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import detector_stage_diagnostic as stage
from .comparison import detection_ap, detection_counts
from .detection import box_iou_matrix


BASELINE = "native_hard_nms"
PAPER = "https://arxiv.org/abs/1704.04503"


def soft_nms(boxes, scores, *, method="gaussian", sigma=.5, iou_threshold=.5,
             score_floor=.001, max_detections=100):
    """Return original indices and updated scores in greedy selection order.

    Continuous xyxy coordinates: no inclusive-pixel '+1'. Select the highest
    UPDATED score after every decay. Ties retain source candidate order.
    Gaussian: score *= exp(-IoU**2 / sigma), at every overlap.
    Linear: score *= 1-IoU, only when IoU > iou_threshold.
    This function has no access to ground truth.
    """
    stage.bench.require(method in {"linear", "gaussian"}, "Unknown Soft-NMS method")
    stage.bench.require(np.isfinite(sigma) and sigma > 0, "sigma must be positive")
    stage.bench.require(0 <= iou_threshold <= 1 and 0 <= score_floor <= 1,
                        "Invalid IoU threshold or score floor")
    stage.bench.require(isinstance(max_detections, int) and max_detections > 0,
                        "max_detections must be a positive integer")
    boxes = np.array(boxes, dtype=np.float64, copy=True).reshape(-1, 4)
    working = np.array(scores, dtype=np.float64, copy=True).reshape(-1)
    stage.bench.require(len(boxes) == len(working), "One score per candidate required")
    stage.bench.require(np.isfinite(boxes).all() and np.isfinite(working).all(), "Nonfinite candidate")
    stage.bench.require(((working >= 0) & (working <= 1)).all(), "Scores must be in [0,1]")
    stage.bench.require((boxes[:, 2:] > boxes[:, :2]).all(), "Non-positive candidate area")
    remaining = np.flatnonzero(working > score_floor)
    selected, decayed = [], []
    while len(remaining) and len(selected) < max_detections:
        position = int(np.argmax(working[remaining]))
        chosen = int(remaining[position])
        selected.append(chosen)
        decayed.append(float(working[chosen]))
        remaining = np.delete(remaining, position)
        if not len(remaining):
            break
        a, b = boxes[chosen], boxes[remaining]
        wh = np.maximum(0., np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2]))
        intersection = wh[:, 0] * wh[:, 1]
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        overlap = intersection / (area_a + area_b - intersection)
        weights = (np.exp(-(overlap ** 2) / sigma) if method == "gaussian" else
                   np.where(overlap > iou_threshold, 1. - overlap, 1.))
        working[remaining] *= weights
        remaining = remaining[working[remaining] > score_floor]
    return selected, decayed


def _trace_path(directory, item):
    return Path(directory) / "frames" / (item["case_id"] + "__" + item["sample_id"] + ".json")


def prepare(stage_directory, *, methods=("linear", "gaussian"), sigma=.5,
            confidence_thresholds=(.01, .10, .50, .90)):
    """Pin a completed validation diagnostic and its exact native settings."""
    root = Path(stage_directory).resolve()
    project = Path(__file__).resolve().parents[2]
    stage.bench.require(root.is_relative_to(project / "notebooks/work"),
                        "Use a section 12C report under notebooks/work")
    identity = json.loads((root / "identity.json").read_text("utf-8"))
    status = json.loads((root / "status.json").read_text("utf-8"))
    stage_id = stage.bench.rf.digest(identity)
    stage.bench.require(identity["model"] == "fasterrcnn_mobile", "Expected MobileNet stage report")
    stage.bench.require(status["report_id"] == stage_id and status["complete"] and
        status["native_output_parity_verified"] and
        status["completed_frames"] == status["selected_frames"] == len(identity["frames"]),
        "Section 12C must be complete, with native-output checks passed")
    methods = list(methods)
    stage.bench.require(methods and len(set(methods)) == len(methods) and
                        set(methods) <= {"linear", "gaussian"}, "Choose linear and/or gaussian once each")
    stage.bench.require(np.isfinite(sigma) and sigma > 0, "sigma must be positive")
    thresholds = sorted(set(float(t) for t in confidence_thresholds))
    stage.bench.require(thresholds and all(0 <= t <= 1 for t in thresholds), "Invalid confidence cutoffs")
    fingerprints, settings = [], None
    for item in identity["frames"]:
        path = _trace_path(root, item)
        record = json.loads(path.read_text("utf-8"))
        stage.bench.require(record["report_id"] == stage_id and record["native_output_parity_verified"],
                            "Mismatched or unverified frame: " + item["sample_id"])
        stage.bench.require(record["split"] == "val", "This control accepts validation only")
        for key in ("sample_id", "case_id", "video_id", "centre_frame", "source_id",
                    "component_uid", "width", "height", "gt_boxes", "is_focus"):
            stage.bench.require(record[key] == item[key], "Frame identity differs: " + key)
        settings = record["settings"] if settings is None else settings
        stage.bench.require(record["settings"] == settings, "Native settings differ between frames")
        fingerprints.append(dict(case_id=item["case_id"], sample_id=item["sample_id"],
                                 sha256=stage.bench.rf.file_hash(path)))
    stage.bench.require(settings is not None, "No source frames")
    protocol = dict(schema=1, source_stage_report_id=stage_id,
        source_identity_sha256=stage.bench.rf.file_hash(root / "identity.json"),
        checkpoint_sha256=identity["checkpoint_sha256"], frames=fingerprints,
        methods=methods, gaussian_sigma=float(sigma),
        linear_iou_threshold=settings["roi_nms"], score_floor=settings["roi_score_floor"],
        max_detections=settings["roi_detection_limit"], confidence_thresholds=thresholds,
        code_sha256=stage.bench.rf.file_hash(__file__),
        metric_sha256={name: stage.bench.rf.file_hash(Path(__file__).with_name(name + ".py"))
                      for name in ("comparison", "detection")},
        packages={name: importlib.metadata.version(name) for name in
                  ("numpy", "pandas", "pycocotools")},
        protocol="saved_native_baseline_vs_linear_gaussian_preNMS_candidates_v1",
        paper=PAPER, coordinates="continuous_original_pixel_xyxy_no_plus_one")
    report_id = stage.bench.rf.digest(protocol)
    directory = root / "soft_nms_control_v1" / report_id[:16]
    stage.bench.rf.guard_config(directory / "identity.json", protocol)
    stage._write_json(dict(source_stage_directory=str(root), source_stage_status=status,
                           inference=False, training=False), directory / "provenance.json")
    return dict(directory=str(directory), source_directory=str(root), report_id=report_id,
                identity=protocol)


def _predict(record, method, identity):
    """Run suppression without ever passing GT to the algorithm."""
    common = {key: record[key] for key in ("case_id", "sample_id", "video_id", "centre_frame",
        "source_id", "component_uid", "width", "height", "gt_boxes", "is_focus")}
    if method == BASELINE:
        result = record["stages"]["final_native_floor"]
        return common | dict(pred_boxes=result["boxes"], scores=result["scores"])
    candidates = record["stages"]["roi_before_nms"]
    indices, scores = soft_nms(candidates["boxes"], candidates["scores"],
        method=method.removeprefix("soft_"), sigma=identity["gaussian_sigma"],
        iou_threshold=identity["linear_iou_threshold"], score_floor=identity["score_floor"],
        max_detections=identity["max_detections"])
    return common | dict(pred_boxes=[candidates["boxes"][i] for i in indices], scores=scores,
                         candidate_indices=indices,
                         original_scores=[candidates["scores"][i] for i in indices])


def _metrics(records, original_by_id, method, thresholds):
    groups = [("case", value, [r for r in records if r["case_id"] == value])
              for value in dict.fromkeys(r["case_id"] for r in records)]
    groups += [("source", value, [r for r in records if r["source_id"] == value])
               for value in sorted({r["source_id"] for r in records})]
    metrics, counts = [], []
    for scope, group, subset in groups:
        gt_count = sum(len(r["gt_boxes"]) for r in subset)
        ap = detection_ap(subset) if gt_count else {k: np.nan for k in
                                                  ("AP50_95", "AP50", "AP75", "AP_small", "AR100")}
        covered50 = covered75 = tight_available = tight_lost = 0
        for record in subset:
            gt = record["gt_boxes"]
            post = box_iou_matrix(record["pred_boxes"], gt)
            pre = box_iou_matrix(original_by_id[record["sample_id"]]["stages"]["roi_before_nms"]["boxes"], gt)
            best_post = post.max(axis=0) if len(post) else np.zeros(len(gt))
            best_pre = pre.max(axis=0) if len(pre) else np.zeros(len(gt))
            covered50 += int((best_post >= .5).sum())
            covered75 += int((best_post >= .75).sum())
            tight_available += int((best_pre >= .75).sum())
            tight_lost += int(((best_pre >= .75) & (best_post < .75)).sum())
        meta = dict(method=method, scope=scope, group=group, frames=len(subset), GT=gt_count)
        metrics.append(meta | {key: 100 * ap[key] for key in ("AP50_95", "AP50", "AP75", "AR100")} |
            dict(mean_detections=float(np.mean([len(r["scores"]) for r in subset])),
                 coverage50_pct=100 * covered50 / gt_count if gt_count else np.nan,
                 coverage75_pct=100 * covered75 / gt_count if gt_count else np.nan,
                 tight_available=tight_available, tight_lost=tight_lost))
        for threshold in thresholds:
            c = detection_counts(subset, threshold)
            counts.append(meta | {key: c[key] for key in ("threshold", "TP", "FP", "FN", "FP_per_frame")} |
                dict(precision50_pct=100*c["precision50"], recall50_pct=100*c["recall50"],
                     F1_50_pct=100*c["F1_50"]))
    # Equal-source AP within this selected sample; never call this full-val AP.
    source_rows = [r for r in metrics if r["scope"] == "source"]
    macro = dict(method=method, scope="source_macro", group="selected_frames_only")
    for column in ("frames", "GT", "tight_available", "tight_lost"):
        macro[column] = sum(r[column] for r in source_rows)
    for column in ("AP50_95", "AP50", "AP75", "AR100", "mean_detections", "coverage50_pct", "coverage75_pct"):
        macro[column] = float(np.mean([r[column] for r in source_rows]))
    metrics.append(macro)
    return metrics, counts


def run(plan):
    """Run/reuse each method independently, saving its predictions and metrics."""
    directory, identity = Path(plan["directory"]), plan["identity"]
    stage.bench.require(stage.bench.rf.file_hash(__file__) == identity["code_sha256"],
                        "Helper changed; reload it and prepare a new plan")
    methods = [BASELINE] + ["soft_" + value for value in identity["methods"]]
    source = []
    for item in identity["frames"]:
        path = _trace_path(plan["source_directory"], item)
        stage.bench.require(stage.bench.rf.file_hash(path) == item["sha256"], "Source trace changed")
        source.append(json.loads(path.read_text("utf-8")))
    original_by_id = {r["sample_id"]: r for r in source}
    for method in methods:
        result_path = directory / "methods" / (method + ".json")
        if result_path.is_file():
            cached = json.loads(result_path.read_text("utf-8"))
            stage.bench.require(cached["report_id"] == plan["report_id"], "Method cache identity mismatch")
            print(method + ": reusing saved metrics")
            continue
        prediction_path = directory / "predictions" / (method + ".json")
        if prediction_path.is_file():
            cached = json.loads(prediction_path.read_text("utf-8"))
            stage.bench.require(cached["metadata"]["report_id"] == plan["report_id"], "Prediction identity mismatch")
            predictions = cached["records"]
        else:
            predictions = [_predict(record, method, identity)
                           for record in tqdm(source, desc=method, unit="frame")]
            stage._write_json(dict(metadata=dict(report_id=plan["report_id"], method=method,
                checkpoint_sha256=identity["checkpoint_sha256"], coordinates="original_pixel_xyxy",
                split="val", partial_frame_coverage=True), records=predictions), prediction_path)
        metrics, counts = _metrics(predictions, original_by_id, method, identity["confidence_thresholds"])
        stage._write_json(dict(report_id=plan["report_id"], method=method, metrics=metrics,
                               confidence_counts=counts), result_path)
        print(method + ": predictions and metrics saved")
    return load_report(directory)


def load_report(directory):
    """Reopen completed method results without source traces, model or GPU."""
    directory = Path(directory)
    identity = json.loads((directory / "identity.json").read_text("utf-8"))
    report_id = stage.bench.rf.digest(identity)
    expected = [BASELINE] + ["soft_" + method for method in identity["methods"]]
    metrics, counts, finished = [], [], []
    for method in expected:
        path = directory / "methods" / (method + ".json")
        if not path.is_file():
            continue
        result = json.loads(path.read_text("utf-8"))
        stage.bench.require(result["report_id"] == report_id and result["method"] == method,
                            "Mismatched saved method")
        metrics.extend(result["metrics"])
        counts.extend(result["confidence_counts"])
        finished.append(method)
    if not finished:
        raise FileNotFoundError("No Soft-NMS control results yet. Set RUN_SOFT_NMS_CONTROL=True.")
    metrics, counts = pd.DataFrame(metrics), pd.DataFrame(counts)
    baseline = metrics.loc[metrics.method.eq(BASELINE)].set_index(["scope", "group"])
    for column in ("AP50_95", "AP75"):
        metrics["delta_" + column] = [r[column] - baseline.loc[(r["scope"], r["group"]), column]
                                      for r in metrics.to_dict("records")]
    stage._write_csv(metrics, directory / "comparison.csv")
    stage._write_csv(counts, directory / "confidence_counts.csv")
    status = dict(report_id=report_id, source_frames=len(identity["frames"]),
                  finished_methods=finished, complete=finished == expected,
                  scope="selected_section12C_frames_only", model_inference=False, training=False)
    stage._write_json(status, directory / "status.json")
    readme = directory / "README.md"
    if not readme.is_file() or readme.read_text("utf-8") != _README:
        readme.write_text(_README, encoding="utf-8")
    return dict(directory=directory, status=status, comparison=metrics, confidence_counts=counts)


_README = """# Soft-NMS control on saved section 12C frames

No detector inference or training is performed. Native baseline predictions come
from final_native_floor. Linear and Gaussian Soft-NMS start from roi_before_nms,
after the SAME native score/size filters, using the same post-decay score floor
and maximum detection count. Earlier RPN processing remains unchanged.

Linear decay is 1-IoU above the native final-NMS threshold. Gaussian decay is
exp(-IoU**2/sigma), at all overlaps, with the recorded sigma. Coordinates use
continuous xyxy areas without inclusive-pixel '+1'. Highest UPDATED score is
selected at every iteration. Scores never increase, and box coordinates never
change. Ties preserve original candidate order.
Reference: https://arxiv.org/abs/1704.04503

comparison.csv reports COCO AP50:95/AP50/AP75/AR100 as percentages. Deltas are
percentage POINTS against the saved native baseline on identical frames.
Case/source rows are restricted to the sampled source frames, not whole videos.
source_macro is an equal mean across the SOURCES IN THIS SAMPLE, not full-val AP.
GT counts are box observations across frames, not unique animals. These are
deliberately selected difficult clips and a successful comparison clip.

coverage75_pct asks whether any retained box overlaps a GT by at least .75.
tight_available/tight_lost count GT observations with an available tight candidate
before suppression, and those losing all such boxes afterwards. More duplicates
can raise coverage without raising AP. Judge AP75/AP50:95 and extra detections
together. Proposals/coverage are not ordinary precision measurements.

confidence_counts.csv uses the project's one-to-one greedy IoU>=.5 matching.
The SAME numeric cutoff is descriptive; Soft-NMS changes score distributions.
These rows are not a matched-false-positive-budget comparison. A deployment
threshold needs validation calibration, rather than inheriting .90 automatically.

identity.json pins source report, every input trace checksum, algorithms, native
floor/cap, metric code and library versions. Source traces and models stay
read-only. methods/*.json preserve metrics; predictions/*.json preserve original
pixel boxes and final/decayed scores. Soft exports also preserve original scores
and candidate indices. These caches cover only scanned frames and can be loaded
as custom three-panel viewer sources. Reopening a completed run reuses results.
No end-to-end inference-speed claim is made by this CPU-only cached control.
"""
