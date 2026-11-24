"""Read-only tracing of the selected FP32 Faster R-CNN MobileNet checkpoint.

Nothing runs on import. Hooks observe a normal, single-image inference pass;
decoded ROI candidates are reconstructed and checked against its native output.
This is a small validation diagnostic, not an alternative AP evaluator.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import boxes as box_ops
from torchvision.models.detection.transform import resize_boxes
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from .detection import box_iou_matrix, greedy_iou_match


DEFAULT_CASES = {
    "D1": ("chimpact/Azibo_ObsChimp_2017_05_27_b_clip_0_1000", 390),
    "D2": ("chimpact/Azibo_ObsChimp_2017_05_27_b_clip_4000_5000", 620),
    "D3": ("chimpact/Azibo_ObsChimp_2016_05_29_d_clip_1000_2000", 150),
    "D4": ("panaf500_chimp/pbMMPocj0m", 101),
    "C1": ("chimpact/Azibo_ObsChimp_2016_05_29_d_clip_3000_4000", 310),
}


def _write_json(payload, path):
    """Avoid replacing identical reports, including files being synced by OneDrive."""
    path = Path(path)
    encoded = json.dumps(payload, indent=2, default=str)
    if path.is_file() and path.read_text(encoding="utf-8") == encoded:
        return
    bench.atomic_json(payload, path)


def _write_csv(frame, path):
    path = Path(path)
    encoded = frame.to_csv(index=False, lineterminator="\n")
    if not path.is_file() or path.read_text(encoding="utf-8") != encoded:
        frame.to_csv(path, index=False, lineterminator="\n")


def select_frames(frames, cases, frames_per_video):
    """Evenly spaced native labelled frames, plus each exact reviewed frame."""
    bench.require(isinstance(frames_per_video, int) and frames_per_video >= 0,
                  "frames_per_video must be an integer >= 0; 0 means reviewed frames only")
    selected = []
    for case, (video, focus) in cases.items():
        rows = frames.loc[frames.video_id.eq(video)].sort_values("centre_frame").copy()
        bench.require(not rows.empty, f"Video missing from frozen pool: {video}")
        bench.require(rows.split.eq("val").all(), f"Diagnostic accepts validation only: {video}")
        bench.require(not rows.centre_frame.duplicated().any(), "Duplicate source frame")
        bench.require(rows.centre_frame.eq(focus).any(), f"Reviewed frame is unlabelled: {case}/{focus}")
        count = min(frames_per_video, len(rows))
        indices = np.rint(np.linspace(0, len(rows) - 1, count)).astype(int) if count else []
        chosen = set(rows.iloc[indices].centre_frame.astype(int)) | {int(focus)}
        rows = rows.loc[rows.centre_frame.isin(chosen)].copy()
        rows["case_id"] = case
        rows["is_focus"] = rows.centre_frame.eq(focus)
        selected.append(rows)
    bench.require(selected, "Select at least one case")
    result = pd.concat(selected, ignore_index=True)
    bench.require(not result.sample_id.duplicated().any(), "Cases must use distinct videos/frames")
    return result


def prepare(source, frames, pin, config, output_root, *, device="cuda",
            frames_per_video=20, cases=None, thresholds=(0.01, 0.10, 0.50, 0.90)):
    """Audit provenance and pin a resumable report. Does not load a model."""
    bench.require(config["precision"] == "fp32", "This diagnostic targets the existing FP32 baseline")
    device = str(torch.device(device))
    if device.startswith("cuda"):
        bench.require(torch.cuda.is_available(), "CUDA unavailable; explicitly choose device='cpu'")
    cases = dict(DEFAULT_CASES if cases is None else cases)
    thresholds = sorted(set(float(x) for x in thresholds))
    bench.require(thresholds and all(config["min_score"] <= x <= 1 for x in thresholds),
                  "Display thresholds must be between the native score floor and 1")
    selected = select_frames(frames, cases, frames_per_video)
    audit = compat.audit_model(source, "fasterrcnn_mobile", frames, pin, config)
    project = Path(__file__).resolve().parents[2]
    output_root = Path(output_root).resolve()
    bench.require(output_root.is_relative_to(project / "notebooks/work"),
                  "Keep diagnostic outputs under notebooks/work, outside original datasets")
    ledger_path = project / pin["reference"] / "data/image_index.json"
    ledger = json.loads(ledger_path.read_text("utf-8"))
    fingerprints = []
    for row in selected.to_dict("records"):
        digest = bench.rf.file_hash(row["image_path"])
        bench.require(digest == ledger.get(row["sample_id"]),
                      "Selected JPEG differs from frozen image ledger: " + row["sample_id"])
        fingerprints.append({k: row[k] for k in (
            "case_id", "sample_id", "video_id", "centre_frame", "component_uid",
            "source_id", "split", "width", "height", "gt_boxes", "is_focus")}
            | {"image_sha256": digest})
    runtime = bench.runtime()
    hardware = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "CPU"
    identity = dict(schema=1, model="fasterrcnn_mobile", checkpoint_sha256=audit["best_sha256"],
        checkpoint_epoch=audit["best_epoch"], training_signature=audit["signature"], config=config,
        helper_sha256=bench.rf.file_hash(__file__),
        benchmark_helper_sha256=bench.rf.file_hash(bench.__file__),
        compatibility_helper_sha256=bench.rf.file_hash(compat.__file__),
        image_ledger_sha256=bench.rf.file_hash(ledger_path),
        packages=runtime["packages"], device=device, hardware=hardware,
        cuda=runtime["cuda"], frames_per_video=frames_per_video,
        thresholds=thresholds, frames=fingerprints,
        protocol="single_image_native_eval_hooks_fp32_no_optimizer_v1")
    report_id = bench.rf.digest(identity)
    directory = output_root / report_id[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    _write_csv(selected, directory / "selected_frames.csv")
    _write_json(dict(checkpoint=str(Path(source).resolve() / "best.pt"),
                     audit=audit, dataset_pin=pin), directory / "provenance.json")
    return dict(directory=str(directory), report_id=report_id, identity=identity,
                source=str(Path(source).resolve()), rows=selected.to_dict("records"))


@contextmanager
def _capture(model):
    """Temporary hooks: never replace model methods or edit trained weights."""
    captured = {}

    def transform_hook(module, args, output):
        captured["image_size"] = output[0].image_sizes[0]

    def backbone_hook(module, args, output):
        captured["feature_shapes"] = {k: list(v.shape) for k, v in output.items()}

    def rpn_hook(module, args, output):
        captured["proposals"] = [p.detach() for p in output[0]]

    def predictor_hook(module, args, output):
        captured["logits"], captured["regression"] = [x.detach() for x in output]

    handles = []
    try:
        for module, hook in ((model.transform, transform_hook), (model.backbone, backbone_hook),
                             (model.rpn, rpn_hook), (model.roi_heads.box_predictor, predictor_hook)):
            handles.append(module.register_forward_hook(hook))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def trace_frame(adapter, image, row, thresholds):
    """Trace one standard forward pass and verify native postprocessing parity."""
    model = adapter.model
    bench.require(not model.training, "Diagnostic requires eval mode")
    image = image.to(adapter.device)
    with _capture(model) as captured:
        native = model([image])[0]
    roi = model.roi_heads
    bench.require(captured["logits"].shape[1] == 2, "Expected background + one chimp class")
    proposals = captured["proposals"]
    image_size = captured["image_size"]
    decoded = roi.box_coder.decode(captured["regression"], proposals)
    # BoxCoder returns [0, classes*4] for zero proposals, but [N, classes, 4]
    # otherwise. Normalise both valid cases before selecting the chimp channel.
    decoded = decoded.reshape(-1, captured["logits"].shape[-1], 4)
    decoded = box_ops.clip_boxes_to_image(decoded, image_size)[:, 1, :]
    scores = captured["logits"].softmax(-1)[:, 1]

    # Reproduce the installed TorchVision ROI postprocessing in its native order.
    indices = torch.where(scores > roi.score_thresh)[0]
    indices = indices[box_ops.remove_small_boxes(decoded[indices], min_size=1e-2)]
    eligible_boxes, eligible_scores = decoded[indices], scores[indices]
    keep = box_ops.batched_nms(eligible_boxes, eligible_scores,
                              torch.ones_like(eligible_scores, dtype=torch.int64), roi.nms_thresh)
    kept = keep[:roi.detections_per_img]
    expected = resize_boxes(eligible_boxes[kept], image_size, image.shape[-2:])
    bench.require(bool(native["labels"].eq(1).all()), "Unexpected foreground class")
    torch.testing.assert_close(expected, native["boxes"], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(eligible_scores[kept], native["scores"], rtol=1e-6, atol=1e-7)

    def stage(boxes, confidence=None, *, from_native=False):
        size = image.shape[-2:] if from_native else image_size
        original = resize_boxes(boxes, size, (int(row["height"]), int(row["width"])))
        bench.require(bool(torch.isfinite(original).all()), "Nonfinite predicted box")
        if confidence is not None:
            bench.require(bool(torch.isfinite(confidence).all()), "Nonfinite prediction score")
        return dict(boxes=original.cpu().tolist(),
                    scores=None if confidence is None else confidence.cpu().tolist())

    stages = {
        "rpn_top100": stage(proposals[0][:100]),
        "rpn_all": stage(proposals[0]),
        "roi_decoded_all": stage(decoded, scores),
        "roi_before_nms": stage(eligible_boxes, eligible_scores),
        "roi_after_nms_uncapped": stage(eligible_boxes[keep], eligible_scores[keep]),
        "final_native_floor": stage(native["boxes"], native["scores"], from_native=True),
    }
    for threshold in thresholds:
        mask = native["scores"] >= threshold
        stages[f"final_conf_{threshold:.2f}"] = stage(
            native["boxes"][mask], native["scores"][mask], from_native=True)
    return dict(schema=1, **{k: row[k] for k in (
        "case_id", "sample_id", "video_id", "centre_frame", "source_id", "component_uid",
        "width", "height", "gt_boxes", "split", "is_focus")},
        native_output_parity_verified=True, feature_shapes=captured["feature_shapes"],
        settings=dict(rpn_nms=float(model.rpn.nms_thresh),
            rpn_post_nms_limit=int(model.rpn.post_nms_top_n()),
            roi_score_floor=float(roi.score_thresh), roi_nms=float(roi.nms_thresh),
            roi_detection_limit=int(roi.detections_per_img)), stages=stages)


def _frame_path(directory, row):
    return Path(directory) / "frames" / (row["case_id"] + "__" + row["sample_id"] + ".json")


def _read_frame(path, report_id):
    result = json.loads(Path(path).read_text("utf-8"))
    bench.require(result["report_id"] == report_id and result["native_output_parity_verified"],
                  "Incomplete or mismatched saved trace: " + str(path))
    return result


def run(plan, frames, pin, config):
    """Resume missing frames only. Each successful frame is saved atomically."""
    bench.require(config == plan["identity"]["config"], "Configuration changed after planning")
    bench.require(bench.rf.file_hash(__file__) == plan["identity"]["helper_sha256"],
                  "Diagnostic helper changed; reload and prepare a new plan")
    pending = [r for r in plan["rows"] if not _frame_path(plan["directory"], r).is_file()]
    if not pending:
        print("All selected frames already saved; reading the report without loading weights.")
        return load_report(plan["directory"])
    device = torch.device(plan["identity"]["device"])
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    adapter = None
    try:
        # Initializing the temporary architecture must not consume the user's RNG state.
        with torch.random.fork_rng(devices=cuda_devices):
            adapter, _, audit = compat.load_selected(
                plan["source"], "fasterrcnn_mobile", frames, pin, config, device=str(device))
            bench.require(audit["best_sha256"] == plan["identity"]["checkpoint_sha256"],
                          "Checkpoint changed after planning")
            dataset = bench.Frames(pd.DataFrame(pending), config["resolution"], flip=0.)
            for i, row in enumerate(tqdm(pending, desc="MobileNet stage diagnostic", unit="frame")):
                bench.require(bench.rf.file_hash(row["image_path"]) == next(
                    f["image_sha256"] for f in plan["identity"]["frames"] if f["sample_id"] == row["sample_id"]),
                    "Selected JPEG changed after planning")
                image, _, _ = dataset[i]
                trace = trace_frame(adapter, image, row, plan["identity"]["thresholds"])
                trace["report_id"] = plan["report_id"]
                _write_json(trace, _frame_path(plan["directory"], row))
    finally:
        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return load_report(plan["directory"])


def score_trace(record):
    """Separate geometric coverage from one-to-one matched detection recall."""
    gt = record["gt_boxes"]
    meta = {k: record[k] for k in ("case_id", "sample_id", "video_id", "centre_frame", "is_focus")}
    rows, per_gt = [], [dict(meta, gt_index=i, gt_box=box) for i, box in enumerate(gt)]
    area = record["width"] * record["height"]
    small = sum((b[2] - b[0]) * (b[3] - b[1]) < .01 * area for b in gt)
    overlap = box_iou_matrix(gt, gt)
    np.fill_diagonal(overlap, 0)
    max_overlap = float(overlap.max()) if overlap.size else 0.
    for name, stage in record["stages"].items():
        boxes = stage["boxes"]
        ious = box_iou_matrix(boxes, gt)
        best = ious.max(axis=0) if len(boxes) else np.zeros(len(gt))
        row = dict(meta, stage=name, GT=len(gt), boxes=len(boxes), small_GT=small,
                   crowded=len(gt) >= 3, max_GT_pair_IoU=max_overlap)
        for threshold, suffix in ((.5, "50"), (.75, "75")):
            matches, _, _ = greedy_iou_match(boxes, gt, min_iou=threshold)
            row["covered_" + suffix] = int((best >= threshold).sum())
            row["matched_" + suffix] = len(matches)
        rows.append(row)
        for i, item in enumerate(per_gt):
            item[name + "_best_IoU"] = float(best[i])
            if stage["scores"] is not None:
                useful = [float(s) for j, s in enumerate(stage["scores"]) if ious[j, i] >= .5]
                item[name + "_best_matching_score50"] = max(useful) if useful else None
    for item in per_gt:
        has = lambda name: item[name + "_best_IoU"] >= .5
        item["coverage_lost_at_refinement"] = has("rpn_all") and not has("roi_decoded_all")
        item["coverage_lost_at_native_floor_or_size_filter"] = has("roi_decoded_all") and not has("roi_before_nms")
        item["coverage_lost_at_final_NMS"] = has("roi_before_nms") and not has("roi_after_nms_uncapped")
        item["coverage_lost_at_detection_cap"] = has("roi_after_nms_uncapped") and not has("final_native_floor")
        item["no_RPN_box_at_IoU50"] = not has("rpn_all")
        for name in record["stages"]:
            if name.startswith("final_conf_"):
                item["coverage_lost_at_" + name] = has("final_native_floor") and not has(name)
    return rows, per_gt


def load_report(directory):
    """Rebuild CSVs/portable prediction files using saved frame traces only."""
    directory = Path(directory)
    identity = json.loads((directory / "identity.json").read_text("utf-8"))
    report_id = bench.rf.digest(identity)
    metrics, gt_rows, records = [], [], []
    exports = {"roi_before_nms": [], "final_native_floor": []}
    for row in identity["frames"]:
        path = _frame_path(directory, row)
        if not path.is_file():
            continue
        record = _read_frame(path, report_id)
        scored, details = score_trace(record)
        metrics.extend(scored)
        gt_rows.extend(details)
        records.append(record)
        for stage, target in exports.items():
            target.append({k: record[k] for k in (
                "sample_id", "source_id", "video_id", "centre_frame", "component_uid",
                "width", "height", "gt_boxes")} | {
                    "pred_boxes": record["stages"][stage]["boxes"],
                    "scores": record["stages"][stage]["scores"]})
    if not records:
        raise FileNotFoundError("No completed frame traces yet. Set RUN_STAGE_DIAGNOSTIC=True and run the cell.")
    frame_metrics = pd.DataFrame(metrics)
    gt_details = pd.DataFrame(gt_rows) if gt_rows else pd.DataFrame(columns=[
        "case_id", "sample_id", "video_id", "centre_frame", "is_focus", "gt_index", "gt_box"])
    grouped = frame_metrics.groupby(["case_id", "stage"], sort=False)
    summary = grouped.agg(frames=("sample_id", "size"), GT=("GT", "sum"),
        mean_boxes=("boxes", "mean"), covered_50=("covered_50", "sum"),
        covered_75=("covered_75", "sum"), matched_50=("matched_50", "sum"),
        matched_75=("matched_75", "sum")).reset_index()
    for iou in ("50", "75"):
        summary["coverage" + iou + "_pct"] = 100 * summary["covered_" + iou] / summary.GT.replace(0, np.nan)
        summary["matched_recall" + iou + "_pct"] = 100 * summary["matched_" + iou] / summary.GT.replace(0, np.nan)
    _write_csv(frame_metrics, directory / "frame_metrics.csv")
    _write_csv(gt_details, directory / "gt_diagnostics.csv")
    _write_csv(summary, directory / "stage_summary.csv")
    focus = frame_metrics.loc[frame_metrics.is_focus].copy()
    _write_csv(focus, directory / "reviewed_frame_metrics.csv")
    flags = [c for c in gt_details if c.startswith("coverage_lost_") or c == "no_RPN_box_at_IoU50"]
    evidence = gt_details.groupby("case_id", sort=False)[flags].sum().reset_index()
    _write_csv(evidence, directory / "coverage_loss_counts.csv")
    for stage, predictions in exports.items():
        _write_json(dict(metadata=dict(stage=stage, report_id=report_id,
            checkpoint_sha256=identity["checkpoint_sha256"], partial_frame_coverage=True,
            coordinates="original_pixel_xyxy", split="val"), records=predictions),
            directory / (stage + "_predictions.json"))
    status = dict(completed_frames=len(records), selected_frames=len(identity["frames"]),
                  complete=len(records) == len(identity["frames"]), report_id=report_id,
                  native_output_parity_verified=True)
    _write_json(status, directory / "status.json")
    readme = directory / "README.md"
    if not readme.is_file() or readme.read_text(encoding="utf-8") != _README:
        readme.write_text(_README, encoding="utf-8")
    return dict(directory=directory, status=status, summary=summary, frame_metrics=frame_metrics,
                gt_details=gt_details, focus=focus, coverage_losses=evidence)


_README = """# MobileNet stage diagnostic

This report uses validation images and a read-only selected checkpoint. It never
trains, tunes NMS, changes labels, or creates test results. Selection consists of
evenly spaced native labelled frames plus the manually reviewed frame per case.
This is a deliberately selected diagnostic sample, not a representative test set.

## Reopening and resuming

identity.json pins checkpoint/configuration/code, device/packages, exact frame IDs,
GT and verified JPEG hashes. provenance.json stores checkpoint and dataset paths.
selected_frames.csv records original source-frame indices and file locations.
frames/*.json preserve every completed frame's native-pixel boxes, available
scores, feature-map shapes, native settings and normal-output parity check.
Rerunning the same plan skips these frames. A changed identity gets a new folder.
status.json says whether the selected scan is complete. Derived CSVs can be
rebuilt from the JSON traces without weights or a running kernel.

## Reading stages and metrics

- rpn_top100 / rpn_all: proposals AFTER native RPN filtering/NMS, before ROI
  refinement. The first 100 follow native objectness ranking. Proposal scores are
  not captured and are never invented. A miss here includes possible RPN-stage
  suppression; it does not prove the backbone produced no useful signal.
- roi_decoded_all: class-specific foreground boxes after regression and clipping,
  before the native score/size filters or final NMS. Includes low-quality boxes.
- roi_before_nms: candidates passing the native minimum score and size filters.
- roi_after_nms_uncapped: native final NMS, before the detection-count limit.
- final_native_floor: actual native detector output, at its saved minimum score.
- final_conf_*: that same final output filtered by the named display threshold.

coverage50/75_pct asks whether EACH GT has ANY box at that IoU. This is geometric
coverage, not precision or AP; one box can cover more than one GT. matched_recall
uses the project's one-to-one greedy IoU matching, so a shared box cannot count
as two detections. Proposal/decoded-stage box counts are not false-positive counts.
GT has not been manually certified complete. Inaccurate or ambiguous annotations
can affect all these comparisons. Empty frames have no object recall.

coverage_loss_counts.csv contains geometric evidence flags, not mutually exclusive
causal diagnoses. Each flag compares GT coverage immediately across two stages.
ROI regression can also recover GT not initially covered at the chosen IoU.
No usable proposal at IoU .5 alone is therefore not proof of an irrecoverable miss.
Scored/refined boxes and candidates are not ground truth.

frame_metrics.csv and gt_diagnostics.csv permit exact-frame investigation. Their
is_focus column identifies the original reviewed frames. reviewed_frame_metrics.csv
is the corresponding small table. stage_summary.csv aggregates each selected
video separately, including mixed conditions elsewhere in that video.

roi_before_nms_predictions.json and final_native_floor_predictions.json can be
loaded into the three-panel viewer as custom caches. They cover ONLY the scanned
source frames; other frames remain unprocessed. Pre-NMS outputs are diagnostic
candidates with duplicates and must not be presented as final detector accuracy.

Normal model inference is executed once per image. Hooks are removed even on
failure. Reconstructed postprocessing must match the normal detector's boxes and
scores before a trace can be saved. Sampling is fixed, though GPU floating-point
results need not be bitwise identical across different hardware/library versions.
"""
