"""Inference-only, stratified validation audit of the frozen MobileNet detector.

The normal forward pass is observed with temporary hooks, never monkey-patched.
GT is used after inference for diagnostic measurements, not for predictions.
Nothing runs on import. See section 12F of detector_model_comparison.ipynb.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import torch
from torchvision.models.detection.rpn import concat_box_prediction_layers
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import boxes as box_ops
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from . import detector_stage_diagnostic as stage_diag
from .detection import box_iou_matrix


CATEGORIES = ("empty", "small", "crowded", "overlapping", "ordinary")
DEFAULTS = dict(seed=42, frames_per_source=128, min_per_component=4,
                stress_per_category_source=6, review_frames_per_video=20,
                thresholds=[0.10, 0.50, 0.90], small_area_fraction=0.01,
                overlap_iou=0.30, ranking_iou_gap=0.05)

# Exact reviewed pre-fix implementations. This repair only normalises the shape
# of an empty RoI decode; completed nonempty traces retain identical semantics.
# Unknown code changes are never accepted for cache reuse.
EMPTY_PROPOSAL_COMPATIBLE_HELPERS = {
    ("f608c1b56a7985cfdcb0df8f8171622077529873e0f6cf84d5979f97eb9c3353",
     "27d9a546bb667ea13c7cc2f15df3496aceda3e377469cd2945482d84579e938d"),
}


def _rank(seed, namespace, value):
    return hashlib.sha256(f"{seed}|{namespace}|{value}".encode()).hexdigest()


def _allocate(capacities, budget, minimum):
    """Bounded proportional allocation, with every component represented."""
    capacities = dict(sorted(capacities.items()))
    allocated = {k: min(v, minimum) for k, v in capacities.items()}
    bench.require(budget >= sum(allocated.values()),
                  f"frames_per_source must be at least {sum(allocated.values())} "
                  "to cover this source's recording components")
    remaining = min(budget, sum(capacities.values())) - sum(allocated.values())
    while remaining:
        room = {k: capacities[k] - allocated[k] for k in capacities if capacities[k] > allocated[k]}
        total = sum(room.values())
        quotas = {k: remaining * v / total for k, v in room.items()}
        floors = {k: int(v) for k, v in quotas.items()}
        for k, count in floors.items():
            allocated[k] += count
        remaining -= sum(floors.values())
        if remaining:
            order = sorted(room, key=lambda k: (-(quotas[k] - floors[k]), k))
            for k in order:
                if remaining and allocated[k] < capacities[k]:
                    allocated[k] += 1
                    remaining -= 1
    return allocated


def _categories(row, settings):
    boxes = row["gt_boxes"]
    area = row["width"] * row["height"]
    small = any((b[2] - b[0]) * (b[3] - b[1]) < settings["small_area_fraction"] * area for b in boxes)
    overlap = box_iou_matrix(boxes, boxes)
    np.fill_diagonal(overlap, 0)
    overlapping = bool(overlap.size and overlap.max() >= settings["overlap_iou"])
    return dict(empty=not boxes, small=small, crowded=len(boxes) >= 3,
                overlapping=overlapping,
                ordinary=bool(1 <= len(boxes) <= 2 and not small and not overlapping))


def select_frames(frames, settings):
    """Source/component-stratified probability sample + separate stress panels.

    SHA256 ordering is independent of input row order and Python's salted hash.
    Population weights apply ONLY to the representative sample. Supplements do
    not alter its membership, weights, or population estimates.
    """
    for name in ("frames_per_source", "min_per_component"):
        bench.require(isinstance(settings[name], int) and settings[name] > 0, name + " must be positive")
    for name in ("stress_per_category_source", "review_frames_per_video"):
        bench.require(isinstance(settings[name], int) and settings[name] >= 0, name + " must be >= 0")
    val = frames.loc[frames.split.eq("val")].sort_values("sample_id").copy()
    bench.require(not val.empty and not val.sample_id.duplicated().any(), "Missing/duplicate validation frames")
    bench.require(not set(val.component_uid) & set(frames.loc[frames.split.ne("val"), "component_uid"]),
                  "Recording component crosses validation and another split")
    seed = settings["seed"]
    metadata = {}
    for row in val.to_dict("records"):
        metadata[row["sample_id"]] = dict(representative=False, geometry_stress=False,
            review_stress=False, population_weight=0., case_id="broad", is_focus=False,
            **_categories(row, settings))
    inventory = []
    for source, group in val.groupby("source_id", sort=True):
        sizes = group.groupby("component_uid", sort=True).size().to_dict()
        allocation = _allocate(sizes, settings["frames_per_source"], settings["min_per_component"])
        for component, part in group.groupby("component_uid", sort=True):
            chosen = sorted(part.sample_id, key=lambda s: _rank(seed, "representative", s))[:allocation[component]]
            for sample in chosen:
                metadata[sample].update(representative=True, population_weight=len(part) / len(chosen))
            inventory.append(dict(source_id=source, component_uid=component, population_frames=len(part),
                                  sampled_frames=len(chosen), inclusion_probability=len(chosen) / len(part),
                                  population_weight=len(part) / len(chosen)))
        for category in CATEGORIES:
            candidates = [r for r in group.to_dict("records") if metadata[r["sample_id"]][category]]
            # Round-robin over components, then videos, to avoid one adjacent-frame burst.
            by_component = {}
            for row in candidates:
                by_component.setdefault(row["component_uid"], {}).setdefault(row["video_id"], []).append(row["sample_id"])
            ordered = []
            for component, videos in by_component.items():
                entries = []
                for video, samples in videos.items():
                    for rank, sample in enumerate(sorted(samples, key=lambda s: _rank(seed, category, s))):
                        entries.append((rank, _rank(seed, category, video), sample))
                entries.sort()
                for rank, (_, _, sample) in enumerate(entries):
                    ordered.append((rank, _rank(seed, category, component), sample))
            for _, _, sample in sorted(ordered)[:settings["stress_per_category_source"]]:
                metadata[sample]["geometry_stress"] = True
    if settings["review_frames_per_video"]:
        available_cases = {k: v for k, v in stage_diag.DEFAULT_CASES.items() if val.video_id.eq(v[0]).any()}
        if available_cases:
            reviews = stage_diag.select_frames(val, available_cases, settings["review_frames_per_video"])
            for row in reviews.to_dict("records"):
                metadata[row["sample_id"]].update(review_stress=True, case_id=row["case_id"], is_focus=row["is_focus"])
    rows = []
    for row in val.to_dict("records"):
        meta = metadata[row["sample_id"]]
        if any(meta[k] for k in ("representative", "geometry_stress", "review_stress")):
            rows.append(row | meta)
    return pd.DataFrame(rows), pd.DataFrame(inventory)


def maximum_matches(ious, threshold):
    """Exact maximum-cardinality bipartite matching; ignores detection scores.

    This is the geometric recall opportunity in these boxes, NOT deployable
    accuracy. An augmenting path prevents greedy matching from understating it.
    """
    edges = [np.flatnonzero(ious[:, g] >= threshold).tolist() for g in range(ious.shape[1])]
    owner = {}

    def visit(g, seen):
        for p in edges[g]:
            if p in seen:
                continue
            seen.add(p)
            if p not in owner or visit(owner[p], seen):
                owner[p] = g
                return True
        return False

    for g in sorted(range(len(edges)), key=lambda j: (len(edges[j]), j)):
        visit(g, set())
    return sorted(owner.items())


def _score_matches(ious, scores, threshold):
    available = set(range(ious.shape[1]))
    matches = []
    for p in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        if not available:
            break
        g = max(available, key=lambda j: (float(ious[p, j]), -j))
        if ious[p, g] >= threshold:
            available.remove(g)
            matches.append((p, g))
    return matches


def _measure(name, boxes, gt, scores=None):
    ious = box_iou_matrix(boxes, gt)
    best = ious.max(axis=0) if len(boxes) else np.zeros(len(gt))
    result = dict(stage=name, GT=len(gt), boxes=len(boxes), best_IoU=best.tolist())
    for threshold, suffix in ((.5, "50"), (.75, "75")):
        result["covered_" + suffix] = int((best >= threshold).sum())
        result["potential_matches_" + suffix] = len(maximum_matches(ious, threshold))
        if name.startswith("final_"):
            tp = len(_score_matches(ious, scores, threshold))
            result["score_tp_" + suffix] = tp
            result["score_fp_" + suffix] = len(boxes) - tp
    return result


@contextmanager
def _capture_rpn(model):
    captured, handles = {}, []

    def transformed(module, args, output):
        captured["image_size"] = output[0].image_sizes[0]

    def head(module, args, output):
        captured["objectness"], captured["deltas"] = output

    def anchors(module, args, output):
        captured["anchors"] = output

    def proposals(module, args, output):
        # RPN.forward returns (boxes, losses), whereas filter_proposals returns
        # (boxes, objectness scores). The second forward result is NOT scores.
        captured["proposals"] = output[0]

    def predictor(module, args, output):
        captured["roi_logits"], captured["roi_regression"] = output

    try:
        for module, hook in ((model.transform, transformed), (model.rpn.head, head),
                             (model.rpn.anchor_generator, anchors), (model.rpn, proposals),
                             (model.roi_heads.box_predictor, predictor)):
            handles.append(module.register_forward_hook(hook))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def trace_frame(adapter, image, row, settings):
    """One normal inference; parity checks on both RPN and final outputs."""
    model = adapter.model
    with _capture_rpn(model) as captured:
        record = stage_diag.trace_frame(adapter, image, row, settings["thresholds"])
    rpn = model.rpn
    objectness, deltas = concat_box_prediction_layers(captured["objectness"], captured["deltas"])
    counts = [int(o[0].numel()) for o in captured["objectness"]]
    decoded = rpn.box_coder.decode(deltas, captured["anchors"]).reshape(1, -1, 4)
    logits = objectness.reshape(1, -1)
    top = rpn._get_top_n_idx(logits, counts)[0]
    levels = torch.cat([torch.full((n,), level, dtype=torch.int64, device=logits.device)
                        for level, n in enumerate(counts)])
    clipped = box_ops.clip_boxes_to_image(decoded[0], captured["image_size"])
    boxes, scores, lvl = clipped[top], logits[0, top].sigmoid(), levels[top]
    valid = box_ops.remove_small_boxes(boxes, rpn.min_size)
    valid = valid[scores[valid] >= rpn.score_thresh]
    boxes, scores, lvl = boxes[valid], scores[valid], lvl[valid]
    kept = box_ops.batched_nms(boxes, scores, lvl, rpn.nms_thresh)
    capped = kept[:rpn.post_nms_top_n()]
    torch.testing.assert_close(boxes[capped], captured["proposals"][0], rtol=1e-5, atol=1e-4)
    native_boxes, native_scores = rpn.filter_proposals(decoded, objectness, [captured["image_size"]], counts)
    torch.testing.assert_close(boxes[capped], native_boxes[0], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(scores[capped], native_scores[0], rtol=1e-6, atol=1e-7)

    def original(tensor):
        return resize_boxes(tensor, captured["image_size"], (int(row["height"]), int(row["width"]))).cpu().tolist()

    early = {"anchors": original(captured["anchors"][0]),
             "rpn_decoded_all": original(clipped),
             "rpn_topk_before_size_score": original(clipped[top]),
             "rpn_before_nms": original(boxes),
             "rpn_after_nms_uncapped": original(boxes[kept])}
    # Full raw anchor arrays are unnecessary for reopening: save their exact
    # derived measurements and per-GT best IoUs; retain all ROI-stage candidates.
    record["early_metrics"] = [_measure(name, b, row["gt_boxes"]) for name, b in early.items()]
    # Compute suppression ancestry in the exact coordinates used by native NMS,
    # rather than introducing source-pixel rounding at the IoU threshold.
    roi = model.roi_heads
    roi_boxes = roi.box_coder.decode(captured["roi_regression"], captured["proposals"])
    roi_boxes = roi_boxes.reshape(-1, captured["roi_logits"].shape[-1], 4)
    roi_boxes = box_ops.clip_boxes_to_image(roi_boxes, captured["image_size"])[:, 1, :]
    roi_scores = captured["roi_logits"].softmax(-1)[:, 1]
    eligible = torch.where(roi_scores > roi.score_thresh)[0]
    eligible = eligible[box_ops.remove_small_boxes(roi_boxes[eligible], 1e-2)]
    roi_boxes, roi_scores = roi_boxes[eligible], roi_scores[eligible]
    roi_kept = box_ops.batched_nms(roi_boxes, roi_scores, torch.ones_like(roi_scores, dtype=torch.long), roi.nms_thresh)
    bench.require(len(roi_kept) == len(record["stages"]["roi_after_nms_uncapped"]["boxes"]), "RoI NMS count changed")
    native_parents = [-1] * len(roi_boxes)
    kept_indices = roi_kept.cpu().tolist()
    kept_set = set(kept_indices)
    overlaps = box_ops.box_iou(roi_boxes, roi_boxes[roi_kept]).cpu().numpy()
    native_scores = roi_scores.cpu().tolist()
    for p in range(len(roi_boxes)):
        if p not in kept_set:
            parents = [k for j, k in enumerate(kept_indices) if overlaps[p, j] > roi.nms_thresh
                       and native_scores[k] >= native_scores[p]]
            bench.require(parents, "Native NMS ancestry could not be reconstructed")
            native_parents[p] = parents[0]
    record["native_kept_candidate_indices"] = kept_indices
    record["native_parent_indices"] = native_parents
    record["rpn_output_parity_verified"] = True
    record["settings"].update(rpn_pre_nms_per_level=int(rpn.pre_nms_top_n()),
                              rpn_score_floor=float(rpn.score_thresh), rpn_min_size=float(rpn.min_size),
                              anchor_sizes=[list(v) for v in rpn.anchor_generator.sizes],
                              anchor_ratios=[list(v) for v in rpn.anchor_generator.aspect_ratios])
    for name in ("representative", "geometry_stress", "review_stress", "population_weight", *CATEGORIES):
        record[name] = row[name]
    return record


def analyse_trace(record, settings):
    """Derive regression pairs, ranking comparisons and actual suppression events."""
    gt, stages = record["gt_boxes"], record["stages"]
    metrics = list(record["early_metrics"])
    metrics += [_measure(name, s["boxes"], gt, s["scores"]) for name, s in stages.items()]
    per_gt = [dict(gt_index=g, gt_box=b) for g, b in enumerate(gt)]
    for m in metrics:
        for g, item in enumerate(per_gt):
            item[m["stage"] + "_best_IoU"] = m["best_IoU"][g]

    proposals, refined = stages["rpn_all"]["boxes"], stages["roi_decoded_all"]["boxes"]
    bench.require(len(proposals) == len(refined), "RoI proposal/refined index alignment changed")
    before, after = box_iou_matrix(proposals, gt), box_iou_matrix(refined, gt)
    regression = []
    if gt:
        for p in range(len(proposals)):
            g, new_g = int(before[p].argmax()), int(after[p].argmax())
            regression.append(dict(proposal_index=p, assigned_gt=g, refined_best_gt=new_g,
                proposal_IoU=float(before[p, g]), refined_IoU_same_gt=float(after[p, g]),
                refined_best_IoU=float(after[p, new_g]), delta_IoU=float(after[p, g] - before[p, g]),
                positive_like=bool(before[p, g] >= .5), score=stages["roi_decoded_all"]["scores"][p]))

    candidates = stages["roi_before_nms"]
    boxes, confidence = candidates["boxes"], candidates["scores"]
    ious = box_iou_matrix(boxes, gt)
    # Reconstruct ancestry from the actual native survivors. Identical-coordinate
    # candidates are mapped by score too; equal-score parent choices are flagged.
    lookup = {}
    for i, (b, s) in enumerate(zip(boxes, confidence)):
        lookup.setdefault(tuple(b) + (s,), []).append(i)
    kept = []
    for b, s in zip(stages["roi_after_nms_uncapped"]["boxes"], stages["roi_after_nms_uncapped"]["scores"]):
        choices = lookup.get(tuple(b) + (s,), [])
        bench.require(choices, "Native NMS survivor cannot be aligned to candidates")
        kept.append(choices.pop(0))
    kept_set, events = set(kept), []
    for p in range(len(boxes)):
        if p in kept_set:
            continue
        if "native_parent_indices" in record:
            bench.require(kept == record["native_kept_candidate_indices"], "Saved native candidate alignment differs")
            k = record["native_parent_indices"][p]
            bench.require(k in kept_set, "Invalid saved native suppressor")
        else:
            overlaps = box_iou_matrix([boxes[p]], [boxes[k] for k in kept])[0]
            parents = [k for j, k in enumerate(kept) if overlaps[j] > record["settings"]["roi_nms"]
                       and confidence[k] >= confidence[p]]
            bench.require(parents, "Removed candidate has no valid native-kept suppressor")
            k = parents[0]
        g = int(ious[p].argmax()) if gt else -1
        parent_g = int(ious[k].argmax()) if gt else -1
        child_iou = float(ious[p, g]) if gt else 0.
        parent_iou = float(ious[k, g]) if gt else 0.
        parent_best = float(ious[k, parent_g]) if gt else 0.
        events.append(dict(candidate_index=p, suppressor_index=k, gt_index=g,
            suppressed_box=boxes[p], suppressor_box=boxes[k], suppressed_score=confidence[p],
            suppressor_score=confidence[k], mutual_IoU=float(box_iou_matrix([boxes[p]], [boxes[k]])[0, 0]),
            suppressed_gt_IoU=child_iou, suppressor_same_gt_IoU=parent_iou,
            suppressor_best_gt=parent_g, suppressor_best_gt_IoU=parent_best,
            score_tie=confidence[k] == confidence[p],
            better_box_suppressed=child_iou >= .5 and child_iou - parent_iou >= settings["ranking_iou_gap"],
            different_best_gt=child_iou >= .5 and parent_best >= .5 and g != parent_g))

    for g, item in enumerate(per_gt):
        # Same-GT grouping prevents a merged candidate from automatically counting
        # as a good ranking example for several animals.
        assigned = [p for p in range(len(boxes)) if int(ious[p].argmax()) == g and ious[p, g] >= .5]
        best = max(assigned, key=lambda p: (float(ious[p, g]), -p)) if assigned else None
        top = max(assigned, key=lambda p: (confidence[p], -p)) if assigned else None
        item.update(assigned_candidate_count=len(assigned), rank_comparable=len(assigned) >= 2,
                    best_candidate_IoU=float(ious[best, g]) if best is not None else None,
                    best_candidate_score=confidence[best] if best is not None else None,
                    top_score_candidate_IoU=float(ious[top, g]) if top is not None else None,
                    top_score=confidence[top] if top is not None else None,
                    ranking_gap=float(ious[best, g] - ious[top, g]) if assigned else None,
                    ranking_score_tie=bool(len(assigned) >= 2 and confidence[top] == confidence[best]
                        and ious[best, g] - ious[top, g] >= settings["ranking_iou_gap"]),
                    ranking_reversal=bool(len(assigned) >= 2 and
                        ious[best, g] - ious[top, g] >= settings["ranking_iou_gap"]
                        and confidence[top] > confidence[best]),
                    better_box_suppressed=any(e["gt_index"] == g and e["better_box_suppressed"] for e in events))
    return metrics, per_gt, regression, events


def prepare(source, frames, pin, config, output_root, *, device="cuda", settings=None):
    """Freeze selection, checkpoint, data, software and report identity; no inference."""
    settings = DEFAULTS | (settings or {})
    bench.require(set(settings) == set(DEFAULTS), "Unknown audit setting")
    bench.require(0 < settings["small_area_fraction"] < 1 and 0 < settings["overlap_iou"] <= 1,
                  "Invalid geometric category thresholds")
    bench.require(0 < settings["ranking_iou_gap"] < 1, "ranking_iou_gap must be between 0 and 1")
    settings["thresholds"] = sorted(set(float(t) for t in settings["thresholds"]))
    bench.require(settings["thresholds"] and all(config["min_score"] <= t <= 1 for t in settings["thresholds"]),
                  "Confidence thresholds must be within the native score range")
    bench.require(len({f"{t:.2f}" for t in settings["thresholds"]}) == len(settings["thresholds"]),
                  "Thresholds must have distinct two-decimal names")
    bench.require(config["precision"] == "fp32", "Audit requires the frozen FP32 baseline")
    selected, inventory = select_frames(frames, settings)
    audit = compat.audit_model(source, "fasterrcnn_mobile", frames, pin, config)
    project, output_root = Path(__file__).resolve().parents[2], Path(output_root).resolve()
    bench.require(output_root.is_relative_to(project / "notebooks/work"), "Keep audit outputs under notebooks/work")
    device = str(torch.device(device))
    if device.startswith("cuda"):
        bench.require(torch.cuda.is_available(), "CUDA unavailable; explicitly select device='cpu'")
    ledger_path = project / pin["reference"] / "data/image_index.json"
    ledger = json.loads(ledger_path.read_text("utf-8"))
    fingerprints = []
    columns = ["sample_id", "source_id", "video_id", "centre_frame", "component_uid", "split", "width", "height",
               "gt_boxes", "case_id", "is_focus", "representative", "geometry_stress", "review_stress",
               "population_weight", *CATEGORIES]
    for row in selected.to_dict("records"):
        digest = bench.rf.file_hash(row["image_path"])
        bench.require(digest == ledger.get(row["sample_id"]), "Frozen JPEG changed: " + row["sample_id"])
        fingerprints.append({k: row[k] for k in columns} | {"image_sha256": digest})
    runtime = bench.runtime()
    identity = dict(schema=1, protocol="native_hooks_stratified_validation_pipeline_v1", settings=settings,
        config=config, checkpoint_sha256=audit["best_sha256"], checkpoint_epoch=audit["best_epoch"],
        training_signature=audit["signature"], selected_pool_sha256=compat.pool_fingerprint(frames),
        helper_sha256=bench.rf.file_hash(__file__), stage_helper_sha256=bench.rf.file_hash(stage_diag.__file__),
        benchmark_helper_sha256=bench.rf.file_hash(bench.__file__), compatibility_helper_sha256=bench.rf.file_hash(compat.__file__),
        image_ledger_sha256=bench.rf.file_hash(ledger_path), packages=runtime["packages"], cuda=runtime["cuda"],
        device=device, hardware=torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "CPU",
        frames=fingerprints)
    report_id = bench.rf.digest(identity)
    directory = output_root / report_id[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    stage_diag._write_csv(selected, directory / "selected_frames.csv")
    stage_diag._write_csv(inventory, directory / "selection_inventory.csv")
    stage_diag._write_json(dict(source=str(Path(source).resolve()), audit=audit, dataset_pin=pin), directory / "provenance.json")
    plan = dict(directory=str(directory), report_id=report_id, identity=identity,
                source=str(Path(source).resolve()), rows=selected.to_dict("records"), inventory=inventory)
    plan["reused_frames"] = reuse_empty_proposal_compatible_frames(plan)
    return plan


def _frame_path(directory, sample):
    return Path(directory) / "frames" / (sample + ".json")


def _read_trace(path, identity, expected):
    record = json.loads(Path(path).read_text("utf-8"))
    bench.require(record["report_id"] == bench.rf.digest(identity) and record["native_output_parity_verified"]
                  and record["rpn_output_parity_verified"], "Incomplete/mismatched audit trace: " + str(path))
    for k, v in expected.items():
        bench.require(record.get(k) == v, f"Audit trace metadata differs: {expected['sample_id']}/{k}")
    return record


def reuse_empty_proposal_compatible_frames(plan):
    """Carry forward verified nonempty traces from the exact pre-fix helpers.

    Old reports stay byte-identical. The new report gets its own identity,
    recomputed diagnostic tables and a per-frame inference origin. Checkpoint,
    images/GT, selection, settings, packages, device and every other identity
    field must match. This is NOT a generic fingerprint bypass.
    """
    directory, identity = Path(plan["directory"]), plan["identity"]
    manifest_path = directory / "reused_frames.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else dict(
        target_report_id=plan["report_id"], reason="empty_proposal_shape_fix", frames={})
    bench.require(manifest["target_report_id"] == plan["report_id"], "Cache reuse manifest differs")
    ignored = {"helper_sha256", "stage_helper_sha256"}
    comparable = {k: v for k, v in identity.items() if k not in ignored}
    for identity_path in sorted(directory.parent.glob("*/identity.json")):
        if identity_path.parent == directory:
            continue
        previous = json.loads(identity_path.read_text("utf-8"))
        pair = (previous.get("helper_sha256"), previous.get("stage_helper_sha256"))
        if pair not in EMPTY_PROPOSAL_COMPATIBLE_HELPERS:
            continue
        if {k: v for k, v in previous.items() if k not in ignored} != comparable:
            continue
        previous_id = bench.rf.digest(previous)
        for expected in tqdm(identity["frames"], desc="Carry forward verified traces", unit="frame",
                             disable=len(identity["frames"]) < 20):
            sample = expected["sample_id"]
            target = _frame_path(directory, sample)
            old_path = _frame_path(identity_path.parent, sample)
            if target.is_file() or not old_path.is_file():
                continue
            record = _read_trace(old_path, previous, expected)
            bench.require(len(record["stages"]["rpn_all"]["boxes"]) > 0,
                          "Pre-fix cache unexpectedly contains an empty-proposal trace")
            measurements, gt, regression, suppression = analyse_trace(record, identity["settings"])
            for key, value in (("measurements", measurements), ("gt_diagnostics", gt),
                               ("regression_pairs", regression), ("suppression_events", suppression)):
                bench.require(record[key] == value, "Pre-fix diagnostics do not recompute identically: " + sample)
            origin = dict(report_id=previous_id, helper_sha256=pair[0], stage_helper_sha256=pair[1],
                          frame_sha256=bench.rf.file_hash(old_path), directory=str(identity_path.parent.resolve()))
            record.update(report_id=plan["report_id"], inference_origin=origin, measurements=measurements,
                          gt_diagnostics=gt, regression_pairs=regression, suppression_events=suppression)
            stage_diag._write_json(record, target)
            manifest["frames"][sample] = origin
    # Recover manifest entries too if a process stopped after a frame copy but
    # before the final manifest write. Original source files are never modified.
    for expected in identity["frames"]:
        sample = expected["sample_id"]
        target = _frame_path(directory, sample)
        if sample not in manifest["frames"] and target.is_file():
            record = _read_trace(target, identity, expected)
            if "inference_origin" in record:
                manifest["frames"][sample] = record["inference_origin"]
    if manifest["frames"]:
        stage_diag._write_json(manifest, manifest_path)
    return len(manifest["frames"])


def run(plan, frames, pin, config, *, max_new_frames=None):
    """Resume missing images only; every finished image survives kernel closure."""
    identity = plan["identity"]
    bench.require(config == identity["config"], "Configuration changed; prepare a new plan")
    for path, key in ((__file__, "helper_sha256"), (stage_diag.__file__, "stage_helper_sha256"),
                      (bench.__file__, "benchmark_helper_sha256"), (compat.__file__, "compatibility_helper_sha256")):
        bench.require(bench.rf.file_hash(path) == identity[key], "Audit dependencies changed; reload and prepare again")
    bench.require(compat.pool_fingerprint(frames) == identity["selected_pool_sha256"], "Frozen frame/GT pool changed")
    expected = {r["sample_id"]: r for r in identity["frames"]}
    pending = []
    for row in plan["rows"]:
        path = _frame_path(plan["directory"], row["sample_id"])
        if path.is_file():
            _read_trace(path, identity, expected[row["sample_id"]])
        else:
            pending.append(row)
    if not pending:
        print("All audit frames are saved. Rebuilding tables without model inference.")
        return load_report(plan["directory"])
    if max_new_frames is not None:
        bench.require(isinstance(max_new_frames, int) and max_new_frames > 0,
                      "max_new_frames must be None or a positive integer")
        pending = pending[:max_new_frames]
    device, adapter = torch.device(identity["device"]), None
    active_sample = None
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            adapter, _, audit = compat.load_selected(plan["source"], "fasterrcnn_mobile", frames, pin, config, device=str(device))
            bench.require(audit["best_sha256"] == identity["checkpoint_sha256"], "Selected checkpoint changed")
            dataset = bench.Frames(pd.DataFrame(pending), config["resolution"], flip=0.)
            for i, row in enumerate(tqdm(pending, desc="MobileNet pipeline audit", unit="frame")):
                active_sample = row["sample_id"]
                fingerprint = expected[row["sample_id"]]
                bench.require(bench.rf.file_hash(row["image_path"]) == fingerprint["image_sha256"], "Selected JPEG changed")
                image, _, _ = dataset[i]
                record = trace_frame(adapter, image, row, identity["settings"])
                record.update(fingerprint)
                record["report_id"] = plan["report_id"]
                # Save the analysis too so reopening never depends on a GPU or weights.
                measurements, gt, regression, suppression = analyse_trace(record, identity["settings"])
                record.update(measurements=measurements, gt_diagnostics=gt,
                              regression_pairs=regression, suppression_events=suppression)
                stage_diag._write_json(record, _frame_path(plan["directory"], row["sample_id"]))
    except Exception as error:
        stage_diag._write_json(dict(report_id=plan["report_id"], sample_id=active_sample,
            exception_type=type(error).__name__, message=str(error), traceback=traceback.format_exc()),
            Path(plan["directory"]) / "last_failure.json")
        raise
    finally:
        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return load_report(plan["directory"])


def _panels(record):
    if record["representative"]:
        yield "representative", record["population_weight"]
    if record["geometry_stress"]:
        yield "geometry_stress", 1.
    if record["review_stress"]:
        yield "review_stress", 1.


def _summary(frame, extra_groups=()):
    output = []
    names = ["cohort", "source_id", *extra_groups, "stage"]
    for keys, group in frame.groupby(names, sort=False):
        w = group.analysis_weight
        total_gt = float((group.GT * w).sum())
        item = dict(zip(names, keys), frames=len(group),
                    videos=group.video_id.nunique(), components=group.component_uid.nunique(),
                    weighted_frames=float(w.sum()), weighted_GT=total_gt)
        for suffix in ("50", "75"):
            for column, label in (("covered_", "coverage"), ("potential_matches_", "potential_recall")):
                item[label + suffix + "_pct"] = 100 * float((group[column + suffix] * w).sum()) / total_gt if total_gt else None
            if keys[-1].startswith("final_"):
                tp = float((group["score_tp_" + suffix] * w).sum())
                fp = float((group["score_fp_" + suffix] * w).sum())
                item["score_recall" + suffix + "_pct"] = 100 * tp / total_gt if total_gt else None
                item["precision" + suffix + "_pct"] = 100 * tp / (tp + fp) if tp + fp else None
                item["FP" + suffix + "_per_frame"] = fp / float(w.sum())
        output.append(item)
    return pd.DataFrame(output)


TRANSITIONS = (("anchors", "rpn_decoded_all"), ("rpn_decoded_all", "rpn_topk_before_size_score"),
               ("rpn_topk_before_size_score", "rpn_before_nms"), ("rpn_before_nms", "rpn_after_nms_uncapped"),
               ("rpn_after_nms_uncapped", "rpn_all"), ("rpn_all", "roi_decoded_all"),
               ("roi_decoded_all", "roi_before_nms"), ("roi_before_nms", "roi_after_nms_uncapped"),
               ("roi_after_nms_uncapped", "final_native_floor"))


def load_report(directory):
    """Rebuild reports solely from saved JSON; no model/JPEG/video reads."""
    directory = Path(directory)
    identity = json.loads((directory / "identity.json").read_text("utf-8"))
    bench.require(identity["protocol"] == "native_hooks_stratified_validation_pipeline_v1", "Unknown audit protocol")
    metrics, details, regression, events, queue, predictions = [], [], [], [], [], []
    complete = reused = 0
    for expected in identity["frames"]:
        path = _frame_path(directory, expected["sample_id"])
        if not path.is_file():
            continue
        record = _read_trace(path, identity, expected)
        complete += 1
        reused += "inference_origin" in record
        meta = {k: record[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "split",
                                      "case_id", "is_focus", *CATEGORIES)}
        for cohort, weight in _panels(record):
            common = dict(meta, cohort=cohort, analysis_weight=weight)
            metrics.extend(common | {k: v for k, v in m.items() if k != "best_IoU"} for m in record["measurements"])
            details.extend(common | item for item in record["gt_diagnostics"])
            regression.extend(common | item for item in record["regression_pairs"])
        events.extend(meta | item for item in record["suppression_events"])
        gt = record["gt_diagnostics"]
        final_metrics = {m["stage"]: m for m in record["measurements"]}
        queue.append(meta | dict(representative=record["representative"], geometry_stress=record["geometry_stress"],
            review_stress=record["review_stress"], GT=len(gt),
            no_rpn50_GT=sum(g["rpn_all_best_IoU"] < .5 for g in gt),
            nms_tight_lost_GT=sum(g["roi_before_nms_best_IoU"] >= .75 and g["roi_after_nms_uncapped_best_IoU"] < .75 for g in gt),
            ranking_reversal_GT=sum(g["ranking_reversal"] for g in gt),
            better_box_suppressed_GT=sum(g["better_box_suppressed"] for g in gt),
            FP50_native_floor=final_metrics["final_native_floor"]["score_fp_50"],
            FP50_at_0_50=final_metrics.get("final_conf_0.50", {}).get("score_fp_50"),
            FP50_at_0_90=final_metrics.get("final_conf_0.90", {}).get("score_fp_50"),
            final_boxes=len(record["stages"]["final_native_floor"]["boxes"])))
        predictions.append({k: record[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid",
                                                  "width", "height", "gt_boxes")} | {
            "pred_boxes": record["stages"]["final_native_floor"]["boxes"],
            "scores": record["stages"]["final_native_floor"]["scores"]})
    if not complete:
        raise FileNotFoundError("No completed audit frames. Set RUN_PIPELINE_AUDIT=True to run/resume.")
    frame = pd.DataFrame(metrics)
    gt = pd.DataFrame(details)
    pairs = pd.DataFrame(regression)
    summary = _summary(frame)
    component_summary = _summary(frame.loc[frame.cohort.eq("representative")], ("component_uid",))
    categories = []
    rep = frame.loc[frame.cohort.eq("representative")]
    for category in CATEGORIES:
        part = rep.loc[rep[category]]
        if len(part):
            categories.append(_summary(part).assign(category=category))
    category_summary = pd.concat(categories, ignore_index=True) if categories else pd.DataFrame()
    losses, ranking, refinement = [], [], []
    if len(gt):
        transitions = list(TRANSITIONS) + [("final_native_floor", f"final_conf_{t:.2f}") for t in identity["settings"]["thresholds"]]
        for (cohort, source), group in gt.groupby(["cohort", "source_id"], sort=False):
            w = group.analysis_weight
            base = dict(cohort=cohort, source_id=source, GT=len(group), weighted_GT=float(w.sum()))
            comparable = group.rank_comparable
            ranking.append(base | dict(comparable_GT=int(comparable.sum()),
                ranking_reversal_pct=100 * float(w[group.ranking_reversal].sum()) / float(w[comparable].sum()) if comparable.any() else None,
                ranking_score_tie_pct=100 * float(w[group.get("ranking_score_tie", pd.Series(False, index=group.index))].sum()) / float(w[comparable].sum()) if comparable.any() else None,
                better_box_suppressed_GT_pct=100 * float(w[group.better_box_suppressed].sum()) / float(w.sum())))
            for a, b in transitions:
                for threshold, suffix in ((.5, "50"), (.75, "75")):
                    prior, later = group[a + "_best_IoU"] >= threshold, group[b + "_best_IoU"] >= threshold
                    eligible = float(w[prior].sum())
                    lost = float(w[prior & ~later].sum())
                    losses.append(base | dict(from_stage=a, to_stage=b, IoU=threshold,
                        eligible_weighted_GT=eligible, lost_weighted_GT=lost,
                        recovered_weighted_GT=float(w[~prior & later].sum()),
                        lost_pct_of_prior_covered=100 * lost / eligible if eligible else None,
                        lost_pct_of_all_GT=100 * lost / float(w.sum())))
    if len(pairs):
        positive = pairs.loc[pairs.positive_like]
        for (cohort, source), group in positive.groupby(["cohort", "source_id"], sort=False):
            w = group.analysis_weight
            refinement.append(dict(cohort=cohort, source_id=source, positive_like_pairs=len(group),
                mean_delta_IoU=float((w * group.delta_IoU).sum() / w.sum()),
                improved_pct=100 * float(w[group.delta_IoU > 1e-6].sum() / w.sum()),
                worsened_pct=100 * float(w[group.delta_IoU < -1e-6].sum() / w.sum()),
                best_gt_changed_pct=100 * float(w[group.assigned_gt.ne(group.refined_best_gt)].sum() / w.sum())))
    queue = pd.DataFrame(queue).sort_values(["nms_tight_lost_GT", "ranking_reversal_GT", "no_rpn50_GT", "sample_id"],
                                           ascending=[False, False, False, True]).reset_index(drop=True)
    tables = dict(stage_summary=summary, component_summary=component_summary,
                  category_summary=category_summary, stage_losses=pd.DataFrame(losses),
                  ranking_summary=pd.DataFrame(ranking), regression_summary=pd.DataFrame(refinement),
                  frame_metrics=frame, gt_diagnostics=gt, regression_pairs=pairs,
                  suppression_events=pd.DataFrame(events), review_queue=queue)
    for name, table in tables.items():
        stage_diag._write_csv(table, directory / (name + ".csv"))
    status = dict(completed_frames=complete, selected_frames=len(identity["frames"]), complete=complete == len(identity["frames"]),
                  report_id=bench.rf.digest(identity), reused_frames=reused,
                  native_and_RPN_output_parity_verified=True)
    stage_diag._write_json(status, directory / "status.json")
    stage_diag._write_json(dict(metadata=dict(report_id=status["report_id"], checkpoint_sha256=identity["checkpoint_sha256"],
        stage="final_native_floor", partial_frame_coverage=True, coordinates="original_pixel_xyxy", split="val"),
        records=predictions), directory / "final_native_floor_predictions.json")
    readme = directory / "README.md"
    if not readme.is_file() or readme.read_text("utf-8") != README:
        readme.write_text(README, encoding="utf-8")
    return dict(directory=directory, status=status, **tables)


README = """# MobileNet validation pipeline audit

Inference only, original selected weights and frozen JPEGs. Only validation is
sampled. Normal forward outputs and reconstructed RPN outputs must match.

## Selection and interpretation
Representative: fixed SHA256 sampling without replacement within source x
recording component. Each component has a minimum allocation; remaining source
budget is proportional to component frame counts. Weight N_component/n_component
estimates source frame-population totals. These are ratios of weighted totals,
not a claim of exact population metrics or independent adjacent-frame observations.
Do not pool the unequal sources or stress rows to obtain a population score.
Geometry stress supplements and legacy D1-D4/C1 reviews are separate panels.
A frame can be in several panels but is inferred once. Categories overlap.
Small means <1% image area by default (relative area survives square resizing);
crowded means >=3 annotated animals; overlapping means GT pair IoU>=.30.
These geometry proxies are not verified occlusion, visibility, or difficulty labels.
The annotated-empty flag means zero GT boxes, not certified absence of chimps.

## Measurements
anchors: raw, unclipped anchor geometry; not predictions or training assignments.
rpn_decoded_all: regressed proposals clipped to the image, before per-level top-K.
rpn_topk_before_size_score: actual native per-level objectness top-K, after clipping.
rpn_before_nms: top-K proposals passing native size/objectness filters.
rpn_after_nms_uncapped: native level-wise RPN NMS before its count cap.
rpn_all/top100: actual proposals entering RoI processing / first 100 thereof.
roi_decoded_all: corresponding refined foreground boxes; same index as rpn_all.
roi_before_nms/after_nms_uncapped: final candidate filtering and class-wise NMS.
final_native_floor: actual native final detections including its count cap.
final_conf_*: diagnostic thresholds applied to those detections.

coverage: each GT has any candidate at IoU .50/.75; can share candidates.
potential_recall: exact maximum-cardinality one-to-one box/GT matching, ignoring
scores. A geometric recall opportunity; NOT AP, precision, or a deployable oracle.
Final score_recall/precision/FP_per_frame: ordinary score-ordered one-to-one
matching at the named IoU. Not a replacement for the notebook's COCO evaluator.
Section 12C used greedy IoU matching; this new potential metric is deliberately
an exact matching opportunity, so borderline matching ambiguities can differ.
stage_losses compares coverage across adjacent stages. Losses and recoveries
can coexist; do not add rows as independent causal shares of total error.
Regression pairs keep the proposal's best GT fixed across refinement; positive-
like means proposal IoU>=.50 at inference, not the actual training sampler.
ranking_summary compares same-best-GT candidates with IoU>=.50; it is conditional
on at least two such candidates and may miss other kinds of ranking failure.
Strict score reversals and equal-score/tie-breaking quality gaps are separate.
suppression_events records removed boxes and a native-kept earlier suppressor.
Equal-score ties are explicitly marked; the precise parent among ties is ambiguous.
Different best-GT assignments are proxies, not proof of different chimp identities.

## Reopening
identity/provenance pin weights, configuration, code, packages, device, GT and
selected JPEG checksums. Selection and inventories are saved before inference.
The empty-proposal repair can carry forward nonempty traces from the exact
reviewed pre-fix helpers when every other identity field matches. Old reports
remain unchanged; reused_frames.json and each copied trace's inference_origin
record the original implementation/report/checksum. Unknown code differences
are never accepted. Native empty proposal/detection outputs are valid results.
Each frame JSON contains ROI candidates, paired-refinement measurements, exact
suppression pairs and early RPN/anchor measurements. Raw anchor arrays are not
saved. load_report(directory) rebuilds tables from JSON without weights/images or
GPU inference. Interrupted runs resume only missing frames. Inference exceptions
are also saved to last_failure.json if a frame fails. Use complete=true before
drawing conclusions from the complete planned sample. Same environment
and inputs give the same selection; cross-device floating-point and NMS ties need
not be bitwise identical. Never use GT-assisted matching as an inference method.

Annotations remain uncorrected. Review queue entries are leads, not established
annotation errors or diagnoses. Source and recording-component concentration,
annotation ambiguity and repeated video frames limit inference from this sample.
"""
