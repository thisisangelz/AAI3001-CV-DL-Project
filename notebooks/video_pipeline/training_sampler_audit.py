"""Observe genuine training-mode proposal selection without optimizer updates.

Temporary wrappers call native methods once and preserve their returned indices.
Every model tensor/buffer, module mode and RNG stream is restored after a probe.
Saved training checkpoints, benchmark helpers and source datasets stay read-only.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.ops import boxes as box_ops

from . import detector_benchmark as bench, detector_pipeline_audit as pipeline
from . import mobilenet_boxquality as boxq
from . import detector_stage_diagnostic as storage
from .pilot import cpu_state, rng_state, restore_rng

DEFAULTS = dict(seed=42, frames_per_source=4, repeats=2, probe_epoch=19,
                flip_probability=.5, multi_gt_coverage=.5, verify_native_parity=True)
RPN_REASONS = ("rpn_topk_rejected", "rpn_too_small", "rpn_score_rejected",
               "rpn_nms_rejected", "rpn_count_cap_rejected", "roi_pool")
ROI_REASONS = ("selected_foreground", "selected_background", "ignored_by_matcher",
               "not_sampled_foreground", "not_sampled_background")


def _clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return [_clone(v) for v in value]
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    return value


@contextmanager
def _preserved(model):
    state, modes, rng = cpu_state(deepcopy(model.state_dict())), [(m, m.training) for m in model.modules()], rng_state()
    try:
        yield state
    finally:
        model.load_state_dict(state)
        for module, mode in modes:
            module.training = mode
        restore_rng(rng)


class _ObserveSampler:
    def __init__(self, original, capture):
        self.original, self.capture = original, capture

    def __call__(self, labels):
        masks = self.original(labels)
        self.capture.update(labels=_clone(labels), masks=_clone(masks))
        return masks


@contextmanager
def _observe(model):
    rpn, roi = model.rpn, model.roi_heads
    saved = dict(nms=[], rpn_loss={})
    filter_native, top_native = rpn.filter_proposals, rpn._get_top_n_idx
    assign_native, sample_native = roi.assign_targets_to_proposals, roi.subsample
    select_native, nms_native = roi.select_training_samples, box_ops.batched_nms

    def top_indices(logits, counts):
        result = top_native(logits, counts)
        saved["top_indices"] = _clone(result)
        return result

    def nms(boxes, scores, groups, threshold):
        result = nms_native(boxes, scores, groups, threshold)
        if saved.get("in_rpn_filter"):
            saved["nms"].append(dict(boxes=_clone(boxes), scores=_clone(scores), groups=_clone(groups), keep=_clone(result)))
        return result

    def filtered(proposals, logits, image_shapes, counts):
        saved.update(decoded=_clone(proposals), objectness=_clone(logits), image_shapes=image_shapes,
                     anchor_counts=counts, rpn_pre_limit=rpn.pre_nms_top_n(), rpn_post_limit=rpn.post_nms_top_n(),
                     rpn_score_floor=rpn.score_thresh, rpn_min_size=rpn.min_size, rpn_nms=rpn.nms_thresh)
        saved["in_rpn_filter"] = True
        try:
            result = filter_native(proposals, logits, image_shapes, counts)
        finally:
            saved["in_rpn_filter"] = False
        saved["rpn_output"] = _clone(result)
        return result

    def assigned(proposals, gt_boxes, gt_labels):
        result = assign_native(proposals, gt_boxes, gt_labels)
        saved.update(roi_pool=_clone(proposals), gt_boxes=_clone(gt_boxes),
                     matched=_clone(result[0]), roi_labels=_clone(result[1]))
        return result

    def sampled(labels):
        result = sample_native(labels)
        saved["sampled_indices"] = _clone(result)
        return result

    def selected(proposals, targets):
        result = select_native(proposals, targets)
        saved["selected"] = _clone(result)
        return result

    def prediction(module, args, output):
        saved["logits"], saved["regression"] = _clone(output)

    with ExitStack() as stack:
        for owner, name, replacement in ((rpn, "filter_proposals", filtered), (rpn, "_get_top_n_idx", top_indices),
            (box_ops, "batched_nms", nms), (roi, "assign_targets_to_proposals", assigned),
            (roi, "subsample", sampled), (roi, "select_training_samples", selected),
            (rpn, "fg_bg_sampler", _ObserveSampler(rpn.fg_bg_sampler, saved["rpn_loss"]))):
            stack.enter_context(patch.object(owner, name, replacement))
        handle = roi.box_predictor.register_forward_hook(prediction)
        stack.callback(handle.remove)
        yield saved


def geometry(boxes, gt_boxes, coverage):
    """Flag substantial overlap with >=2 GT rectangles, not confirmed merged animals."""
    n = len(boxes)
    if not len(gt_boxes):
        return [dict(best_gt_iou=0., nearest_gt=None, covered_gt_indices=[], potential_multi_gt=False) for _ in range(n)]
    ious = box_ops.box_iou(boxes, gt_boxes)
    lt = torch.maximum(boxes[:, None, :2], gt_boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], gt_boxes[None, :, 2:])
    fractions = (rb-lt).clamp(min=0).prod(2) / box_ops.box_area(gt_boxes).clamp(min=1e-8)[None, :]
    best, closest = ious.max(1)
    values, indices, covered = best.cpu().tolist(), closest.cpu().tolist(), (fractions >= coverage).cpu().numpy()
    return [dict(best_gt_iou=values[i], nearest_gt=indices[i],
                 covered_gt_indices=np.flatnonzero(covered[i]).tolist(),
                 potential_multi_gt=bool(covered[i].sum() >= 2)) for i in range(n)]


def _rpn_rows(capture, image_index, coverage):
    i = image_index
    boxes = box_ops.clip_boxes_to_image(capture["decoded"][i], capture["image_shapes"][i])
    scores = capture["objectness"].reshape(len(capture["image_shapes"]), -1)[i].sigmoid()
    levels = torch.cat([torch.full((n,), k, device=boxes.device, dtype=torch.long)
                        for k, n in enumerate(capture["anchor_counts"])])
    reasons = ["rpn_topk_rejected"] * len(boxes)
    ids = capture["top_indices"][i]
    for index in ids.tolist(): reasons[index] = "rpn_too_small"
    ids = ids[box_ops.remove_small_boxes(boxes[ids], capture["rpn_min_size"])]
    for index in ids.tolist(): reasons[index] = "rpn_score_rejected"
    ids = ids[scores[ids] >= capture["rpn_score_floor"]]
    for index in ids.tolist(): reasons[index] = "rpn_nms_rejected"
    observed = capture["nms"][i]
    torch.testing.assert_close(boxes[ids], observed["boxes"])
    torch.testing.assert_close(scores[ids], observed["scores"])
    torch.testing.assert_close(levels[ids], observed["groups"])
    kept = ids[observed["keep"]]
    for index in kept.tolist(): reasons[index] = "rpn_count_cap_rejected"
    final_ids = kept[:capture["rpn_post_limit"]]
    for index in final_ids.tolist(): reasons[index] = "roi_pool"
    torch.testing.assert_close(boxes[final_ids], capture["rpn_output"][0][i])
    torch.testing.assert_close(scores[final_ids], capture["rpn_output"][1][i])
    labels = capture["rpn_loss"]["labels"][i]
    positive, negative = (part[i].bool() for part in capture["rpn_loss"]["masks"])
    anchor_labels, anchor_positive, anchor_negative = labels.cpu().tolist(), positive.cpu().tolist(), negative.cpu().tolist()
    geometries = geometry(boxes, capture["gt_boxes"][i], coverage)
    coordinates, confidence = boxes.cpu().tolist(), scores.cpu().tolist()
    rows = [dict(candidate_id=f"A{j:05d}", anchor_index=j, box=b, objectness=confidence[j],
        stage_reason=reasons[j], rpn_anchor_label=int(anchor_labels[j]),
        originating_anchor_used_in_rpn_objectness=bool(anchor_positive[j] or anchor_negative[j]),
        originating_anchor_used_in_rpn_regression=bool(anchor_positive[j]), **geometries[j]) for j, b in enumerate(coordinates)]
    return rows, final_ids.cpu().tolist()


def _records(model, capture, losses, coverage):
    roi = model.roi_heads
    selected_boxes, selected_matched, selected_labels, _ = capture["selected"]
    sizes = [len(b) for b in selected_boxes]
    refined = roi.box_coder.decode(capture["regression"], selected_boxes).reshape(-1, 2, 4)[:, 1]
    confidence = capture["logits"].softmax(-1)[:, 1]
    labels_all = torch.cat(selected_labels)
    q = roi.assigned_quality(capture["regression"], selected_boxes, selected_labels, selected_matched,
        [{"boxes": g} for g in capture["gt_boxes"]], capture["image_shapes"])
    actual_targets = q if roi.arm == "quality_ce" else labels_all.to(q.dtype)
    confidence_values, target_values = confidence.cpu().tolist(), actual_targets.cpu().tolist()
    expected_ce = boxq.quality_ce_loss(capture["logits"], actual_targets)
    torch.testing.assert_close(expected_ce, losses["loss_classifier"], rtol=1e-5, atol=1e-6)
    records, offset = [], 0
    for i, count in enumerate(sizes):
        rpn_rows, final_anchor_ids = _rpn_rows(capture, i, coverage)
        pool, labels = capture["roi_pool"][i], capture["roi_labels"][i]
        gt = capture["gt_boxes"][i]
        rpn_count = len(final_anchor_ids)
        # Native add_gt_proposals appends GT, preserving duplicate-coordinate IDs.
        torch.testing.assert_close(pool[:rpn_count], capture["rpn_output"][0][i])
        torch.testing.assert_close(pool[rpn_count:], gt)
        sampled = capture["sampled_indices"][i].cpu().tolist()
        torch.testing.assert_close(pool[sampled], selected_boxes[i])
        torch.testing.assert_close(labels[sampled], selected_labels[i])
        positions = {j: k for k, j in enumerate(sampled)}
        geometries = geometry(pool, gt, coverage)
        pool_labels, match_values = labels.cpu().tolist(), capture["matched"][i].cpu().tolist()
        refined_part = box_ops.clip_boxes_to_image(refined[offset:offset+count], capture["image_shapes"][i])
        refined_geometry = geometry(refined_part, gt, coverage)
        refined_coordinates = refined_part.cpu().tolist()
        rows = []
        for j, box in enumerate(pool.cpu().tolist()):
            selected, label = j in positions, int(pool_labels[j])
            reason = ("selected_foreground" if label > 0 else "selected_background") if selected else (
                "ignored_by_matcher" if label < 0 else "not_sampled_foreground" if label > 0 else "not_sampled_background")
            origin = "rpn" if j < rpn_count else "appended_gt"
            candidate_id = f"A{final_anchor_ids[j]:05d}" if origin == "rpn" else f"G{j-rpn_count:03d}"
            row = dict(candidate_id=candidate_id, pool_index=j, origin=origin, box=box, label=label,
                stage_reason=reason, classification_loss_used=selected,
                roi_regression_loss_used=selected and label > 0,
                matcher_gt_index=int(match_values[j]) if len(gt) else None,
                objectness=rpn_rows[final_anchor_ids[j]]["objectness"] if origin == "rpn" else None,
                foreground_score=None, loss_target=None, refined_box=None, refined_best_iou=None, **geometries[j])
            if selected:
                k = positions[j]
                row.update(foreground_score=confidence_values[offset+k], loss_target=target_values[offset+k],
                    refined_box=refined_coordinates[k], refined_best_iou=refined_geometry[k]["best_gt_iou"])
            rows.append(row)
        records.append(dict(gt_boxes=gt.cpu().tolist(), image_size=list(capture["image_shapes"][i]),
            rpn_rows=rpn_rows, roi_rows=rows, batch_losses={k: float(v) for k, v in losses.items()},
            settings=dict(rpn_pre_per_level=capture["rpn_pre_limit"], rpn_post_cap=capture["rpn_post_limit"],
                rpn_score_floor=capture["rpn_score_floor"], rpn_nms=capture["rpn_nms"],
                roi_fg_iou=roi.proposal_matcher.high_threshold, roi_bg_iou=roi.proposal_matcher.low_threshold,
                roi_sample_cap=roi.fg_bg_sampler.batch_size_per_image, roi_positive_fraction=roi.fg_bg_sampler.positive_fraction,
                multi_gt_coverage=coverage),
            native_loss_parity_verified=True, rpn_filter_parity_verified=True, actual_sampler_indices_verified=True))
        offset += count
    return records


def trace_batch(adapter, images, boxes, *, seed, coverage=.5, verify_native=True):
    """Genuine train-mode forwards; temporary BN updates and RNG changes restored."""
    model = adapter.model
    bench.require(hasattr(model.roi_heads, "assigned_quality"), "Install the existing objective observer first")
    targets = [{"boxes": b.to(adapter.device), "labels": torch.ones(len(b), device=adapter.device, dtype=torch.long)} for b in boxes]
    images = list(images.to(adapter.device))
    with _preserved(model) as state, torch.no_grad():
        native_losses = None
        if verify_native:
            model.train(); bench.seed_all(seed)
            native_losses = {k: v.detach().clone() for k, v in model(images, targets).items()}
            model.load_state_dict(state)
        model.train(); bench.seed_all(seed)
        with _observe(model) as capture:
            losses = model(images, targets)
        bench.require(all(bool(torch.isfinite(v)) for v in losses.values()), "Nonfinite training-probe loss")
        if native_losses is not None:
            for key, value in native_losses.items():
                torch.testing.assert_close(losses[key], value, rtol=1e-5, atol=1e-6)
        records = _records(model, capture, losses, coverage)
        for record in records:
            record["unobserved_forward_loss_parity_verified"] = native_losses is not None
    return records


def choose_frames(context, settings, sample_ids=None):
    train = context["train"].sort_values("sample_id").copy()
    if sample_ids is not None:
        bench.require(len(sample_ids) == len(set(sample_ids)) and set(sample_ids) <= set(train.sample_id),
                      "Custom IDs must be unique frames from the frozen TRAIN pool")
        result = train.set_index("sample_id").loc[list(sample_ids)].reset_index()
    else:
        chosen = []
        for _, group in train.groupby("source_id", sort=True):
            group = group.copy()
            categories = [pipeline._categories(r, pipeline.DEFAULTS) for r in group.to_dict("records")]
            for name in pipeline.CATEGORIES:
                group[name] = [r[name] for r in categories]
            used, components = set(), set()
            names = ("overlapping", "crowded", "ordinary", "empty")
            for j in range(settings["frames_per_source"]):
                candidates = group.loc[~group.sample_id.isin(used)]
                preferred = candidates.loc[candidates[names[j % len(names)]]]
                if not preferred.empty: candidates = preferred
                distinct = candidates.loc[~candidates.component_uid.isin(components)]
                if not distinct.empty: candidates = distinct
                bench.require(not candidates.empty, "Not enough training frames")
                index = min(candidates.index, key=lambda k: pipeline._rank(settings["seed"], "training_sampler", candidates.loc[k, "sample_id"]))
                row = candidates.loc[index]
                chosen.append(row); used.add(row.sample_id); components.add(row.component_uid)
        result = pd.DataFrame(chosen).reset_index(drop=True)
    bench.require(len(result) > 0 and len(result) % context["settings"]["batch"] == 0,
                  "Use a nonempty number of frames divisible by the original physical batch")
    bench.require(set(result.split) == {"train"}, "This probe uses training frames only")
    return result


def prepare(context, *, settings=None, methods=("reference", "quality_ce"), epoch="best", sample_ids=None):
    boxq.check_context(context)
    settings = DEFAULTS | (settings or {})
    bench.require(set(settings) == set(DEFAULTS), "Unknown sampler-audit settings")
    bench.require(all(type(settings[k]) is int and settings[k] > 0 for k in ("frames_per_source", "repeats")), "Invalid frame/repetition budget")
    bench.require(0 <= settings["flip_probability"] <= 1 and 0 < settings["multi_gt_coverage"] <= 1, "Invalid flip/coverage threshold")
    bench.require(bool(methods) and len(set(methods)) == len(methods) and set(methods) <= {"reference", "quality_ce"}, "Choose control and/or modified model")
    epoch = boxq.resolve_epoch(context, epoch)
    rows = choose_frames(context, settings, sample_ids)
    weights = {}
    for method in methods:
        if method == "reference": weights[method] = context["identity"]["parent_checkpoint_sha256"]
        else:
            saved = torch.load(boxq.checkpoint_path(context, method, epoch), map_location="cpu", weights_only=False)
            weights[method] = saved["weights_sha256"]
            del saved
    identity = dict(schema=1, protocol="native_training_sampler_observation_v1", run_id=context["run_id"], epoch=epoch,
        settings=settings, methods=list(methods), weights=weights, physical_batch=context["settings"]["batch"],
        frames=[{k: r[k] for k in ("sample_id", "video_id", "source_id", "centre_frame", "component_uid", "gt_boxes")} |
                dict(image_sha256=context["ledger"][r["sample_id"]]) for r in rows.to_dict("records")],
        code_sha256=bench.rf.file_hash(__file__), training_code=context["identity"]["code"],
        packages=context["identity"]["packages"], device=context["device"], hardware=context["identity"]["hardware"],
        numeric_flags=boxq.runtime_flags(), selection="small illustrative TRAIN subset; not a population sample",
        meaning="fresh training-mode probe at frozen checkpoints; not a historical training trace; no backward or optimizer")
    directory = context["run_dir"] / "training_sampler_audit" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    storage._write_csv(rows.drop(columns=["gt_boxes"]), directory / "selected_frames.csv")
    return dict(context=context, rows=rows, settings=settings, methods=tuple(methods), epoch=epoch,
                identity=identity, directory=directory)


def _summary(record):
    common = {k: record[k] for k in ("trace_id", "method", "case_id", "sample_id", "source_id", "video_id", "centre_frame", "repeat", "seed")}
    rpn, roi = record["rpn_rows"], record["roi_rows"]
    return common | dict(GT=len(record["gt_boxes"]), rpn_decoded=len(rpn), roi_pool=len(roi),
        rpn_to_roi=sum(r["stage_reason"] == "roi_pool" for r in rpn),
        appended_gt=sum(r["origin"] == "appended_gt" for r in roi),
        classification_used=sum(r["classification_loss_used"] for r in roi),
        rpn_generated_classification_used=sum(r["classification_loss_used"] and r["origin"] == "rpn" for r in roi),
        appended_gt_classification_used=sum(r["classification_loss_used"] and r["origin"] == "appended_gt" for r in roi),
        potential_multi_gt_pool=sum(r["potential_multi_gt"] for r in roi),
        potential_multi_gt_selected=sum(r["potential_multi_gt"] and r["classification_loss_used"] for r in roi),
        **{name: sum(r["stage_reason"] == name for r in (rpn if name in RPN_REASONS else roi)) for name in (*RPN_REASONS[:-1], *ROI_REASONS)})


def run(plan, *, max_new_batches=None):
    context, rows, settings = plan["context"], plan["rows"], plan["settings"]
    boxq.check_context(context)
    bench.require(bench.rf.file_hash(__file__) == plan["identity"]["code_sha256"], "Audit code changed; prepare again")
    bench.require(max_new_batches is None or type(max_new_batches) is int and max_new_batches > 0, "Invalid batch budget")
    directory, batch = plan["directory"], context["settings"]["batch"]
    dataset = boxq.VerifiedFrames(rows, context["config"]["resolution"], ledger=context["ledger"],
        seed=settings["seed"], epoch=settings["probe_epoch"], flip=settings["flip_probability"])
    calls, adapter, original_rng = 0, None, rng_state()
    try:
        for method in plan["methods"]:
            pending = [(repeat, start) for repeat in range(settings["repeats"]) for start in range(0, len(rows), batch)
                       if not (directory / "batches" / f"{method}_r{repeat+1}_b{start//batch:03d}.json").is_file()]
            if not pending: continue
            adapter, actual_weight = boxq.load_selected(context, method, plan["epoch"])
            bench.require(actual_weight == plan["identity"]["weights"][method], "Checkpoint differs from audit plan")
            boxq.install_training_objective(adapter, "native_ce" if method == "reference" else "quality_ce")
            before = boxq.state_fingerprint(adapter.model.state_dict())
            for repeat, start in pending:
                if max_new_batches is not None and calls >= max_new_batches: break
                images, boxes, metadata = bench.collate([dataset[j] for j in range(start, start+batch)])
                seed = settings["seed"] + 100003*repeat + start//batch
                print(f"Sampler probe: {method}, repeat {repeat+1}, batch {start//batch+1}")
                traces = trace_batch(adapter, images, boxes, seed=seed, coverage=settings["multi_gt_coverage"],
                                     verify_native=settings["verify_native_parity"])
                for local, (record, row) in enumerate(zip(traces, metadata, strict=True)):
                    draw = start+local; case_id = f"S{draw+1:02d}"
                    trace_id = f"{method}_{case_id}_r{repeat+1}"
                    image_file = directory / "images" / f"{case_id}.png"
                    if not image_file.is_file():
                        image_file.parent.mkdir(parents=True, exist_ok=True)
                        pixels = images[local].mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
                        Image.fromarray(pixels).save(image_file)
                    record.update({k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "split")})
                    record.update(trace_id=trace_id, method=method, case_id=case_id, repeat=repeat+1, seed=seed,
                        audit_id=bench.rf.digest(plan["identity"]),
                        image_path=image_file.relative_to(directory).as_posix(), objective=adapter.model.roi_heads.arm,
                        image_flipped=random.Random(settings["seed"]+1000003*settings["probe_epoch"]+draw).random() < settings["flip_probability"])
                    storage._write_json(record, directory / "traces" / (trace_id + ".json"))
                bench.require(boxq.state_fingerprint(adapter.model.state_dict()) == before, "Temporary model state was not restored")
                storage._write_json(dict(complete=True, trace_ids=[r["trace_id"] for r in traces]),
                    directory / "batches" / f"{method}_r{repeat+1}_b{start//batch:03d}.json")
                calls += 1
            del adapter; adapter = None
            gc.collect()
            if str(context["device"]).startswith("cuda"): torch.cuda.empty_cache()
            if max_new_batches is not None and calls >= max_new_batches: break
    finally:
        del adapter
        restore_rng(original_rng)
    expected = len(plan["methods"])*settings["repeats"]*len(rows)//batch
    completed = len(list((directory / "batches").glob("*.json")))
    _build_tables(directory)
    storage._write_json(dict(complete=completed == expected, completed_batches=completed, expected_batches=expected,
        no_optimizer=True, no_backward=True, source_checkpoints_read_only=True), directory / "status.json")
    storage._write_json(dict(directory=directory.relative_to(context["run_dir"]).as_posix()), context["run_dir"] / "training_sampler_audit/LATEST.json")
    return load(directory)


def _build_tables(directory):
    summaries, decisions = [], []
    committed = {name for path in (directory / "batches").glob("*.json")
                 for name in json.loads(path.read_text("utf-8"))["trace_ids"]}
    for path in sorted((directory / "traces").glob("*.json")):
        if path.stem not in committed: continue
        record = json.loads(path.read_text("utf-8")); summaries.append(_summary(record))
        common = {k: record[k] for k in ("trace_id", "method", "case_id", "source_id", "video_id", "centre_frame", "repeat")}
        for scope, rows in (("RPN", record["rpn_rows"]), ("RoI", record["roi_rows"])):
            counts = Counter((r["stage_reason"], r["potential_multi_gt"]) for r in rows)
            decisions.extend(common | dict(scope=scope, reason=reason, potential_multi_gt=flag, count=count)
                             for (reason, flag), count in counts.items())
    storage._write_csv(pd.DataFrame(summaries), directory / "frame_summary.csv")
    storage._write_csv(pd.DataFrame(decisions), directory / "decision_counts.csv")


def load(directory):
    directory = Path(directory)
    def read(name):
        try: return pd.read_csv(directory / name)
        except (FileNotFoundError, pd.errors.EmptyDataError): return pd.DataFrame()
    return dict(directory=directory, identity=json.loads((directory / "identity.json").read_text("utf-8")),
        status=json.loads((directory / "status.json").read_text("utf-8")),
        summary=read("frame_summary.csv"), decisions=read("decision_counts.csv"))


def load_latest(run_directory):
    root = Path(run_directory).resolve()
    target = (root / json.loads((root / "training_sampler_audit/LATEST.json").read_text("utf-8"))["directory"]).resolve()
    bench.require(target.is_relative_to(root / "training_sampler_audit"), "Audit pointer leaves this run")
    return load(target)


def read_trace(report, trace_id):
    bench.require(trace_id in set(report["summary"].trace_id), "Unknown saved trace")
    return json.loads((report["directory"] / "traces" / (trace_id + ".json")).read_text("utf-8"))


def export_box_tables(report, trace_id):
    record = read_trace(report, trace_id)
    directory = report["directory"] / "exports" / trace_id
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for scope, rows in (("rpn", record["rpn_rows"]), ("roi", record["roi_rows"])):
        path = directory / (scope + "_all_boxes.csv")
        storage._write_csv(pd.DataFrame(rows), path)
        outputs[scope] = path
    return outputs


def _draw_gt(ax, record, pixels):
    from matplotlib.patches import Rectangle
    ax.imshow(pixels)
    for index, (x1, y1, x2, y2) in enumerate(record["gt_boxes"]):
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="#ffd600", linewidth=1.5, alpha=.8))
        ax.text(x1, max(0, y1-3), f"GT{index}", fontsize=7, color="black",
                bbox=dict(facecolor="#ffd600", alpha=.85, pad=.5, edgecolor="none"))
    ax.set_xlim(0, pixels.width); ax.set_ylim(pixels.height, 0); ax.axis("off")


def _draw_box(ax, box, label, color, *, dashed=False):
    from matplotlib.patches import Rectangle
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color,
                           linewidth=2, linestyle="--" if dashed else "-"))
    ax.text(max(0, x1), max(0, y1+8), label, fontsize=7, color="white",
            bbox=dict(facecolor=color, alpha=.9, edgecolor="none", pad=1))


def _save_figure(report, record, fig, name, metadata):
    import matplotlib.pyplot as plt
    directory = report["directory"] / "exports" / record["trace_id"]
    directory.mkdir(parents=True, exist_ok=True)
    paths = {suffix: directory / (name + "." + suffix) for suffix in ("png", "svg")}
    fig.savefig(paths["png"], dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    storage._write_json({k: record[k] for k in ("trace_id", "method", "video_id", "centre_frame", "repeat", "seed", "image_flipped")} |
                        metadata, directory / (name + ".metadata.json"))
    return paths


def render_overview(report, trace_id, *, max_boxes=8, potential_only=False):
    """Six panels; all counts are actual, displayed overlays are capped explicitly."""
    import matplotlib.pyplot as plt
    record = read_trace(report, trace_id)
    with Image.open(report["directory"] / record["image_path"]) as original:
        pixels = original.convert("RGB")
    fig, axes = plt.subplots(2, 3, figsize=(15, 11.8))
    stages = [("Ground truth", None, None, "#ffd600"),
        ("Selected foreground: used by classifier", "roi_rows", "selected_foreground", "#009e73"),
        ("Selected background: also used by classifier", "roi_rows", "selected_background", "#d55e00"),
        ("Foreground not drawn this pass", "roi_rows", "not_sampled_foreground", "#0072b2"),
        ("Background not drawn this pass", "roi_rows", "not_sampled_background", "#666666"),
        ("Rejected by RPN NMS, before RoI pool", "rpn_rows", "rpn_nms_rejected", "#9c27b0")]
    displayed = {}
    for ax, (title, scope, reason, color) in zip(axes.flat, stages, strict=True):
        _draw_gt(ax, record, pixels)
        if scope is None:
            ax.set_title(title + f" ({len(record['gt_boxes'])} boxes)", fontsize=10); continue
        selected = [r for r in record[scope] if r["stage_reason"] == reason and (not potential_only or r["potential_multi_gt"])]
        chosen = sorted(selected, key=lambda r: (-r["potential_multi_gt"], -(r.get("objectness") or 0), r["candidate_id"]))[:max_boxes]
        displayed[reason] = [r["candidate_id"] for r in chosen]
        for row in chosen:
            _draw_box(ax, row["box"], row["candidate_id"] + (" GT-added" if row.get("origin") == "appended_gt" else ""),
                      color, dashed="not_sampled" in reason or scope == "rpn_rows")
        ax.set_title(title + f"\nshowing {len(chosen)} of {len(selected)}", fontsize=9)
        if not selected:
            ax.text(.5, .05, "No boxes in this category", transform=ax.transAxes, ha="center", color="white",
                    bbox=dict(facecolor="black", alpha=.7, pad=3))
    fig.suptitle(f"{record['method']} | {record['case_id']} | repeat {record['repeat']} | seed {record['seed']}\n"
                 f"{record['video_id']} | source frame {record['centre_frame']}", fontsize=11, y=.99)
    fig.text(.5, .015, "Yellow = GT. Other boxes are ORIGINAL inputs to the next stage, not final detections.\n"
             f"Flipped training input: {record['image_flipped']}. Multi-GT geometry flags are not confirmed errors.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=.025, right=.975, top=.88, bottom=.065, hspace=.26, wspace=.08)
    name = f"overview_max{max_boxes}_multi{int(potential_only)}"
    return _save_figure(report, record, fig, name, dict(displayed_ids=displayed, view="training_input_boxes"))


def render_detail(report, trace_id, candidate_id, *, scope="RoI"):
    import matplotlib.pyplot as plt
    record = read_trace(report, trace_id)
    bench.require(scope in {"RoI", "RPN"}, "Choose RoI or RPN")
    found = [r for r in record["roi_rows" if scope == "RoI" else "rpn_rows"] if r["candidate_id"] == candidate_id]
    bench.require(len(found) == 1, "Candidate ID is not in this scope/trace")
    row = found[0].copy()
    if scope == "RPN":
        linked = next((r for r in record["roi_rows"] if r["candidate_id"] == candidate_id), None)
        if linked is not None:
            row.update({k: linked[k] for k in ("classification_loss_used", "foreground_score", "loss_target", "refined_box")})
            row["roi_sampler_decision"] = linked["stage_reason"]
    with Image.open(report["directory"] / record["image_path"]) as original:
        pixels = original.convert("RGB")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    for ax in axes: _draw_gt(ax, record, pixels)
    axes[0].set_title("Ground truth", fontsize=11)
    color = "#009e73" if row.get("classification_loss_used") else "#d55e00"
    _draw_box(axes[1], row["box"], candidate_id, color)
    axes[1].set_title("Input proposal\n" + row["stage_reason"], fontsize=10)
    if row.get("refined_box") is not None:
        _draw_box(axes[2], row["refined_box"], "RoI refined box", "#0072b2")
        axes[2].set_title(f"Actual sampled RoI output\nconfidence={row['foreground_score']:.4f}; target={row['loss_target']:.4f}", fontsize=10)
    else:
        axes[2].set_title("No RoI output computed", fontsize=11)
        axes[2].text(.5, .5, "This proposal did not reach\nthe RoI classifier on this pass.",
                     transform=axes[2].transAxes, ha="center", color="white",
                     bbox=dict(facecolor="black", alpha=.8, pad=6))
    fig.suptitle(f"{record['method']} | {record['video_id']} | frame {record['centre_frame']}\n"
                 f"{candidate_id} | repeat {record['repeat']} | {row['stage_reason']}", fontsize=11)
    coverage = record["settings"].get("multi_gt_coverage", .5)
    fig.text(.5, .02, f"Original-proposal best GT IoU={row['best_gt_iou']:.3f}; "
             f"GT rectangles >={100*coverage:.0f}% covered: {row['covered_gt_indices']}. "
             "Geometry overlap alone does not prove a merged-chimp error.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .88))
    return _save_figure(report, record, fig, scope.lower() + "_" + candidate_id, dict(scope=scope, candidate=row))


def make_browser(report):
    """Browse saved decisions and export PNG/SVG without further model forwards."""
    import ipywidgets as widgets
    from IPython.display import display, Image as DisplayImage, clear_output
    summaries = report["summary"]
    bench.require(not summaries.empty, "Run at least one sampler-probe batch first")
    trace = widgets.Dropdown(options=[(f"{r.method} | {r.case_id} | repeat {r.repeat} | {r.source_id} f{r.centre_frame}", r.trace_id)
        for r in summaries.itertuples()], description="Frame:", layout=widgets.Layout(width="95%"))
    scope = widgets.Dropdown(options=["RoI", "RPN"], description="Scope:")
    reason = widgets.Dropdown(description="Decision:", layout=widgets.Layout(width="420px"))
    multi = widgets.Checkbox(value=False, description="Potential multi-GT only")
    candidate = widgets.Combobox(description="Box ID:", ensure_option=False, layout=widgets.Layout(width="350px"))
    maximum = widgets.IntSlider(value=8, min=1, max=24, description="Overlay cap:", continuous_update=False)
    overview = widgets.Button(description="Show/export overview")
    detail = widgets.Button(description="Show/export box")
    tables = widgets.Button(description="Export all box tables")
    info, output = widgets.HTML(), widgets.Output()
    state = {}

    def refresh(change=None):
        state["record"] = read_trace(report, trace.value)
        options = ["all", *(ROI_REASONS if scope.value == "RoI" else RPN_REASONS)]
        previous = reason.value
        reason.options = options
        reason.value = previous if previous in options else "all"
        choose()

    def choose(change=None):
        record = state["record"]
        rows = record["roi_rows" if scope.value == "RoI" else "rpn_rows"]
        rows = [r for r in rows if (reason.value == "all" or r["stage_reason"] == reason.value)
                and (not multi.value or r["potential_multi_gt"])]
        rows.sort(key=lambda r: (-r["potential_multi_gt"], -(r.get("objectness") or 0), r["candidate_id"]))
        candidate.options = [r["candidate_id"] for r in rows[:300]]
        if candidate.value not in {r["candidate_id"] for r in rows}:
            candidate.value = rows[0]["candidate_id"] if rows else ""
        info.value = (f"<b>{len(rows)} matching boxes.</b> First 300 IDs suggested; type any saved ID. "
            "All boxes remain in JSON and the exportable tables. A/G prefix = RPN-generated/GT-appended. "
            "'Not sampled' does not mean an annotation error. The current view is a fresh probe, not a past training log.")

    def show(paths):
        display(DisplayImage(filename=str(paths["png"])))
        print("PNG:", paths["png"]); print("SVG:", paths["svg"])

    def draw_overview(button):
        with output:
            clear_output(wait=True)
            show(render_overview(report, trace.value, max_boxes=maximum.value, potential_only=multi.value))

    def draw_detail(button):
        with output:
            clear_output(wait=True)
            if not candidate.value: print("No candidate selected"); return
            try:
                show(render_detail(report, trace.value, candidate.value, scope=scope.value))
                record = state["record"]
                row = next(r for r in record["roi_rows" if scope.value == "RoI" else "rpn_rows"] if r["candidate_id"] == candidate.value)
                display(pd.DataFrame([{k: v for k, v in row.items() if k not in {"box", "refined_box"}}]))
            except ValueError as error: print(error)

    def save_tables(button):
        with output:
            clear_output(wait=True)
            for name, path in export_box_tables(report, trace.value).items(): print(name, path)

    trace.observe(refresh, names="value"); scope.observe(refresh, names="value")
    reason.observe(choose, names="value"); multi.observe(choose, names="value")
    overview.on_click(draw_overview); detail.on_click(draw_detail); tables.on_click(save_tables)
    refresh()
    return widgets.VBox([trace, widgets.HBox([scope, reason]), widgets.HBox([multi, maximum]), candidate,
                         widgets.HBox([overview, detail, tables]), info, output])
