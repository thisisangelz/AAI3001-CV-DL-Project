"""Read saved training/eval traces; pair ranking mistakes with targets and NMS.

No model loading, training, inference or test-set access. Core analysis is stdlib;
plotting/COCO scoring import optional dependencies only when explicitly requested.
Training probes are illustrative fresh forwards, never historical sample logs.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
from contextlib import redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys

DEFAULTS = dict(iou_gap=.05, good_iou=.75, candidate_iou=.50, multi_coverage=.50,
                broad_coverage=.80, display_confidence=.50)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["no_rows"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root): raise ValueError("Saved path leaves this experiment")
    return path


def _pct(n, d):
    return 100*n/d if d else None


def _mean(values):
    return sum(values)/len(values) if values else None


def _area(box):
    return max(0., box[2]-box[0])*max(0., box[3]-box[1])


def _intersection(a, b):
    return max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))


def iou(a, b):
    inter = _intersection(a, b)
    return inter/max(_area(a)+_area(b)-inter, 1e-12)


def multi_geometry(box, gt, settings):
    values = [iou(box, g) for g in gt]
    fractions = [_intersection(box, g)/max(_area(g), 1e-12) for g in gt]
    # Both are geometry flags. Even the stricter one needs human review.
    return dict(best_iou=max(values, default=0.), best_gt=values.index(max(values)) if values else None,
        multi=sum(f >= settings["multi_coverage"] for f in fractions) >= 2,
        broad_multi=sum(f >= settings["broad_coverage"] for f in fractions) >= 2
                    and max(values, default=0.) < settings["good_iou"])


def find_pairs(candidates, gt, settings):
    """One best-IoU vs highest-score pair per best-matched GT, not all NxN pairs.

    Both candidates must have best IoU >= .50 by default. This is a conservative
    within-chimp ranking test; pure background FPs and missing candidates are separate.
    """
    groups = defaultdict(list)
    for row in candidates:
        geom = multi_geometry(row["refined_box"], gt, settings)
        if geom["best_iou"] >= settings["candidate_iou"]:
            groups[geom["best_gt"]].append(row | dict(refined_iou=geom["best_iou"]))
    pairs = []
    for g, rows in sorted(groups.items()):
        if len(rows) < 2: continue
        best = max(rows, key=lambda r: (r["refined_iou"], -r["index"]))
        top = max(rows, key=lambda r: (r["score"], -r["index"]))
        gap = best["refined_iou"]-top["refined_iou"]
        reversal = gap >= settings["iou_gap"] and top["score"] > best["score"]
        target_order = ("correct" if best["target"] > top["target"] else
                        "inverted" if best["target"] < top["target"] else "equal")
        pairs.append(dict(gt_index=g, comparable_candidates=len(rows), reversal=reversal,
            ap75_crossing=reversal and best["refined_iou"] >= settings["good_iou"] > top["refined_iou"],
            has_good_and_loose=any(r["refined_iou"] >= settings["good_iou"] for r in rows)
                and any(r["refined_iou"] < settings["good_iou"] for r in rows),
            target_order=target_order, iou_gap=gap, score_gap=top["score"]-best["score"], better=best, worse=top))
    return pairs


def training_candidates(record):
    return [dict(index=r["pool_index"], candidate_id=r["candidate_id"], box=r["box"],
        refined_box=r["refined_box"], score=r["foreground_score"], target=r["loss_target"],
        original_label=r["label"], assigned_gt=r["matcher_gt_index"] if r["label"] > 0 else None, origin=r["origin"],
        original_iou=r["best_gt_iou"], objectness=r["objectness"], status=r["stage_reason"])
        for r in record["roi_rows"] if r["classification_loss_used"] and r["origin"] == "rpn"]


def inference_candidates(record, method):
    raw, stages = record["stages"]["roi_decoded_all"], record["stages"]
    lookup = defaultdict(deque)
    for i, (b, s) in enumerate(zip(raw["boxes"], raw["scores"], strict=True)):
        lookup[tuple(b)+(s,)].append(i)
    eligible = []
    for b, s in zip(stages["roi_before_nms"]["boxes"], stages["roi_before_nms"]["scores"], strict=True):
        eligible.append(lookup[tuple(b)+(s,)].popleft())
    kept = {eligible[k] for k in record["native_kept_candidate_indices"]}
    final = {eligible[k] for k in record["native_kept_candidate_indices"][:record["settings"]["roi_detection_limit"]]}
    parents = {eligible[k]: eligible[p] for k, p in enumerate(record["native_parent_indices"]) if p >= 0}
    regression = {r["proposal_index"]: r for r in record["regression_pairs"]}
    rows = []
    for i in eligible:
        pair = regression.get(i)
        label = int(pair["proposal_IoU"] >= .5) if pair else 0
        q = pair["refined_IoU_same_gt"] if label else 0.
        rows.append(dict(index=i, candidate_id=f"P{i:04d}", box=stages["rpn_all"]["boxes"][i],
            refined_box=raw["boxes"][i], score=raw["scores"][i], target=q if method == "quality_ce" else float(label),
            original_label=label, assigned_gt=pair["assigned_gt"] if pair and label else None,
            original_iou=pair["proposal_IoU"] if pair else 0., origin="rpn", objectness=None,
            status="final_saved" if i in final else "nms_survivor_count_capped" if i in kept else "roi_nms_rejected",
            suppressor_index=parents.get(i)))
    return rows


def _pair_row(pair, record, trace_key, kind, weight):
    row = dict(kind=kind, trace_key=trace_key, method=record.get("method"), source_id=record["source_id"],
        sample_id=record["sample_id"], video_id=record["video_id"], frame=record["centre_frame"],
        component_uid=record["component_uid"], gt_index=pair["gt_index"], case_id=record["case_id"],
        representative=record.get("representative", False), repeat=record.get("repeat"), weight=weight,
        reversal=pair["reversal"], ap75_crossing=pair["ap75_crossing"], iou_gap=pair["iou_gap"],
        score_gap=pair["score_gap"], target_order=pair["target_order"], has_good_and_loose=pair["has_good_and_loose"],
        comparable_candidates=pair["comparable_candidates"], target_is_actual=kind == "training")
    for label in ("better", "worse"):
        item = pair[label]
        for field in ("candidate_id", "index", "score", "target", "original_label", "assigned_gt", "original_iou", "refined_iou", "status"):
            row[label+"_"+field] = item[field]
        row[label+"_logit_derivative"] = item["score"]-item["target"]
    return row


def _training_tables(records, settings):
    groups, pairs, trace_index, exposure = defaultdict(list), [], {}, []
    for record, relative in records:
        key = record["trace_id"]; trace_index[key] = dict(path=relative, kind="training", method=record["method"])
        if record["repeat"] != 1: continue  # Repetitions are not independent images.
        for row in record["roi_rows"]:
            groups[(record["method"], record["source_id"], row["origin"])].append((record, row))
        for pair in find_pairs(training_candidates(record), record["gt_boxes"], settings):
            pairs.append(_pair_row(pair, record, key, "training", 1.))
        candidates = training_candidates(record)
        for g, gt in enumerate(record["gt_boxes"]):
            positives = [r for r in candidates if r["original_label"] > 0 and r["assigned_gt"] == g]
            qualities = [iou(r["refined_box"],gt) for r in positives]
            exposure.append(dict(method=record["method"],source_id=record["source_id"],sample_id=record["sample_id"],
                gt_index=g,selected_RPN_foregrounds=len(positives),
                hard_foreground_pair_available=any(q>=settings["good_iou"] for q in qualities)
                    and any(settings["candidate_iou"]<=q<settings["good_iou"] for q in qualities)
                    and max(qualities,default=0)-min(qualities,default=0)>=settings["iou_gap"]))
    summary = []
    for (method, source, origin), values in sorted(groups.items()):
        selected = [(r, v) for r, v in values if v["classification_loss_used"]]
        original_flags = [(r, v) for r, v in values if multi_geometry(v["box"], r["gt_boxes"], settings)["multi"]]
        strict = [(r, v) for r, v in values if multi_geometry(v["box"], r["gt_boxes"], settings)["broad_multi"]]
        strict_selected = [(r, v) for r, v in strict if v["classification_loss_used"]]
        flagged_selected = [(r, v) for r, v in original_flags if v["classification_loss_used"]]
        positive = [v for _, v in flagged_selected if v["label"] > 0]
        refined_strict = [v for r, v in selected if multi_geometry(v["refined_box"], r["gt_boxes"], settings)["broad_multi"]]
        summary.append(dict(method=method, source_id=source, origin=origin,
            unique_images=len({r["sample_id"] for r, _ in values}), pool=len(values), selected=len(selected),
            selected_pct=_pct(len(selected), len(values)), original_multi=len(original_flags),
            original_multi_selected=len(flagged_selected), original_multi_foreground=len(positive),
            original_multi_background=sum(v["label"] == 0 for _, v in flagged_selected),
            original_multi_foreground_mean_target=_mean([v["loss_target"] for v in positive]),
            original_multi_foreground_mean_score=_mean([v["foreground_score"] for v in positive]),
            broad_multi_original=len(strict), broad_multi_original_selected=len(strict_selected),
            broad_multi_refined_selected=len(refined_strict),
            broad_multi_refined_foreground=sum(v["label"] > 0 for v in refined_strict),
            broad_multi_refined_mean_target=_mean([v["loss_target"] for v in refined_strict])))
    exposure_summary = []
    for method,source in sorted({(r["method"],r["source_id"]) for r in exposure}):
        rows = [r for r in exposure if r["method"]==method and r["source_id"]==source]
        exposure_summary.append(dict(method=method,source_id=source,GT=len(rows),
            GT_with_two_RPN_foregrounds=sum(r["selected_RPN_foregrounds"]>=2 for r in rows),
            GT_with_hard_foreground_pair=sum(r["hard_foreground_pair_available"] for r in rows),
            hard_foreground_pair_GT_pct=_pct(sum(r["hard_foreground_pair_available"] for r in rows),len(rows))))
    return summary, pairs, trace_index, exposure_summary


def _pair_summary(rows, kind):
    groups = defaultdict(list)
    for row in rows:
        if kind == "validation" and not row["representative"]: continue
        groups[(row["method"], row["source_id"])].append(row)
    results = []
    for (method, source), values in sorted(groups.items()):
        total = sum(v["weight"] for v in values)
        rev = [v for v in values if v["reversal"]]
        crossing = [v for v in values if v["ap75_crossing"]]
        rw = sum(v["weight"] for v in rev)
        results.append(dict(kind=kind, method=method, source_id=source,
            unique_images=len({v["sample_id"] for v in values}), comparable_GT=len(values),
            weighted_comparable_GT=total, ranking_reversal_pct=_pct(rw, total),
            good_and_loose_competitor_GT=sum(v["has_good_and_loose"] for v in values),
            ap75_crossing_GT=len(crossing), ap75_crossing_pct=_pct(sum(v["weight"] for v in crossing), total),
            reversal_target_correct_pct=_pct(sum(v["weight"] for v in rev if v["target_order"] == "correct"), rw),
            reversal_target_equal_pct=_pct(sum(v["weight"] for v in rev if v["target_order"] == "equal"), rw),
            reversal_target_inverted_pct=_pct(sum(v["weight"] for v in rev if v["target_order"] == "inverted"), rw),
            reversal_better_background_pct=_pct(sum(v["weight"] for v in rev if v["better_original_label"] == 0), rw)))
    return results


def run(run_directory, *, sampler_directory=None, settings=None):
    """Build section-18 tables from completed, checksum-consistent saved results."""
    root = Path(run_directory).resolve(); settings = DEFAULTS | (settings or {})
    if set(settings) != set(DEFAULTS) or not 0 < settings["candidate_iou"] < settings["good_iou"] <= 1:
        raise ValueError("Invalid ranking settings")
    if not 0 < settings["iou_gap"] < 1 or not 0 < settings["multi_coverage"] <= settings["broad_coverage"] <= 1 or not 0 <= settings["display_confidence"] <= 1:
        raise ValueError("Invalid geometry/confidence thresholds")
    inputs = {}
    def read(path):
        data = path.read_bytes(); inputs[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    def table(path):
        data = path.read_bytes(); inputs[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    config = read(root / "run_config.json")
    selected = read(root / "models/quality_ce/selected_checkpoint.json")
    epoch, run_id = selected["epoch"], selected["run_id"]
    if _digest(config) != run_id: raise ValueError("Run configuration fingerprint differs")
    audit_root = root / "pipeline_audit" / f"epoch_{epoch:04d}"
    status = read(audit_root / "status.json")
    if not status["complete"] or status["run_id"] != run_id: raise ValueError("Complete the matching validation audit first")
    if sampler_directory is None:
        sampler_directory = _inside(root, read(root / "training_sampler_audit/LATEST.json")["directory"])
    sampler = Path(sampler_directory).resolve()
    if not sampler.is_relative_to(root / "training_sampler_audit"): raise ValueError("Foreign sampler directory")
    identity = read(sampler / "identity.json"); sampler_status = read(sampler / "status.json")
    if identity["run_id"] != run_id or identity["epoch"] != epoch or not sampler_status["complete"]:
        raise ValueError("Need the completed sampler probe for this selected epoch")
    expected_weights = dict(reference=config["parent_checkpoint_sha256"], quality_ce=selected["weights_sha256"])
    if identity["weights"] != expected_weights: raise ValueError("Sampler checkpoint mismatch")
    committed = []
    for path in sorted((sampler / "batches").glob("*.json")):
        committed.extend(read(path)["trace_ids"])
    training = []
    for tid in sorted(set(committed)):
        path = sampler / "traces" / (tid + ".json"); record = read(path)
        if record["audit_id"] != _digest(identity) or record["split"] != "train" or not record["actual_sampler_indices_verified"]:
            raise ValueError("Unverified/foreign training trace")
        training.append((record, path.relative_to(root).as_posix()))
    train_summary, train_pairs, trace_index, exposure_summary = _training_tables(training, settings)
    selection_design = read(sampler / "selection_design.json") if (sampler / "selection_design.json").is_file() else dict(
        design="small deliberately varied illustrative sample; no population prevalence claim")
    selection_design["unique_images"] = len(identity["frames"])
    for record, _ in training:
        image_path = sampler / record["image_path"]
        inputs[image_path.relative_to(root).as_posix()] = _hash(image_path)
    validation_pairs, suppressions, opportunities, image_index = [], [], [], {}
    if (root / "inputs/audit_frames.csv").is_file():
        image_index.update({r["sample_id"]:r["image_path"] for r in table(root / "inputs/audit_frames.csv")})
    for method in ("reference", "quality_ce"):
        directories = sorted(p.parent for p in (audit_root / method).glob("*/identity.json"))
        if len(directories) != 1: raise ValueError("Ambiguous validation audit directory")
        directory = directories[0]; vid = read(directory / "identity.json"); vstatus = read(directory / "status.json")
        if not vstatus["complete"] or vid["run_id"] != run_id or vid["checkpoint_sha256"] != expected_weights[method]:
            raise ValueError("Validation checkpoint mismatch")
        if (directory / "selected_frames.csv").is_file():
            for row in table(directory / "selected_frames.csv"):
                image_index[row["sample_id"]] = row["image_path"]
        for frame in vid["frames"]:
            path = directory / "frames" / (frame["sample_id"]+".json"); record = read(path)
            if record["split"] != "val" or record["report_id"] != vstatus["report_id"] or not record["native_output_parity_verified"]:
                raise ValueError("Unverified/non-validation trace")
            record["method"] = method
            key = method+"__"+record["sample_id"]
            trace_index[key] = dict(path=path.relative_to(root).as_posix(), kind="validation", method=method)
            candidates = inference_candidates(record, method)
            weight = float(record["population_weight"]) if record["representative"] else 0.
            for pair in find_pairs(candidates, record["gt_boxes"], settings):
                validation_pairs.append(_pair_row(pair, record, key, "validation", weight))
            for event in record["suppression_events"]:
                if event["suppressed_gt_IoU"] < settings["good_iou"] or event["suppressor_same_gt_IoU"] >= settings["good_iou"]: continue
                suppressions.append(dict(trace_key=key, method=method, source_id=record["source_id"],
                    video_id=record["video_id"], frame=record["centre_frame"], sample_id=record["sample_id"],
                    representative=record["representative"], weight=weight, **event))
            for g in record["gt_diagnostics"]:
                opportunities.append(dict(method=method, source_id=record["source_id"], representative=record["representative"],
                    weight=weight, sample_id=record["sample_id"], gt_index=g["gt_index"],
                    good_before=g["roi_before_nms_best_IoU"] >= settings["good_iou"],
                    good_after=g["roi_after_nms_uncapped_best_IoU"] >= settings["good_iou"]))
    opportunity_summary = []
    for method in ("reference", "quality_ce"):
        for source in sorted({r["source_id"] for r in opportunities}):
            rows = [r for r in opportunities if r["representative"] and r["method"] == method and r["source_id"] == source]
            total = sum(r["weight"] for r in rows)
            lost = sum(r["weight"] for r in rows if r["good_before"] and not r["good_after"])
            opportunity_summary.append(dict(method=method, source_id=source, representative_GT=len(rows),
                nms_loses_all_AP75_boxes_pct_of_all_GT=_pct(lost, total),
                nms_loses_all_AP75_boxes_pct_of_precovered=_pct(lost, sum(r["weight"] for r in rows if r["good_before"]))))
    history = table(root / "models/quality_ce/history.csv")
    history_summary = []
    for row in history:
        n = float(row["positive_rois"])
        history_summary.append(dict(epoch=int(row["epoch"]), sampled_positive_rois=int(n),
            below_050_pct=_pct(float(row["quality_bin_0_025"])+float(row["quality_bin_025_050"]), n),
            iou_050_075_pct=_pct(float(row["quality_bin_050_075"]), n),
            iou_075_100_pct=_pct(float(row["quality_bin_075_100"]), n),
            mean_positive_quality=float(row["mean_positive_quality"]), mean_positive_score=float(row["mean_positive_score"])))
    full_ap = table(root / f"reports/full_validation/epoch_{epoch:04d}/comparison.csv")
    stage = table(audit_root / "stage_summary.csv")
    stage = [{k: float(v) if k.endswith("_pct") and v else v for k, v in r.items()} for r in stage
             if r["cohort"] == "representative" and r["stage"] in
             {"rpn_all", "roi_decoded_all", "roi_before_nms", "roi_after_nms_uncapped", "final_native_floor", "final_conf_0.50"}]
    pairs = train_pairs+validation_pairs
    pairs.sort(key=lambda r: (not r["ap75_crossing"], not r["reversal"], r["kind"], r["method"], r["better_score"], r["trace_key"], r["gt_index"]))
    for i, pair in enumerate(pairs): pair["pair_id"] = f"R{i+1:05d}"
    report_identity = dict(schema=1, run_id=run_id, epoch=epoch, settings=settings,
        code_sha256=_hash(__file__), inputs=inputs,
        definitions="train: repeat1/RPN-origin only for pairs; validation: weighted representative summaries; stress kept separate; targets hypothetical on val")
    directory = root / "ranking_investigation" / _digest(report_identity)[:16]
    result = dict(identity=report_identity, trace_index=trace_index, image_index=image_index, sampler_directory=sampler.relative_to(root).as_posix(),
        training_summary=train_summary, training_pairs=_pair_summary(train_pairs, "training"),
        training_selection=selection_design, training_exposure=exposure_summary,
        validation_pairs=_pair_summary(validation_pairs, "validation"), pairs=pairs, suppression_pairs=suppressions,
        validation_opportunity=opportunity_summary, historical_quality=history_summary,
        full_validation_AP=full_ap, validation_stages=stage)
    _json(directory / "report.json", result)
    for name, rows in result.items():
        if isinstance(rows, list): _csv(directory / (name+".csv"), rows)
    _json(root / "ranking_investigation/LATEST.json", dict(directory=directory.relative_to(root).as_posix()))
    return load(directory)


def load(directory):
    directory = Path(directory).resolve()
    return _read(directory / "report.json") | dict(directory=directory, root=directory.parents[1])


def load_latest(run_directory):
    root = Path(run_directory).resolve()
    return load(_inside(root, _read(root / "ranking_investigation/LATEST.json")["directory"]))


def prepare_training_probe(context, *, frames_per_source=32, seed=42):
    """Uniform frame sample within each source, without replacement; fresh probe only."""
    from . import training_sampler_audit as sampler
    if type(frames_per_source) is not int or frames_per_source<1: raise ValueError("Positive frame budget required")
    sample_ids=[]
    for source,group in context["train"].groupby("source_id",sort=True):
        if len(group)<frames_per_source: raise ValueError("Source has fewer frames than the requested budget")
        sample_ids.extend(sorted(group.sample_id,key=lambda x:hashlib.sha256((f"{seed}|uniform_train_ranking|"+x).encode()).hexdigest())[:frames_per_source])
    settings=dict(seed=seed,frames_per_source=frames_per_source,repeats=1,probe_epoch=19,flip_probability=.5,
                  multi_gt_coverage=.5,verify_native_parity=True)
    plan=sampler.prepare(context,settings=settings,methods=["reference","quality_ce"],epoch="best",sample_ids=sample_ids)
    _json(plan["directory"] / "selection_design.json",dict(
        design="equal-source uniform-frame sample without replacement via SHA256 ranking",seed=seed,
        per_source=frames_per_source,sample_ids=sample_ids))
    return plan


def read_pair(report, pair_id):
    rows = [r for r in report["pairs"] if r["pair_id"] == pair_id]
    if len(rows) != 1: raise ValueError("Unknown pair ID")
    row = rows[0]; trace = report["trace_index"][row["trace_key"]]
    path = _inside(report["root"], trace["path"])
    if _hash(path) != report["identity"]["inputs"][trace["path"]]: raise ValueError("Source trace changed; rebuild report")
    record = _read(path); record["method"] = trace["method"]
    return row, record


def pipeline_rows(report, pair_id, *, confidence=None):
    """Scalar breadcrumb table for the same two proposal IDs, never re-run NMS."""
    pair, record = read_pair(report, pair_id)
    confidence = report["identity"]["settings"]["display_confidence"] if confidence is None else confidence
    if not 0 <= confidence <= 1: raise ValueError("Confidence must be in [0,1]")
    rows = []
    for name in ("better", "worse"):
        training = pair["kind"] == "training"
        item = dict(candidate=name, ID=pair[name+"_candidate_id"],
            original_proposal_IoU=pair[name+"_original_iou"], refined_IoU=pair[name+"_refined_iou"],
            classification_score=pair[name+"_score"], original_label=pair[name+"_original_label"],
            assigned_GT=pair[name+"_assigned_gt"], target=pair[name+"_target"],
            target_meaning="actual sampled training target" if training else "hypothetical rule; not a training observation",
            logit_derivative=pair[name+"_logit_derivative"],
            status=pair[name+"_status"], selected_for_loss=True if training else None,
            visible_at_display_threshold=None if training else pair[name+"_status"] == "final_saved" and pair[name+"_score"] >= confidence)
        rows.append(item)
    return rows


def evaluate_ap50_75(report, *, project=None):
    """COCO 101-point AP over six IoUs, full saved val set; no inference.

    Also recompute standard AP50/AP75/mAP50-95 and require agreement with the
    existing report. Retains empty frames, 100 detections/image and all scores.
    """
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from .comparison import coco_annotations
    root = report["root"]; epoch = report["identity"]["epoch"]
    pointer = root / f"reports/full_validation/epoch_{epoch:04d}/prediction_files.json"
    paths = _read(pointer); inputs = {pointer.relative_to(root).as_posix(): _hash(pointer)}
    code_paths = [Path(sys.modules[COCOeval.__module__].__file__), Path(sys.modules[coco_annotations.__module__].__file__)]
    import importlib.metadata
    code_identity = dict(helper=_hash(__file__), coco_and_adapter={str(p): _hash(p) for p in code_paths},
                         numpy=importlib.metadata.version("numpy"), pycocotools=importlib.metadata.version("pycocotools"))
    for method in ("reference", "quality_ce"):
        inputs[paths[method]] = _hash(_inside(root, paths[method]))
    metric_identity = dict(run_id=report["identity"]["run_id"], epoch=epoch, code=code_identity, inputs=inputs,
        definition="COCO101-point; IoUs .50:.05:.75; all areas; maxDets100; equal-source macro; full frozen validation")
    saved = report["directory"] / "ap50_75" / _digest(metric_identity)[:16]
    if (saved / "results.json").is_file(): return _read(saved / "results.json")["rows"]
    config = _read(root / "run_config.json")
    weights = dict(reference=config["parent_checkpoint_sha256"],
                   quality_ce=_read(root / "models/quality_ce/selected_checkpoint.json")["weights_sha256"])
    metric_keys = ("AP50_75","AP50","AP55","AP60","AP65","AP70","AP75","AP50_95")
    output = []
    for method in ("reference", "quality_ce"):
        path = _inside(root, paths[method]); inputs[paths[method]] = _hash(path)
        payload = _read(path); records = payload["records"]
        cache_identity = payload["identity"]
        if (cache_identity["run_id"] != report["identity"]["run_id"] or cache_identity["scope"] != "full_validation"
            or cache_identity["weights_sha256"] != weights[method] or cache_identity["rows_sha256"] != config["subset_sha256"]["val"]):
            raise ValueError("Foreign prediction cache")
        if len({r["sample_id"] for r in records}) != len(records): raise ValueError("Duplicate validation image")
        expected = {r["source"]: r for r in report["full_validation_AP"] if r["method"] == method}
        per_source = []
        for source in sorted({r["source_id"] for r in records}):
            group = [r for r in records if r["source_id"] == source]
            if len(group) != int(expected[source]["frames"]) or sum(len(r["gt_boxes"]) for r in group) != int(expected[source]["GT"]):
                raise ValueError("Incomplete full-validation prediction cache")
            part = saved / f"{method}__{source}.json"
            if part.is_file():
                row = _read(part); per_source.append(row); output.append(row); continue
            print(f"COCO AP50:75 from saved predictions: {method}, {source}, {len(group):,} frames", flush=True)
            predictions = [dict(image_id=i, category_id=0, bbox=[b[0], b[1], b[2]-b[0], b[3]-b[1]], score=float(s))
                for i, r in enumerate(group, 1) for b, s in zip(r["pred_boxes"], r["scores"], strict=True)]
            with redirect_stdout(StringIO()):
                gt = COCO(); gt.dataset = coco_annotations(group); gt.createIndex()
                if predictions: pred = gt.loadRes(predictions)
                else:
                    pred = COCO(); pred.dataset = gt.dataset | dict(annotations=[]); pred.createIndex()
                evaluator = COCOeval(gt, pred, "bbox"); evaluator.evaluate(); evaluator.accumulate()
            precision = evaluator.eval["precision"][:, :, :, 0, -1]
            ap = lambda v: float(v[v >= 0].mean()*100) if np.any(v >= 0) else None
            thresholds = evaluator.params.iouThrs
            values = dict(AP50_75=ap(precision[thresholds <= .7500001]), AP50=ap(precision[np.isclose(thresholds,.5)]),
                          AP75=ap(precision[np.isclose(thresholds,.75)]), AP50_95=ap(precision))
            values.update({f"AP{t}":ap(precision[np.isclose(thresholds,t/100)]) for t in (55,60,65,70)})
            for key in ("AP50", "AP75", "AP50_95"):
                if abs(values[key]-float(expected[source][key])) > 1e-6: raise ValueError("Existing COCO metric does not reproduce: "+key)
            row = dict(method=method, source=source, frames=len(group), GT=sum(len(r["gt_boxes"]) for r in group), **values)
            _json(part,row)
            per_source.append(row); output.append(row)
        output.append(dict(method=method, source="source_macro", frames=sum(r["frames"] for r in per_source),
            GT=sum(r["GT"] for r in per_source), **{k: _mean([r[k] for r in per_source]) for k in metric_keys}))
    baseline = {r["source"]:r["AP50_75"] for r in output if r["method"] == "reference"}
    for row in output: row["delta_AP50_75_pp"] = row["AP50_75"]-baseline[row["source"]]
    _json(saved / "results.json", dict(identity=metric_identity, rows=output))
    _csv(saved / "results.csv", output)
    _json(report["directory"] / "AP50_75_LATEST.json", dict(directory=saved.relative_to(report["directory"]).as_posix()))
    return output


def load_ap50_75(report):
    path = _inside(report["directory"], _read(report["directory"] / "AP50_75_LATEST.json")["directory"])
    saved = _read(path / "results.json")
    for relative, fingerprint in saved["identity"]["inputs"].items():
        if _hash(_inside(report["root"], relative)) != fingerprint: raise ValueError("AP input changed; recompute")
    return saved["rows"]


def _pixels(report, record, kind, frames=None):
    from PIL import Image
    if kind == "training":
        path = _inside(report["root"], report["sampler_directory"]+"/"+record["image_path"])
        relative = path.relative_to(report["root"]).as_posix()
        expected = report["identity"]["inputs"][relative]
    else:
        path = Path(report["image_index"][record["sample_id"]])
        if frames is not None:
            matches = frames.loc[frames.sample_id.eq(record["sample_id"])]
            if len(matches) != 1: raise ValueError("Image not in the frozen frame pool")
            path = Path(matches.iloc[0].image_path)
        expected = record["image_sha256"]
    if _hash(path) != expected: raise ValueError("Source image changed")
    with Image.open(path) as original: pixels = original.convert("RGB")
    if kind == "validation": pixels = pixels.resize((record["width"], record["height"]), Image.Resampling.BILINEAR)
    return pixels


def export_pair(report, pair_id, *, frames=None, confidence=None):
    """Export a six-panel, stable-ID pipeline figure plus exact tabular breadcrumbs."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    pair, record = read_pair(report, pair_id); settings = report["identity"]["settings"]
    confidence = settings["display_confidence"] if confidence is None else confidence
    breadcrumbs = pipeline_rows(report, pair_id, confidence=confidence)
    candidates = (training_candidates(record) if pair["kind"] == "training" else inference_candidates(record, pair["method"]))
    by_index = {r["index"]: r for r in candidates}
    chosen = [by_index[pair[name+"_index"]] for name in ("better", "worse")]
    pixels = _pixels(report, record, pair["kind"], frames)
    fig, axes = plt.subplots(2, 3, figsize=(15, 11.5))
    colors = ("#009e73", "#d55e00")
    def draw(ax, box, color, text, lw=2):
        x1,y1,x2,y2 = box
        ax.add_patch(Rectangle((x1,y1), x2-x1,y2-y1,fill=False,edgecolor=color,linewidth=lw))
        ax.text(max(0,x1),max(8,y1+9),text,fontsize=7,color="white",
                bbox=dict(facecolor=color,alpha=.85,pad=1,edgecolor="none"))
    for ax in axes.flat:
        ax.imshow(pixels); ax.axis("off"); ax.set_xlim(0,pixels.width); ax.set_ylim(pixels.height,0)
        for g,b in enumerate(record["gt_boxes"]):
            draw(ax,b,"#b39b00",f"GT{g}",lw=1)
    axes[0,0].set_title(f"1. Ground truth | target GT{pair['gt_index']}",fontsize=10)
    for c, color, name in zip(chosen, colors, ("better", "worse"), strict=True):
        draw(axes[0,1],c["box"],color,c["candidate_id"]+" original")
        draw(axes[0,2],c["refined_box"],color,f"{c['candidate_id']} p={c['score']:.3f}")
    axes[0,1].set_title("2. Original RPN proposals\nSame IDs remain aligned through refinement",fontsize=10)
    axes[0,2].set_title("3. Refined boxes + classification scores\nGreen = better IoU; orange = highest score",fontsize=10)
    if pair["kind"] == "training":
        for c, color, ax in zip(chosen,colors,axes[1,:2],strict=True):
            draw(ax,c["refined_box"],color,c["candidate_id"])
            ax.set_title(f"Actual sampled target q={c['target']:.3f}\nscore p={c['score']:.3f}; p-q={c['score']-c['target']:+.3f}",fontsize=10)
        axes[1,2].text(.5,.5,"Both were selected for classification.\nTraining has no final RoI NMS.\n\np-q is a local logit derivative,\nnot a measured parameter update.",ha="center",va="center",transform=axes[1,2].transAxes,
            fontsize=10,bbox=dict(facecolor="white",alpha=.85,pad=8))
        axes[1,2].set_title("6. Training interpretation",fontsize=10)
    else:
        for c, color in zip(chosen,colors,strict=True):
            draw(axes[1,0],c["refined_box"],color,c["candidate_id"]+" eligible")
            if c["status"] != "roi_nms_rejected": draw(axes[1,1],c["refined_box"],color,c["candidate_id"]+" survived")
            if c["status"] == "final_saved" and c["score"] >= confidence:
                draw(axes[1,2],c["refined_box"],color,c["candidate_id"]+" visible")
        # The actual suppressor may be a third candidate, rather than the top-score comparison box.
        parent = chosen[0].get("suppressor_index")
        if parent is not None:
            p = by_index[parent]
            draw(axes[1,1],p["refined_box"],"#9c27b0",f"ACTUAL suppressor {p['candidate_id']} p={p['score']:.3f}")
        axes[1,0].set_title("4. Both eligible immediately before RoI NMS",fontsize=10)
        axes[1,1].set_title("5. Actual native NMS survival\nPurple = actual suppressor of green, if rejected",fontsize=10)
        axes[1,2].set_title(f"6. Saved final boxes at display confidence {confidence:.2f}\nOnly these pair members shown",fontsize=10)
    fig.suptitle(f"{pair_id} | {pair['kind']} | {pair['method']} | source frame {pair['frame']}\n{pair['video_id']}",fontsize=11,y=.99)
    label = "ACTUAL training targets" if pair["kind"] == "training" else "Targets in the table are HYPOTHETICAL training rules on validation candidates"
    fig.text(.5,.02,f"Better IoU={pair['better_refined_iou']:.3f}, score={pair['better_score']:.3f}; "
             f"worse IoU={pair['worse_refined_iou']:.3f}, score={pair['worse_score']:.3f}.\n{label}. "
             "Yellow = GT. Candidate overlays are restricted to this pair and its actual suppressor.",ha="center",fontsize=8)
    fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.075,wspace=.10,hspace=.28)
    directory = report["directory"] / "exports" / pair_id; directory.mkdir(parents=True,exist_ok=True)
    paths = {suffix: directory / (f"pipeline_conf{confidence:.2f}."+suffix) for suffix in ("png","svg")}
    for suffix,path in paths.items(): fig.savefig(path,dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    _csv(directory / "pipeline_breadcrumbs.csv",breadcrumbs)
    _json(directory / "pair_and_candidates.json",dict(pair=pair,candidates=chosen,breadcrumbs=breadcrumbs,
        trace=report["trace_index"][pair["trace_key"]],confidence=confidence))
    return paths


def make_browser(report, *, frames=None):
    import ipywidgets as W
    from IPython.display import display, clear_output, Image
    kind = W.Dropdown(options=["validation","training"],description="Trace:")
    method = W.Dropdown(options=["reference","quality_ce"],description="Model:")
    source = W.Dropdown(options=["all",*sorted({r["source_id"] for r in report["pairs"]})],description="Source:")
    crossing = W.Checkbox(value=True,description="AP75-crossing reversals only",indent=False)
    case = W.Combobox(description="Pair ID:",ensure_option=False,layout=W.Layout(width="350px"))
    confidence = W.FloatSlider(value=report["identity"]["settings"]["display_confidence"],min=0,max=1,step=.01,
                              description="Display >=",continuous_update=False)
    button = W.Button(description="Trace / export pair"); info = W.HTML(); output = W.Output()
    def refresh(change=None):
        rows = [r for r in report["pairs"] if r["kind"] == kind.value and r["method"] == method.value
                and (source.value == "all" or r["source_id"] == source.value) and (not crossing.value or r["ap75_crossing"])]
        case.options = [r["pair_id"] for r in rows]
        if case.value not in case.options: case.value = case.options[0] if rows else ""
        info.value = f"{len(rows)} pairs match. The dropdown suggests IDs; any saved pair ID can be typed. Training = actual target; validation = hypothetical target."
    def show(button):
        with output:
            clear_output(wait=True)
            if not case.value: print("No matching pair; disable the AP75 filter or change model/source."); return
            paths = export_pair(report,case.value,frames=frames,confidence=confidence.value)
            import pandas as pd
            display(pd.DataFrame(pipeline_rows(report,case.value,confidence=confidence.value)))
            display(Image(filename=str(paths["png"]))); print("Saved PNG:",paths["png"]); print("Saved SVG:",paths["svg"])
    for control in (kind,method,source,crossing): control.observe(refresh,names="value")
    button.on_click(show); refresh()
    return W.VBox([W.HBox([kind,method,source]),crossing,W.HBox([case,confidence]),button,info,output])


def code_map():
    """Actual function locations/snippets, including the installed TorchVision version."""
    directory = Path(__file__).resolve().parent
    specs = [(directory/"mobilenet_boxquality.py","quality_ce_loss","Soft classification targets; q is detached"),
        (directory/"mobilenet_boxquality.py","ObservedRoIHeads.assigned_quality","q uses refined IoU only for originally foreground-labelled proposals"),
        (directory/"mobilenet_boxquality.py","ObservedRoIHeads.forward","Native sampling, shared RoI features, parallel classifier/regressor and losses"),
        (directory/"training_sampler_audit.py","_observe","Native returned proposal/sampler indices captured without changes"),
        (directory/"boxquality_ranking_audit.py","inference_candidates","Original proposal ID to actual pre/post-NMS state"),
        (directory/"boxquality_ranking_audit.py","find_pairs","Same-GT pairing and AP75-crossing definition")]
    for module, names in (("torchvision.models.detection.roi_heads",["RoIHeads.select_training_samples","RoIHeads.assign_targets_to_proposals","RoIHeads.postprocess_detections","fastrcnn_loss"]),
                          ("torchvision.models.detection.rpn",["RegionProposalNetwork.filter_proposals"]),
                          ("torchvision.models.detection.faster_rcnn",["FastRCNNPredictor.forward"])):
        if module in sys.modules:
            path = Path(sys.modules[module].__file__)
        else:
            import importlib.metadata
            try: path = Path(importlib.metadata.distribution("torchvision").locate_file(module.replace(".","/")+".py"))
            except importlib.metadata.PackageNotFoundError: continue
        if path.is_file(): specs.extend((path,name,"Installed TorchVision backend") for name in names)
    results = []
    for path,name,why in specs:
        source = path.read_text(encoding="utf-8"); lines = source.splitlines(); nodes = ast.parse(source).body
        node = None
        for part in name.split("."):
            node = next(n for n in nodes if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name == part)
            nodes = node.body
        results.append(dict(function=name,path=str(path),line=node.lineno,end_line=node.end_lineno,
            purpose=why,code="\n".join(lines[node.lineno-1:node.end_lineno])))
    return results
