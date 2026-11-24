"""Bounded paired audit of the completed native and promotion-ranking detectors.

Fresh eval traces, native training-sampler observations and offline NMS replays.
No optimizer, checkpoint selection, or modification of existing experiment code.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import gc
import json
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models.detection.roi_heads import fastrcnn_loss
from torchvision.ops import boxes as box_ops

from . import detector_benchmark as bench, detector_pipeline_audit as pipeline
from . import detector_stage_diagnostic as stage, detector_soft_nms as soft
from . import mobilenet_condition_comparison as conditions
from . import mobilenet_ranking_experiment as ranking, mobilenet_sampling_experiment as lean
from . import training_sampler_audit as sampler

METHODS = ("original_control", "ranking")
STAGES = ("rpn_all", "roi_decoded_all", "roi_before_nms", "roi_after_nms_uncapped",
          "final_native_floor", "final_conf_0.50")
QUOTAS = {"overlap": 16, "single": 8, "separated_multi": 8}
REVIEW_CASES = ("CHECK_chimpact_0", "NEW_chimpact_crowded_separated_1",
                "NEW_chimpact_substantial_box_overlap_1", "OV01", "OV02", "D3",
                "CHECK_panaf500_chimp_5", "NEW_panaf500_chimp_substantial_box_overlap_2")
OLD_RELATIVE = "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/mobilenet_pipeline_audit_v1/27b405b90e52c98d"
read, write, digest, file_hash = conditions.read, conditions.write_json, conditions.digest, conditions.file_hash


def _cohort(group):
    return {"substantial_box_overlap": "overlap", "single": "single",
            "two_separated": "separated_multi", "crowded_separated": "separated_multi"}.get(group, "other")


def _metadata(row):
    geo = conditions.geometry(row["gt_boxes"], row["width"], row["height"])
    return {k: v for k, v in geo.items() if not k.startswith("target_")} | {"cohort": _cohort(geo["group"])}


def choose_frames(rows, old_identity, case_ids, *, seed=42):
    """Prediction-blind matched TRAIN/VAL pairs; intentional overlap enrichment.

    Match within source/cohort/count/min-size/edge bins. Retain the declared
    quota where supported; never substitute unreported nonmatching conditions.
    This is a mechanism sample, not a prevalence or benchmark estimator.
    """
    table = rows.copy()
    meta = [_metadata(r) for r in table.to_dict("records")]
    for key in meta[0]: table[key] = [m[key] for m in meta]
    old_ids = {f["sample_id"] for f in old_identity["frames"]}
    key_cols = ["source_id", "cohort", "count_bin", "size_bin", "any_edge"]
    train = table.loc[table.split.eq("train")].copy()
    pools = {key: g for key, g in train.groupby(key_cols, sort=True)}
    used, times, component_counts, video_counts = set(), defaultdict(list), Counter(), Counter()

    def allowed(row):
        return row["sample_id"] not in used and all(abs(float(row["timestamp_seconds"])-t) >= .4-1e-6
            for t in times[row["video_id"]])

    def commit(row):
        used.add(row["sample_id"]); times[row["video_id"]].append(float(row["timestamp_seconds"]))
        component_counts[row["component_uid"]] += 1; video_counts[row["video_id"]] += 1

    chosen, inventory = [], []
    for source in conditions.SOURCES:
        for cohort, budget in QUOTAS.items():
            val = table.loc[table.split.eq("val") & table.source_id.eq(source) & table.cohort.eq(cohort)
                            & ~table.sample_id.isin(case_ids)].copy()
            # Prefer the independently selected representative pool for reuse;
            # geometry supplements follow if a condition lacks enough frames.
            representative = {f["sample_id"] for f in old_identity["frames"] if f["representative"]}
            val["reuse_priority"] = np.where(val.sample_id.isin(representative), 0,
                                             np.where(val.sample_id.isin(old_ids), 1, 2))
            candidates = val.to_dict("records")
            count = 0
            while count < budget:
                options = []
                for v in candidates:
                    if not allowed(v): continue
                    key = tuple(v[k] for k in key_cols)
                    if key not in pools: continue
                    options.append(v)
                options.sort(key=lambda v: (component_counts[v["component_uid"]], video_counts[v["video_id"]],
                    v["reuse_priority"], digest([seed, "validation", v["sample_id"]])))
                found = False
                for v in options:
                    key = tuple(v[k] for k in key_cols)
                    eligible = [t for t in pools[key].to_dict("records") if allowed(t)]
                    if not eligible: continue
                    t = min(eligible, key=lambda r: (component_counts[r["component_uid"]], video_counts[r["video_id"]],
                                                     digest([seed, "training", r["sample_id"]])))
                    pair_id = f"{source}_{cohort}_{count+1:02d}"
                    for item in (t, v):
                        commit(item)
                        chosen.append(item | dict(pair_id=pair_id, main=True, case_id=pair_id, is_focus=False))
                    count += 1; found = True; break
                if not found: break
            inventory.append(dict(source=source, cohort=cohort, requested_pairs=budget, selected_pairs=count))
    result = pd.DataFrame(chosen)
    if result.empty: raise ValueError("No matched audit frames")
    if any(i["selected_pairs"] != i["requested_pairs"] for i in inventory):
        raise ValueError("Requested matched audit support unavailable: "+str(inventory))
    return result, pd.DataFrame(inventory)


def prepare(project, *, device=None):
    project = Path(project).resolve(); run = project/conditions.DEFAULT_RUN
    identity = read(run/"identity.json")
    rows = bench.data.load_manifest(run/"inputs/rows.csv")
    if ranking.compat.pool_fingerprint(rows) != identity["pool_sha256"]:
        raise ValueError("Frozen development pool changed")
    old = project/OLD_RELATIVE; old_id = read(old/"identity.json")
    control = project/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt"
    candidate = run/"exports/epoch_0020_e1cdbbdace59/mobilenet_ranking.pt"
    paths = dict(original_control=control, ranking=candidate)
    hashes = {m: file_hash(p) for m, p in paths.items()}
    if hashes["original_control"] != conditions.CONTROL_SHA or old_id["checkpoint_sha256"] != hashes["original_control"]:
        raise ValueError("Historical control/checkpoint provenance changed")
    if hashes["ranking"] != read(candidate.with_name("metadata.json"))["checkpoint_sha256"]:
        raise ValueError("Ranking export changed")
    if old_id["config"] != identity["config"]:
        raise ValueError("Old control trace preprocessing/config differs")
    for key, path in [("helper_sha256", pipeline.__file__), ("stage_helper_sha256", stage.__file__),
                      ("benchmark_helper_sha256", bench.__file__)]:
        if old_id[key] != file_hash(path): raise ValueError("Old trace helper differs: "+key)
    ledger_path = project/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/image_index.json"
    if file_hash(ledger_path) != identity["image_ledger_sha256"]: raise ValueError("Image ledger changed")
    ledger = read(ledger_path)
    prior = conditions.open_report(project)
    cases = {c["case_id"]: c for c in read(prior["directory"]/"cases.json")}
    cases = {k: cases[k] for k in REVIEW_CASES}
    selected, inventory = choose_frames(rows, old_id, {c["sample_id"] for c in cases.values()})
    for name, case in cases.items():
        if case["sample_id"] in set(selected.sample_id): continue
        row = rows.loc[rows.sample_id.eq(case["sample_id"])].iloc[0].to_dict()
        selected = pd.concat([selected, pd.DataFrame([row | _metadata(row) | dict(
            main=False, pair_id="review_only", case_id=name, is_focus=True)])], ignore_index=True)
    train_components = set(rows.loc[rows.split.eq("train"), "component_uid"])
    if train_components & set(rows.loc[rows.split.eq("val"), "component_uid"]):
        raise ValueError("Recording component leakage")
    for row in selected.itertuples():
        if file_hash(row.image_path) != ledger[row.sample_id]: raise ValueError("Audit image changed")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bench.seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)
    protocol = dict(schema=1, code=file_hash(__file__),
        helpers={Path(p).stem: file_hash(p) for p in (pipeline.__file__, stage.__file__, ranking.__file__, sampler.__file__, soft.__file__)},
        checkpoints=hashes, config=identity["config"], ranking=identity["ranking"],
        pool=identity["pool_sha256"], ledger=identity["image_ledger_sha256"],
        device=device, environment=bench.runtime(), selected=selected[["sample_id", "pair_id", "main"]].to_dict("records"),
        training_probe=dict(repeats=2, physical_batch=2, flip=.5, seed=42, probe_epoch=19,
                            meaning="fresh selected-checkpoint observation, not historical exposure"),
        study="conditional matched mechanism sample, not a population benchmark; no optimizer")
    root = run/"reports/ranking_pipeline_audit"; directory = root/digest(protocol)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    write(directory/"identity.json", protocol)
    bench.data.save_manifest(selected, directory/"selected_frames.csv")
    inventory.to_csv(directory/"selection_inventory.csv", index=False)
    write(root/"LATEST.json", dict(directory=str(directory), identity=digest(protocol)))
    return dict(project=project, run=run, directory=directory, protocol=protocol, rows=rows, selected=selected,
                inventory=inventory, cases=cases, paths=paths, old=old, old_id=old_id, ledger=ledger,
                config=identity["config"], ranking=identity["ranking"], device=device)


def _adapter(context, method):
    saved = torch.load(context["paths"][method], map_location="cpu", weights_only=False)
    if saved["epoch"] != 20 or saved["config"] != context["config"]:
        raise ValueError("Expected original selected epoch-20 recipe")
    if method == "ranking" and lean.state_hash(saved["model"]) != saved["weights_sha256"]:
        raise ValueError("Ranking tensor hash mismatch")
    adapter = bench.Adapter("fasterrcnn_mobile", context["config"], pretrained=False, device=context["device"])
    adapter.model.load_state_dict(saved["model"], strict=True); adapter.model.eval()
    return adapter


def _trace_path(context, method, sid):
    return context["directory"]/"eval_traces"/method/(sid+".json")


def eval_traces(context, *, max_new_frames=None):
    new = reused = 0
    old_frames = {f["sample_id"]: f for f in context["old_id"]["frames"]}
    for method in METHODS:
        adapter = None
        try:
            for index, row in enumerate(context["selected"].to_dict("records")):
                path = _trace_path(context, method, row["sample_id"])
                if path.exists(): continue
                if max_new_frames is not None and new >= max_new_frames: return
                origin = None
                if method == "original_control" and row["sample_id"] in old_frames:
                    oldpath = context["old"]/"frames"/(row["sample_id"]+".json")
                    oldrow = old_frames[row["sample_id"]]
                    for key in ("source_id", "video_id", "centre_frame", "component_uid", "split", "gt_boxes", "width", "height"):
                        if oldrow[key] != row[key]: raise ValueError("Old trace GT/metadata mismatch: "+key)
                    if oldrow["image_sha256"] != context["ledger"][row["sample_id"]]: raise ValueError("Old JPEG differs")
                    record = read(oldpath)
                    if not record["native_output_parity_verified"] or not record["rpn_output_parity_verified"]:
                        raise ValueError("Old trace parity unverified")
                    origin = dict(path=str(oldpath), sha256=file_hash(oldpath), report=record["report_id"])
                    reused += 1
                else:
                    if adapter is None: adapter = _adapter(context, method)
                    adapter.model.eval()
                    image = bench.Frames(pd.DataFrame([row]), context["config"]["resolution"])[0][0]
                    native_row = row | {k: False for k in pipeline.CATEGORIES} | dict(
                        representative=False, geometry_stress=False, review_stress=not row["main"], population_weight=0.)
                    record = pipeline.trace_frame(adapter, image, native_row, pipeline.DEFAULTS)
                    new += 1
                record["paired_audit"] = dict(identity=digest(context["protocol"]), method=method,
                    checkpoint=context["protocol"]["checkpoints"][method], image=context["ledger"][row["sample_id"]],
                    reused_from=origin)
                write(path, record)
                if index % 16 == 0: print(f"Eval {method}: {index+1}/{len(context['selected'])}; new {new}, reused {reused}", flush=True)
        finally:
            del adapter; gc.collect()
            if context["device"].startswith("cuda"): torch.cuda.empty_cache()
    print(f"Eval traces complete: {new} new forwards, {reused} original-control traces reused", flush=True)


def select_loss_pairs(candidates, gt_count, nms_threshold, settings):
    """Exact deterministic ranking pair selection on observed native samples."""
    valid = [c for c in candidates if c["label"] > 0 and c["origin"] == "rpn"
             and c["refined_best_gt"] == c["assigned_gt"] and c["quality"] >= settings["min_quality"]]
    pairs = []
    for g in range(gt_count):
        options = [c for c in valid if c["assigned_gt"] == g]
        if not options: continue
        best = max(options, key=lambda c: (c["quality"], -c["position"]))
        if best["quality"] < settings["good_quality"]: continue
        loose = [c for c in options if best["quality"]-c["quality"] >= settings["min_quality_gap"]
                 and conditions.iou_matrix([best["refined_box"]], [c["refined_box"]])[0, 0] > nms_threshold]
        if not loose: continue
        loser = max(loose, key=lambda c: (c["margin"], -c["position"]))
        difference = best["margin"]-loser["margin"]
        pairs.append(dict(gt_index=g, better_position=best["position"], loose_position=loser["position"],
            better_quality=best["quality"], loose_quality=loser["quality"], better_score=best["score"],
            loose_score=loser["score"], margin_difference=difference,
            correct_order=difference > 0, margin_satisfied=difference >= settings["margin"],
            penalty=max(settings["margin"]-difference, 0.)))
    return pairs


def _probe_batch(adapter, images, boxes, *, seed, settings):
    """Observe actual RPN-origin indices and native RoI sampling; restore all state."""
    model = adapter.model
    targets = [dict(boxes=b.to(adapter.device), labels=torch.ones(len(b), dtype=torch.long, device=adapter.device)) for b in boxes]
    with sampler._preserved(model) as state, torch.no_grad():
        model.train(); bench.seed_all(seed)
        reference = {k: v.detach().clone() for k, v in model(list(images.to(adapter.device)), targets).items()}
        model.load_state_dict(state); bench.seed_all(seed)
        with sampler._observe(model) as capture:
            losses = model(list(images.to(adapter.device)), targets)
        for key in losses: torch.testing.assert_close(losses[key], reference[key], rtol=1e-5, atol=1e-6)
        proposals, matched, labels, regression_targets = capture["selected"]
        ce, reg = fastrcnn_loss(capture["logits"], capture["regression"], labels, regression_targets)
        torch.testing.assert_close(ce, losses["loss_classifier"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reg, losses["loss_box_reg"], rtol=1e-5, atol=1e-6)
        refined = model.roi_heads.box_coder.decode(capture["regression"], proposals).reshape(-1, 2, 4)[:, 1]
        logits = capture["logits"]; margin = logits[:, 1]-logits[:, 0]; probability = logits.softmax(-1)[:, 1]
        records, offset, raw_values, eligible_total, violating_total = [], 0, [], 0, 0
        for i, selected in enumerate(proposals):
            n = len(selected); gt = capture["gt_boxes"][i]
            rpn_count = len(capture["rpn_output"][0][i])
            pool = capture["roi_pool"][i]; sampled = capture["sampled_indices"][i]
            torch.testing.assert_close(pool[:rpn_count], capture["rpn_output"][0][i])
            torch.testing.assert_close(pool[rpn_count:], gt)
            torch.testing.assert_close(pool[sampled], selected)
            decoded = box_ops.clip_boxes_to_image(refined[offset:offset+n], capture["image_shapes"][i])
            ious = box_ops.box_iou(decoded, gt)
            best_quality, best_gt = ious.max(1) if len(gt) else (torch.zeros(n, device=decoded.device), torch.full((n,), -1, device=decoded.device))
            candidates = []
            for j, pool_index in enumerate(sampled.cpu().tolist()):
                label = int(labels[i][j]); assignment = int(matched[i][j]) if len(gt) else -1
                quality = float(ious[j, assignment]) if len(gt) else 0.
                candidates.append(dict(position=j, pool_index=pool_index, origin="rpn" if pool_index < rpn_count else "appended_gt",
                    label=label, assigned_gt=assignment, proposal_box=selected[j].cpu().tolist(),
                    refined_box=decoded[j].cpu().tolist(), quality=quality, refined_best_gt=int(best_gt[j]),
                    refined_best_quality=float(best_quality[j]), score=float(probability[offset+j]), margin=float(margin[offset+j])))
            pairs = select_loss_pairs(candidates, len(gt), model.roi_heads.nms_thresh, settings)
            positive = torch.where((labels[i] > 0) & (sampled < rpn_count))[0]
            assignment = matched[i][positive]
            quality = ious[positive, assignment] if len(positive) else margin.new_zeros(0)
            if len(positive): quality = torch.where(best_gt[positive].eq(assignment), quality, quality.new_full(quality.shape, -1))
            official, counts = ranking.promotion_loss(margin[offset:offset+n][positive], quality, assignment,
                decoded[positive], len(gt), model.roi_heads.nms_thresh, settings)
            expected = sum(p["penalty"] for p in pairs)/max(len(pairs), 1)
            np.testing.assert_allclose(float(official), expected, atol=2e-6, rtol=1e-5)
            if int(counts[0]) != len(pairs): raise ValueError("Observed pair selection differs from the implemented loss")
            raw_values.append(float(official)); eligible_total += int(counts[0]); violating_total += int(counts[1])
            records.append(dict(gt_boxes=gt.cpu().tolist(), candidates=candidates, pairs=pairs,
                gt_count=len(gt), selected_rpn_foregrounds=sum(c["label"] > 0 and c["origin"] == "rpn" for c in candidates),
                selected_backgrounds=sum(c["label"] == 0 for c in candidates), appended_gt_selected=sum(c["origin"] == "appended_gt" for c in candidates),
                pool_size=len(pool), sampled=len(selected), raw_rank_loss=float(official),
                actual_native_indices_verified=True, native_loss_and_unobserved_forward_parity=True))
            offset += n
        np.testing.assert_allclose(float(model.roi_heads.last_rank_loss), np.mean(raw_values), atol=2e-6, rtol=1e-5)
        if int(model.roi_heads.last_rank_stats[1]) != eligible_total or int(model.roi_heads.last_rank_stats[2]) != violating_total:
            raise ValueError("Loss telemetry differs from recorded pairs")
    return records


def training_probes(context, *, repeats=2):
    train = context["selected"].loc[context["selected"].main & context["selected"].split.eq("train")].copy()
    train["batch_order"] = [digest([42, "probe_batch", s]) for s in train.sample_id]
    train = train.sort_values("batch_order").reset_index(drop=True)
    data = bench.Frames(train, context["config"]["resolution"], seed=42, epoch=19, flip=.5)
    for method in METHODS:
        adapter = None
        try:
            for repeat in range(repeats):
                for start in range(0, len(train), 2):
                    path = context["directory"]/"training_probes"/method/f"r{repeat+1}_b{start//2:03d}.json"
                    if path.exists(): continue
                    if adapter is None:
                        adapter = _adapter(context, method)
                        ranking.install_objective(adapter, context["ranking"])
                        adapter.model.roi_heads.rank_weight = .02
                    images, boxes, rows = bench.collate([data[j] for j in range(start, start+2)])
                    seed = 42+100003*repeat+start//2
                    before = lean.state_hash(adapter.model.state_dict())
                    result = _probe_batch(adapter, images, boxes, seed=seed, settings=context["ranking"])
                    if lean.state_hash(adapter.model.state_dict()) != before: raise ValueError("Probe changed model weights/buffers")
                    for record, row in zip(result, rows, strict=True):
                        record.update({k: row[k] for k in ("sample_id", "source_id", "component_uid", "cohort", "pair_id")})
                        record.update(method=method, repeat=repeat+1, seed=seed,
                            meaning="fresh frozen-checkpoint training-mode probe; control eligibility is hypothetical")
                    write(path, dict(identity=digest(context["protocol"]), records=result, all_state_and_rng_restored=True))
                    if start % 16 == 0: print(f"Native sampler {method}: repeat {repeat+1}, {start+2}/{len(train)} frames", flush=True)
        finally:
            del adapter; gc.collect()
            if context["device"].startswith("cuda"): torch.cuda.empty_cache()


def _align_candidates(record):
    raw, before = (record["stages"][k] for k in ("roi_decoded_all", "roi_before_nms"))
    lookup = defaultdict(list)
    for p, (b, s) in enumerate(zip(raw["boxes"], raw["scores"], strict=True)):
        lookup[tuple(b)+(s,)].append(p)
    indices = []
    for b, s in zip(before["boxes"], before["scores"], strict=True):
        choices = lookup[tuple(b)+(s,)]
        if not choices: raise ValueError("Pre-NMS candidate cannot be aligned to its original RPN proposal")
        indices.append(choices.pop(0))
    return indices


def pair_scope(record, child, parent, settings, alignment=None):
    """Hypothetical inference-pair scope, NOT historical or sampled eligibility."""
    alignment = _align_candidates(record) if alignment is None else alignment
    gt = record["gt_boxes"]; proposals = record["stages"]["rpn_all"]["boxes"]
    raw = record["stages"]["roi_decoded_all"]["boxes"]
    a, b = alignment[child], alignment[parent]
    original = conditions.iou_matrix([proposals[a], proposals[b]], gt)
    refined = conditions.iou_matrix([raw[a], raw[b]], gt)
    assigned, best = original.argmax(1), refined.argmax(1)
    foreground = original.max(1) >= .5
    reasons = []
    if not foreground[0]: reasons.append("better_original_background")
    if not foreground[1]: reasons.append("suppressor_original_background")
    if foreground.all() and assigned[0] != assigned[1]: reasons.append("different_original_GT_assignments")
    if any(foreground[j] and best[j] != assigned[j] for j in range(2)): reasons.append("refined_assignment_changed")
    qa, qb = float(refined[0, assigned[0]]), float(refined[1, assigned[1]])
    if foreground.all():
        if min(qa, qb) < settings["min_quality"]: reasons.append("assigned_refined_quality_below_0.50")
        if qa < settings["good_quality"]: reasons.append("better_assigned_quality_below_0.75")
        if qa-qb < settings["min_quality_gap"]: reasons.append("quality_gap_below_0.10")
    if conditions.iou_matrix([raw[a]], [raw[b]])[0, 0] <= record["settings"]["roi_nms"]:
        reasons.append("not_NMS_competitors")
    return dict(hypothetically_in_scope=not reasons, exclusion_reasons=";".join(reasons) or "in_scope_geometry",
        child_raw_index=a, parent_raw_index=b,
        child_proposal_best_IoU=float(original[0].max()), parent_proposal_best_IoU=float(original[1].max()),
        child_original_GT=int(assigned[0]) if foreground[0] else -1, parent_original_GT=int(assigned[1]) if foreground[1] else -1,
        child_refined_GT=int(best[0]), parent_refined_GT=int(best[1]))


def analyse_frame(record, meta, method, settings):
    gt = record["gt_boxes"]; n = len(gt); stages = record["stages"]
    matrices = {name: conditions.iou_matrix(value["boxes"], gt) for name, value in stages.items()}
    common = {k: meta[k] for k in ("sample_id", "source_id", "split", "component_uid", "cohort", "main", "pair_id")}
    common["method"] = method
    frame_rows = []
    for name in STAGES:
        matrix = matrices[name]
        part = common | dict(stage=name, GT=n, candidates=len(matrix))
        for threshold, suffix in ((.5, "50"), (.75, "75")):
            part["potential"+suffix] = len(pipeline.maximum_matches(matrix, threshold))
            part["score_hits"+suffix] = (len(pipeline._score_matches(matrix, stages[name]["scores"], threshold))
                                        if stages[name]["scores"] is not None else None)
        frame_rows.append(part)
    before = stages["roi_before_nms"]; before_matrix = matrices["roi_before_nms"]
    bests = {name: matrix.max(0) if len(matrix) else np.zeros(n) for name, matrix in matrices.items()}
    native75 = {g for _, g in pipeline._score_matches(matrices["final_conf_0.50"], stages["final_conf_0.50"]["scores"], .75)}
    distinct_pre = {g for _, g in pipeline.maximum_matches(before_matrix, .75)}
    alignment = _align_candidates(record)
    parents = record["native_parent_indices"]
    targets, losses = [], []
    overlap = conditions.geometry(gt, meta["width"], meta["height"])["target_overlap"]
    for g in range(n):
        assigned = [p for p in range(len(before_matrix)) if int(before_matrix[p].argmax()) == g and before_matrix[p, g] >= .5]
        best = max(assigned, key=lambda p: (before_matrix[p, g], -p)) if assigned else None
        loose = []
        if best is not None and before_matrix[best, g] >= .75:
            loose = [p for p in assigned if before_matrix[best, g]-before_matrix[p, g] >= settings["min_quality_gap"]
                     and conditions.iou_matrix([before["boxes"][best]], [before["boxes"][p]])[0, 0] > record["settings"]["roi_nms"]]
        competitor = max(loose, key=lambda p: (before["scores"][p], -p)) if loose else None
        scored_correct = before["scores"][best] > before["scores"][competitor] if loose else None
        scored_tie = before["scores"][best] == before["scores"][competitor] if loose else None
        failure = "hit75"
        if g not in native75:
            if bests["roi_decoded_all"][g] < .75: failure = "no_accurate_refined_candidate"
            elif bests["roi_before_nms"][g] < .75: failure = "native_score_or_size_filter"
            elif bests["roi_after_nms_uncapped"][g] < .75: failure = "all_accurate_candidates_lost_NMS"
            elif bests["final_native_floor"][g] < .75: failure = "detection_count_cap"
            elif bests["final_conf_0.50"][g] < .75: failure = "confidence_below_0.50"
            else: failure = "one_to_one_score_assignment_competition"
        target = common | dict(gt_index=g, target_overlap=overlap[g], hit75=g in native75, failure=failure,
            pair_available=bool(loose), correct_order=scored_correct, score_tie=scored_tie,
            best_candidate=best, competitor=competitor,
            good_score=before["scores"][best] if best is not None else None,
            loose_score=before["scores"][competitor] if competitor is not None else None,
            distinct_pre_NMS_match=g in distinct_pre,
            **{name+"_best_IoU": float(bests[name][g]) for name in STAGES})
        targets.append(target)
        if failure != "all_accurate_candidates_lost_NMS" or g not in distinct_pre: continue
        children = [p for p in range(len(before_matrix)) if before_matrix[p, g] >= .75 and parents[p] >= 0]
        if not children: raise ValueError("An NMS-lost accurate target lacks a saved suppressor")
        child = max(children, key=lambda p: (before_matrix[p, g], before["scores"][p], -p))
        parent = parents[child]; parent_g = int(before_matrix[parent].argmax())
        scope = pair_scope(record, child, parent, settings, alignment)
        losses.append(common | dict(gt_index=g, candidate_index=child, suppressor_index=parent,
            candidate_quality=float(before_matrix[child, g]), suppressor_same_GT_quality=float(before_matrix[parent, g]),
            suppressor_best_GT=parent_g, suppressor_best_quality=float(before_matrix[parent, parent_g]),
            candidate_score=before["scores"][child], suppressor_score=before["scores"][parent],
            score_tie=before["scores"][child] == before["scores"][parent],
            accurate_other_animal_conflict=parent_g != g and before_matrix[parent, parent_g] >= .75,
            **scope))
    return frame_rows, targets, losses


def _aggregate_stages(frame_rows):
    frames = pd.DataFrame(frame_rows)
    rows = []
    for scope in ("all", "overlap", "single", "separated_multi"):
        chosen = frames.loc[frames.main & (True if scope == "all" else frames.cohort.eq(scope))]
        for key, group in chosen.groupby(["split", "source_id", "method", "stage"], sort=True):
            row = dict(zip(["split", "source", "method", "stage"], key)) | dict(
                cohort=scope, frames=group.sample_id.nunique(), recordings=group.component_uid.nunique(), GT=int(group.GT.sum()))
            for suffix in ("50", "75"):
                row["potential_recall"+suffix] = 100*group["potential"+suffix].sum()/group.GT.sum()
                row["score_recall"+suffix] = (100*group["score_hits"+suffix].sum()/group.GT.sum()
                                             if group["score_hits"+suffix].notna().all() else None)
            rows.append(row)
    return pd.DataFrame(rows)


def _paired_ordering(targets):
    table = pd.DataFrame(targets); table = table.loc[table.main]
    joined = table.pivot(index=["sample_id", "gt_index", "split", "source_id", "component_uid", "cohort"],
                         columns="method", values=["pair_available", "correct_order", "score_tie"]).reset_index()
    results = []
    for scope in ("all", "overlap", "single", "separated_multi"):
        selected = joined if scope == "all" else joined.loc[joined["cohort"].eq(scope)]
        for (split, source), group in selected.groupby(["split", "source_id"], sort=True):
            both = group.loc[group[("pair_available", "original_control")] & group[("pair_available", "ranking")]]
            row = dict(split=split, source=source, cohort=scope, all_GT=len(group), paired_comparable_GT=len(both))
            for method in METHODS:
                row[method+"_available_GT"] = int(group[("pair_available", method)].sum())
                row[method+"_correct_pct"] = 100*both[("correct_order", method)].mean() if len(both) else None
                row[method+"_tie_pct"] = 100*both[("score_tie", method)].mean() if len(both) else None
            row["delta_correct_pp"] = (row["ranking_correct_pct"]-row["original_control_correct_pct"]) if len(both) else None
            results.append(row)
    return pd.DataFrame(results)


def _probe_tables(context):
    frame_rows, pair_rows, target_rows = [], [], []
    for method in METHODS:
        for path in sorted((context["directory"]/"training_probes"/method).glob("*.json")):
            payload = read(path)
            if payload["identity"] != digest(context["protocol"]) or not payload["all_state_and_rng_restored"]:
                raise ValueError("Foreign/unrestored sampler trace")
            for record in payload["records"]:
                common = {k: record[k] for k in ("method", "sample_id", "source_id", "component_uid", "cohort", "repeat")}
                frame_rows.append(common | dict(GT=record["gt_count"], eligible_GT=len(record["pairs"]),
                    selected_rpn_foregrounds=record["selected_rpn_foregrounds"], selected_backgrounds=record["selected_backgrounds"],
                    appended_GT=record["appended_gt_selected"], raw_rank_loss=record["raw_rank_loss"]))
                for pair in record["pairs"]: pair_rows.append(common | pair)
                lookup = {p["gt_index"]: p for p in record["pairs"]}
                for g in range(record["gt_count"]):
                    fg = [c for c in record["candidates"] if c["label"] > 0 and c["origin"] == "rpn" and c["assigned_gt"] == g]
                    agree = [c for c in fg if c["refined_best_gt"] == g and c["quality"] >= .5]
                    reason = ("eligible_pair" if g in lookup else "fewer_than_two_sampled_RPN_foregrounds" if len(fg) < 2 else
                              "no_sampled_accurate_agreeing_RPN_foreground" if not any(c["quality"] >= .75 for c in agree) else
                              "no_qualifying_loose_competitor")
                    target_rows.append(common | dict(gt_index=g, reason=reason, sampled_RPN_foregrounds=len(fg)))
    frames, pairs, targets = pd.DataFrame(frame_rows), pd.DataFrame(pair_rows), pd.DataFrame(target_rows)
    summary = []
    for key, group in frames.groupby(["method", "source_id", "cohort"], sort=True):
        method, source, cohort = key
        selected = pairs.loc[pairs.method.eq(method) & pairs.source_id.eq(source) & pairs.cohort.eq(cohort)] if len(pairs) else pairs
        summary.append(dict(method=method, source=source, cohort=cohort, unique_frames=group.sample_id.nunique(),
            observations=len(group), GT_observations=int(group.GT.sum()), eligible_pair_observations=int(group.eligible_GT.sum()),
            eligible_GT_pct=100*group.eligible_GT.sum()/group.GT.sum(),
            correct_order_pct=100*selected.correct_order.mean() if len(selected) else None,
            margin_satisfied_pct=100*selected.margin_satisfied.mean() if len(selected) else None,
            mean_raw_rank_loss=group.raw_rank_loss.mean()))
    exclusions = targets.groupby(["method", "source_id", "cohort", "reason"], as_index=False).size()
    return frames, pairs, targets, pd.DataFrame(summary), exclusions


def _replay(record, variant):
    if variant == "native": part = record["stages"]["final_native_floor"]
    else:
        part = record["stages"]["roi_before_nms"]
        keep, scores = soft.soft_nms(part["boxes"], part["scores"], method=variant,
            iou_threshold=record["settings"]["roi_nms"], sigma=.5, score_floor=.001, max_detections=100)
        part = dict(boxes=[part["boxes"][j] for j in keep], scores=scores)
    return {k: record[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "width", "height", "gt_boxes")} | dict(
        pred_boxes=part["boxes"], scores=part["scores"])


def _replay_tables(context):
    rows = []
    main = context["selected"].loc[context["selected"].main]
    for method in METHODS:
        traces = {sid: read(_trace_path(context, method, sid)) for sid in main.sample_id}
        for (split, source), part in main.groupby(["split", "source_id"]):
            for scope in ("all", "overlap", "controls"):
                group = part if scope == "all" else part.loc[part.cohort.eq("overlap") if scope == "overlap" else ~part.cohort.eq("overlap")]
                for variant in ("native", "linear", "gaussian"):
                    records = [_replay(traces[sid], variant) for sid in group.sample_id]
                    metrics = lean.ap_metrics(records)
                    tp50 = tp75 = detections = total_gt = 0
                    for record in records:
                        tp50 += len(conditions.match_targets(record, .5, .5)); tp75 += len(conditions.match_targets(record, .5, .75))
                        detections += sum(s >= .5 for s in record["scores"]); total_gt += len(record["gt_boxes"])
                    rows.append(dict(method=method, split=split, source=source, cohort=scope, postprocess=variant,
                        frames=len(group), GT=total_gt, **metrics,
                        recall50_at_score05=100*tp50/total_gt, recall75_at_score05=100*tp75/total_gt,
                        FP50_per_frame_at_score05=(detections-tp50)/len(group)))
    return pd.DataFrame(rows)


def summarize(context):
    directory = context["directory"]
    frame_rows, target_rows, suppression_rows = [], [], []
    for method in METHODS:
        for row in context["selected"].to_dict("records"):
            record = read(_trace_path(context, method, row["sample_id"]))
            if record["paired_audit"]["identity"] != digest(context["protocol"]): raise ValueError("Foreign eval trace")
            frames, targets, suppressed = analyse_frame(record, row, method, context["ranking"])
            frame_rows.extend(frames); target_rows.extend(targets); suppression_rows.extend(suppressed)
    frames, targets, suppressions = pd.DataFrame(frame_rows), pd.DataFrame(target_rows), pd.DataFrame(suppression_rows)
    tables = dict(frame_stages=frames, target_diagnostics=targets, lost_target_suppressors=suppressions,
                  stage_summary=_aggregate_stages(frame_rows), paired_ordering=_paired_ordering(target_rows))
    main_targets = targets.loc[targets.main]
    tables["failure_breakdown"] = main_targets.groupby(["split", "source_id", "method", "cohort", "failure"], as_index=False).size()
    tables["recording_summary"] = main_targets.groupby(["split", "source_id", "component_uid", "method", "cohort"], as_index=False).agg(
        GT=("gt_index", "size"), hit75=("hit75", "sum"))
    tables["recording_summary"]["recall75"] = 100*tables["recording_summary"].hit75/tables["recording_summary"].GT
    scope_rows = []
    for key, group in suppressions.loc[suppressions.main].groupby(["split", "source_id", "method", "cohort"], sort=True):
        split, source, method, cohort = key
        scope_rows.append(dict(split=split, source=source, method=method, cohort=cohort, lost_targets=len(group),
            in_scope_geometry=int(group.hypothetically_in_scope.sum()),
            in_scope_geometry_pct=100*group.hypothetically_in_scope.mean(),
            accurate_other_animal_conflicts=int(group.accurate_other_animal_conflict.sum()),
            score_ties=int(group.score_tie.sum())))
    tables["loss_scope_summary"] = pd.DataFrame(scope_rows)
    reason_rows = []
    for row in suppressions.loc[suppressions.main].to_dict("records"):
        for reason in row["exclusion_reasons"].split(";"):
            reason_rows.append({k: row[k] for k in ("split", "source_id", "method", "cohort")} | dict(reason=reason))
    tables["scope_exclusion_reasons"] = pd.DataFrame(reason_rows).groupby(["split", "source_id", "method", "cohort", "reason"], as_index=False).size()
    probe_frames, probe_pairs, probe_targets, probe_summary, probe_exclusions = _probe_tables(context)
    tables.update(probe_frames=probe_frames, probe_pairs=probe_pairs, probe_targets=probe_targets,
                  probe_summary=probe_summary, probe_exclusions=probe_exclusions, postprocessing_replay=_replay_tables(context))
    # Direct paired inference ordering is the train/val transfer check. Native
    # training-mode margin satisfaction is kept separate, not compared to eval.
    for name, table in tables.items(): table.to_csv(directory/(name+".csv"), index=False)
    tables["directory"] = directory
    return tables


TABLES = ("frame_stages", "target_diagnostics", "lost_target_suppressors", "stage_summary", "paired_ordering",
          "failure_breakdown", "recording_summary", "loss_scope_summary", "scope_exclusion_reasons",
          "probe_frames", "probe_pairs", "probe_targets", "probe_summary", "probe_exclusions", "postprocessing_replay")


def run(project, *, device=None):
    context = prepare(project, device=device)
    directory = context["directory"]
    if not (directory/"complete.json").exists():
        started = time.perf_counter()
        eval_traces(context)
        training_probes(context)
        summarize(context)
        reused = sum(read(_trace_path(context, m, s))["paired_audit"]["reused_from"] is not None
                     for m in METHODS for s in context["selected"].sample_id)
        write(directory/"complete.json", dict(identity=digest(context["protocol"]),
            main_frames=int(context["selected"].main.sum()), review_frames=int((~context["selected"].main).sum()),
            eval_traces=2*len(context["selected"]), control_traces_reused=reused,
            fresh_eval_forwards=2*len(context["selected"])-reused,
            training_probe_image_observations=2*2*int((context["selected"].main & context["selected"].split.eq("train")).sum()),
            native_parity_double_forward=True, optimizer_steps=0, elapsed_seconds=time.perf_counter()-started))
    return open_report(project)


def open_report(project):
    project = Path(project).resolve(); run = project/conditions.DEFAULT_RUN
    pointer = read(run/"reports/ranking_pipeline_audit/LATEST.json")
    directory = Path(pointer["directory"])
    if not directory.exists(): directory = run/"reports/ranking_pipeline_audit"/directory.name
    identity = read(directory/"identity.json"); status = read(directory/"complete.json")
    if identity["code"] != file_hash(__file__) or digest(identity) != pointer["identity"] or status["identity"] != pointer["identity"]:
        raise ValueError("Pipeline audit code/identity differs; rebuild in a separate audit directory")
    report = dict(project=project, run=run, directory=directory, identity=identity, status=status)
    for name in TABLES: report[name] = pd.read_csv(directory/(name+".csv"))
    report["selected"] = bench.data.load_manifest(directory/"selected_frames.csv")
    report["inventory"] = pd.read_csv(directory/"selection_inventory.csv")
    return report
