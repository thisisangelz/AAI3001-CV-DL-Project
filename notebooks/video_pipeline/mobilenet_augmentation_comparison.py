"""CPU-only comparison of completed augmentation runs and frozen predictions.

No training, model construction, inference, checkpoint selection or source-file
mutation occurs here. Every expensive metric/image pass is independently cached.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from . import mobilenet_condition_comparison as conditions
from . import mobilenet_sampling_experiment as lean
from . import detector_benchmark as bench, detector_compat as compat

METHODS = ("original_control", "obstruction", "lighting", "chimp_overlap")
LABELS = dict(original_control="Historical control", obstruction="Obstruction",
              lighting="Lighting", chimp_overlap="Overlap + appearance")
COLORS = dict(original_control="grey", obstruction="tab:green", lighting="tab:orange", chimp_overlap="tab:blue")
SOURCES = ("chimpact", "panaf500_chimp")
METRICS = ("AP50_95", "AP50", "AP75", "AR100")
COARSE = ("single", "separated_multi", "box_overlap_proxy")
CONTROL_SHA = conditions.CONTROL_SHA
DEFAULTS = dict(seed=42, score_cutoff=.5, recall_bootstraps=2000,
                panel_per_group_source=2, photometry_shard=256)
DEFAULT_RUNS = {
    "obstruction": "notebooks/work2/chimp_aug/obstruction/runs/51d0468809c45871",
    "lighting": "notebooks/work2/chimp_aug/lighting/runs/ebf2b83b7f99a0e4",
    "chimp_overlap": "notebooks/work/mobilenet_augmentation_artifacts/overlap_appearance_seed42_v2/chimp_overlap/runs/879ac472a88ceee9",
}
DEFAULT_CONTROL = ("notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/"
                   "compatible_analysis_v1/14274c74e47a/models/fasterrcnn_mobile/prediction_cache/" + CONTROL_SHA + ".json")
DEFAULT_CATALOG = ("notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/"
                   "8d5fedbadbdcd1ae/reports/condition_comparison/c3109afc1744eff9/cases.json")

read = conditions.read
digest = conditions.digest
file_hash = conditions.file_hash
write_json = conditions.write_json


def save_csv(table, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(tmp, index=False); tmp.replace(path)
    return table


def _relative(project, value):
    value = Path(value)
    return value if value.is_absolute() else project / value


def validate_prediction_identity(identity, checkpoint, run_identity, arm, epoch):
    """Bind predictions to actual tensors, the completed run and selected epoch."""
    weights = lean.state_hash(checkpoint["model"])
    expected = dict(run=bench.rf.digest(run_identity), arm=arm, epoch=int(epoch),
                    scope="val", samples=run_identity["val_sha256"], weights=weights)
    if identity != expected:
        raise ValueError(f"{arm}: prediction identity does not match selected weights/run")
    if any(checkpoint[k] != expected[k] for k in ("run", "arm", "epoch")) or checkpoint["weights_sha256"] != weights:
        raise ValueError(f"{arm}: checkpoint metadata/tensor checksum mismatch")
    return weights


def load(project, *, runs=None, control_cache=DEFAULT_CONTROL, shared=None,
         image_root=None, output=None, settings=None):
    """Load/verify caches only. Relocated friend folders are supported directly."""
    import torch
    project = Path(project).resolve()
    shared = _relative(project, shared or "notebooks/work/mobilenet_augmentation_shared")
    image_root = _relative(project, image_root or "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images")
    output = _relative(project, output or "notebooks/work2/aug_compare")
    settings = {**DEFAULTS, **(settings or {})}
    if not 0 <= settings["score_cutoff"] <= 1 or settings["recall_bootstraps"] < 1:
        raise ValueError("Invalid fixed score cutoff or bootstrap count")
    rows = bench.data.load_manifest(shared / "val.csv")
    train = bench.data.load_manifest(shared / "train.csv")
    fingerprint = compat.pool_fingerprint(rows)
    recipe = read(shared / "recipe.json")
    for name in ("val.csv", "train.csv", "ledger.json"):
        if file_hash(shared / name) != recipe["files"][name]:
            raise ValueError("Shared input changed: " + name)
    ledger = read(shared / "ledger.json")
    paths = {m: _relative(project, p) for m, p in (runs or DEFAULT_RUNS).items()}
    if set(paths) != set(METHODS[1:]):
        raise ValueError("Specify exactly obstruction, lighting and chimp_overlap run folders")
    identities, histories, provenance, predictions, audit, summaries = {}, {}, {}, {}, [], {}
    expected_identity = None
    for arm in METHODS[1:]:
        run = paths[arm]
        identity = read(run / "identity.json")
        summary = read(run / "results/summary.json")
        status = read(run / "models" / arm / "status.json")
        epoch = int(summary["selected_epoch"])
        if identity["arm"] != arm or identity != summary["identity"]:
            raise ValueError("Run/summary identity mismatch: " + arm)
        if (not status["finished"] or status["completed_epochs"] != 25 or
                status["best_epoch"] != epoch or status["stop_reason"] != "fixed_budget_complete"):
            raise ValueError("Expected a completed fixed-25 run: " + arm)
        if (identity["val_sha256"] != fingerprint or
                identity["train_sha256"] != compat.pool_fingerprint(train) or
                identity["initial_state"] != recipe["initial_state"]):
            raise ValueError("Frozen inputs/initialisation differ: " + arm)
        if expected_identity is not None:
            for field in ("config", "runtime", "policy", "shared", "initial_state"):
                if identity[field] != expected_identity[field]:
                    raise ValueError(f"Unmatched experiment field {field}: {arm}")
            differences = {k for k in identity["code"].keys() | expected_identity["code"].keys()
                           if identity["code"].get(k) != expected_identity["code"].get(k)}
            if differences - {"mobilenet_augmentation"}:
                raise ValueError("Unexpected helper differences: " + str(differences))
        else:
            expected_identity = identity
        history = pd.read_csv(run / "models" / arm / "history.csv")
        if (history.epoch.tolist() != list(range(1, 26)) or not history.draws.eq(15264).all()
                or not history.updates.eq(954).all()):
            raise ValueError("Incomplete or different training budget: " + arm)
        if int(history.loc[history.val_source_macro_AP50_95.idxmax(), "epoch"]) != epoch:
            raise ValueError("Checkpoint does not follow strict-best selection: " + arm)
        pred_dir = run / "predictions" / arm / f"epoch_{epoch:04d}" / "val"
        pred_identity = read(pred_dir / "identity.json")
        checkpoint = torch.load(run / "models" / arm / "best.pt", map_location="cpu", weights_only=True)
        weights = validate_prediction_identity(pred_identity, checkpoint, identity, arm, epoch)
        del checkpoint
        if history.loc[history.epoch.eq(epoch), "weights_sha256"].iloc[0] != weights:
            raise ValueError("Selected history weights differ: " + arm)
        records, shard_hashes = [], []
        for shard in sorted((pred_dir / "shards").glob("*.json")):
            payload = read(shard)
            if payload["identity"] != bench.rf.digest(pred_identity):
                raise ValueError("Foreign prediction shard: " + str(shard))
            records.extend(payload["records"]); shard_hashes.append(file_hash(shard))
        # Checks order, IDs, GT, dimensions, finite scores/boxes and alignment.
        lean._verify_records(records, rows)
        identities[arm], histories[arm], predictions[arm], summaries[arm] = identity, history, records, summary
        provenance[arm] = dict(weights=weights, epoch=epoch, shards=digest(shard_hashes), run=pred_identity["run"])
        audit.append(dict(method=arm, selected_epoch=epoch, completed_epochs=25, frames=len(records),
            presentations=int(history.presented_images.sum()), updates=int(history.updates.sum()),
            gpu=identity["environment"]["device"], checksum_and_GT="verified", run_folder=str(run)))
        print(f"Verified {arm}: epoch {epoch}, {len(records):,} frames", flush=True)
    sequences = [h.draw_sequence_sha256.tolist() for h in histories.values()]
    if any(sequence != sequences[0] for sequence in sequences[1:]):
        raise ValueError("Training-frame draw sequences differ between augmentation runs")
    control_path = _relative(project, control_cache)
    payload = read(control_path)
    if payload["identity"]["checkpoint"] != CONTROL_SHA or payload["identity"]["samples"] != fingerprint:
        raise ValueError("Wrong historical control cache")
    for key in ("resolution", "precision", "min_score", "max_detections"):
        if payload["identity"]["config"][key] != expected_identity["config"][key]:
            raise ValueError("Historical inference configuration differs: " + key)
    lean._verify_records(payload["records"], rows)
    predictions = {"original_control": payload["records"], **predictions}
    provenance["original_control"] = dict(weights=CONTROL_SHA, epoch=20, file=file_hash(control_path))
    key = dict(schema=1, predictions=provenance, settings=settings,
               validation=fingerprint, ledger=file_hash(shared / "ledger.json"), helper=file_hash(__file__))
    directory = output / digest(key)[:12]; directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "identity.json", key)
    context = dict(project=project, directory=directory, rows=rows, ledger=ledger, image_root=image_root,
        predictions=predictions, lookup={m: {r["sample_id"]: r for r in rr} for m, rr in predictions.items()},
        identities=identities, histories=histories, summaries=summaries, paths=paths,
        provenance=provenance, settings=settings, audit=pd.DataFrame(audit), key=key)
    save_csv(context["audit"], directory / "run_audit.csv")
    return context


def _cache(context, kind, identity, build):
    path = context["directory"] / "cache" / kind / (digest(identity) + ".json")
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity:
            raise ValueError("Unexpected analysis cache identity")
        return saved["value"]
    result = build()
    write_json(path, dict(identity=identity, value=result))
    return result


def ap(context, ids, method):
    # Preserve original validation order; AP is never a mean of frame/recording AP.
    wanted = set(ids)
    records = [r for r in context["predictions"][method] if r["sample_id"] in wanted]
    if len(records) != len(wanted):
        raise ValueError("Unknown or duplicate analysis IDs")
    key = dict(weights=context["provenance"][method], ids=digest([r["sample_id"] for r in records]),
               metric="COCO_all_native_GT_max100_AP50_95_v1")
    def build():
        print(f"Scoring {method}: {len(records):,} real frames", flush=True)
        return {k: float(v) if np.isfinite(v) else None for k, v in lean.ap_metrics(records).items()}
    values = _cache(context, "ap", key, build)
    return {k: values[k] for k in METRICS}


def inventory(context):
    rows = []
    for r in context["predictions"]["original_control"]:
        geom = conditions.geometry(r["gt_boxes"], r["width"], r["height"])
        iou = conditions.iou_matrix(r["gt_boxes"], r["gt_boxes"]); np.fill_diagonal(iou, 0)
        coarse = ("empty" if geom["n_gt"] == 0 else "single" if geom["n_gt"] == 1 else
                  "box_overlap_proxy" if iou.max() > .05 else "separated_multi")
        rows.append({k: r[k] for k in ("sample_id", "source_id", "component_uid", "video_id", "centre_frame")} |
                    {k: v for k, v in geom.items() if not k.startswith("target_")} | dict(condition=coarse))
    table = pd.DataFrame(rows)
    save_csv(table, context["directory"] / "frame_inventory.csv")
    return table


def score_groups(context, frames, groups=None, filename="condition_metrics.csv"):
    groups = groups or {"all": frames.sample_id.tolist(),
        **{g: frames.loc[frames.condition.eq(g), "sample_id"].tolist() for g in COARSE},
        "any_small_box_proxy": frames.loc[frames.any_small, "sample_id"].tolist(),
        "any_edge_box_proxy": frames.loc[frames.any_edge, "sample_id"].tolist()}
    result = []
    for group, ids in groups.items():
        subset = frames.loc[frames.sample_id.isin(ids)]
        source_rows = []
        for source, part in subset.groupby("source_id", sort=True):
            for method in METHODS:
                item = dict(condition=group, source=source, method=method, frames=len(part),
                    GT=int(part.n_gt.sum()), recordings=int(part.component_uid.nunique()),
                    **ap(context, part.sample_id, method))
                result.append(item); source_rows.append(item)
        if {r["source"] for r in source_rows} == set(SOURCES):
            for method in METHODS:
                pieces = [r for r in source_rows if r["method"] == method]
                result.append(dict(condition=group, source="source_macro", method=method, frames=len(subset),
                    GT=int(subset.n_gt.sum()), recordings=int(subset.component_uid.nunique()),
                    **{metric: float(np.mean([r[metric] for r in pieces]))
                       if all(r[metric] is not None for r in pieces) else None for metric in METRICS}))
    table = with_deltas(pd.DataFrame(result), ["condition", "source"])
    return save_csv(table, context["directory"] / filename)


def with_deltas(table, keys):
    table = table.copy()
    for metric in METRICS:
        table[metric] = pd.to_numeric(table[metric], errors="raise")
    baseline = table.loc[table.method.eq("original_control"), keys + list(METRICS)]
    baseline = baseline.rename(columns={k: "control_" + k for k in METRICS})
    result = table.merge(baseline, on=keys, validate="many_to_one", how="left")
    for k in METRICS: result["delta_" + k] = result[k] - result["control_" + k]
    return result


def recording_metrics(context, frames):
    rows = []
    for (source, component), part in frames.groupby(["source_id", "component_uid"], sort=True):
        for method in METHODS:
            rows.append(dict(source=source, component_uid=component, method=method, frames=len(part),
                             GT=int(part.n_gt.sum()), **ap(context, part.sample_id, method)))
    return save_csv(with_deltas(pd.DataFrame(rows), ["source", "component_uid"]),
                    context["directory"] / "recording_metrics.csv")


def photometry(context, *, max_new_shards=None):
    """Small verified thumbnails, committed per shard; never detector inference."""
    records, fresh = [], 0
    rows = context["rows"].to_dict("records"); size = context["settings"]["photometry_shard"]
    for start in range(0, len(rows), size):
        path = context["directory"] / "photometry" / f"{start:08d}.json"
        part = rows[start:start+size]
        key = dict(samples=[r["sample_id"] for r in part], ledger=context["key"]["ledger"], version=1)
        if path.exists():
            saved = read(path)
            if saved["identity"] != key: raise ValueError("Foreign photometry shard")
            values = saved["records"]
        elif max_new_shards is not None and fresh >= max_new_shards:
            continue
        else:
            values = []
            for r in part:
                p = image_path(context, r["sample_id"])
                if file_hash(p) != context["ledger"][r["sample_id"]]:
                    raise ValueError("Image checksum changed: " + str(p))
                with Image.open(p) as im:
                    im.draft("RGB", (64, 64)); im.thumbnail((64, 64))
                    rgb = np.asarray(im.convert("RGB"), dtype=float) / 255
                luma = rgb @ np.array([.2126, .7152, .0722])
                mean = float(luma.mean()); p10, p90 = np.quantile(luma, [.1, .9])
                values.append(dict(sample_id=r["sample_id"], mean_luma=mean,
                    light_bin="dim" if mean < .25 else "mid" if mean < .5 else "bright",
                    luma_p90_minus_p10=float(p90-p10), uneven_proxy=bool(p90-p10 >= .55)))
            write_json(path, dict(identity=key, records=values)); fresh += 1
            if fresh % 10 == 0: print(f"Photometry cached: {start+len(part):,}/{len(rows):,}", flush=True)
        records.extend(values)
    table = pd.DataFrame(records)
    save_csv(table, context["directory"] / "photometry.csv")
    print(f"Photometry coverage: {len(table):,}/{len(rows):,}; rerun to finish an interrupted pass")
    return table


def image_path(context, sample_id):
    # Portable manifests use JPEG filenames; friend-machine absolute paths are ignored.
    root = context["image_root"]
    path = root / (sample_id + ".jpg")
    if not path.is_file():
        row = context["rows"].loc[context["rows"].sample_id.eq(sample_id)].iloc[0]
        path = root / Path(row.image_path).name
    if not path.is_file(): raise FileNotFoundError("Set IMAGE_ROOT to the decoded JPEG store: " + str(path))
    return path


def target_masks(record):
    geom = conditions.geometry(record["gt_boxes"], record["width"], record["height"])
    n = len(record["gt_boxes"]); pair = conditions.iou_matrix(record["gt_boxes"], record["gt_boxes"])
    np.fill_diagonal(pair, 0)
    overlap = pair.max(axis=1) > .05 if n else np.zeros(0, dtype=bool)
    return dict(all=np.ones(n, dtype=bool), box_overlap_proxy=overlap, no_box_overlap_proxy=~overlap,
                small_box_proxy=np.asarray(geom["target_small"], bool),
                edge_box_proxy=np.asarray(geom["target_edge"], bool))


def frame_detection_counts(context):
    """Match all native GT before selecting any target-condition subset."""
    cutoff = context["settings"]["score_cutoff"]
    path = context["directory"] / "frame_detection_counts.csv"
    if path.exists(): return pd.read_csv(path)
    rows = []
    for method in METHODS:
        for r in context["predictions"][method]:
            hit50 = {g for _, g in conditions.match_targets(r, cutoff, .5)}
            hit75 = {g for _, g in conditions.match_targets(r, cutoff, .75)}
            active = sum(float(s) >= cutoff for s in r["scores"])
            for group, mask in target_masks(r).items():
                targets = set(np.flatnonzero(mask).tolist())
                rows.append(dict(method=method, source=r["source_id"], component_uid=r["component_uid"],
                    sample_id=r["sample_id"], target=group, GT=len(targets), hit50=len(targets & hit50),
                    hit75=len(targets & hit75), unmatched_predictions=active-len(hit50)))
        print("Matched real validation targets:", method, flush=True)
    return save_csv(pd.DataFrame(rows), path)


def paired_cluster_interval(control_hits, model_hits, totals, *, repetitions=2000, seed=42):
    """Paired recording bootstrap of a ratio difference, in percentage points."""
    c, m, n = (np.asarray(a, dtype=float) for a in (control_hits, model_hits, totals))
    if c.shape != m.shape or c.shape != n.shape or not len(n):
        raise ValueError("Cluster count arrays must have identical nonempty shapes")
    if (n < 0).any() or (c < 0).any() or (m < 0).any() or (c > n).any() or (m > n).any():
        raise ValueError("Invalid matched counts")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(n), size=(repetitions, len(n)))
    denom = n[draws].sum(axis=1); valid = denom > 0
    differences = 100 * (m[draws].sum(axis=1)[valid] - c[draws].sum(axis=1)[valid]) / denom[valid]
    if not len(differences) or np.count_nonzero(n) < 2: return None, None
    return tuple(float(v) for v in np.quantile(differences, [.025, .975]))


def recall_report(context, counts):
    result = []; seed = context["settings"]["seed"]
    for (source, target), frame_group in counts.groupby(["source", "target"], sort=True):
        summed = frame_group.groupby(["method", "component_uid"], sort=True)[["GT", "hit50", "hit75"]].sum()
        baseline = summed.loc["original_control"]
        # Keep all recording clusters, including zero targets in a given group.
        for method in METHODS:
            current = summed.loc[method].reindex(baseline.index)
            if not np.array_equal(current.GT.to_numpy(), baseline.GT.to_numpy()):
                raise ValueError("Models evaluated on different target denominators")
            total = int(current.GT.sum()); clusters = int((current.GT > 0).sum())
            item = dict(source=source, target=target, method=method, GT=total,
                        recordings_with_targets=clusters, score_cutoff=context["settings"]["score_cutoff"])
            for threshold in (50, 75):
                hits = current[f"hit{threshold}"]; base = baseline[f"hit{threshold}"]
                item[f"recall{threshold}"] = 100 * hits.sum()/total if total else np.nan
                item[f"delta_recall{threshold}"] = 100 * (hits.sum()-base.sum())/total if total else np.nan
                lo, hi = paired_cluster_interval(base, hits, current.GT,
                    repetitions=context["settings"]["recall_bootstraps"], seed=seed)
                item[f"delta_recall{threshold}_lo"], item[f"delta_recall{threshold}_hi"] = lo, hi
            item["uncertainty_note"] = "fragile: fewer than 5 target-bearing recordings" if clusters < 5 else "recording bootstrap; not training-seed uncertainty"
            result.append(item)
    return save_csv(pd.DataFrame(result), context["directory"] / "target_recall.csv")


def curves_and_cost(context):
    rows, timing, exposure = [], [], []
    original = context["project"] / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/history.csv"
    if original.is_file():
        history = pd.read_csv(original)
        for r in history.to_dict("records"):
            for source in (*SOURCES, "source_macro"):
                rows.append(dict(method="original_control", epoch=r["epoch"], source=source,
                                 AP50_95=100*r[source+"_AP50_95"], train_loss=r["train_loss"]))
        timing.append(dict(method="original_control", gpu="historical; not hardware-matched",
            training_hours=history.train_seconds.sum()/3600, validation_hours=history.val_seconds.sum()/3600,
            session_hours=np.nan, presentations=int(history.draws.sum()), updates=int(history.draws.sum()/16)))
    for method, history in context["histories"].items():
        for r in history.to_dict("records"):
            for source in (*SOURCES, "source_macro"):
                rows.append(dict(method=method, epoch=r["epoch"], source=source,
                                 AP50_95=r["val_"+source+"_AP50_95"], train_loss=r["train_loss"]))
        s = context["summaries"][method]; presented = int(history.presented_images.sum())
        timing.append(dict(method=method, gpu=context["identities"][method]["environment"]["device"],
            training_hours=s["recorded_training_hours"], validation_hours=s["recorded_validation_hours"],
            session_hours=s["recorded_session_hours"], presentations=presented, updates=int(history.updates.sum())))
        exposure.append(dict(method=method, presented=presented,
            any_augmentation_percent=100*history.augmented_images.sum()/presented,
            pasted_chimp_percent=100*history.added_chimps.sum()/presented,
            appearance_percent=100*history.photometric_images.sum()/presented if "photometric_images" in history else
                               100*history.augmented_images.sum()/presented if method == "lighting" else 0.))
    return (save_csv(pd.DataFrame(rows), context["directory"] / "learning_curves.csv"),
            save_csv(pd.DataFrame(timing), context["directory"] / "timing.csv"),
            save_csv(pd.DataFrame(exposure), context["directory"] / "augmentation_exposure.csv"))


def reviewed_cases(context, catalog=DEFAULT_CATALOG):
    catalog = _relative(context["project"], catalog)
    cases = {r["case_id"]: r for r in read(catalog)}
    reviews = read(Path(__file__).with_name("mobilenet_condition_review.json"))
    output = []
    for review in reviews:
        case = cases[review["case_id"]]
        if case["image_sha256"] != review["image_sha256"] or context["ledger"][case["sample_id"]] != review["image_sha256"]:
            raise ValueError("Historical reviewed image identity changed")
        if case["sample_id"] not in context["lookup"]["original_control"]:
            raise ValueError("Reviewed example outside frozen validation")
        output.append({**case, **review, "scope": "previously selected illustrative cases"})
    write_json(context["directory"] / "previous_reviewed_cases.json", output)
    return output


def validate_reviews(context, cases):
    """Reject guessed visibility, missing image binding and ambiguous GT indices."""
    seen = set()
    for case in cases:
        sid = case["sample_id"]
        if sid in seen: raise ValueError("Duplicate reviewed sample; consolidate its conditions: " + sid)
        seen.add(sid)
        if context["ledger"].get(sid) != case["image_sha256"]:
            raise ValueError("Review is not bound to original image: " + sid)
        record = context["lookup"]["original_control"][sid]
        for condition, indices in case.get("review_targets", {}).items():
            if not isinstance(condition, str) or len(set(indices)) != len(indices) or any(
                    type(g) is not int or not 0 <= g < len(record["gt_boxes"]) for g in indices):
                raise ValueError("Invalid reviewed GT target: " + str(case.get("case_id")))


def reviewed_results(context, cases, *, filename="reviewed_target_results.csv"):
    # Different historical case aliases may identify one image. Never count twice.
    combined = {}
    for case in cases:
        sid = case["sample_id"]
        if sid not in combined:
            combined[sid] = {**case, "review_targets": {}}
        for condition, targets in case.get("review_targets", {}).items():
            merged = set(combined[sid]["review_targets"].get(condition, [])) | set(targets)
            combined[sid]["review_targets"][condition] = sorted(merged)
    validate_reviews(context, list(combined.values()))
    result = []; cutoff = context["settings"]["score_cutoff"]
    for case in combined.values():
        for group, targets in case.get("review_targets", {}).items():
            if not targets: continue
            for method in METHODS:
                r = context["lookup"][method][case["sample_id"]]
                hits = {t: {g for _, g in conditions.match_targets(r, cutoff, t/100)} for t in (50, 75)}
                result.append(dict(case_id=case["case_id"], sample_id=case["sample_id"], source=r["source_id"],
                    component_uid=r["component_uid"], condition=group, method=method, GT=len(targets),
                    hit50=sum(g in hits[50] for g in targets), hit75=sum(g in hits[75] for g in targets),
                    score_cutoff=cutoff, scope=case.get("scope", "review panel; descriptive")))
    columns = ["case_id", "sample_id", "source", "component_uid", "condition", "method", "GT", "hit50", "hit75", "score_cutoff", "scope"]
    return save_csv(pd.DataFrame(result, columns=columns), context["directory"] / filename)


def make_review_panel(context, frames, lights=None):
    """Select before inspecting predictions; supplementary, not population AP."""
    part = frames.rename(columns={"source_id": "source"}).copy()
    ids, reasons = [], {}
    groups = {g: part.loc[part.condition.eq(g)] for g in ("single", "separated_multi", "box_overlap_proxy")}
    if lights is not None and not lights.empty:
        part = part.merge(lights, on="sample_id", validate="one_to_one")
        groups.update({"lighting_"+g: part.loc[part.light_bin.eq(g)] for g in ("dim", "mid", "bright")})
        groups["uneven_luma_proxy"] = part.loc[part.uneven_proxy]
    for name, group in groups.items():
        for source in SOURCES:
            selected = conditions.balanced_pick(group.loc[group.source.eq(source)],
                context["settings"]["panel_per_group_source"], context["settings"]["seed"])
            for sid in selected:
                if sid not in reasons: ids.append(sid); reasons[sid] = []
                reasons[sid].append(name)
    panel = []
    for i, sid in enumerate(ids, 1):
        r = context["lookup"]["original_control"][sid]
        panel.append(dict(case_id=f"PANEL_{i:03d}", sample_id=sid, source=r["source_id"],
            video_id=r["video_id"], frame=r["centre_frame"], image_sha256=context["ledger"][sid],
            selection_reasons=reasons[sid], reviewed=False, reviewer="", confounds="", verdict="",
            frame_conditions=[], review_targets={}, scope="prediction-blind review panel; descriptive"))
    # Keep edits stable when rerunning cells. A settings/data change gets a new report directory.
    path = context["directory"] / "condition_reviews.json"
    if not path.exists(): write_json(path, panel)
    existing = read(path)
    expected = {r["sample_id"]: r["image_sha256"] for r in panel}
    if {r["sample_id"]: r["image_sha256"] for r in existing} != expected:
        raise ValueError("Review file membership differs from this frozen panel")
    validate_reviews(context, existing)
    return existing


def update_reviews(context, updates):
    path = context["directory"] / "condition_reviews.json"
    current = read(path); by_id = {r["case_id"]: r for r in current}
    allowed = {"reviewed", "reviewer", "confounds", "verdict", "frame_conditions", "review_targets"}
    for change in updates:
        case_id = change["case_id"]
        if case_id not in by_id or set(change) - allowed - {"case_id"}:
            raise ValueError("Unknown panel case or immutable review field")
        by_id[case_id].update({k: v for k, v in change.items() if k != "case_id"})
        if by_id[case_id]["reviewed"] and not by_id[case_id]["reviewer"].strip():
            raise ValueError("Record a reviewer for an approved condition annotation")
    validate_reviews(context, current); write_json(path, current)
    return current


def render_case(context, case, *, predictions=True):
    sid = case["sample_id"]; path = image_path(context, sid)
    if file_hash(path) != case["image_sha256"]: raise ValueError("Visual review image changed")
    score = context["settings"]["score_cutoff"]
    key = dict(sample=sid, image=case["image_sha256"], score=score,
               predictions=predictions, notes=case.get("verdict", ""), targets=case.get("review_targets", {}))
    destination = context["directory"] / "visuals" / (case["case_id"] + "_" + digest(key)[:8] + ".png")
    if destination.exists(): return destination
    image = Image.open(path).convert("RGB")
    if predictions:
        fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
        axes = axes.ravel(); model_axes = list(zip(axes[1:5], METHODS))
    else:
        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
        axes = [ax]; model_axes = []
    record = context["lookup"]["original_control"][sid]
    for ax in axes[:5]:
        ax.imshow(image); ax.axis("off")
        for g, b in enumerate(record["gt_boxes"]):
            ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color="cyan", lw=1.4))
            ax.text(b[0], b[1], f"G{g}", color="yellow", fontsize=8, backgroundcolor="black")
    axes[0].set_title("Native GT - inspect the difficulty before predictions")
    for ax, method in model_axes:
        r = context["lookup"][method][sid]
        matches = conditions.match_targets(r, score, .5); assigned = dict(matches)
        ious = conditions.iou_matrix(r["pred_boxes"], r["gt_boxes"])
        for p, (b, confidence) in enumerate(zip(r["pred_boxes"], r["scores"], strict=True)):
            if confidence < score: continue
            colour = "lime" if p in assigned else "magenta"
            ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color=colour, lw=1.4, linestyle="--"))
            suffix = f" G{assigned[p]} IoU {ious[p, assigned[p]]:.2f}" if p in assigned else " unmatched"
            ax.text(b[0], b[3], f"{confidence:.2f}"+suffix, color=colour, fontsize=7, backgroundcolor="black")
        hits75 = len(conditions.match_targets(r, score, .75))
        ax.set_title(f"{LABELS[method]} epoch {context['provenance'][method]['epoch']}\nhits .50/.75: {len(matches)}/{hits75} of {len(r['gt_boxes'])}")
    if predictions:
        axes[5].axis("off")
        notes = (f"{case['case_id']}\n{record['source_id']}\nFrame {record['centre_frame']}\n\n"
                 f"{case.get('verdict', 'Unreviewed candidate')}\n\n"
                 f"Confounds: {case.get('confounds', 'unknown')}\n\n"
                 f"Cyan: native GT\nLime: matched prediction at IoU .50\nMagenta: unmatched prediction\nScore >= {score}\n\n"
                 "One-to-one matching against every GT.\nUnmatched does not prove a false alarm\nwhen the native annotation is incomplete.")
        import textwrap
        axes[5].text(0, 1, "\n".join(textwrap.fill(line, 48) for line in notes.splitlines()), va="top", fontsize=10)
    fig.suptitle(f"{case['case_id']} | {record['video_id']} frame {record['centre_frame']}", fontsize=11)
    destination.parent.mkdir(parents=True, exist_ok=True); fig.savefig(destination, dpi=115); plt.close(fig)
    return destination


def changed_cases(context, counts, frames):
    """Outcome-selected explanations, explicitly separate from benchmark samples."""
    table = counts.loc[counts.target.eq("all")]
    baseline = table.loc[table.method.eq("original_control"), ["sample_id", "hit75", "hit50"]]
    result = []
    for method in METHODS[1:]:
        part = table.loc[table.method.eq(method)].merge(baseline, on="sample_id", suffixes=("", "_control"), validate="one_to_one")
        part["delta"] = part.hit75 - part.hit75_control
        for outcome, eligible in (("improvement", part.loc[part.delta > 0]),
                                  ("regression", part.loc[part.delta < 0]),
                                  ("persistent_miss", part.loc[(part.delta == 0) & (part.hit75 < part.GT)])):
            for source in SOURCES:
                candidates = eligible.loc[eligible.source.eq(source)].copy()
                if candidates.empty: continue
                candidates["rank"] = candidates.sample_id.map(lambda s: digest([context["settings"]["seed"], s]))
                chosen = candidates.sort_values("rank").iloc[0]
                r = context["lookup"][method][chosen.sample_id]
                result.append(dict(case_id=f"CHANGE_{method}_{source}_{outcome}", sample_id=r["sample_id"],
                    source=source, method=method, outcome=outcome, delta_hit75=int(chosen.delta),
                    image_sha256=context["ledger"][r["sample_id"]],
                    verdict=f"{outcome}, selected from changed per-frame recall at IoU .75",
                    scope="outcome-selected explanation; not representative frequency evidence"))
    write_json(context["directory"] / "changed_cases.json", result)
    return result


def plot_overview(context, metrics, curves):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, source in zip(axes, (*SOURCES, "source_macro")):
        part = metrics.loc[metrics.condition.eq("all") & metrics.source.eq(source)].set_index("method").reindex(METHODS)
        ax.bar(range(4), part.AP50_95, color=[COLORS[m] for m in METHODS])
        for i, (_, r) in enumerate(part.iterrows()): ax.text(i, r.AP50_95+.2, f"{r.AP50_95:.2f}", ha="center", fontsize=9)
        ax.set(xticks=range(4), xticklabels=["Control", "Obstruction", "Lighting", "Overlap +\nappearance"],
               ylabel="AP50:95 (%)", title=source, ylim=(0, 65))
        ax.tick_params(axis="x", labelrotation=20)
    fig.savefig(context["directory"] / "overall_comparison.png", dpi=140)
    fig2, axes2 = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, source in zip(axes2, (*SOURCES, "source_macro")):
        for method in METHODS:
            part = curves.loc[curves.source.eq(source) & curves.method.eq(method)]
            ax.plot(part.epoch, part.AP50_95, label=LABELS[method], color=COLORS[method], lw=1.4)
        ax.set(title=source, xlabel="Completed epoch", ylabel="Validation AP50:95 (%)")
    axes2[0].legend(fontsize=8)
    fig2.savefig(context["directory"] / "validation_curves.png", dpi=140)
    return fig, fig2


def plot_conditions(context, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    groups = (*COARSE, "any_small_box_proxy", "any_edge_box_proxy")
    for ax, source in zip(axes, SOURCES):
        part = metrics.loc[metrics.source.eq(source) & metrics.condition.isin(groups) & metrics.method.ne("original_control")]
        pivot = part.pivot(index="condition", columns="method", values="delta_AP50_95").reindex(groups)
        pivot = pivot.reindex(columns=METHODS[1:]).rename(columns=LABELS)
        pivot.plot.barh(ax=ax, color=[COLORS[m] for m in METHODS[1:]]); ax.axvline(0, color="black", lw=.7)
        ax.set(title=source, xlabel="AP50:95 change from control (points)", ylabel="")
    fig.savefig(context["directory"] / "condition_deltas.png", dpi=140)
    return fig


def plot_recordings(context, table):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained", gridspec_kw={"width_ratios": [1, 1.7]})
    for ax, source in zip(axes, SOURCES):
        part = table.loc[table.source.eq(source) & table.method.ne("original_control")]
        pivot = part.pivot(index="component_uid", columns="method", values="delta_AP50_95").reindex(columns=METHODS[1:])
        values = pivot.to_numpy(); limit = max(1, float(np.nanmax(np.abs(values))))
        im = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set(yticks=range(len(pivot)), yticklabels=[s.split("/")[-1] for s in pivot.index],
               xticks=range(3), xticklabels=["Obstruction", "Lighting", "Overlap + appearance"], title=source)
        ax.tick_params(axis="y", labelsize=8); ax.tick_params(axis="x", labelrotation=20)
        if len(pivot) <= 5:
            for y, row in enumerate(values):
                for x, v in enumerate(row): ax.text(x, y, f"{v:+.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax, label="AP50:95 change (points)", shrink=.6)
    fig.savefig(context["directory"] / "recording_deltas.png", dpi=140)
    return fig


def optional_ap_bootstrap(context, frames, *, repetitions=100, max_new_replicates=None):
    """Exact pooled AP per paired recording resample. Slow, opt-in, resumable.

    Duplicate sampled recordings are repeated as distinct images for COCO AP;
    using a set of sample IDs here would silently destroy bootstrap multiplicity.
    """
    result = []; fresh = 0
    for source, part in frames.groupby("source_id", sort=True):
        components = sorted(part.component_uid.unique())
        by_component = {c: part.loc[part.component_uid.eq(c), "sample_id"].tolist() for c in components}
        rng = np.random.default_rng(context["settings"]["seed"])
        for replicate in range(repetitions):
            draw = rng.choice(components, size=len(components), replace=True).tolist()
            key = dict(source=source, replicate=replicate, draw=draw, predictions=context["provenance"])
            path = context["directory"] / "ap_bootstrap" / (digest(key) + ".json")
            if path.exists():
                values = read(path)["records"]
            elif max_new_replicates is not None and fresh >= max_new_replicates:
                continue
            else:
                ids = [sid for component in draw for sid in by_component[component]]
                point = {m: lean.ap_metrics([context["lookup"][m][sid] for sid in ids])["AP50_95"] for m in METHODS}
                values = [dict(source=source, replicate=replicate, method=m, delta_AP50_95=point[m]-point["original_control"])
                          for m in METHODS[1:]]
                write_json(path, dict(identity=key, records=values)); fresh += 1
                print(f"AP bootstrap {source}: {replicate+1}/{repetitions}", flush=True)
            result.extend(values)
    table = pd.DataFrame(result)
    save_csv(table, context["directory"] / "ap_bootstrap_replicates.csv")
    if table.empty: return table
    interval = table.groupby(["source", "method"]).delta_AP50_95.agg(
        replicates="count", lo=lambda v: v.quantile(.025), hi=lambda v: v.quantile(.975)).reset_index()
    interval["caution"] = interval.source.map(lambda s: "fragile: only 3 recording clusters" if s == "chimpact" else "conditional on this seed and validation set")
    return save_csv(interval, context["directory"] / "ap_bootstrap_intervals.csv")
