"""CPU-only, TRAIN-only inventory of conservative temporal visual redundancy.

No detector/model/gradient imports. Candidate removals are bounded by a retained
anchor, not chained through successively different frames. Similarity is not a
guarantee of equal learning value. Nothing edits the frozen training manifest.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import inspect
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import PIL
from PIL import Image

from .mobilenet_condition_comparison import geometry, digest, file_hash, read, write_json

REFERENCE = "notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae"
OUTPUT = "notebooks/work/mobilenet_training_redundancy_artifacts/inventory_v1"
SOURCES = ("chimpact", "panaf500_chimp")
FEATURE_SPEC = dict(scene_RGB=32, chimp_RGB=32, difference_hash=[9, 8], version=1)
PROFILES = {
    "strict": dict(seconds=2., scene_mae=.025, scene_hash=4, crop_mae=.040, crop_hash=4, box_iou=.90, overlap_delta=.05),
    "balanced": dict(seconds=2., scene_mae=.040, scene_hash=8, crop_mae=.060, crop_hash=8, box_iou=.85, overlap_delta=.10),
    "exploratory": dict(seconds=2., scene_mae=.060, scene_hash=12, crop_mae=.090, crop_hash=12, box_iou=.75, overlap_delta=.15),
}
STRATA = ["component_uid", "group", "size_bin", "any_edge"]


def load_train(project):
    project = Path(project).resolve(); reference = project/REFERENCE
    identity = read(reference/"identity.json")
    manifest = reference/"inputs/train.csv"
    rows = pd.read_csv(manifest, keep_default_na=False, float_precision="round_trip")
    for name in ("gt_boxes", "gt_chimp_ids", "instance_uids"):
        rows[name] = rows[name].map(json.loads)
    if set(rows.split) != {"train"} or rows.sample_id.duplicated().any():
        raise ValueError("The inventory admits unique frozen TRAIN frames only")
    # Match the existing pool fingerprint without importing the GPU/model stack.
    canonical = rows.drop(columns=[c for c in ("image_path", "video_path") if c in rows])
    original_fingerprint = sha256(json.dumps(canonical.to_dict("records"), sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()
    if original_fingerprint != identity["train_sha256"]: raise ValueError("Frozen training pool fingerprint differs")
    # Bind both the exact manifest bytes and the original run's declared pool.
    ledger_path = project/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/image_index.json"
    if file_hash(ledger_path) != identity["image_ledger_sha256"]: raise ValueError("Frozen image ledger changed")
    ledger = read(ledger_path)
    if not set(rows.sample_id) <= set(ledger): raise ValueError("Missing image ledger entries")
    validation = pd.read_csv(reference/"inputs/val.csv", usecols=["sample_id", "component_uid", "split"])
    if set(rows.sample_id) & set(validation.sample_id) or set(rows.component_uid) & set(validation.component_uid):
        raise ValueError("Training and validation recording components overlap")
    for row in rows.itertuples():
        if len(row.gt_boxes) != row.num_chimps or len(row.gt_chimp_ids) != row.num_chimps:
            raise ValueError("Training annotation lengths disagree")
    return dict(project=project, reference=reference, rows=rows.reset_index(drop=True), ledger=ledger,
                train_manifest_sha256=file_hash(manifest), declared_train_pool=identity["train_sha256"],
                ledger_sha256=identity["image_ledger_sha256"], config=identity["config"])


def dhash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    bits = np.packbits(pixels[:, 1:] > pixels[:, :-1], bitorder="little")
    return int.from_bytes(bits.tobytes(), "little")


def extract_feature(args):
    row, expected_sha = args
    path = Path(row["image_path"]); data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha: raise ValueError("Frozen JPEG changed: "+row["sample_id"])
    with Image.open(BytesIO(data)) as source:
        if source.size != (int(row["width"]), int(row["height"])): raise ValueError("Native JPEG dimensions differ")
        image = source.convert("RGB")
        scene = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        crops, crop_hashes = [], []
        for b in row["gt_boxes"]:
            crop = image.crop(tuple(float(v) for v in b))
            crops.append(np.asarray(crop.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8))
            crop_hashes.append(dhash(crop))
        return dict(scene=scene, scene_hash=dhash(image), crops=crops, crop_hashes=crop_hashes,
                    file_size=len(data), mtime_ns=path.stat().st_mtime_ns)


def build_features(context, *, workers=4, shard_size=256):
    started = time.perf_counter(); rows = context["rows"].to_dict("records")
    feature_code = sha256((inspect.getsource(dhash)+inspect.getsource(extract_feature)).encode()).hexdigest()
    identity = dict(spec=FEATURE_SPEC, code=feature_code, manifest=context["train_manifest_sha256"],
                    ledger=context["ledger_sha256"], Pillow=PIL.__version__, numpy=np.__version__)
    directory = context["project"]/OUTPUT/"features"/digest(identity)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    scenes, scene_hashes, all_crops, all_hashes, offsets = [], [], [], [], [0]
    fresh = reused = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(rows), shard_size):
            group = rows[start:start+shard_size]
            path = directory/f"{start:08d}.npz"; meta_path = path.with_suffix(".json")
            valid = False
            if path.exists() and meta_path.exists():
                meta = read(meta_path)
                valid = meta["identity"] == digest(identity) and meta["sample_ids"] == [r["sample_id"] for r in group]
                if valid:
                    valid = all(Path(r["image_path"]).stat().st_size == stamp[0]
                                and Path(r["image_path"]).stat().st_mtime_ns == stamp[1]
                                for r, stamp in zip(group, meta["stamps"], strict=True))
            if not valid:
                results = list(executor.map(extract_feature, ((r, context["ledger"][r["sample_id"]]) for r in group)))
                local_offsets = [0]
                for f in results: local_offsets.append(local_offsets[-1]+len(f["crops"]))
                crop_arrays = [c for f in results for c in f["crops"]]
                np.savez_compressed(path, scene=np.stack([f["scene"] for f in results]),
                    scene_hash=np.asarray([f["scene_hash"] for f in results], dtype=np.uint64),
                    crops=np.stack(crop_arrays) if crop_arrays else np.empty((0, 32, 32, 3), dtype=np.uint8),
                    crop_hash=np.asarray([h for f in results for h in f["crop_hashes"]], dtype=np.uint64),
                    offsets=np.asarray(local_offsets, dtype=np.int32))
                write_json(meta_path, dict(identity=digest(identity), sample_ids=[r["sample_id"] for r in group],
                    stamps=[[f["file_size"], f["mtime_ns"]] for f in results], verified_JPEG_sha256=True,
                    npz_sha256=file_hash(path)))
                fresh += len(group)
            else: reused += len(group)
            meta = read(meta_path)
            if file_hash(path) != meta["npz_sha256"]: raise ValueError("Feature shard changed")
            with np.load(path, allow_pickle=False) as saved:
                scenes.append(saved["scene"]); scene_hashes.append(saved["scene_hash"])
                cached_crops, cached_hashes, cached_offsets = saved["crops"], saved["crop_hash"], saved["offsets"]
                for i in range(len(group)):
                    lo, hi = cached_offsets[i:i+2]
                    all_crops.append(cached_crops[lo:hi].copy()); all_hashes.append(cached_hashes[lo:hi].copy())
                    offsets.append(offsets[-1]+int(hi-lo))
            if start % (shard_size*8) == 0: print(f"CPU image inventory {min(start+shard_size,len(rows))}/{len(rows)}; fresh {fresh}, cached {reused}", flush=True)
    return dict(scene=np.concatenate(scenes), scene_hash=np.concatenate(scene_hashes), crops=all_crops, crop_hash=all_hashes,
                identity=identity, directory=directory, elapsed_seconds=time.perf_counter()-started,
                freshly_verified_images=fresh, cached_images=reused)


def metadata(rows):
    result = rows.drop(columns=["gt_boxes", "gt_chimp_ids", "instance_uids"]).copy()
    values = [geometry(r.gt_boxes, r.width, r.height) for r in rows.itertuples()]
    for key in values[0]:
        if not key.startswith("target_"): result[key] = [g[key] for g in values]
    result["ids_usable"] = [len(set(ids)) == len(ids) == len(boxes)
                            for ids, boxes in zip(rows.gt_chimp_ids, rows.gt_boxes, strict=True)]
    return result


def compare(a, b, rows, meta, features):
    """Compare one candidate to its retained anchor, tracking the SAME animals."""
    left, right = rows.iloc[a], rows.iloc[b]
    ma, mb = meta.iloc[a], meta.iloc[b]
    reasons = []
    if left.video_id != right.video_id: reasons.append("different_video")
    elapsed = abs(float(right.timestamp_seconds)-float(left.timestamp_seconds))
    if (left.width, left.height) != (right.width, right.height): reasons.append("different_dimensions")
    if ma.n_gt != mb.n_gt: reasons.append("chimp_count_changed")
    if ma.group != mb.group or ma.size_bin != mb.size_bin or ma.any_edge != mb.any_edge:
        reasons.append("condition_or_size_or_edge_changed")
    ids_a, ids_b = list(left.gt_chimp_ids), list(right.gt_chimp_ids)
    identity_ok = bool(ma.ids_usable and mb.ids_usable and set(ids_a) == set(ids_b))
    if not identity_ok: reasons.append("annotated_identity_set_changed_or_unusable")
    scene_mae = float(np.abs(features["scene"][a].astype(np.int16)-features["scene"][b].astype(np.int16)).mean()/255)
    scene_hash = (int(features["scene_hash"][a]) ^ int(features["scene_hash"][b])).bit_count()
    crop_mae, crop_hash, min_iou, worst = 0., 0, 1., -1
    if identity_ok and ids_a:
        order = [ids_b.index(identity) for identity in ids_a]
        ca = features["crops"][a]; cb = features["crops"][b][order]
        differences = np.abs(ca.astype(np.int16)-cb.astype(np.int16)).mean(axis=(1,2,3))/255
        crop_mae = float(differences.max()); worst = int(differences.argmax())
        crop_hash = max((int(x) ^ int(y)).bit_count() for x, y in zip(features["crop_hash"][a], features["crop_hash"][b][order], strict=True))
        ba, bb = np.asarray(left.gt_boxes, float), np.asarray(right.gt_boxes, float)[order]
        intersection = np.maximum(np.minimum(ba[:, 2:], bb[:, 2:])-np.maximum(ba[:, :2], bb[:, :2]), 0).prod(1)
        union = np.maximum(ba[:, 2:]-ba[:, :2], 0).prod(1)+np.maximum(bb[:, 2:]-bb[:, :2], 0).prod(1)-intersection
        min_iou = float((intersection/np.maximum(union, 1e-9)).min())
    elif not identity_ok:
        crop_mae = 1.; crop_hash = 64; min_iou = 0.
    return dict(anchor_index=int(a), candidate_index=int(b), seconds=elapsed, structural_ok=not reasons,
        structural_reasons=";".join(reasons) or "same_annotation_structure", scene_mae=scene_mae, scene_hash=scene_hash,
        crop_mae=crop_mae, crop_hash=crop_hash, min_box_iou=min_iou,
        overlap_delta=abs(float(ma.max_iom)-float(mb.max_iom)), small_target=bool(ma.any_small or mb.any_small),
        worst_crop_index=worst)


def accepts(pair, settings):
    if not pair["structural_ok"] or pair["seconds"] > settings["seconds"]+1e-8: return False
    # Small visible targets get the strict profile's safeguards in EVERY profile.
    limits = settings if not pair["small_target"] else {
        k: min(settings[k], PROFILES["strict"][k]) if k not in ("box_iou", "seconds") else
           max(settings[k], PROFILES["strict"][k]) if k == "box_iou" else settings[k] for k in settings}
    return (pair["scene_mae"] <= limits["scene_mae"] and pair["scene_hash"] <= limits["scene_hash"]
        and pair["crop_mae"] <= limits["crop_mae"] and pair["crop_hash"] <= limits["crop_hash"]
        and pair["min_box_iou"] >= limits["box_iou"] and pair["overlap_delta"] <= limits["overlap_delta"])


def cluster_profile(rows, meta, features, name):
    settings = PROFILES[name]; assignments, pair_rows = [], []
    for video, indices in rows.groupby("video_id", sort=True).groups.items():
        order = sorted(indices, key=lambda i: (float(rows.iloc[i].timestamp_seconds), int(rows.iloc[i].centre_frame)))
        anchor = None
        for index in order:
            pair = None if anchor is None else compare(anchor, index, rows, meta, features)
            merge = pair is not None and accepts(pair, settings)
            if pair is not None:
                pair_rows.append(pair | dict(profile=name, source=rows.iloc[index].source_id, candidate_merge=merge))
            if not merge: anchor = index
            assignments.append(dict(index=int(index), sample_id=rows.iloc[index].sample_id, profile=name,
                source=rows.iloc[index].source_id, video_id=video, component_uid=rows.iloc[index].component_uid,
                anchor_index=int(anchor), anchor_id=rows.iloc[anchor].sample_id, retained_anchor=not merge,
                group=meta.iloc[index].group, size_bin=meta.iloc[index].size_bin,
                any_edge=bool(meta.iloc[index].any_edge), any_small=bool(meta.iloc[index].any_small)))
    return pd.DataFrame(assignments), pd.DataFrame(pair_rows)


def allocate(capacities, budget):
    """Proportional quotas, min one per occupied stratum, capped by capacity."""
    capacities = dict(sorted(capacities.items()))
    if budget < len(capacities) or budget > sum(capacities.values()):
        raise ValueError("Budget cannot cover the occupied strata without repetition")
    result = {key: 1 for key in capacities}; remaining = budget-len(result)
    while remaining:
        room = {key: capacities[key]-result[key] for key in capacities if capacities[key] > result[key]}
        total = sum(room.values()); quotas = {key: remaining*value/total for key, value in room.items()}
        for key, q in quotas.items():
            count = int(q); result[key] += count; remaining -= count
        for key in sorted(room, key=lambda k: (-(quotas[k]-int(quotas[k])), str(k))):
            if remaining and result[key] < capacities[key]: result[key] += 1; remaining -= 1
    return result


def hit_probability(population, draws, cluster_size):
    """Uniform draws WITHOUT replacement; exact finite-population coverage."""
    if draws <= 0: return 0.
    if draws > population-cluster_size: return 1.
    miss = 1.
    for j in range(cluster_size): miss *= (population-draws-j)/(population-j)
    return 1.-miss


def _round_robin_anchors(group, rows, count):
    queues = []
    anchors = group.loc[group.retained_anchor]
    for video, part in anchors.groupby("video_id", sort=True):
        indices = part.anchor_index.tolist()
        indices.sort(key=lambda i: float(rows.iloc[i].timestamp_seconds))
        # Evenly spaced order, rather than filling from the first seconds.
        distributed = []
        pending = [(0, len(indices))]
        while pending:
            lo, hi = pending.pop(0)
            if lo >= hi: continue
            mid = (lo+hi)//2; distributed.append(indices[mid])
            pending.extend([(lo, mid), (mid+1, hi)])
        queues.append(deque(distributed))
    result = []
    while queues and len(result) < count:
        for queue in list(queues):
            if len(result) >= count: break
            result.append(queue.popleft())
            if not queue: queues.remove(queue)
    return result


def budget_inventory(context, rows, meta, assignments, fraction, seed=42):
    full_draws = int(context["config"]["draws_per_epoch"])
    batch = int(context["config"]["effective_batch"])
    total = int(full_draws*fraction)//batch*batch
    per_source = total//2; rng = np.random.default_rng(seed)
    summaries, selected_rows, coverage_rows = [], [], []
    for source in SOURCES:
        part = assignments.loc[assignments.source.eq(source)].copy()
        part["stratum"] = [tuple(x) for x in part[STRATA].itertuples(index=False, name=None)]
        grouped = {key: group for key, group in part.groupby("stratum", sort=True)}
        quotas = allocate({key: len(g) for key, g in grouped.items()}, per_source)
        original_expected = reduced_random_expected = diverse_expected = ideal_bound = 0.
        source_n = len(part); source_k = part.anchor_id.nunique()
        random_indices, diverse_indices = [], []
        for key, group in grouped.items():
            q = quotas[key]; n = len(group); sizes = group.groupby("anchor_index").size().to_dict()
            random_pick = rng.choice(group["index"].to_numpy(), size=q, replace=False).tolist()
            core = _round_robin_anchors(group, rows, min(int(.8*q), len(sizes)))
            core_set = set(core)
            remainder = [i for i in group["index"] if i not in core_set]
            exploration = rng.choice(remainder, size=q-len(core), replace=False).tolist()
            diverse_pick = core+exploration
            random_indices.extend(random_pick); diverse_indices.extend(diverse_pick)
            for size in sizes.values():
                original_expected += 1.-(1.-.5*size/source_n)**full_draws
                reduced_random_expected += hit_probability(n, q, size)
            chosen_clusters = set(core)
            diverse_expected += len(core)+sum(hit_probability(n-len(core), q-len(core), size)
                for anchor, size in sizes.items() if anchor not in chosen_clusters)
            ideal_bound += min(q, len(sizes))
            coverage_rows.append(dict(profile=part.iloc[0].profile, fraction=fraction, source=source,
                component_uid=key[0], group=key[1], size_bin=key[2], any_edge=key[3], original_frames=n,
                cluster_count=len(sizes), quota=q, diversity_core=len(core)))
        lookup = part.set_index("index")
        random_seen = lookup.loc[random_indices].anchor_id.nunique()
        diverse_seen = lookup.loc[diverse_indices].anchor_id.nunique()
        summaries.append(dict(profile=part.iloc[0].profile, requested_fraction=fraction, total_draws=total,
            optimizer_updates=total//batch, source=source, original_frames=source_n, clusters=source_k,
            quota_per_source=per_source, full_native_expected_clusters=original_expected,
            reduced_random_expected_clusters=reduced_random_expected, diversity_expected_clusters=diverse_expected,
            stratified_best_case_clusters=ideal_bound, random_seed42_clusters=random_seen, diverse_seed42_clusters=diverse_seen,
            diversity_vs_full_native_percent=100*diverse_expected/original_expected,
            best_case_vs_full_native_percent=100*ideal_bound/original_expected,
            original_recordings=part.component_uid.nunique(),
            selected_recordings=lookup.loc[diverse_indices].component_uid.nunique()))
        for arm, indices in [("random", random_indices), ("diversity_plus_exploration", diverse_indices)]:
            for i in indices:
                selected_rows.append(dict(profile=part.iloc[0].profile, fraction=fraction, arm=arm, source=source,
                    sample_id=rows.iloc[i].sample_id, index=int(i), anchor_id=lookup.loc[i, "anchor_id"]))
    return pd.DataFrame(summaries), pd.DataFrame(selected_rows), pd.DataFrame(coverage_rows)


def run(project):
    started = time.perf_counter(); context = load_train(project)
    features = build_features(context)
    rows, meta = context["rows"], metadata(context["rows"])
    protocol = dict(schema=1, code=file_hash(__file__), train_manifest=context["train_manifest_sha256"],
        declared_train_pool=context["declared_train_pool"], image_ledger=context["ledger_sha256"],
        feature_identity=features["identity"], profiles=PROFILES, seed=42, budget_fractions=[.5, .75],
        source_balance=.5, diversity_share=.8, quota_strata=STRATA,
        scope="TRAIN-only pixels and annotations; validation metadata used only to check disjoint groups",
        meaning="visual redundancy proxy, not learning equivalence or a measured training speedup")
    root = context["project"]/OUTPUT; directory = root/"reports"/digest(protocol)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/"identity.json", protocol)
    if not (directory/"complete.json").exists():
        meta.to_csv(directory/"frame_inventory.csv", index=False)
        summaries, pair_tables, cluster_tables, budgets, selections, coverage = [], [], [], [], [], []
        for name in PROFILES:
            print("Comparing conservative temporal anchors:", name, flush=True)
            clusters, pairs = cluster_profile(rows, meta, features, name)
            cluster_tables.append(clusters); pair_tables.append(pairs)
            for source, group in clusters.groupby("source"):
                sizes = group.groupby("anchor_id").size()
                summaries.append(dict(profile=name, source=source, frames=len(group), retained_anchors=len(sizes),
                    candidate_redundant_frames=int(len(group)-len(sizes)), candidate_redundant_percent=100*(len(group)-len(sizes))/len(group),
                    median_cluster_size=float(sizes.median()), max_cluster_size=int(sizes.max()),
                    recordings=group.component_uid.nunique(), clips=group.video_id.nunique()))
            for fraction in (.5, .75):
                b, s, c = budget_inventory(context, rows, meta, clusters, fraction)
                budgets.append(b); selections.append(s); coverage.append(c)
        pd.DataFrame(summaries).to_csv(directory/"redundancy_summary.csv", index=False)
        pd.concat(pair_tables, ignore_index=True).to_csv(directory/"anchor_pair_metrics.csv", index=False)
        pd.concat(cluster_tables, ignore_index=True).to_csv(directory/"cluster_assignments.csv", index=False)
        pd.concat(budgets, ignore_index=True).to_csv(directory/"budget_projection.csv", index=False)
        pd.concat(selections, ignore_index=True).to_csv(directory/"candidate_selection_preview.csv", index=False)
        pd.concat(coverage, ignore_index=True).to_csv(directory/"quota_coverage.csv", index=False)
        timing = pd.read_csv(context["reference"]/"models/ranking/history.csv")
        train_seconds, val_seconds = float(timing.train_seconds.sum()), float(timing.val_seconds.sum())
        projections = []
        for fraction in (.5, .75):
            total = int(context["config"]["draws_per_epoch"]*fraction)//int(context["config"]["effective_batch"])*int(context["config"]["effective_batch"])
            actual = total/context["config"]["draws_per_epoch"]
            projected = actual*train_seconds+val_seconds
            projections.append(dict(requested_fraction=fraction, actual_fraction=actual,
                historical_training_seconds=train_seconds, historical_validation_seconds=val_seconds,
                projected_train_plus_validation_seconds=projected,
                projected_saving_percent=100*(1-projected/(train_seconds+val_seconds)),
                meaning="linear projection at same epoch count and validation cadence; not measured speedup; excludes selection overhead"))
        pd.DataFrame(projections).to_csv(directory/"runtime_projection.csv", index=False)
        write_json(directory/"complete.json", dict(identity=digest(protocol), frames=len(rows),
            feature_seconds=features["elapsed_seconds"], freshly_verified_images=features["freshly_verified_images"],
            cached_images=features["cached_images"], total_inventory_seconds=time.perf_counter()-started,
            detector_forwards=0, optimizer_steps=0, torch_imported="torch" in sys.modules,
            feature_directory=str(features["directory"])))
    write_json(root/"LATEST.json", dict(directory=str(directory), identity=digest(protocol)))
    return open_report(context["project"])


def open_report(project):
    project = Path(project).resolve(); root = project/OUTPUT
    pointer = read(root/"LATEST.json"); directory = Path(pointer["directory"])
    if not directory.exists(): directory = root/"reports"/directory.name
    identity = read(directory/"identity.json"); status = read(directory/"complete.json")
    if identity["code"] != file_hash(__file__) or digest(identity) != pointer["identity"] or status["identity"] != pointer["identity"]:
        raise ValueError("Inventory helper/identity changed; rebuild this CPU-only report")
    result = dict(project=project, directory=directory, identity=identity, status=status)
    for name in ("frame_inventory", "redundancy_summary", "anchor_pair_metrics", "cluster_assignments", "budget_projection",
                 "candidate_selection_preview", "quota_coverage", "runtime_projection"):
        result[name] = pd.read_csv(directory/(name+".csv"))
    return result
