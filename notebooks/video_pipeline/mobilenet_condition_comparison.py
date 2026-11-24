"""Read-only, cached-prediction condition audit of the completed MobileNet runs.

Geometry supplies reproducible *proxies*, never occlusion annotations. AP always
uses every GT and cached detection in a selected image. No model is constructed.
"""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

SOURCES = ("chimpact", "panaf500_chimp")
GROUPS = ("empty", "single", "two_separated", "crowded_separated",
          "light_box_intersection", "substantial_box_overlap")
DEFAULT_RUN = "notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae"
CONTROL_SHA = "17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load(project, run_dir=None):
    """Validate and load existing validation caches. Never fall back to inference."""
    from . import detector_benchmark as bench, detector_compat as compat
    from . import mobilenet_sampling_experiment as lean
    project = Path(project).resolve()
    run = Path(run_dir).resolve() if run_dir else project/DEFAULT_RUN
    identity = read(run/"identity.json")
    rows = bench.data.load_manifest(run/"inputs/val.csv")
    if compat.pool_fingerprint(rows) != identity["val_sha256"]:
        raise ValueError("Validation manifest changed")
    provenance = read(run/"historical_reference_provenance.json")
    original = Path(provenance["cache"])
    if not original.is_file():
        # Support relocating the checkout without weakening the saved hash check.
        original = project/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/14274c74e47a/models/fasterrcnn_mobile/prediction_cache"/(CONTROL_SHA+".json")
    if file_hash(original) != provenance["sha256"]:
        raise ValueError("Historical prediction file changed")
    payload = read(original)
    if (payload["identity"]["checkpoint"] != CONTROL_SHA
            or payload["identity"]["samples"] != identity["val_sha256"]
            or payload["identity"]["config"] != identity["config"]):
        raise ValueError("Historical predictions do not belong to this experiment")
    prediction_dir = run/"predictions/ranking/epoch_0020/val"
    pred_id = read(prediction_dir/"identity.json")
    if (pred_id["samples"] != identity["val_sha256"] or pred_id["epoch"] != 20
            or pred_id["run"] != bench.rf.digest(identity)):
        raise ValueError("Unexpected ranking prediction identity")
    predictions = {"original_control": payload["records"], "ranking": []}
    shard_hashes = []
    for shard in sorted((prediction_dir/"shards").glob("*.json")):
        part = read(shard)
        if part["identity"] != bench.rf.digest(pred_id):
            raise ValueError("Foreign prediction shard: "+str(shard))
        predictions["ranking"].extend(part["records"])
        shard_hashes.append(file_hash(shard))
    # Coverage, GT, dimensions, ordering and finiteness checks from the experiment.
    for records in predictions.values():
        lean._verify_records(records, rows)
    ledger_path = project/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/image_index.json"
    if file_hash(ledger_path) != identity["image_ledger_sha256"]:
        raise ValueError("Image ledger changed")
    return dict(project=project, run=run, rows=rows, predictions=predictions,
                lookup={m: {r["sample_id"]: r for r in records} for m, records in predictions.items()},
                ledger=read(ledger_path), identity=identity,
                cache_id=dict(control=provenance["sha256"], ranking=digest(shard_hashes),
                              ranking_weights=pred_id["weights"], validation=identity["val_sha256"]))


def geometry(boxes, width, height):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4); n = len(b)
    area = np.prod(np.maximum(b[:, 2:]-b[:, :2], 0), axis=1)
    relative = area/(width*height)
    intersection = np.prod(np.maximum(np.minimum(b[:, None, 2:], b[None, :, 2:])
                                     - np.maximum(b[:, None, :2], b[None, :, :2]), 0), axis=2)
    np.fill_diagonal(intersection, 0)
    iom = intersection/np.maximum(np.minimum(area[:, None], area[None, :]), 1e-9)
    maximum = float(iom.max()) if n else 0.
    edge = ((b[:, 0] <= .01*width) | (b[:, 1] <= .01*height)
            | (b[:, 2] >= .99*width) | (b[:, 3] >= .99*height))
    group = ("empty" if n == 0 else "single" if n == 1 else
             "substantial_box_overlap" if maximum >= .3 else
             "light_box_intersection" if maximum > 0 else
             "two_separated" if n == 2 else "crowded_separated")
    minimum = float(relative.min()) if n else 0.
    return dict(n_gt=n, group=group, max_iom=maximum, min_area=minimum,
                median_area=float(np.median(relative)) if n else 0.,
                any_small=bool((relative < .01).any()), any_edge=bool(edge.any()),
                size_bin=("empty" if n == 0 else "<1%" if minimum < .01 else
                          "1-4%" if minimum < .04 else ">=4%"),
                count_bin=str(n) if n < 3 else "3-4" if n < 5 else "5+",
                target_overlap=(iom.max(axis=1) >= .3).tolist() if n else [],
                target_small=(relative < .01).tolist(), target_edge=edge.tolist())


def spaced_ids(rows, seconds=.4):
    """Analysis-only temporal spacing; never changes validation or its saved AP."""
    selected = []
    for _, video in rows.groupby("video_id", sort=True):
        last = -np.inf
        for row in video.sort_values(["timestamp_seconds", "centre_frame", "sample_id"]).itertuples():
            if row.timestamp_seconds-last >= seconds-1e-6:
                selected.append(row.sample_id); last = row.timestamp_seconds
    return selected


def _photometry(args):
    row, ledger = args
    path = Path(row.image_path)
    if file_hash(path) != ledger[row.sample_id]:
        raise ValueError("Image changed: "+str(path))
    with Image.open(path) as image:
        image.draft("RGB", (64, 64)); image.thumbnail((64, 64))
        rgb = np.asarray(image.convert("RGB"), dtype=float)/255
    luma = rgb @ np.array([.2126, .7152, .0722])
    mean = float(luma.mean())
    return dict(sample_id=row.sample_id, mean_luma=mean,
                light_bin="dim" if mean < .25 else "mid" if mean < .5 else "bright")


def frame_table(context):
    rows = context["rows"]
    records = []
    for row in rows.itertuples():
        records.append(dict(sample_id=row.sample_id, source=row.source_id, video_id=row.video_id,
            component_uid=row.component_uid, centre_frame=row.centre_frame,
            **{k: v for k, v in geometry(row.gt_boxes, row.width, row.height).items()
               if not k.startswith("target_")}))
    table = pd.DataFrame(records)
    ids = set(spaced_ids(rows)); table["spaced_pool"] = table.sample_id.isin(ids)
    path = context["run"]/"reports/condition_comparison/photometry.json"
    key = dict(validation=context["cache_id"]["validation"], samples=digest(sorted(ids)),
               ledger=context["identity"]["image_ledger_sha256"], version=1)
    if path.exists() and read(path)["identity"] == key:
        light = read(path)["records"]
    else:
        chosen = rows.loc[rows.sample_id.isin(ids)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            light = list(pool.map(_photometry, ((r, context["ledger"]) for r in chosen.itertuples())))
        write_json(path, dict(identity=key, records=light))
    return table.merge(pd.DataFrame(light), on="sample_id", how="left", validate="one_to_one")


def balanced_pick(table, count, seed):
    """Round-robin components, then videos, then shuffled frames; no predictions."""
    rng = np.random.default_rng(seed)
    queues = {}
    for component, group in table.groupby("component_uid", sort=True):
        videos = []
        for _, video in group.groupby("video_id", sort=True):
            videos.append(deque(rng.permutation(sorted(video.sample_id)).tolist()))
        rng.shuffle(videos)
        queues[component] = deque(videos)
    components = deque(sorted(queues)); rng.shuffle(components)
    selected = []
    while len(selected) < count and components:
        component = components.popleft(); videos = queues[component]
        frames = videos.popleft(); selected.append(frames.popleft())
        if frames: videos.append(frames)
        if videos: components.append(component)
    return selected


def matched_ids(table, seed=42, strict=False):
    """Coarsened exact matching, restricted to shared measured support."""
    keys = ["group", "count_bin", "size_bin"]
    if strict: keys += ["any_edge", "light_bin"]
    selections, coverage = [], []
    for cell, group in table.groupby(keys, sort=True):
        counts = group.groupby("source").size().reindex(SOURCES, fill_value=0)
        take = int(counts.min())
        coverage.append(dict(cell=str(cell), chimpact=int(counts.iloc[0]), panaf=int(counts.iloc[1]),
                             retained_per_source=take))
        for source in SOURCES:
            selections.extend(balanced_pick(group.loc[group.source.eq(source)], take, seed))
    return selections, pd.DataFrame(coverage)


def _ap(context, ids, method):
    from .mobilenet_sampling_experiment import ap_metrics
    ids = sorted(ids)
    key = dict(predictions=context["cache_id"], ids=digest(ids), method=method, metric="COCO_all_GT_max100_v1")
    path = context["run"]/"reports/condition_comparison/metric_cache"/(digest(key)+".json")
    if path.exists(): return read(path)["metrics"]
    print(f"Scoring {method}: {len(ids)} frames", flush=True)
    metrics = ap_metrics([context["lookup"][method][s] for s in ids])
    metrics = {k: float(v) if np.isfinite(v) else None for k, v in metrics.items()}
    write_json(path, dict(identity=key, metrics=metrics))
    return metrics


def score_subsets(context, frames, subsets):
    result = []
    for name, ids in subsets.items():
        chosen = frames.loc[frames.sample_id.isin(ids)]
        # Overall mixed-condition AP is recomputed, not averaged across strata.
        for condition in ("all", *GROUPS):
            group = chosen if condition == "all" else chosen.loc[chosen.group.eq(condition)]
            for source in SOURCES:
                part = group.loc[group.source.eq(source)]
                if part.empty: continue
                support = "limited" if part.component_uid.nunique() < 3 or len(part) < 30 else "descriptive"
                for method in context["predictions"]:
                    result.append(dict(subset=name, condition=condition, source=source, method=method,
                        frames=len(part), GT=int(part.n_gt.sum()), videos=part.video_id.nunique(),
                        recordings=part.component_uid.nunique(), support=support,
                        **_ap(context, part.sample_id.tolist(), method)))
    return pd.DataFrame(result)


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    inter = np.prod(np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:])
                              - np.maximum(a[:, None, :2], b[None, :, :2]), 0), axis=2)
    area_a = np.prod(np.maximum(a[:, 2:]-a[:, :2], 0), axis=1)
    area_b = np.prod(np.maximum(b[:, 2:]-b[:, :2], 0), axis=1)
    return inter/np.maximum(area_a[:, None]+area_b[None, :]-inter, 1e-9)


def match_targets(record, score=.5, iou=.5):
    """Match against ALL GT before inspecting target difficulty (avoids stealing)."""
    from .detector_pipeline_audit import _score_matches
    scores = np.asarray(record["scores"])
    selected = np.flatnonzero(scores >= score)
    matrix = iou_matrix(np.asarray(record["pred_boxes"]).reshape(-1, 4)[selected], record["gt_boxes"])
    pairs = _score_matches(matrix, scores[selected], iou)
    return [(int(selected[p]), g) for p, g in pairs]


def target_statistics(context, frames):
    """Recording-level evidence; intervals resample recordings, not frames."""
    counts = []
    rows = context["rows"].set_index("sample_id")
    for f in frames.loc[frames.spaced_pool].itertuples():
        row = rows.loc[f.sample_id]
        flags = geometry(row.gt_boxes, row.width, row.height)
        masks = dict(all=np.ones(f.n_gt, bool), box_overlap=np.asarray(flags["target_overlap"], bool),
            no_box_overlap=~np.asarray(flags["target_overlap"], bool),
            small=np.asarray(flags["target_small"], bool), edge=np.asarray(flags["target_edge"], bool))
        for method in context["predictions"]:
            record = context["lookup"][method][f.sample_id]
            for cutoff in (.001, .5):
                hits = {}
                for threshold in (.5, .75):
                    found = np.zeros(f.n_gt, bool)
                    for _, g in match_targets(record, cutoff, threshold): found[g] = True
                    hits[threshold] = found
                for target, mask in masks.items():
                    if not mask.any(): continue
                    counts.append(dict(source=f.source, component_uid=f.component_uid, method=method,
                        score_cutoff=cutoff, target=target, GT=int(mask.sum()),
                        hit50=int((hits[.5]&mask).sum()), hit75=int((hits[.75]&mask).sum())))
    per_recording = pd.DataFrame(counts).groupby(
        ["source", "component_uid", "method", "score_cutoff", "target"], as_index=False)[["GT", "hit50", "hit75"]].sum()
    summary = []
    for key, part in per_recording.groupby(["source", "method", "score_cutoff", "target"], sort=True):
        row = dict(zip(["source", "method", "score_cutoff", "target"], key))
        row.update(GT=int(part.GT.sum()), recordings=len(part))
        rng = np.random.default_rng(42)
        picks = rng.integers(len(part), size=(1000, len(part)))
        for suffix in ("50", "75"):
            numerator = part["hit"+suffix].to_numpy(); denominator = part.GT.to_numpy()
            row["recall"+suffix] = 100*numerator.sum()/denominator.sum()
            # With only one recording, don't present a zero-width pseudo CI.
            bounds = np.percentile(100*numerator[picks].sum(1)/denominator[picks].sum(1), [2.5, 97.5]) if len(part) >= 3 else [np.nan, np.nan]
            row["recall"+suffix+"_lo"], row["recall"+suffix+"_hi"] = bounds
        summary.append(row)
    return per_recording, pd.DataFrame(summary)


def build(project, run_dir=None):
    """Build a bounded CPU-only study using two frozen selected-epoch caches."""
    context = load(project, run_dir)
    key = dict(schema=1, code=file_hash(__file__), caches=context["cache_id"],
               spacing_seconds=.4, seed=42, matched_on=["group", "count_bin", "min_area_bin"],
               strict_extra=["edge", "mean_luma_bin"])
    root = context["run"]/"reports/condition_comparison"; directory = root/digest(key)[:16]
    if (directory/"complete.json").exists():
        write_json(root/"LATEST.json", dict(directory=str(directory), identity=key))
        return open_report(context["project"], context["run"])
    directory.mkdir(parents=True, exist_ok=True)
    frames = frame_table(context); pool = frames.loc[frames.spaced_pool].copy()
    matched, support = matched_ids(pool)
    strict, strict_support = matched_ids(pool, strict=True)
    subsets = dict(spaced=pool.sample_id.tolist(), matched=matched, matched_strict=strict)
    frames.to_csv(directory/"frames.csv", index=False)
    support.to_csv(directory/"matching_support.csv", index=False)
    strict_support.to_csv(directory/"strict_matching_support.csv", index=False)
    write_json(directory/"selected_ids.json", subsets)
    score_subsets(context, frames, subsets).to_csv(directory/"metrics.csv", index=False)
    # A few alternative matches check whether one seeded selection drives the gap.
    # These are sensitivity checks, NOT independent replications or AP intervals.
    sensitivity = []
    for seed in (42, 43, 44):
        ids, _ = matched_ids(pool, seed=seed, strict=True)
        for source in SOURCES:
            part = pool.loc[pool.sample_id.isin(ids) & pool.source.eq(source)]
            for method in context["predictions"]:
                sensitivity.append(dict(seed=seed, source=source, method=method, frames=len(part),
                                        **_ap(context, part.sample_id.tolist(), method)))
    pd.DataFrame(sensitivity).to_csv(directory/"matching_sensitivity.csv", index=False)
    recordings, recall = target_statistics(context, frames)
    recordings.to_csv(directory/"recording_recall.csv", index=False)
    recall.to_csv(directory/"target_recall.csv", index=False)
    write_json(directory/"complete.json", key)
    write_json(root/"LATEST.json", dict(directory=str(directory), identity=key))
    return open_report(context["project"], context["run"])


def open_report(project, run_dir=None):
    project = Path(project).resolve(); run = Path(run_dir).resolve() if run_dir else project/DEFAULT_RUN
    pointer = read(run/"reports/condition_comparison/LATEST.json")
    directory = Path(pointer["directory"])
    if not directory.exists(): directory = run/"reports/condition_comparison"/directory.name
    if read(directory/"complete.json") != pointer["identity"]:
        raise ValueError("Incomplete/mismatched condition report")
    if pointer["identity"]["code"] != file_hash(__file__):
        raise ValueError("Condition helper changed; set BUILD_CONDITION_REPORT=True to rebuild the audit")
    result = dict(project=project, run=run, directory=directory, identity=pointer["identity"])
    for name in ("frames", "metrics", "target_recall", "recording_recall", "matching_support", "strict_matching_support", "matching_sensitivity"):
        result[name] = pd.read_csv(directory/(name+".csv"))
    result["selected_ids"] = read(directory/"selected_ids.json")
    return result


def overview(report):
    pieces = []
    for scope, frame in [("full_validation", report["frames"]),
                         ("spaced_pool", report["frames"].loc[report["frames"].spaced_pool])]:
        for (source, group), part in frame.groupby(["source", "group"]):
            pieces.append(dict(scope=scope, source=source, condition=group, frames=len(part),
                percent_frames=100*len(part)/len(frame.loc[frame.source.eq(source)]),
                GT=int(part.n_gt.sum()), recordings=part.component_uid.nunique(),
                any_small_percent=100*part.any_small.mean(), any_edge_percent=100*part.any_edge.mean()))
    return pd.DataFrame(pieces)


def source_gaps(report):
    table = report["metrics"]
    values = table.pivot(index=["subset", "condition", "method"], columns="source", values="AP50_95").reset_index()
    values["PanAf_minus_ChimpACT_pp"] = values["panaf500_chimp"]-values["chimpact"]
    return values


def plot_report(report):
    overview_table = overview(report)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    frequencies = overview_table.loc[overview_table.scope.eq("spaced_pool")].pivot(index="condition", columns="source", values="percent_frames").reindex(GROUPS).fillna(0)
    frequencies.plot.barh(ax=axes[0]); axes[0].set(xlabel="% of temporally spaced frames", ylabel="", title="Different condition mixtures")
    metrics = report["metrics"]
    for source, color in zip(SOURCES, ("tab:blue", "tab:orange")):
        part = metrics.loc[metrics.method.eq("original_control") & metrics.condition.eq("all") & metrics.source.eq(source)].set_index("subset").reindex(["spaced", "matched", "matched_strict"])
        axes[1].plot(range(3), part.AP50_95, "o-", color=color, label=source)
    axes[1].set(xticks=range(3), xticklabels=["Spaced", "Matched", "+ light/edge"], ylabel="AP50:95 (%)", title="Original control: matched comparison")
    axes[1].legend()
    recall = report["target_recall"]
    for j, source in enumerate(SOURCES):
        part = recall.loc[recall.method.eq("original_control") & recall.score_cutoff.eq(.5) & recall.source.eq(source)].set_index("target").reindex(["no_box_overlap", "box_overlap"])
        x = np.arange(2)+(-.17 if j == 0 else .17)
        axes[2].bar(x, part.recall75, width=.34, label=source)
        for xx, (_, r) in zip(x, part.iterrows()):
            if pd.notna(r.recall75_lo): axes[2].plot([xx, xx], [r.recall75_lo, r.recall75_hi], color="black")
    axes[2].set(xticks=range(2), xticklabels=["No box overlap", "Box overlap"], ylabel="Recall at IoU .75 (%)", title="All-GT matching, score ≥ .5")
    axes[2].legend(); return fig


def previous_cases(context):
    from .detector_stage_diagnostic import DEFAULT_CASES
    catalog = context["project"]/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/difficult_video_cases_v2/cases.csv"
    cases = [dict(case_id=r.case_id, video_id=r.video_id, frame=int(r.recommended_frame), origin="earlier difficult-case review", previous_tag=r.difficulty)
             for r in pd.read_csv(catalog).itertuples()]
    for case_id, values in DEFAULT_CASES.items():
        cases.append(dict(case_id=case_id, video_id=values[0], frame=values[1], origin="earlier D1-D4/C1 diagnostic", previous_tag="diagnostic"))
    lookup = {(r.video_id, r.centre_frame): r for r in context["rows"].itertuples()}
    for case in cases:
        row = lookup[(case["video_id"], case["frame"])]
        case.update(sample_id=row.sample_id, source=row.source_id,
                    image_sha256=context["ledger"][row.sample_id])
    return cases


def candidate_cases(context, report, per_group=2):
    """New controls/candidates chosen WITHOUT scores or misses; not curated errors."""
    pool = report["frames"].loc[report["frames"].spaced_pool].copy()
    cases = []
    rows = context["rows"].set_index("sample_id")
    for source in SOURCES:
        for group in ("single", "crowded_separated", "substantial_box_overlap"):
            candidates = pool.loc[pool.source.eq(source) & pool.group.eq(group)
                                  & ~pool.any_small & ~pool.any_edge & ~pool.light_bin.eq("dim")]
            for i, sid in enumerate(balanced_pick(candidates, per_group, 42), 1):
                row = rows.loc[sid]
                cases.append(dict(case_id=f"NEW_{source}_{group}_{i}", sample_id=sid, source=source,
                    video_id=row.video_id, frame=int(row.centre_frame), previous_tag=group,
                    origin="geometry-selected, prediction-blind", image_sha256=context["ledger"][sid]))
    return cases


def render_case(context, case, destination, *, score=.5):
    row = context["rows"].set_index("sample_id").loc[case["sample_id"]]
    if file_hash(row.image_path) != case["image_sha256"]:
        raise ValueError("Reviewed image changed")
    image = Image.open(row.image_path).convert("RGB")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
    for ax in axes:
        ax.imshow(image); ax.axis("off")
        for g, b in enumerate(row.gt_boxes):
            ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color="cyan", lw=1.5))
            ax.text(b[0], b[1], f"G{g}", color="yellow", fontsize=9, backgroundcolor="black")
    axes[0].set_title("Native GT — inspect difficulty first")
    for ax, method in zip(axes[1:], context["predictions"]):
        record = context["lookup"][method][case["sample_id"]]
        matches = match_targets(record, score, .5)
        assigned = {p: g for p, g in matches}
        matrix = iou_matrix(record["pred_boxes"], record["gt_boxes"])
        for p, (box, probability) in enumerate(zip(record["pred_boxes"], record["scores"], strict=True)):
            if probability < score: continue
            color = "lime" if p in assigned else "magenta"
            ax.add_patch(Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1], fill=False, color=color, lw=1.4, linestyle="--"))
            best = f" G{assigned[p]} IoU {matrix[p, assigned[p]]:.2f}" if p in assigned else " unmatched"
            ax.text(box[0], box[3], f"{probability:.2f}"+best, color=color, fontsize=7, backgroundcolor="black")
        hits75 = len(match_targets(record, score, .75))
        ax.set_title(f"{method} epoch 20 | hits .50/.75: {len(matches)}/{hits75} of {len(row.gt_boxes)}")
    fig.suptitle(f"{case['case_id']} | {row.video_id} frame {row.centre_frame}\nCyan GT; lime matched prediction at IoU .50; magenta unmatched; displayed score ≥ {score}", fontsize=10)
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140); plt.close(fig)
    return destination


def render_gallery(context, report):
    cases = previous_cases(context)+candidate_cases(context, report)
    review_path = Path(__file__).with_name("mobilenet_condition_review.json")
    if review_path.exists():
        lookup = {(r.video_id, r.centre_frame): r for r in context["rows"].itertuples()}
        for review in read(review_path):
            if "added_case" not in review: continue
            values = review["added_case"]; row = lookup[(values["video_id"], values["frame"])]
            if context["ledger"][row.sample_id] != review["image_sha256"]:
                raise ValueError("Curated review image differs")
            cases.append(dict(case_id=review["case_id"], sample_id=row.sample_id, source=row.source_id,
                video_id=row.video_id, frame=int(row.centre_frame), origin="prediction-blind control search, visually checked",
                previous_tag=values["tag"], image_sha256=review["image_sha256"]))
    directory = report["directory"]/"visuals"
    for case in cases:
        render_case(context, case, directory/(case["case_id"]+".png"))
    write_json(report["directory"]/"cases.json", cases)
    return pd.DataFrame(cases)


def review_table(report):
    path = Path(__file__).with_name("mobilenet_condition_review.json")
    reviews = read(path)
    cases = pd.DataFrame(read(report["directory"]/"cases.json"))
    table = cases.merge(pd.DataFrame(reviews), on=["case_id", "image_sha256"], how="left", validate="one_to_one")
    table["review_status"] = np.where(table.verdict.notna(), "assistant visually reviewed", "unreviewed candidate")
    return table


def reviewed_target_results(context, report):
    """Descriptive counts on named, reviewed targets; no population inference."""
    review = review_table(report)
    rows = []
    for case in review.to_dict("records"):
        if not isinstance(case.get("review_targets"), dict): continue
        for condition, targets in case["review_targets"].items():
            for method in context["predictions"]:
                record = context["lookup"][method][case["sample_id"]]
                if any(type(g) is not int or g < 0 or g >= len(record["gt_boxes"]) for g in targets):
                    raise ValueError("Invalid reviewed target index: "+case["case_id"])
                hit50 = {g for _, g in match_targets(record, .5, .5)}
                hit75 = {g for _, g in match_targets(record, .5, .75)}
                rows.append(dict(case_id=case["case_id"], source=case["source"], condition=condition,
                    method=method, reviewed_GT=str(targets), GT=len(targets),
                    hit50=sum(g in hit50 for g in targets), hit75=sum(g in hit75 for g in targets),
                    scope="selected examples only; not a representative occlusion benchmark"))
    result = pd.DataFrame(rows)
    result.to_csv(report["directory"]/"reviewed_target_results.csv", index=False)
    return result
