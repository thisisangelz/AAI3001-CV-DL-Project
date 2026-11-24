"""Small recording-balanced train/validation check for the frozen MobileNet.

Kept separate from the fingerprinted external-evaluation helper so existing
ChimpBehave predictions, reports and notebook outputs remain reusable.
"""
from collections import defaultdict
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import mobilenet_external_evaluation as external
from . import detector_benchmark as bench, detector_compat as compat
from .pilot import atomic_json


def recording_sample(rows, budget=512, seed=42):
    """Cover every independent recording component, then spread its frame draws.

    Equal quotas are filled round-robin; small components give unused capacity
    back to the others. Within a component, one random frame per temporal bin
    avoids drawing the whole quota from a single short part of the recording.
    Related recordings share component_uid, the original split/leakage unit.
    """
    bench.require(isinstance(budget, int) and budget > 0, "Frame budget must be positive")
    bench.require(set(rows.split) <= {"train", "val"} and not rows.sample_id.duplicated().any(),
                  "Use unique original development frames only")
    result = []
    for (source, split), pool in rows.groupby(["source_id", "split"], sort=True):
        groups = [(key, group.sort_values(["video_id", "centre_frame", "sample_id"]))
                  for key, group in pool.groupby("component_uid", sort=True)]
        target = min(budget, len(pool))
        bench.require(target >= len(groups), "Budget must cover every recording component; increase it")
        rng = np.random.default_rng(seed + int(bench.rf.digest([source, split])[:8], 16))
        order = rng.permutation(len(groups))
        quotas = np.zeros(len(groups), dtype=int)
        remaining = target
        while remaining:
            for j in order:
                if quotas[j] < len(groups[j][1]):
                    quotas[j] += 1
                    remaining -= 1
                    if not remaining:
                        break
        for j, (component, group) in enumerate(groups):
            local_rng = np.random.default_rng(seed + int(bench.rf.digest([source, split, component])[:8], 16))
            edges = np.linspace(0, len(group), quotas[j] + 1, dtype=int)
            indices = [int(local_rng.integers(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]
            result.append(group.iloc[indices])
    return pd.concat(result, ignore_index=True).sort_values(["source_id", "split", "component_uid", "video_id", "centre_frame"]).reset_index(drop=True)


def prepare(context, budget=512, seed=42, bootstrap_repeats=2000):
    external.check_context(context)
    bench.require(isinstance(bootstrap_repeats, int) and bootstrap_repeats >= 100,
                  "Use at least 100 inexpensive recording bootstrap repetitions")
    development = context["development"]
    bench.require(set(development.source_id) == {"chimpact", "panaf500_chimp"} and set(development.split) == {"train", "val"},
                  "This check accepts only the control's original ChimpACT/PanAf development pool")
    bench.require(compat.pool_fingerprint(development) == context["pin"]["dataset"]["selected_frames_sha256"],
                  "Original development pool changed")
    bench.require(set(development.loc[development.split.eq("train"), "component_uid"]).isdisjoint(
        development.loc[development.split.eq("val"), "component_uid"]), "Recording leakage between train and validation")
    rows = recording_sample(development, budget, seed)
    identity = dict(schema=1, checkpoint=context["audit"]["best_sha256"], parent_run=bench.rf.digest(context["identity"]),
        samples=external._fingerprint(rows), budget_per_source_split=budget, seed=seed,
        sampling="equal_component_quota_then_stratified_temporal_bins_v1",
        uncertainty="independent_component_bootstrap_of_mean_positive_component_AP_gap_not_pooled_AP",
        bootstrap_repeats=bootstrap_repeats, helper=bench.rf.file_hash(__file__),
        threshold=context["identity"]["threshold"], shard_frames=64, inference_batch=context["identity"]["inference_batch"])
    directory = context["run_dir"] / "recording_gap_check" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    external._save_rows(rows, directory / "sample_manifest.csv")
    coverage = rows.groupby(["source_id", "split"]).agg(frames=("sample_id", "size"),
        recording_components=("component_uid", "nunique"), parent_recordings=("recording_group", "nunique"))
    coverage.to_csv(directory / "sample_coverage.csv")
    return dict(context=context, rows=rows, identity=identity, directory=directory, coverage=coverage.reset_index())


def bootstrap_gap(train, val, repeats=2000, seed=42):
    """95% percentile interval for train-minus-val mean component AP (pp).

    Components, not frames, are independently resampled within each split.
    This is conditional on the selected frame sample and one fixed checkpoint.
    """
    train, val = np.asarray(train, float), np.asarray(val, float)
    train, val = train[np.isfinite(train)], val[np.isfinite(val)]
    if len(train) < 2 or len(val) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    gaps = train[rng.integers(len(train), size=(repeats, len(train)))].mean(1)
    gaps -= val[rng.integers(len(val), size=(repeats, len(val)))].mean(1)
    return tuple(np.percentile(gaps, [2.5, 97.5]))


def summarise(records, threshold=.5, repeats=2000, seed=42):
    groups = defaultdict(list)
    for record in records:
        groups[record["source_id"], record["split"], record["component_uid"]].append(record)
    by_recording = []
    for (source, split, component), group in tqdm(sorted(groups.items()), desc="Score recording components"):
        row = external._metric_row(group, split, component, threshold)
        by_recording.append(dict(source=source, split=split, component_uid=component,
            parent_recordings=" | ".join(sorted({r["recording_group"] for r in group})),
            frames=len(group), GT=row["GT"], AP50_95=row["AP50_95"], FP_per_frame=row["FP_per_frame"]))
    per_recording = pd.DataFrame(by_recording)
    summary, gaps = [], []
    for (source, split), components in per_recording.groupby(["source", "split"], sort=True):
        group = [r for r in records if r["source_id"] == source and r["split"] == split]
        pooled = external._metric_row(group, split, source, threshold)
        summary.append(dict(source=source, split=split, frames=len(group), recording_components=len(components),
            components_with_chimps=int(components.AP50_95.notna().sum()),
            sample_AP50_95=pooled["AP50_95"], mean_recording_AP50_95=float(components.AP50_95.mean()),
            recording_AP_min=float(components.AP50_95.min()), recording_AP_max=float(components.AP50_95.max()),
            FP_per_frame=pooled["FP_per_frame"]))
    for source, group in per_recording.groupby("source", sort=True):
        train = group.loc[group.split.eq("train"), "AP50_95"].dropna().to_numpy()
        val = group.loc[group.split.eq("val"), "AP50_95"].dropna().to_numpy()
        low, high = bootstrap_gap(train, val, repeats, seed + int(bench.rf.digest(source)[:8], 16))
        gaps.append(dict(source=source, train_mean_recording_AP=float(np.mean(train)) if len(train) else np.nan,
            val_mean_recording_AP=float(np.mean(val)) if len(val) else np.nan,
            gap_pp=float(np.mean(train) - np.mean(val)) if len(train) and len(val) else np.nan,
            gap_95_low_pp=low, gap_95_high_pp=high, train_components=len(train), val_components=len(val),
            caveat="Few validation components; interval is exploratory" if len(val) < 5 else "Conditional on this sample and checkpoint"))
    return dict(summary=pd.DataFrame(summary), gaps=pd.DataFrame(gaps), per_recording=per_recording)


def run(plan, *, enabled=True, max_new_shards=None):
    """Reuse validation predictions; resume training inference in small shards."""
    context, rows, directory, identity = (plan[k] for k in ("context", "rows", "directory", "identity"))
    external.check_context(context)
    bench.require(bench.rf.file_hash(__file__) == identity["helper"] and external._fingerprint(rows) == identity["samples"],
                  "Gap-check code/sample changed; rerun preparation")
    records, adapter, new = [], None, 0
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    try:
        for start in tqdm(range(0, len(train), 64), desc="Larger training sample", disable=not enabled):
            shard = train.iloc[start:start + 64].reset_index(drop=True)
            path = directory / "train_predictions" / f"{start:06d}.json"
            key = dict(plan=bench.rf.digest(identity), rows=external._fingerprint(shard))
            if path.is_file():
                saved = external.read(path)
                bench.require(saved["identity"] == key, "Stale train prediction shard")
                predictions = saved["records"]
            elif enabled and (max_new_shards is None or new < max_new_shards):
                if adapter is None:
                    external._verify_images(context, train)
                    adapter = external.load_control(context)
                config = {**context["config"], "val_batch": identity["inference_batch"]}
                predictions = bench.infer(adapter, shard, config, progress=False)
                external._verify_records(predictions, shard)
                atomic_json(dict(identity=key, records=predictions), path)
                new += 1
            else:
                continue
            external._verify_records(predictions, shard)
            records.extend(predictions)
    finally:
        del adapter
        gc.collect()
        if context["device"] == "cuda":
            torch.cuda.empty_cache()
    complete = len(records) == len(train)
    status = dict(complete=complete, train_predicted=len(records), train_required=len(train), new_shards=new)
    atomic_json(status, directory / "status.json")
    if complete:
        validation, cache_path = external.validation_records(context)
        selected_val = set(rows.loc[rows.split.eq("val"), "sample_id"])
        records += [r.copy() for r in validation if r["sample_id"] in selected_val]
        metadata = rows.set_index("sample_id").to_dict("index")
        bench.require(len(records) == len(rows) and len({r["sample_id"] for r in records}) == len(rows), "Incomplete/duplicate check coverage")
        for record in records:
            row = metadata[record["sample_id"]]
            record.update({k: row[k] for k in ("split", "recording_group")})
        if not (directory / "report_provenance.json").is_file():
            result = summarise(records, identity["threshold"], identity["bootstrap_repeats"], identity["seed"])
            for name, table in result.items():
                table.to_csv(directory / (name + ".csv"), index=False)
            atomic_json(dict(identity=bench.rf.digest(identity), validation_cache=str(cache_path),
                validation_cache_sha256=bench.rf.file_hash(cache_path),
                uncertainty="95% component-bootstrap interval of equal-component mean AP difference (percentage points); not a pooled AP interval",
                empty_only_components="Excluded from component AP means; retained in pooled AP and FP/frame",
                limitation="Recording-balanced descriptive comparison, not matched scenes or proof of overfitting"), directory / "report_provenance.json")
    result = {name: pd.read_csv(directory / (name + ".csv")) if complete and (directory / (name + ".csv")).is_file()
              else pd.DataFrame() for name in ("summary", "gaps", "per_recording")}
    return dict(status=status, **result)
