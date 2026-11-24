"""CPU-only audit of saved budget draws, schedules and validation detections.

No training, model inference, notebook edits or changes to pinned helpers.
Reports are bound to the observed completed-epoch snapshot, not called final.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))
from video_pipeline import mobilenet_sampling_experiment as lean
from video_pipeline import mobilenet_condition_comparison as conditions
from video_pipeline.detection import greedy_iou_match


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def manifest(path):
    rows = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    for name in ("gt_boxes", "gt_chimp_ids", "instance_uids"):
        rows[name] = rows[name].map(json.loads)
    return rows


def exposure_audit(run, identity, train, metadata, historical, budget_history, output):
    epochs, n = int(budget_history.epoch.max()), len(train)
    weights = torch.tensor(1/train.groupby("source_id").sample_id.transform("size").to_numpy(float), dtype=torch.double)
    totals = {method: np.zeros(n, np.int64) for method in ("historical_control", "budget_random")}
    orientations = {method: np.zeros((n, 2), np.int64) for method in totals}
    per_epoch, mixtures = [], []
    for epoch in range(1, epochs+1):
        control_row = historical.set_index("epoch").loc[epoch]
        indices = torch.multinomial(weights, int(control_row.draws), replacement=True,
            generator=torch.Generator().manual_seed(identity["config"]["seed"]+epoch-1)).tolist()
        assert fingerprint(indices) == control_row.draw_sequence_sha256, "Control reconstruction does not match saved sequence hash"
        saved = read(run/"sampling/budget_random"/f"epoch_{epoch:04d}.json")
        assert saved["epoch"] == epoch and saved["sha256"] == fingerprint(saved["indices"])
        assert saved["run"] == fingerprint(identity)
        assert saved["sha256"] == budget_history.set_index("epoch").loc[epoch, "draw_sequence_sha256"]
        assert len(saved["indices"]) == len(set(saved["indices"]))
        for method, selection in (("historical_control", indices), ("budget_random", saved["indices"])):
            totals[method] += np.bincount(selection, minlength=n)
            flip = [int(random.Random(identity["config"]["seed"]+1000003*(epoch-1)+draw).random() < .5)
                    for draw in range(len(selection))]
            np.add.at(orientations[method], (selection, flip), 1)
            chosen = metadata.iloc[selection]
            for source in sorted(train.source_id.unique()):
                mask = train.source_id.eq(source).to_numpy()
                count = totals[method][mask]
                source_rows = chosen.loc[chosen.source.eq(source)]
                per_epoch.append(dict(method=method, epoch=epoch, source=source, draws=len(source_rows),
                    unique_frames=source_rows.sample_id.nunique(), clips=source_rows.video_id.nunique(),
                    recordings=source_rows.component_uid.nunique(), visual_groups=source_rows.anchor_id.nunique(),
                    cumulative_unique_frames=int((count > 0).sum()), pool_frames=int(mask.sum()),
                    cumulative_mean_presentations=float(count.mean()), minimum_presentations=int(count.min()),
                    both_flip_orientations=int((orientations[method][mask] > 0).all(axis=1).sum())))
            for source, part in chosen.groupby("source"):
                for key in ("group", "size_bin", "any_edge", "component_uid", "video_id"):
                    for value, count in part.groupby(key).size().items():
                        mixtures.append(dict(method=method, epoch=epoch, source=source, variable=key,
                                             value=str(value), draws=int(count)))
    epoch_table = pd.DataFrame(per_epoch)
    epoch_table.to_csv(output/"exposure_by_epoch.csv", index=False)
    final = []
    for method, counts in totals.items():
        for source, group in metadata.groupby("source"):
            positions = group.index.to_numpy(); selected = counts[positions]
            final.append(dict(method=method, source=source, epochs=epochs, pool_frames=len(group),
                seen_frames=int((selected > 0).sum()), never_seen_frames=int((selected == 0).sum()),
                presentations=int(selected.sum()), mean_presentations=float(selected.mean()),
                p10_presentations=float(np.quantile(selected, .1)), median_presentations=float(np.median(selected)),
                p90_presentations=float(np.quantile(selected, .9)), minimum_presentations=int(selected.min()),
                pool_clips=group.video_id.nunique(), seen_clips=group.loc[selected > 0].video_id.nunique(),
                pool_recordings=group.component_uid.nunique(), seen_recordings=group.loc[selected > 0].component_uid.nunique(),
                both_orientations_frames=int((orientations[method][positions] > 0).all(axis=1).sum())))
    final = pd.DataFrame(final); final.to_csv(output/"exposure_summary.csv", index=False)
    mix = pd.DataFrame(mixtures).groupby(["method", "source", "variable", "value"], as_index=False).draws.sum()
    mix["percentage"] = 100*mix.draws/mix.groupby(["method", "source", "variable"]).draws.transform("sum")
    pivot = mix.pivot(index=["source", "variable", "value"], columns="method", values="percentage").fillna(0).reset_index()
    pivot["budget_minus_control_percentage_points"] = pivot.budget_random-pivot.historical_control
    pivot.to_csv(output/"mixture_differences.csv", index=False)
    return epoch_table, final, pivot


def cached_validation(run, identity, train, val, best, output):
    cache_root = ROOT/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1"
    cache = next(cache_root.glob("*/models/fasterrcnn_mobile/prediction_cache/"+identity["control_sha256"]+".json"))
    original = read(cache)
    assert original["identity"]["checkpoint"] == identity["control_sha256"]
    assert original["identity"]["config"] == identity["native_config"]
    baseline = original["records"]
    folder = run/"predictions/budget_random"/f"epoch_{best:04d}"/"val"
    shard_identity = read(folder/"identity.json")
    assert shard_identity["run"] == fingerprint(identity) and shard_identity["epoch"] == best
    candidate = []
    for path in sorted((folder/"shards").glob("*.json")):
        saved = read(path)
        assert saved["identity"] == fingerprint(shard_identity)
        candidate.extend(saved["records"])
    lean._verify_records(baseline, val); lean._verify_records(candidate, val)
    categories = {r.sample_id: conditions.geometry(r.gt_boxes, r.width, r.height)["group"] for r in val.itertuples()}
    counts = []
    # Same final native detections, matched to every GT, at two fixed IoUs.
    # These are final-output recalls/precision, not RPN or pre-NMS availability.
    for method, records in (("historical_control", baseline), ("budget_random", candidate)):
        for source in sorted(val.source_id.unique()):
            chosen = [r for r in records if r["source_id"] == source]
            for category in ("all", *conditions.GROUPS):
                subset = chosen if category == "all" else [r for r in chosen if categories[r["sample_id"]] == category]
                if not subset: continue
                for threshold in (.5, .75):
                    tp = fp = fn = empty_alarms = empty = 0
                    for row in subset:
                        boxes = [b for b, s in zip(row["pred_boxes"], row["scores"], strict=True) if s >= .5]
                        matched, extra, missed = greedy_iou_match(boxes, row["gt_boxes"], min_iou=threshold)
                        tp += len(matched); fp += len(extra); fn += len(missed)
                        if not row["gt_boxes"]: empty += 1; empty_alarms += bool(boxes)
                    counts.append(dict(method=method, source=source, condition=category, confidence=.5, IoU=threshold,
                        frames=len(subset), recordings=len({r["component_uid"] for r in subset}), gt=tp+fn,
                        TP=tp, FP=fp, FN=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                        FP_per_frame=fp/len(subset), empty_frames=empty,
                        empty_false_alarm_fraction=empty_alarms/empty if empty else np.nan))
    pd.DataFrame(counts).to_csv(output/"validation_condition_counts.csv", index=False)
    prior = ROOT/"notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/full_validation/comparison.csv"
    old_metrics = pd.read_csv(prior).query("method == 'historical_control'").copy()
    new_metrics = pd.read_csv(folder/"metrics.csv")
    compare = pd.concat([old_metrics.assign(arm="historical_control"), new_metrics.assign(arm="budget_random")], ignore_index=True)
    compare[["arm", "source", "frames", "AP50_95", "AP50", "AP75", "AR100"]].to_csv(output/"selected_checkpoint_metrics.csv", index=False)
    return pd.DataFrame(counts), compare


def figures(historical, candidate, identity, exposure, output):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    for method, history, native in (("historical_control", historical, True), ("budget_random", candidate, False)):
        updates = identity["native_config" if native else "config"]["draws_per_epoch"]//identity["config"]["effective_batch"]
        macro = history.source_macro_AP50_95*100 if native else history.val_source_macro_AP50_95
        chimp = history.chimpact_AP50_95*100 if native else history.val_chimpact_AP50_95
        x = history.epoch*updates
        axes[0, 0].plot(history.epoch, macro, "o-", label=method)
        axes[0, 1].plot(x, macro, "o-", label=method)
        axes[1, 0].plot(x, history.train_loss, "o-", label=method)
        axes[1, 1].plot(history.epoch, chimp, "o-", label=method)
        axes[0, 1].axvline(identity["config"]["lr_drop_epoch"]*updates, ls="--", alpha=.4,
            color=axes[0, 1].lines[-1].get_color())
    for ax, title, xlabel, ylabel in zip(axes.flat,
        ("Validation AP by completed epoch", "Validation AP by update count; dashed = LR drop",
         "Native sampled/augmented training loss (different batches)", "ChimpACT validation AP"),
        ("Epoch", "Optimiser updates", "Optimiser updates", "Epoch"),
        ("Equal-source AP50:95 (%)", "Equal-source AP50:95 (%)", "Native training loss", "AP50:95 (%)")):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(output/"schedule_and_performance.png", dpi=140); plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT/"notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1"
    run = Path(read(root/"LATEST.json")["directory"]); identity = read(run/"identity.json")
    control = ROOT/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
    historical = pd.read_csv(control/"history.csv")
    history = pd.read_csv(run/"models/budget_random/history.csv")
    assert len(history) and int(history.epoch.max()) == read(run/"models/budget_random/status.json")["completed_epochs"]
    best = int(history.sort_values(["val_source_macro_AP50_95", "epoch"], ascending=[False, True]).iloc[0].epoch)
    protocol = dict(run=fingerprint(identity), observed_epochs=int(history.epoch.max()), selected_epoch=best,
        history_sha256=sha256((run/"models/budget_random/history.csv").read_bytes()).hexdigest(),
        tool_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), source="saved draw sequences and cached full-validation predictions",
        final_experiment=False, detector_forwards=0, optimiser_steps=0)
    output = run/"reports/budget_diagnosis"/fingerprint(protocol)[:16]; output.mkdir(parents=True, exist_ok=True)
    train, val = manifest(run/"inputs/train.csv"), manifest(run/"inputs/val.csv")
    metadata = pd.read_csv(run/"inputs/strict_clusters.csv")
    assert metadata.sample_id.tolist() == train.sample_id.tolist()
    print("Auditing actual epoch draws and flip exposure", flush=True)
    epochs, summary, mixture = exposure_audit(run, identity, train, metadata, historical, history, output)
    print(summary.round(3).to_string(index=False), flush=True)
    print("Checking cached validation outcomes by GT condition", flush=True)
    counts, metrics = cached_validation(run, identity, train, val, best, output)
    figures(historical, history, identity, epochs, output)
    schedule = []
    for arm, draws in (("historical_control", identity["native_config"]["draws_per_epoch"]), ("budget_random", identity["config"]["draws_per_epoch"])):
        updates = draws//identity["config"]["effective_batch"]
        schedule.append(dict(arm=arm, draws_per_epoch=draws, updates_per_epoch=updates,
            updates_before_LR_drop=updates*identity["config"]["lr_drop_epoch"],
            updates_through_observed_epoch=updates*len(history), planned_updates_25_epochs=updates*25))
    pd.DataFrame(schedule).to_csv(output/"optimisation_budget.csv", index=False)
    for name, table in (("optimisation_budget", pd.DataFrame(schedule)), ("mixture_differences", mixture.query("variable=='group'")),
                        ("validation_all", counts.query("condition=='all'"))):
        print(name, "\n", table.round(4).to_string(index=False), flush=True)
    protocol["report_directory"] = str(output)
    (output/"summary.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    print("AUDIT_COMPLETE", output, flush=True)


if __name__ == "__main__": main()
