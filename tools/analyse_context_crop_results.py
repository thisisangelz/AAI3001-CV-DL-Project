"""CPU-only comparison of completed detector histories; no inference or training."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts"
OUT = ROOT / "notebooks/work/augmentation_comparison/completed_run_analysis"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib_cache")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = {}
    for label, name in [("Baseline", "merged512_v3_draw75_v1"), ("Targeted crop", "merged512_v3_contextcrop20_v1")]:
        directory = ARTIFACTS / name
        status = json.loads((directory / "models/rfdetr_small/pilot_status.json").read_text())
        history = read_csv(directory / "models/rfdetr_small/pilot_history.csv")
        best = next(r for r in history if int(r["epoch"]) == status["progress"]["best_epoch"])
        assert len(history) == status["progress"]["completed_epochs"]
        assert status["status"] == "finished"
        assert abs(float(best["val_AP50_95"]) - status["progress"]["best_ap"]) < 1e-9
        assert best == max(history, key=lambda r: float(r["val_AP50_95"]))
        runs[label] = dict(directory=directory, status=status["progress"], history=history,
                           best=best, config=json.loads((directory / "run_config.json").read_text()))
    baseline, crop = runs.values()
    checks = {k: baseline["config"][k] == crop["config"][k] for k in
              ["dataset", "dataset_identity", "seed", "resolution", "initialization_sha256", "recipe", "stopping",
               "sampler", "versions", "code", "selection_metric", "evaluation"]}
    checks["manifest_bytes"] = (baseline["directory"] / "frame_manifest.csv").read_bytes() == (crop["directory"] / "frame_manifest.csv").read_bytes()
    coverage = [read_csv(run["directory"] / "sampling/coverage_by_epoch.csv") for run in runs.values()]
    sequences = [{(r["epoch"], r["source_id"]): r["sequence_sha256"] for r in rows} for rows in coverage]
    checks["common_epoch_draw_sequences"] = all(v == sequences[1][k] for k, v in sequences[0].items())
    assert all(checks.values()), checks

    scores = []
    for source in ["chimpact", "panaf500_chimp", "source_macro"]:
        for metric in ["AP50_95", "AP50", "AP75", "AP_small", "AR100"]:
            def score(run):
                if source == "source_macro":
                    if metric == "AP_small":
                        return None
                    return mean(float(run["best"][s + "_" + metric]) for s in ["chimpact", "panaf500_chimp"])
                value = float(run["best"][source + "_" + metric])
                return value if value >= 0 else None
            a, b = score(baseline), score(crop)
            scores.append(dict(source=source, metric=metric, baseline_percent=None if a is None else a*100,
                               crop_percent=None if b is None else b*100,
                               delta_pp=None if a is None or b is None else (b-a)*100))
    write_csv(OUT / "selected_checkpoint_metrics.csv", scores)

    audit = read_csv(crop["directory"] / "crop_audit/application_by_epoch.csv")
    rates = []
    for scope, end in [("through_selected_epoch", crop["status"]["best_epoch"]), ("whole_run", len(crop["history"]))]:
        for source in ["chimpact", "panaf500_chimp", "all"]:
            rows = [r for r in audit if int(r["epoch"]) <= end and (source == "all" or r["source_id"] == source)]
            draws, selected, applied = [sum(int(r[k]) for r in rows) for k in ["draws", "selected", "applied"]]
            rates.append(dict(scope=scope, source=source, draws=draws, attempted=selected, applied=applied,
                              attempt_percent=100*selected/draws, applied_percent=100*applied/draws))
    write_csv(OUT / "crop_usage.csv", rates)

    timing = []
    for label, run in runs.items():
        h = run["history"]
        timing.append(dict(run=label, completed_epochs=len(h), selected_epoch=run["status"]["best_epoch"],
            optimizer_steps=int(h[-1]["global_step"]), total_draws=len(h)*15264,
            recorded_active_hours=sum(float(r["train_seconds"])+float(r["val_seconds"]) for r in h)/3600,
            median_train_minutes=median(float(r["train_seconds"]) for r in h)/60,
            median_validation_minutes=median(float(r["val_seconds"]) for r in h)/60,
            common_epochs_5_to_12_mean_train_minutes=mean(float(r["train_seconds"]) for r in h if 5 <= int(r["epoch"]) <= 12)/60,
            common_epochs_5_to_12_mean_validation_minutes=mean(float(r["val_seconds"]) for r in h if 5 <= int(r["epoch"]) <= 12)/60))
    write_csv(OUT / "timing.csv", timing)

    # COCO AP-small uses ORIGINAL-pixel area <= 32^2, not the policy's 512 short-side threshold.
    small = defaultdict(lambda: dict(objects=0, frames=set(), videos=set(), components=set()))
    val_counts = Counter()
    with (baseline["directory"] / "frame_manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                continue
            val_counts[row["source_id"]] += 1
            n = sum((x2-x)*(y2-y) <= 1024 for x,y,x2,y2 in json.loads(row["gt_boxes"]))
            source = small[row["source_id"]]
            if n:
                source["objects"] += n
                for key, field in [("frames", "sample_id"), ("videos", "video_id"), ("components", "component_uid")]:
                    source[key].add(row[field])
    small_support = {s: {k: len(v) if isinstance(v, set) else v for k,v in counts.items()} for s,counts in small.items()}
    deltas = []
    for a,b in zip(baseline["history"], crop["history"]):
        row = dict(epoch=int(a["epoch"]))
        for metric in ["val_AP50_95", "chimpact_AP50_95", "panaf500_chimp_AP50_95"]:
            row[metric+"_delta_pp"] = 100*(float(b[metric])-float(a[metric]))
        deltas.append(row)
    write_csv(OUT / "same_epoch_deltas.csv", deltas)
    summary = dict(matched_settings=checks, validation_frames=dict(val_counts), small_object_support=small_support,
                   completion={k:v["status"] for k,v in runs.items()}, timing=timing,
                   selected_metrics=scores, crop_rates=rates,
                   important_limits=["Single-seed experiment; validation used for checkpoint selection.",
                    "Candidate has no saved section-15.6 prediction cache; fixed-threshold FP/FN and overlap recall remain unavailable.",
                    "Native training loss is affected by different augmentation; it does not establish a comparable fit gap.",
                    "Recorded active timing includes stalls, but excludes startup, interrupted unsaved work and checkpoint overhead."])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.7), layout="constrained")
    colors = {"Baseline":"#4267a9", "Targeted crop":"#d66b28"}
    for ax, key, title in zip(axes[0], ["val_AP50_95", "chimpact_AP50_95", "panaf500_chimp_AP50_95"],
                             ["Equal-source mean AP50-95", "ChimpACT AP50-95", "PanAf AP50-95"]):
        for label, run in runs.items():
            h = run["history"]
            ax.plot([int(r["epoch"]) for r in h], [100*float(r[key]) for r in h], label=label, color=colors[label], marker=".")
            ax.scatter(run["status"]["best_epoch"], 100*float(run["best"][key]), marker="*", s=150, color=colors[label], zorder=5)
        ax.set(title=title, xlabel="Completed epoch", ylabel="AP (%)")
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9)
    ax = axes[1,0]
    for label,run in runs.items():
        for key, style in [("train_loss", "-"), ("val_loss", "--")]:
            ax.plot([int(r["epoch"]) for r in run["history"]], [float(r[key]) for r in run["history"]], style,
                    color=colors[label], label=label + (" train" if key == "train_loss" else " validation"))
    ax.set(title="Native loss trends (augmentation differs)", xlabel="Completed epoch", ylabel="Loss")
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    ax = axes[1,1]
    groups = ["chimpact", "panaf500_chimp", "source_macro"]
    labels = ["ChimpACT", "PanAf", "Source mean"]
    for offset, metric, color in [(-.18,"AP50_95","#4267a9"),(.18,"AP75","#d66b28")]:
        values = [next(r["delta_pp"] for r in scores if r["source"] == s and r["metric"] == metric) for s in groups]
        bars = ax.bar([i+offset for i in range(3)], values, width=.35, label=metric.replace("_", "-"), color=color)
        ax.bar_label(bars, fmt="%+.2f", fontsize=9, padding=3)
    ax.set_xticks(range(3), labels); ax.set(title="Selected checkpoint: crop minus baseline", ylabel="Change (percentage points)", ylim=(-.65,1.45))
    ax.axhline(0,color="#555",lw=.8); ax.legend(fontsize=8); ax.grid(axis="y",alpha=.2)
    ax = axes[1,2]
    applied = [r["applied_percent"] for r in rates if r["scope"] == "through_selected_epoch" and r["source"] != "all"]
    bars = ax.bar(["ChimpACT", "PanAf"], applied, color=["#668a47", "#668a47"])
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.axhline(20, color="#888", ls="--", label="Configured attempt probability: 20%")
    ax.set(title="Actual crop rate through selected epoch 13", ylabel="Training draws (%)", ylim=(0,23)); ax.legend(fontsize=8)
    fig.suptitle("Completed runs: standard augmentation vs targeted crop\nStars mark each run's selected checkpoint; all scores here are training-time validation metrics", fontsize=14)
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)
    print("Saved analysis:", OUT, flush=True)


if __name__ == "__main__":
    main()
