"""CPU-only tables/figures for the training-frame inventory; no model imports here."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from . import mobilenet_training_redundancy as inventory


def coverage_tables(report):
    meta = report["frame_inventory"]
    temporal = []
    for source, part in meta.groupby("source_id"):
        gaps = part.sort_values(["video_id", "timestamp_seconds"]).groupby("video_id").timestamp_seconds.diff().dropna()
        temporal.append(dict(source=source, adjacent_pairs=len(gaps), p10_gap_seconds=gaps.quantile(.1),
            median_gap_seconds=gaps.median(), p90_gap_seconds=gaps.quantile(.9),
            adjacent_within_half_second_percent=100*gaps.le(.50001).mean()))
    pd.DataFrame(temporal).to_csv(report["directory"]/"temporal_spacing.csv", index=False)
    clusters = report["cluster_assignments"]
    records = []
    for (profile, source, component), group in clusters.groupby(["profile", "source", "component_uid"]):
        records.append(dict(profile=profile, source=source, component_uid=component, frames=len(group),
            anchors=int(group.retained_anchor.sum()), redundant_percent=100*(1-group.retained_anchor.mean())))
    recordings = pd.DataFrame(records)
    recordings.to_csv(report["directory"]/"recording_redundancy.csv", index=False)
    condition_rows = []
    for (profile, source, condition), group in clusters.groupby(["profile", "source", "group"]):
        condition_rows.append(dict(profile=profile, source=source, condition=condition, original_frames=len(group),
            anchors=int(group.retained_anchor.sum()), candidate_redundant_percent=100*(1-group.retained_anchor.mean())))
    pd.DataFrame(condition_rows).to_csv(report["directory"]/"condition_redundancy.csv", index=False)
    drift = []
    previews = report["candidate_selection_preview"]
    for key, selected in previews.groupby(["profile", "fraction", "arm", "source"]):
        profile, fraction, arm, source = key
        original = meta.loc[meta.source_id.eq(source)]
        chosen = meta.set_index("sample_id").loc[selected.sample_id]
        for condition in sorted(original.group.unique()):
            old_pct = 100*original.group.eq(condition).mean(); new_pct = 100*chosen.group.eq(condition).mean()
            drift.append(dict(profile=profile, fraction=fraction, arm=arm, source=source, condition=condition,
                original_percent=old_pct, selected_percent=new_pct, delta_percentage_points=new_pct-old_pct))
        for flag in ("any_small", "any_edge"):
            old_pct = 100*original[flag].mean(); new_pct = 100*chosen[flag].mean()
            drift.append(dict(profile=profile, fraction=fraction, arm=arm, source=source, condition=flag,
                original_percent=old_pct, selected_percent=new_pct, delta_percentage_points=new_pct-old_pct))
    pd.DataFrame(drift).to_csv(report["directory"]/"selection_condition_drift.csv", index=False)
    return recordings


def multi_epoch_coverage(report):
    """Expected cluster coverage, fixed diverse core plus fresh random exploration.

    Independent random controls refresh per epoch. This is an information proxy,
    not an assumption that different epochs' gradients or losses are independent.
    """
    rows = inventory.load_train(report["project"])["rows"]
    assignments = report["cluster_assignments"]
    quota = report["quota_coverage"]
    results = []
    full_draws = int(inventory.read(report["project"]/inventory.REFERENCE/"identity.json")["config"]["draws_per_epoch"])
    for (profile, fraction, source), selected_quota in quota.groupby(["profile", "fraction", "source"]):
        selected = assignments.loc[assignments.profile.eq(profile) & assignments.source.eq(source)].copy()
        selected["stratum"] = [tuple(x) for x in selected[inventory.STRATA].itertuples(index=False, name=None)]
        groups = {key: group for key, group in selected.groupby("stratum")}
        accum = {epochs: dict(full=0., random=0., diverse=0.) for epochs in (1, 5, 25)}
        for qrow in selected_quota.itertuples():
            key = (qrow.component_uid, qrow.group, qrow.size_bin, qrow.any_edge)
            group = groups[key]; n = len(group); q = int(qrow.quota)
            sizes = group.groupby("anchor_index").size().to_dict()
            core = inventory._round_robin_anchors(group, rows, int(qrow.diversity_core)); core_set = set(core)
            for epochs, values in accum.items():
                for size in sizes.values():
                    values["full"] += 1.-(1.-.5*size/len(selected))**(full_draws*epochs)
                    probability = inventory.hit_probability(n, q, size)
                    values["random"] += 1.-(1.-probability)**epochs
                values["diverse"] += len(core)+sum(1.-(1.-inventory.hit_probability(n-len(core), q-len(core), size))**epochs
                    for anchor, size in sizes.items() if anchor not in core_set)
        for epochs, values in accum.items():
            results.append(dict(profile=profile, fraction=fraction, source=source, epochs=epochs,
                full_native_expected_clusters=values["full"], reduced_random_expected_clusters=values["random"],
                informed_expected_clusters=values["diverse"], informed_vs_native_percent=100*values["diverse"]/values["full"],
                random_vs_native_percent=100*values["random"]/values["full"]))
    table = pd.DataFrame(results); table.to_csv(report["directory"]/"multi_epoch_coverage.csv", index=False)
    return table


def refreshed_core_hit(population, draws, cluster_size, clusters, core):
    """Uniform distinct-cluster core refreshed each epoch, then random frames.

    Conditional on NOT selecting this cluster in the core, exactly `core`
    other frames have been removed. Its size remains unchanged. This is a
    coverage expectation, not a claim about optimisation or learning value.
    """
    if not 0 <= core <= min(draws, clusters): raise ValueError("Invalid core size")
    if core == clusters: return 1.
    selected = core/clusters
    return selected+(1-selected)*inventory.hit_probability(population-core, draws-core, cluster_size)


def refreshed_core_coverage(report):
    """A cheap alternative to freezing the same 80% core for 25 epochs.

    Cluster groups are sampled uniformly without replacement inside the SAME
    recording/condition/size/edge quotas each epoch. One member per chosen group
    can also refresh. There is no mandatory clip/time ordering in this variant.
    """
    assignments, quota = report["cluster_assignments"], report["quota_coverage"]
    reference = pd.read_csv(report["directory"]/"multi_epoch_coverage.csv")
    records = []
    for (profile, fraction, source), qpart in quota.groupby(["profile", "fraction", "source"]):
        part = assignments.loc[assignments.profile.eq(profile) & assignments.source.eq(source)]
        groups = {key: group for key, group in part.groupby(inventory.STRATA)}
        expected = {epoch: 0. for epoch in (1, 5, 25)}
        for row in qpart.itertuples():
            group = groups[(row.component_uid, row.group, row.size_bin, row.any_edge)]
            sizes = group.groupby("anchor_id").size()
            for size in sizes:
                hit = refreshed_core_hit(len(group), int(row.quota), int(size), len(sizes), int(row.diversity_core))
                for epoch in expected: expected[epoch] += 1-(1-hit)**epoch
        for epoch, value in expected.items():
            old = reference.loc[reference.profile.eq(profile) & reference.fraction.eq(fraction)
                & reference.source.eq(source) & reference.epochs.eq(epoch)].iloc[0]
            records.append(dict(profile=profile, fraction=fraction, source=source, epochs=epoch,
                full_native_expected_clusters=old.full_native_expected_clusters,
                reduced_random_expected_clusters=old.reduced_random_expected_clusters,
                fixed_core_expected_clusters=old.informed_expected_clusters,
                refreshed_core_expected_clusters=value,
                refreshed_vs_native_percent=100*value/old.full_native_expected_clusters,
                refreshed_vs_random_percent=100*(value/old.reduced_random_expected_clusters-1)))
    result = pd.DataFrame(records)
    result.to_csv(report["directory"]/"refreshed_core_coverage.csv", index=False)
    return result


def plot_inventory(report):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    meta = report["frame_inventory"]
    mixture = meta.groupby(["source_id", "group"]).size().unstack(0).fillna(0)
    mixture.div(mixture.sum(0), axis=1).mul(100).plot.barh(ax=axes[0])
    axes[0].set(xlabel="% TRAIN frames", ylabel="", title="Original condition mixture")
    summary = report["redundancy_summary"]
    summary.pivot(index="profile", columns="source", values="candidate_redundant_percent").reindex(inventory.PROFILES).plot.bar(ax=axes[1], rot=0)
    axes[1].set(ylabel="% candidate-redundant TRAIN frames", title="Threshold sensitivity; small targets protected")
    pair = report["anchor_pair_metrics"].query("profile == 'balanced' and structural_ok == True and seconds <= 2.000001")
    # Empty frames have no crop: their placeholder zero is not an animal match.
    annotated = set(meta.index[meta.n_gt.gt(0)])
    pair = pair.loc[pair.candidate_index.isin(annotated)]
    for source in inventory.SOURCES:
        values = pair.loc[pair.source.eq(source), "crop_mae"]
        axes[2].hist(values, bins=35, alpha=.5, label=source)
    axes[2].axvline(.06, color="black", linestyle="--", label="Balanced crop limit")
    axes[2].set(xlabel="Worst matched-chimp RGB difference (0–1)", ylabel="Frame comparisons", title="Animal appearance, not just background")
    axes[2].legend(fontsize=8)
    return fig


def plot_budget(report):
    table = report["budget_projection"].query("profile == 'balanced'")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for ax, source in zip(axes, inventory.SOURCES):
        part = table.loc[table.source.eq(source)].sort_values("requested_fraction")
        x = np.arange(len(part))
        for offset, column, label in [(-.25, "full_native_expected_clusters", "Original full-budget sampler"),
                                       (0, "reduced_random_expected_clusters", "Reduced random, no replacement"),
                                       (.25, "diversity_expected_clusters", "Reduced diversity + exploration")]:
            ax.bar(x+offset, part[column], width=.25, label=label)
        ax.set(xticks=x, xticklabels=[f"{f:.0%} training budget" for f in part.requested_fraction],
               ylabel="Expected distinct visual groups per epoch", title=source)
        ax.legend(fontsize=8)
    fig.suptitle("Conditional on the balanced similarity proxy; cluster coverage is NOT AP or learning value")
    return fig


def plot_recordings(report, recordings):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, source in zip(axes, inventory.SOURCES):
        selected = recordings.loc[recordings.profile.eq("balanced") & recordings.source.eq(source)]
        ax.scatter(selected.frames, selected.redundant_percent, alpha=.7)
        ax.set(xlabel="TRAIN frames in recording", ylabel="Candidate redundant (%)", title=source, ylim=(0, 100), xscale="log")
        ax.grid(alpha=.2)
    fig.suptitle("Recording variation: redundancy is not assumed to be uniform")
    return fig


def choose_examples(report):
    pairs = report["anchor_pair_metrics"]
    examples = []
    for profile, settings in inventory.PROFILES.items():
        for source in inventory.SOURCES:
            pool = pairs.loc[pairs.profile.eq(profile) & pairs.source.eq(source) & pairs.candidate_merge].copy()
            if pool.empty: continue
            rng = np.random.default_rng(42)
            random_row = pool.iloc[int(rng.integers(len(pool)))]
            pool["pressure"] = np.maximum.reduce([pool.scene_mae/settings["scene_mae"], pool.scene_hash/settings["scene_hash"],
                pool.crop_mae/settings["crop_mae"], pool.crop_hash/settings["crop_hash"],
                (1-pool.min_box_iou)/(1-settings["box_iou"])])
            border = pool.sort_values(["pressure", "crop_mae"], ascending=False).iloc[0]
            for role, row in [("seeded_random", random_row), ("borderline", border)]:
                examples.append(row.to_dict() | dict(example_id=f"{profile}_{source}_{role}", selection_role=role,
                    review_status="not yet visually reviewed", review_notes=""))
    for source in inventory.SOURCES:
        settings = inventory.PROFILES["balanced"]
        pool = pairs.loc[pairs.profile.eq("balanced") & pairs.source.eq(source) & ~pairs.candidate_merge
                         & pairs.structural_ok & pairs.seconds.le(2.+1e-6)].copy()
        if pool.empty: continue
        pool["pressure"] = np.maximum.reduce([pool.scene_mae/settings["scene_mae"], pool.scene_hash/settings["scene_hash"],
            pool.crop_mae/settings["crop_mae"], pool.crop_hash/settings["crop_hash"], (1-pool.min_box_iou)/(1-settings["box_iou"])])
        row = pool.loc[pool.pressure.gt(1)].sort_values("pressure").iloc[0]
        examples.append(row.to_dict() | dict(example_id=f"balanced_{source}_near_miss", selection_role="near_miss_retained",
            review_status="not yet visually reviewed", review_notes=""))
    return pd.DataFrame(examples)


def render_pair(report, rows, example):
    left, right = rows.iloc[int(example["anchor_index"])], rows.iloc[int(example["candidate_index"])]
    images = []
    for row in (left, right):
        with Image.open(row.image_path) as source: images.append(source.convert("RGB").copy())
    focus = int(example["worst_crop_index"])
    right_focus = list(right.gt_chimp_ids).index(left.gt_chimp_ids[focus]) if focus >= 0 else -1
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for j, (row, pixels, target) in enumerate(zip((left, right), images, (focus, right_focus))):
        ax = axes[0, j]; ax.imshow(pixels); ax.axis("off")
        for g, b in enumerate(row.gt_boxes):
            color = "yellow" if g == target else "cyan"
            ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor=color, lw=1.3))
            ax.text(b[0], b[1], f"G{g}", color=color, backgroundcolor="black", fontsize=8, clip_on=True)
        ax.set_title(("Retained anchor" if j == 0 else "Candidate omitted" if example["candidate_merge"] else "Candidate retained")+
                     f" | native frame {row.centre_frame}", fontsize=11)
        ax = axes[1, j]; ax.axis("off")
        if target >= 0:
            b = row.gt_boxes[target]; pad = .1*max(b[2]-b[0], b[3]-b[1])
            crop = pixels.crop((max(0,b[0]-pad),max(0,b[1]-pad),min(row.width,b[2]+pad),min(row.height,b[3]+pad)))
            ax.imshow(crop); ax.set_title("Same annotated animal — native crop with context", fontsize=10)
        else:
            ax.imshow(pixels); ax.set_title("No annotated chimp: inspect the scene for omissions", fontsize=10)
    fig.suptitle(f"{example['example_id']} | {left.native_video_id}\n"
        f"Δt={example['seconds']:.3f}s; scene RGB Δ={example['scene_mae']:.3f}; worst chimp RGB Δ={example['crop_mae']:.3f}; "
        f"minimum same-ID box IoU={example['min_box_iou']:.3f}; scene/chimp hash changes={example['scene_hash']}/{example['crop_hash']}\n"
        "Algorithmic similarity only: inspect pose, partial visibility and annotation boundaries before treating frames as redundant.", fontsize=11)
    path = report["directory"]/"visuals"/(example["example_id"]+".png"); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120); plt.close(fig)


def build(project):
    report = inventory.open_report(project)
    recordings = coverage_tables(report); multi_epoch_coverage(report); refreshed_core_coverage(report)
    for name, figure in [("inventory_summary", plot_inventory(report)), ("budget_coverage", plot_budget(report)),
                         ("recording_variation", plot_recordings(report, recordings))]:
        figure.savefig(report["directory"]/(name+".png"), dpi=140); plt.close(figure)
    rows = inventory.load_train(report["project"])["rows"]
    examples = choose_examples(report)
    review_path = Path(__file__).with_name("mobilenet_redundancy_review.json")
    if review_path.exists():
        reviewed = inventory.read(review_path)
        if reviewed["report_identity"] == report["status"]["identity"]:
            for i, example in examples.iterrows():
                entry = reviewed["examples"].get(example.example_id)
                if entry and (entry["anchor_index"], entry["candidate_index"]) == (example.anchor_index, example.candidate_index):
                    examples.at[i, "review_status"] = entry["review_status"]
                    examples.at[i, "review_notes"] = entry["review_notes"]
    for example in examples.to_dict("records"): render_pair(report, rows, example)
    examples.to_csv(report["directory"]/"visual_examples.csv", index=False)
    inventory.write_json(report["directory"]/"visual_identity.json", dict(report=report["status"]["identity"],
        visual_helper_sha256=inventory.file_hash(__file__)))
    decision_path = Path(__file__).with_name("mobilenet_redundancy_decision.json")
    if decision_path.exists():
        decision = inventory.read(decision_path)
        if decision["report_identity"] == report["status"]["identity"]:
            inventory.write_json(report["directory"]/"decision_notes.json", decision)
    return report
