"""Reopen paired traces and create statistical figures and exact box breadcrumbs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from . import mobilenet_ranking_pipeline_audit as audit

NAMES = dict(original_control="Control", ranking="Ranking")
COLORS = dict(original_control="tab:blue", ranking="tab:orange")
STAGE_LABELS = ["Proposals", "Refined", "Before NMS", "After NMS", "Native final", "Score ≥.5"]


def plot_stages(report, cohort="all"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained", sharey=True)
    table = report["stage_summary"]
    for i, split in enumerate(("train", "val")):
        for j, source in enumerate(audit.conditions.SOURCES):
            ax = axes[i, j]
            for method in audit.METHODS:
                part = table.loc[table.split.eq(split) & table.source.eq(source)
                    & table.method.eq(method) & table.cohort.eq(cohort)].set_index("stage").reindex(audit.STAGES)
                ax.plot(range(len(audit.STAGES)), part.potential_recall75, "o-", color=COLORS[method], label=NAMES[method])
            ax.set(xticks=range(len(audit.STAGES)), xticklabels=STAGE_LABELS, ylim=(0, 100),
                title=f"{source} | {split} | {cohort}", ylabel="Maximum one-to-one recall at IoU .75 (%)")
            ax.tick_params(axis="x", labelrotation=15); ax.grid(alpha=.2); ax.legend()
    fig.suptitle("Identical-image paired inference: where accurate candidate availability changes\nConditional mechanism sample; not full-validation AP or a causal decomposition", fontsize=13)
    return fig


def plot_order_scope(report):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout="constrained")
    table = report["paired_ordering"].query("cohort == 'all'").copy()
    labels = [f"{r.source}\n{r.split}" for r in table.itertuples()]
    axes[0].bar(range(len(table)), table.delta_correct_pp, color=["tab:green" if d >= 0 else "tab:red" for d in table.delta_correct_pp])
    for i, r in enumerate(table.itertuples()):
        axes[0].annotate(f"n={r.paired_comparable_GT}", (i, r.delta_correct_pp), xytext=(0, 7 if r.delta_correct_pp >= 0 else -13), textcoords="offset points", ha="center")
    axes[0].axhline(0, color="black", lw=.7)
    axes[0].set(xticks=range(len(table)), xticklabels=labels, ylabel="Ranking − control correct ordering (pp)",
                title="Same GT with a qualifying pair in BOTH models")
    scope = report["loss_scope_summary"].groupby(["split", "source", "method"], as_index=False)[["lost_targets", "in_scope_geometry"]].sum()
    labels = [f"{r.split} {r.source}\n{NAMES[r.method]}" for r in scope.itertuples()]
    axes[1].bar(range(len(scope)), scope.in_scope_geometry, label="Within geometric scope")
    axes[1].bar(range(len(scope)), scope.lost_targets-scope.in_scope_geometry, bottom=scope.in_scope_geometry, label="Outside geometric scope")
    axes[1].set(xticks=range(len(scope)), xticklabels=labels, ylabel="Annotated target instances",
                title="Targets losing all accurate boxes at NMS")
    axes[1].tick_params(axis="x", labelrotation=40); axes[1].legend()
    fig.suptitle("Scope at inference is hypothetical; real sampled eligibility is audited separately", fontsize=12)
    return fig


def plot_failures(report):
    table = report["failure_breakdown"].groupby(["split", "source_id", "method", "failure"], as_index=False)["size"].sum()
    pivot = table.pivot(index=["split", "source_id", "method"], columns="failure", values="size").fillna(0)
    order = ["hit75", "no_accurate_refined_candidate", "all_accurate_candidates_lost_NMS", "confidence_below_0.50",
             "native_score_or_size_filter", "detection_count_cap", "one_to_one_score_assignment_competition"]
    pivot = pivot.reindex(columns=order, fill_value=0)
    percentages = pivot.div(pivot.sum(1), axis=0)*100
    fig, ax = plt.subplots(figsize=(16, 6), layout="constrained")
    percentages.plot.bar(stacked=True, ax=ax, color=["tab:green", "gray", "tab:red", "tab:orange", "tab:pink", "tab:purple", "tab:blue"])
    ax.set(ylabel="% annotated target instances", xlabel="", ylim=(0, 100), title="Final score ≥.5, IoU .75: descriptive failure categories")
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    return fig


def plot_replay(report):
    table = report["postprocessing_replay"].query("split == 'val' and cohort == 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for ax, source in zip(axes, audit.conditions.SOURCES):
        pivot = table.loc[table.source.eq(source)].pivot(index="postprocess", columns="method", values="AP50_95").reindex(["native", "linear", "gaussian"])
        pivot.rename(columns=NAMES).plot.bar(ax=ax, rot=0)
        ax.set(title=source, xlabel="Offline postprocessing on the SAME pre-NMS boxes", ylabel="Diagnostic-sample AP50:95 (%)")
    fig.suptitle("No retraining; no GT used by postprocessing; these are not full-validation gains")
    return fig


def _trace(report, method, sid):
    return audit.read(report["directory"]/"eval_traces"/method/(sid+".json"))


def _focus_candidates(record, target):
    stages = record["stages"]; before = stages["roi_before_nms"]
    matrix = audit.conditions.iou_matrix(before["boxes"], record["gt_boxes"])
    raw = stages["roi_decoded_all"]
    if len(matrix):
        child = max(range(len(matrix)), key=lambda p: (matrix[p, target], before["scores"][p], -p))
        parent = record["native_parent_indices"][child]
        alignment = audit._align_candidates(record)
        raw_child = alignment[child]
        raw_parent = alignment[parent] if parent >= 0 else None
    else:
        child = parent = None; raw_parent = None
        full = audit.conditions.iou_matrix(raw["boxes"], record["gt_boxes"])
        raw_child = int(full[:, target].argmax()) if len(full) else None
    return child, parent, raw_child, raw_parent


def render_target(report, case_id, sid, target, *, origin):
    row = report["selected"].set_index("sample_id").loc[sid]
    ledger = audit.read(report["project"]/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/image_index.json")
    if audit.file_hash(row.image_path) != ledger[sid]: raise ValueError("Annotated image differs")
    with Image.open(row.image_path) as source: image = source.convert("RGB").copy()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")
    breadcrumbs = []
    traces = {m: _trace(report, m, sid) for m in audit.METHODS}
    extent = [row.gt_boxes[target]]
    focus = {}
    for method, record in traces.items():
        focus[method] = _focus_candidates(record, target)
        child, parent, raw_child, raw_parent = focus[method]
        for raw_index in (raw_child, raw_parent):
            if raw_index is not None: extent.append(record["stages"]["roi_decoded_all"]["boxes"][raw_index])
    x0 = max(0, min(b[0] for b in extent)); y0 = max(0, min(b[1] for b in extent))
    x1 = min(row.width, max(b[2] for b in extent)); y1 = min(row.height, max(b[3] for b in extent))
    pad = .25*max(x1-x0, y1-y0)
    crop = (max(0, x0-pad), min(row.width, x1+pad), min(row.height, y1+pad), max(0, y0-pad))
    for i, method in enumerate(audit.METHODS):
        record = traces[method]; stages = record["stages"]
        child, parent, raw_child, raw_parent = focus[method]
        notes = []
        for j, ax in enumerate(axes[i]):
            ax.imshow(image); ax.set_xlim(crop[:2]); ax.set_ylim(crop[2:]); ax.axis("off")
            for g, b in enumerate(row.gt_boxes):
                if b[2] < crop[0] or b[0] > crop[1] or b[3] < crop[3] or b[1] > crop[2]: continue
                color = "yellow" if g == target else "cyan"
                ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor=color, lw=2 if g == target else .8))
                ax.text(b[0], b[1], f"G{g}", color=color, backgroundcolor="black", fontsize=9, clip_on=True)
            if j < 2:
                stage_name = "rpn_all" if j == 0 else "roi_decoded_all"
                for line, (role, raw_index, color) in enumerate((("best", raw_child, "lime"), ("suppressor", raw_parent, "red"))):
                    if raw_index is None: continue
                    b = stages[stage_name]["boxes"][raw_index]
                    quality = audit.conditions.iou_matrix([b], [row.gt_boxes[target]])[0, 0]
                    score = stages["roi_decoded_all"]["scores"][raw_index]
                    ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor=color, lw=1.8, linestyle="--"))
                    ax.text(.01, .99-.075*line, f"P{raw_index} {role}: IoU {quality:.3f}"+(f" p={score:.6f}" if j else ""),
                        transform=ax.transAxes, va="top", color=color, backgroundcolor="black", fontsize=9, clip_on=True)
                    breadcrumbs.append(dict(case_id=case_id, source=row.source_id, sample_id=sid, gt_index=target,
                        method=method, stage=stage_name, role=role, raw_candidate_index=raw_index, IoU=quality, score=score))
            else:
                final = stages["final_conf_0.50"]
                legend = []
                for p, (b, probability) in enumerate(zip(final["boxes"], final["scores"], strict=True)):
                    quality = audit.conditions.iou_matrix([b], [row.gt_boxes[target]])[0, 0]
                    if b[2] < crop[0] or b[0] > crop[1] or b[3] < crop[3] or b[1] > crop[2]: continue
                    ax.add_patch(Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor="magenta", lw=1.1, linestyle="--"))
                    ax.text(b[0], b[1], f"D{p}", color="magenta", backgroundcolor="black", fontsize=8, clip_on=True)
                    if len(legend) < 6: legend.append(f"D{p}: p={probability:.3f}, IoU(G{target})={quality:.2f}")
                ax.text(.01, .99, "\n".join(legend) or "No final box at score .5", transform=ax.transAxes,
                    va="top", color="magenta", backgroundcolor="black", fontsize=8, clip_on=True)
            ax.set_title(f"{NAMES[method]} | "+["Original RPN seeds", "Refined boxes before NMS", "Native final, score ≥.5"][j], fontsize=11)
        best_iou = (audit.conditions.iou_matrix(stages["roi_before_nms"]["boxes"], [row.gt_boxes[target]]).max()
                    if stages["roi_before_nms"]["boxes"] else 0.)
        after_iou = (audit.conditions.iou_matrix(stages["roi_after_nms_uncapped"]["boxes"], [row.gt_boxes[target]]).max()
                     if stages["roi_after_nms_uncapped"]["boxes"] else 0.)
        if child is not None and parent is not None and parent >= 0:
            scope = audit.pair_scope(record, child, parent, report["identity"]["ranking"])
            note = "All-foreground geometry scope: "+scope["exclusion_reasons"]
        else: note = "Best eligible candidate survived NMS" if child is not None else "No pre-NMS eligible candidate"
        axes[i, 2].text(.01, .01, f"Best IoU: before NMS {best_iou:.3f} → after {after_iou:.3f}\n{note}",
            transform=axes[i, 2].transAxes, fontsize=8, color="white", bbox=dict(facecolor="black", alpha=.8), va="bottom", wrap=True)
    fig.suptitle(f"{case_id} | G{target} | {row.source_id} | {row.native_video_id} frame {row.centre_frame}\n"
                 f"Yellow: focus GT; cyan: other GT; lime: best candidate; red: its native suppressor; candidate IDs are model-local.\n{origin}", fontsize=11)
    path = report["directory"]/"visuals"/(case_id+".png"); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130); plt.close(fig)
    return breadcrumbs


def build_visuals(report):
    directory = report["directory"]
    for name, function in [("paired_stages", plot_stages), ("ordering_and_scope", plot_order_scope),
                           ("failure_categories", plot_failures), ("offline_postprocessing", plot_replay)]:
        fig = function(report); fig.savefig(directory/(name+".png"), dpi=140); plt.close(fig)
    previous = audit.conditions.open_report(report["project"])
    prior_cases = {c["case_id"]: c for c in audit.read(previous["directory"]/"cases.json")}
    focus = {"OV01": 4, "D3": 2, "OV02": 1, "NEW_chimpact_crowded_separated_1": 1}
    examples = []
    for name in audit.REVIEW_CASES:
        case = prior_cases[name]
        examples.append(dict(case_id=name, sample_id=case["sample_id"], gt_index=focus.get(name, 0),
                             origin="Previously visually reviewed case; illustrative, not a population estimate"))
    lost = report["lost_target_suppressors"].query("main == True and split == 'val' and method == 'original_control'")
    if len(lost):
        row = lost.sort_values(["accurate_other_animal_conflict", "candidate_quality"], ascending=False).iloc[0]
        examples.append(dict(case_id="AUTO_NMS_scope", sample_id=row.sample_id, gt_index=int(row.gt_index),
                             origin="Error-selected illustration of a lost accurate candidate; requires visual review"))
    targets = report["target_diagnostics"].query("main == True and split == 'val'")
    joined = targets.pivot(index=["sample_id", "gt_index"], columns="method", values="hit75")
    gains = joined.loc[~joined.original_control & joined.ranking]
    if len(gains):
        sid, g = gains.index[0]
        examples.append(dict(case_id="AUTO_ranking_gain", sample_id=sid, gt_index=int(g),
                             origin="Error-selected illustration where ranking gains an IoU .75 match"))
    missing = targets.query("method == 'original_control' and failure == 'no_accurate_refined_candidate' and target_overlap == True")
    if len(missing):
        row = missing.sort_values("roi_decoded_all_best_IoU").iloc[0]
        examples.append(dict(case_id="AUTO_missing_candidate", sample_id=row.sample_id, gt_index=int(row.gt_index),
                             origin="Error-selected illustration with no accurate refined candidate; requires visual review"))
    breadcrumbs = []
    for example in examples:
        breadcrumbs.extend(render_target(report, example["case_id"], example["sample_id"], example["gt_index"], origin=example["origin"]))
    pd.DataFrame(breadcrumbs).to_csv(directory/"visual_breadcrumbs.csv", index=False)
    audit.write(directory/"visual_examples.json", examples)
    return examples


def iou_sensitivity(report):
    """Check all ten COCO IoU thresholds using saved candidates, without inference."""
    rows = []
    main = report["selected"].loc[report["selected"].main & report["selected"].split.eq("val")]
    for method in audit.METHODS:
        for source, selected in main.groupby("source_id"):
            traces = [_trace(report, method, sid) for sid in selected.sample_id]
            for name in ("roi_before_nms", "roi_after_nms_uncapped", "final_conf_0.50"):
                matrices = [audit.conditions.iou_matrix(r["stages"][name]["boxes"], r["gt_boxes"]) for r in traces]
                gt_count = sum(len(r["gt_boxes"]) for r in traces)
                for threshold in np.linspace(.5, .95, 10):
                    matched = sum(len(audit.pipeline.maximum_matches(m, threshold)) for m in matrices)
                    rows.append(dict(method=method, source=source, stage=name, IoU=round(float(threshold), 2),
                                     GT=gt_count, matched=matched, candidate_recall=100*matched/gt_count))
    table = pd.DataFrame(rows); table.to_csv(report["directory"]/"iou_sensitivity.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for ax, source in zip(axes, audit.conditions.SOURCES):
        for method in audit.METHODS:
            for name, style in [("roi_before_nms", "--"), ("roi_after_nms_uncapped", "-")]:
                selected = table.loc[table.source.eq(source) & table.method.eq(method) & table.stage.eq(name)]
                ax.plot(selected.IoU, selected.candidate_recall, style, color=COLORS[method],
                        label=NAMES[method]+(" before NMS" if style == "--" else " after NMS"))
        ax.set(xlabel="Required IoU", ylabel="Maximum one-to-one candidate recall (%)", ylim=(0, 100), title=source)
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle("All COCO IoU thresholds; candidate recall is not AP50:95")
    fig.savefig(report["directory"]/"iou_sensitivity.png", dpi=140); plt.close(fig)
    return table
