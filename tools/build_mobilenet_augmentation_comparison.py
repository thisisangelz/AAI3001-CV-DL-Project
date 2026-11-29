"""Build the standalone, analysis-only comparison notebook."""
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/mobilenet_augmentation_comparison.ipynb"


def cell(kind, source):
    source = source.strip() + "\n"
    item = dict(cell_type=kind, id="augcmp-" + sha256(source.encode()).hexdigest()[:12],
                metadata={}, source=source.splitlines(keepends=True))
    if kind == "code": item.update(execution_count=None, outputs=[])
    return item


def md(source): return cell("markdown", source)
def code(source): return cell("code", source)


CELLS = [
md('''
# MobileNet augmentation: comparison of completed experiments

**Question:** Did obstruction, lighting, or chimp-overlap augmentation improve
real validation **AP50:95**, especially deployment-relevant ChimpACT performance,
without harmful regressions in ordinary cases?

Compare the historical native-loss control with all three selected augmentation
models. Use overall performance, shared difficult-case groups, ordinary controls,
recording variation and paired annotated examples together. A targeted benefit
and a general improvement are different conclusions. No new winner is selected
from difficult-case examples.

This notebook **does not train**. Sections 1-14 read the completed checkpoints,
histories and saved predictions. Sections 15-18 present the completed frozen
real/synthetic evaluation; their inference switch is off by default. Original runs remain
unchanged. Friends' relocated results are under **`notebooks/work2/chimp_aug/`**.
New reports use the short **`notebooks/work2/aug_compare/`** path.

Run from a fresh `cvdl` kernel, top to bottom. CPU is sufficient. The first pass
can take several minutes to calculate COCO metrics and read thumbnail images;
completed metric and image shards are cached, so interrupted analysis can be
continued with **Run All**. No installation or download is performed.

**Interpretation constraints:** one seed per intervention; a historical control;
three ChimpACT validation recording components; reused validation data; and
overlap **plus appearance** is a combined intervention. Subgroup investigations
are exploratory because overall results have already been inspected. These
analyses neither establish an independent test result nor prove overfitting was fixed.
'''),
md('''
## 1. Setup

Find the project from either the repository root or `notebooks/`. Use existing
CPU/CUDA PyTorch, pandas, matplotlib, Pillow and pycocotools from the project environment.
No variables from the training notebooks are required.
'''),
code('''
from pathlib import Path
import importlib, json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image as DisplayImage

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_augmentation_comparison.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import mobilenet_augmentation_comparison as comparison
comparison = importlib.reload(comparison)
print("Python:", sys.executable)
print("Project:", PROJECT_ROOT)
'''),
md('''
## 2. Input locations, settings and analysis switches

Friend 1 = obstruction; friend 2 = lighting. Paths below point directly to the
received run folders: do not copy them into the old long training path.
The owner run is the completed **overlap + appearance** version, not an earlier
overlap pilot. Keep each model's existing best epoch (17/20/20); selection used
the same full-validation equal-source AP50:95 policy over 25 completed epochs.

The common `.5` score cutoff is for recall and drawings only. COCO AP still uses
all cached detections from the original `.001` floor and max 100 detections.
Changing a score cutoff can change recall through calibration; AP50:95 remains
the main threshold-sweeping metric. No model-specific threshold tuning occurs.
'''),
code('''
RUN_DIRS = {name: PROJECT_ROOT / path for name, path in comparison.DEFAULT_RUNS.items()}
# Friend 1: notebooks/work2/chimp_aug/obstruction/runs/51d0468809c45871
# Friend 2: notebooks/work2/chimp_aug/lighting/runs/ebf2b83b7f99a0e4
CONTROL_CACHE = PROJECT_ROOT / comparison.DEFAULT_CONTROL
SHARED_INPUTS = PROJECT_ROOT / "notebooks/work/mobilenet_augmentation_shared"
IMAGE_ROOT = PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work2/aug_compare"

SETTINGS = dict(comparison.DEFAULTS)
SETTINGS.update(score_cutoff=.5, recall_bootstraps=2000, panel_per_group_source=2)
RUN_PHOTOMETRY = True        # Verified 64px image statistics, cached in 256-frame shards.
MAX_NEW_IMAGE_SHARDS = None  # Optional session cap; rerun to continue.
RUN_LIGHT_PROXY_AP = True
BUILD_REVIEW_PANEL = True
RUN_AP_BOOTSTRAP = False     # Slow optional exact AP resampling; no inference.
AP_BOOTSTRAP_REPLICATES = 100
MAX_NEW_AP_REPLICATES = None # Optional session cap; completed replicates persist.
DISPLAY_REVIEWED_CASES = ["OV01", "OV02", "LL01", "CHECK_chimpact_0"]
DISPLAY_CHANGED_OUTCOME = "regression"  # Or improvement / persistent_miss.
DISPLAY_MAX_CHANGED = 3
SETTINGS["photometry_enabled"] = RUN_PHOTOMETRY

display(pd.DataFrame([dict(model=k, run_folder=str(v)) for k, v in RUN_DIRS.items()]))
'''),
md('''
## 3. Verify model, data and experiment comparability

Verify actual CPU-loaded `best.pt` tensor hashes against prediction identities,
all shard identities, exact validation coverage/order/GT/dimensions and finite
predictions. Compare shared data checksums, initialisation, runtime/configuration,
training-draw sequences, complete 25-epoch histories and strict-best selection.
An integrity mismatch stops analysis rather than silently running new inference.

Different GPUs are recorded; they prevent attributing raw wall-time differences
solely to augmentation. Overlap's helper/settings differ intentionally to include
donor geometry and appearance changes. Historical control allowed adaptive
stopping and actually finished at 25; it is not a newly trained current-engine control.
'''),
code('''
CONTEXT = comparison.load(PROJECT_ROOT, runs=RUN_DIRS, control_cache=CONTROL_CACHE,
    shared=SHARED_INPUTS, image_root=IMAGE_ROOT, output=OUTPUT_ROOT, settings=SETTINGS)
REPORT_DIR = CONTEXT["directory"]
FRAMES = comparison.inventory(CONTEXT)
display(CONTEXT["audit"])
display(FRAMES.groupby("source_id").agg(frames=("sample_id", "size"),
    recordings=("component_uid", "nunique"), chimps=("n_gt", "sum")))
print("Reports:", REPORT_DIR)
print("All augmentation runs share exactly the same 25 training draw sequences.")
print("All four models use the same frozen real validation frames and native GT.")
'''),
md('''
## 4. Overall AP50:95 and secondary metrics

COCO AP is recomputed from saved detections and **all native GT** in the selected
images, never averaged across frame AP or recording AP. The primary overall
summary remains the equal-weight mean of ChimpACT and PanAf source APs; it is not
frame-pooled AP, which would heavily weight PanAf. All changes below are
**percentage points**, not relative percentages or significance tests.
'''),
code('''
OVERALL = comparison.score_groups(CONTEXT, FRAMES,
    {"all": FRAMES.sample_id.tolist()}, filename="overall_metrics.csv")
display(OVERALL[["source", "method", "frames", "recordings", "AP50_95", "delta_AP50_95",
    "AP50", "delta_AP50", "AP75", "delta_AP75", "AR100", "delta_AR100"]].round(3))
display(OVERALL.pivot(index="method", columns="source", values="AP50_95")
    .reindex(comparison.METHODS).round(3))
print("Small positive point differences do not establish reliable improvement or equivalence.")
'''),
md('''
## 5. Learning curves, actual augmentation exposure and cost

Compare full real-validation AP curves and actual training exposure, not merely
the requested augmentation probability: safety gates can reject attempted pastes
or obstructions. Overlap's appearance and paste counts overlap.

Training losses concern different augmented inputs/targets and are not a fair
standalone performance ranking. Lower augmented training loss cannot establish
that the train–validation generalisation gap shrank. No matched unaugmented
training-AP comparison is performed here.

Session hours include saving/replay overhead, exclude setup/preflight and breaks;
historical session totals are unavailable. Different GPUs/power/other workloads
confound time comparisons. The updates/presentations are the matched budget.
'''),
code('''
CURVES, TIMING, EXPOSURE = comparison.curves_and_cost(CONTEXT)
display(TIMING.round(3))
display(EXPOSURE.round(2))
for fig in comparison.plot_overview(CONTEXT, OVERALL, CURVES):
    display(fig); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 4))
for method in comparison.METHODS:
    part = CURVES.loc[(CURVES.method == method) & (CURVES.source == "source_macro")]
    ax.plot(part.epoch, part.train_loss, label=comparison.LABELS[method], color=comparison.COLORS[method])
ax.set(xlabel="Completed epoch", ylabel="Native total loss", title="Training loss on each run's own augmented inputs")
ax.legend(); fig.tight_layout(); fig.savefig(REPORT_DIR / "training_loss.png", dpi=140)
display(fig); plt.close(fig)
'''),
md('''
## 6. Shared geometry groups and ordinary controls

Apply identical groups to all models. `single` = one native GT box;
`separated_multi` = multiple boxes with no pairwise IoU > .05;
`box_overlap_proxy` = at least one box pair with IoU > .05, matching the training
notebooks' reports. This does **not** certify intersecting chimp silhouettes,
heavy occlusion or an absence of other difficulties. Single/separated groups
also do not certify ordinary visibility or exhaustive annotations.

Additional overlapping checks: any GT box <1% of image area, and any box reaching
the outer 1% of the image. These are size/edge proxies. They are not mutually
exclusive, and subgroup APs do not add up to overall AP. Group differences may
also reflect object size, recordings and condition mixtures. Within each group,
models are paired on exactly the same frames. Empty images remain in overall AP;
AP is undefined for a group containing no labelled chimps.
'''),
code('''
CONDITION_METRICS = comparison.score_groups(CONTEXT, FRAMES)
display(FRAMES.groupby(["source_id", "condition"]).agg(frames=("sample_id", "size"),
    recordings=("component_uid", "nunique"), GT=("n_gt", "sum")))
display(CONDITION_METRICS.loc[CONDITION_METRICS.condition != "all",
    ["condition", "source", "method", "frames", "GT", "recordings", "AP50_95", "delta_AP50_95"]].round(3))
fig = comparison.plot_conditions(CONTEXT, CONDITION_METRICS)
display(fig); plt.close(fig)
'''),
md('''
## 7. Recording variation

Recompute each recording's AP with its own frames. Report gains and regressions
across recordings instead of treating adjacent video frames as independent.
These per-recording APs are descriptive and must not be averaged to reconstruct
the full-validation AP. Show all **three ChimpACT recordings** explicitly;
thousands of frames cannot compensate for the limited independent support.
'''),
code('''
RECORDINGS = comparison.recording_metrics(CONTEXT, FRAMES)
display(RECORDINGS.loc[RECORDINGS.source == "chimpact",
    ["component_uid", "method", "frames", "GT", "AP50_95", "delta_AP50_95"]].round(3))
_directions = RECORDINGS.loc[RECORDINGS.method != "original_control"].copy()
_directions["improved"] = _directions.delta_AP50_95 > 0
_directions["regressed"] = _directions.delta_AP50_95 < 0
display(_directions.groupby(["source", "method"]).agg(recordings=("component_uid", "size"),
    improved=("improved", "sum"), regressed=("regressed", "sum"),
    smallest_change=("delta_AP50_95", "min"), largest_change=("delta_AP50_95", "max")).round(3))
fig = comparison.plot_recordings(CONTEXT, RECORDINGS)
display(fig); plt.close(fig)
'''),
md('''
## 8. Target recall with paired recording-level uncertainty

At the same fixed score cutoff, match predictions one-to-one against **all GT
first**, then inspect overlapping/small/edge targets. One detection cannot count
for two chimps. This also prevents a prediction matched to an easy chimp being
reused as a hit on a nearby difficult chimp.

Intervals below bootstrap the paired **recall difference**, resampling complete
recording components. They are **not AP intervals**, do not quantify training-seed
variability and are fragile with only three ChimpACT recordings. They are a
diagnostic supplement to AP50:95. Native-GT unmatched predictions are not
automatically genuine false alarms where annotations are incomplete.
'''),
code('''
FRAME_COUNTS = comparison.frame_detection_counts(CONTEXT)
RECALL = comparison.recall_report(CONTEXT, FRAME_COUNTS)
display(RECALL.loc[RECALL.method != "original_control",
    ["source", "target", "method", "GT", "recordings_with_targets", "recall50", "recall75",
     "delta_recall75", "delta_recall75_lo", "delta_recall75_hi", "uncertainty_note"]].round(3))
fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
for ax, source in zip(axes, comparison.SOURCES):
    part = RECALL.loc[(RECALL.source == source) & (RECALL.method != "original_control") &
        RECALL.target.isin(["all", "box_overlap_proxy", "no_box_overlap_proxy"])]
    for offset, method in zip([-.2, 0, .2], comparison.METHODS[1:]):
        p = part.loc[part.method == method].set_index("target").reindex(["all", "box_overlap_proxy", "no_box_overlap_proxy"])
        x = np.arange(3) + offset
        ax.plot(x, p.delta_recall75, "o", label=comparison.LABELS[method], color=comparison.COLORS[method])
        for xx, (_, r) in zip(x, p.iterrows()):
            if pd.notna(r.delta_recall75_lo):
                ax.plot([xx, xx], [r.delta_recall75_lo, r.delta_recall75_hi], color="grey", alpha=.65)
    ax.axhline(0, color="black", lw=.7)
    ax.set(title=source, xticks=range(3), xticklabels=["All GT", "Overlap proxy", "No overlap proxy"],
        ylabel="Recall at IoU .75 change (points)")
axes[0].legend(fontsize=8)
fig.savefig(REPORT_DIR / "paired_recall_intervals.png", dpi=140)
display(fig); plt.close(fig)
'''),
md('''
## 9. Lighting statistics and proxy performance

Read each real image once as a verified 64-pixel thumbnail. Mean luminance bins
are fixed: <.25 dim, .25–.5 mid, >=.5 bright. P90–P10 >=.55 marks a broad image
luminance-range proxy. These are **not certified chimp-lighting labels**: bright
sky can coexist with a dark chimp; monochrome night imaging and background
content are confounds. Results diagnose image conditions, not proof that the
lighting augmentation solved real shadows.

The first pass reads 22,044 JPEGs but never runs a detector. Atomic 256-frame
shards support interruption. If an optional shard cap is set, coverage stays
visible and lighting AP is deferred until all frames have statistics.
'''),
code('''
LIGHTS = comparison.photometry(CONTEXT, max_new_shards=MAX_NEW_IMAGE_SHARDS) if RUN_PHOTOMETRY else pd.DataFrame()
LIGHT_METRICS = pd.DataFrame()
if len(LIGHTS):
    LIGHT_FRAMES = FRAMES.merge(LIGHTS, on="sample_id", validate="one_to_one")
    display(LIGHT_FRAMES.groupby(["source_id", "light_bin"]).agg(frames=("sample_id", "size"),
        recordings=("component_uid", "nunique"), GT=("n_gt", "sum")))
    if len(LIGHTS) == len(FRAMES) and RUN_LIGHT_PROXY_AP:
        _groups = {"mean_luma_" + g: LIGHT_FRAMES.loc[LIGHT_FRAMES.light_bin == g, "sample_id"].tolist()
                   for g in ["dim", "mid", "bright"]}
        _groups["wide_luma_range_proxy"] = LIGHT_FRAMES.loc[LIGHT_FRAMES.uneven_proxy, "sample_id"].tolist()
        LIGHT_METRICS = comparison.score_groups(CONTEXT, FRAMES, _groups, filename="lighting_proxy_metrics.csv")
        display(LIGHT_METRICS[["condition", "source", "method", "frames", "GT", "recordings",
            "AP50_95", "delta_AP50_95"]].round(3))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
        for ax, source in zip(axes, comparison.SOURCES):
            p = LIGHT_METRICS.loc[(LIGHT_METRICS.source == source) & (LIGHT_METRICS.method != "original_control")]
            p.pivot(index="condition", columns="method", values="delta_AP50_95").reindex(columns=comparison.METHODS[1:]).rename(columns=comparison.LABELS).plot.barh(ax=ax,
                color=[comparison.COLORS[m] for m in comparison.METHODS[1:]])
            ax.axvline(0, color="black", lw=.7); ax.set(title=source, xlabel="AP50:95 change (points)", ylabel="")
        fig.savefig(REPORT_DIR / "lighting_proxy_deltas.png", dpi=140)
        display(fig); plt.close(fig)
    else:
        print("Lighting AP deferred: finish photometry or enable RUN_LIGHT_PROXY_AP.")
else:
    print("Photometry disabled; geometry and reviewed-case comparisons remain available.")
'''),
md('''
## 10. Reuse the earlier reviewed difficult cases

Reuse the 31 prior visual reviews, including real overlap, mixed external
obstruction, lighting examples and ordinary controls. Image hashes bind reviews
to the exact cached frames. Previously assigned GT indices remain unchanged.
The tiny, previously selected examples explain mechanisms; they are **not a
representative occlusion benchmark**. A mixed case remains mixed. Review notes
were assistant visual inspection, not independent exhaustive human annotations.

Plots show native GT, then all four frozen models. Cyan = GT; lime = matched at
IoU .50; magenta = unmatched. Confidence and IoU are annotated. The .50 and .75
hit counts use the same fixed score cutoff. Actual epochs appear in each panel.
'''),
code('''
PREVIOUS_CASES = comparison.reviewed_cases(CONTEXT)
display(pd.DataFrame(PREVIOUS_CASES)[["case_id", "source", "verdict", "confounds"]])
REVIEWED_TARGETS = comparison.reviewed_results(CONTEXT, PREVIOUS_CASES)
display(REVIEWED_TARGETS.groupby(["source", "condition", "method"], as_index=False)
    [["GT", "hit50", "hit75"]].sum())
_previous_by_id = {c["case_id"]: c for c in PREVIOUS_CASES}
for case_id in DISPLAY_REVIEWED_CASES:
    path = comparison.render_case(CONTEXT, _previous_by_id[case_id])
    print(case_id, "-", _previous_by_id[case_id]["verdict"])
    display(DisplayImage(filename=str(path)))
'''),
md('''
## 11. Prediction-blind condition-review panel

Create a small supplementary panel by geometry/lighting proxies, source and
recording rotation **without using model results**. Candidate membership is
fixed for this report. The panel is intentionally condition-balanced rather
than a random sample of the deployment population; report descriptive results
and support counts, not a population-wide occlusion success rate.

Inspect GT-only images before looking at predictions. In the next cell, replace
the empty `NEW_REVIEWS` with entries such as the commented example. Record the
actual condition and GT indices: `chimp_on_chimp_overlap`,
`external_obstruction`, `difficult_lighting`, or `ordinary_control`. Conditions
may overlap. Do not assign precise visibility percentages without reliable
annotations. List confounds (small size, truncation, lighting, other occlusion).
Mark a review complete only after checking the image; do not copy its proxy tag
as truth. The original native annotation is never edited.

The JSON file is written once and edits are preserved on Run All. Unreviewed
examples never silently become verified difficulties. Results remain descriptive
even after review. More data is not required to use the existing reviewed cases.
'''),
code('''
_panel_ready = not RUN_PHOTOMETRY or len(LIGHTS) == len(FRAMES)
REVIEW_PANEL = comparison.make_review_panel(CONTEXT, FRAMES, LIGHTS) if BUILD_REVIEW_PANEL and _panel_ready else []
if REVIEW_PANEL:
    display(pd.DataFrame(REVIEW_PANEL)[["case_id", "source", "selection_reasons", "reviewed", "verdict"]])
    # Change the ID to inspect any candidate without displaying model predictions.
    PANEL_CASE_TO_INSPECT = "PANEL_001"
    _panel_by_id = {c["case_id"]: c for c in REVIEW_PANEL}
    display(DisplayImage(filename=str(comparison.render_case(CONTEXT,
        _panel_by_id[PANEL_CASE_TO_INSPECT], predictions=False))))
    print("Persistent reviews:", REPORT_DIR / "condition_reviews.json")
elif BUILD_REVIEW_PANEL:
    print("Finish the cached photometry pass before freezing this review panel.")
'''),
code('''
NEW_REVIEWS = []
# Example format only: inspect the actual frame before filling any labels.
# NEW_REVIEWS = [dict(case_id="PANEL_001", reviewed=True, reviewer="your name",
#     verdict="Describe the visible difficulty", confounds="Other visible issues",
#     frame_conditions=["chimp_on_chimp_overlap"],
#     review_targets={"chimp_on_chimp_overlap": [0, 1]})]

PANEL_RESULTS = pd.DataFrame()
if BUILD_REVIEW_PANEL and REVIEW_PANEL:
    REVIEW_PANEL = comparison.update_reviews(CONTEXT, NEW_REVIEWS)
    _checked = [c for c in REVIEW_PANEL if c["reviewed"]]
    print(f"Reviewed panel frames: {len(_checked)}/{len(REVIEW_PANEL)}")
    if _checked:
        PANEL_RESULTS = comparison.reviewed_results(CONTEXT, _checked, filename="panel_target_results.csv")
        display(PANEL_RESULTS.groupby(["source", "condition", "method"], as_index=False)[["GT", "hit50", "hit75"]].sum())
        _groups = {label: [c["sample_id"] for c in _checked if label in c["frame_conditions"]]
                   for label in sorted({label for c in _checked for label in c["frame_conditions"]})}
        if _groups:
            display(comparison.score_groups(CONTEXT, FRAMES, _groups,
                filename="review_panel_frame_AP.csv").round(3))
    else:
        print("No verified panel labels yet. Earlier reviewed cases and proxy statistics remain separate.")
'''),
md('''
## 12. Improvements, regressions and persistent failures

Use all validation frames to count how often each model changes the number of
matched detections at IoU .75 and the fixed score cutoff. These are paired
per-frame count changes, **not AP changes** and not independent trials.

Select a seeded example from each outcome/source/model to explain differences.
These examples are explicitly **outcome-selected**, unlike the blind review
panel; do not use them to estimate prevalence. A displayed regression could
reflect score calibration, localisation or missing detection. Do not infer an
NMS/ranking-stage cause from final detections alone.
'''),
code('''
CHANGED_CASES = comparison.changed_cases(CONTEXT, FRAME_COUNTS, FRAMES)
_all_counts = FRAME_COUNTS.loc[FRAME_COUNTS.target == "all"]
_baseline = _all_counts.loc[_all_counts.method == "original_control", ["sample_id", "hit75"]]
_changes = _all_counts.loc[_all_counts.method != "original_control"].merge(
    _baseline, on="sample_id", suffixes=("", "_control"), validate="many_to_one")
_changes["outcome"] = np.where(_changes.hit75 > _changes.hit75_control, "more_hits",
    np.where(_changes.hit75 < _changes.hit75_control, "fewer_hits", "same_hits"))
display(_changes.groupby(["source", "method", "outcome"]).size().rename("frames").reset_index())
display(pd.DataFrame(CHANGED_CASES)[["case_id", "source", "method", "outcome", "delta_hit75"]])
_show = [c for c in CHANGED_CASES if c["outcome"] == DISPLAY_CHANGED_OUTCOME][:DISPLAY_MAX_CHANGED]
for case in _show:
    display(DisplayImage(filename=str(comparison.render_case(CONTEXT, case))))
'''),
md('''
## 13. Optional exact AP uncertainty

Off by default: exact paired recording-cluster bootstrap of source AP50:95 can
take a long time on CPU. It repeatedly recomputes pooled COCO AP from cached
predictions; it is **not** a bootstrap of mean recording AP. Repeated sampled
recordings retain their multiplicity. Both models use each identical resample.
Completed replicates are cached, so this optional step can be interrupted.

Even a narrow interval does not cover training-seed uncertainty, multiple
exploratory comparisons or validation-based selection bias. With three ChimpACT
recordings, intervals remain fragile. The default recall intervals in section 8
must never be described as AP confidence intervals.
'''),
code('''
if RUN_AP_BOOTSTRAP:
    AP_INTERVALS = comparison.optional_ap_bootstrap(CONTEXT, FRAMES,
        repetitions=AP_BOOTSTRAP_REPLICATES, max_new_replicates=MAX_NEW_AP_REPLICATES)
    display(AP_INTERVALS.round(3))
else:
    print("Exact AP bootstrap disabled. Per-recording AP and paired recall uncertainty are already available.")
'''),
md('''
## 14. Documentation and presentation takeaways

Use one common comparison table and state which conclusion the evidence supports:

| Observation | Defensible wording |
|---|---|
| Overall and intended conditions improve consistently | Evidence of a broader benefit; still disclose seed/control limits |
| Intended conditions improve, overall approximately unchanged | Targeted benefit with limited overall impact |
| Intended conditions improve, ordinary cases regress | A trade-off to assess for deployment |
| Small/inconsistent differences | No clear demonstrated improvement |

No automatic 'winner' or equivalence claim is made. Keep AP50:95 primary and
report both datasets. ChimpACT is deployment-relevant but does not represent
every zoo. Do not change subgroup definitions to favour a model or present
selected illustrations as a representative benchmark. Human-verified external
frames should be called an independent test only if they have not influenced
development; do not use this notebook to tune against them.

All reports/figures below are local analysis artifacts. The three source runs,
model weights, native annotations and checkpoint selection are unchanged.
'''),
code('''
_headline = OVERALL.loc[(OVERALL.condition == "all") & (OVERALL.source == "source_macro") &
    (OVERALL.method != "original_control")]
for r in _headline.itertuples():
    print(f"{comparison.LABELS[r.method]}: AP50:95 {r.AP50_95:.3f}; change {r.delta_AP50_95:+.3f} points.")
print("\\nRead targeted and recording results before deciding whether any trade-off is useful.")
print("Verified physical-obstruction evidence currently comes from a small selected case set.")
print("No conclusion here proves the generalisation gap was fixed.")
print("\\nSaved analysis:", REPORT_DIR)
display(pd.DataFrame([dict(file=p.name, size_KB=round(p.stat().st_size/1024, 1))
    for p in sorted(REPORT_DIR.iterdir()) if p.is_file()]))
'''),
]


def main():
    from append_mobilenet_augmentation_stress import CELLS as STRESS_CELLS
    notebook = dict(cells=CELLS + STRESS_CELLS, metadata=dict(
        kernelspec=dict(display_name="cvdl", language="python", name="python3"),
        language_info=dict(name="python", version="3.12.14")), nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK.name}: {len(CELLS) + len(STRESS_CELLS)} cells")


if __name__ == "__main__": main()
