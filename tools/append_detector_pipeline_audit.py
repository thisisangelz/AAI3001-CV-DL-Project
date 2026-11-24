"""Insert owned section 12F cells without changing any existing cell/output."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "mobilenet-broad-pipeline-audit-v1"

INTRO = """## 12F. Broader validation audit — locate the next useful experiment

This extends 12C using the **original selected Faster R-CNN MobileNet checkpoint**,
not the experimental quality head. It performs inference and measurements only.
No training, annotation editing, test-set inspection or model selection runs here.

We want to distinguish: missing proposals, damaging refinement, poor confidence
ranking, and useful boxes lost during suppression. Each stage gets a metric
suited to its job; we do not assign detector mAP to raw anchors or feature maps.

Three panels are kept separate:

1. **Representative validation sample:** 128 frames per source by default,
   sampled without replacement within recording components. Every component gets
   at least four frames (or all its frames if smaller), and remaining places are
   allocated proportionally. Each frame gets weight `component_size / sample_size`
   for estimates within its source. This avoids letting the forced component
   coverage silently change the source's frame distribution.
2. **Geometry stress sample:** up to six frames per source/category, spread
   across components and videos. Categories are GT-empty, small boxes (<1% image
   area), crowded (>=3 GT boxes), overlapping (GT pair IoU>=0.30), and ordinary
   (1–2 GT boxes without the small/overlap flags). Categories can overlap. These
   are geometric proxies, not manual occlusion or difficulty labels.
3. **Previous D1–D4/C1 review:** the same 104-frame diagnostic selection by
   default, reported separately. This preserves successful controls as well as
   failures. A frame belonging to several panels is inferred only once.

The broader sample is not the full validation set. Weighted results are sample
estimates, not new official mAP scores. Adjacent video frames remain correlated;
inspect source and recording-component concentration before generalising.

Run notebook setup/configuration, frozen-data loading and **8C source selection**
first. Keep training/general evaluation switches off. Sections 9–12E and the
quality-head notebook do not need to run. The audit saves each completed frame;
rerunning the same settings resumes. Original datasets/checkpoints stay read-only.

**Empty-proposal repair:** zero proposals are valid, especially on background
frames. Both tracers now handle that output shape. Rerun 12F.1 to reload the shared
helper and prepare the repaired report. Completed nonempty traces from the exact
pre-fix implementation are carried forward only when all other identity fields
match; their origins are recorded and the original report is preserved.
"""

CONFIG = '''# 12F.1 — Choose a fixed audit plan. This cell does not run model inference.
import importlib
from pathlib import Path
import pandas as pd
from IPython.display import display
from video_pipeline import detector_pipeline_audit as pipeline_audit
importlib.reload(pipeline_audit.stage_diag)  # Reload shared tracing fixes without a kernel restart.
pipeline_audit = importlib.reload(pipeline_audit)

_audit_required = ("FRAMES", "DATA_PIN", "CONFIG", "SOURCE_DIRS", "ANALYSIS_ROOT", "DEVICE")
_audit_missing = [name for name in _audit_required if name not in globals()]
if _audit_missing:
    raise RuntimeError("Run setup, frozen-data loading and 8C first. Missing: " + ", ".join(_audit_missing))

RUN_PIPELINE_AUDIT = False  # Change to True to run/resume; False reads saved results.
AUDIT_DEVICE = DEVICE      # Usually "cuda"; choose "cpu" explicitly if necessary.
AUDIT_MAX_NEW_FRAMES = None # None: finish the plan. E.g. 10: partial smoke run, then resume.
AUDIT_SETTINGS = dict(
    seed=42,
    frames_per_source=128,           # Representative frames PER SOURCE, not total.
    min_per_component=4,            # All validation recording components covered.
    stress_per_category_source=6,   # 0 disables geometry supplements.
    review_frames_per_video=20,     # 0 disables the previous D1-D4/C1 panel.
    thresholds=[0.10, 0.50, 0.90],   # Measurement cutoffs; no threshold tuning.
    small_area_fraction=0.01,
    overlap_iou=0.30,
    ranking_iou_gap=0.05,           # Minimum IoU difference for a ranking reversal.
)

AUDIT_PLAN = pipeline_audit.prepare(
    SOURCE_DIRS["fasterrcnn_mobile"], FRAMES, DATA_PIN, CONFIG,
    ANALYSIS_ROOT / "mobilenet_pipeline_audit_v1",
    device=AUDIT_DEVICE, settings=AUDIT_SETTINGS)
AUDIT_DIRECTORY = Path(AUDIT_PLAN["directory"])
AUDIT_RESULTS = None  # Prevent stale displays if this new plan has not run yet.

print("Original MobileNet checkpoint:", AUDIT_PLAN["source"])
print("Checkpoint epoch:", AUDIT_PLAN["identity"]["checkpoint_epoch"])
print("Unique frames to infer:", len(AUDIT_PLAN["rows"]))
print("Verified frames carried forward from the empty-proposal repair:", AUDIT_PLAN["reused_frames"])
print("Outputs:", AUDIT_DIRECTORY)
display(AUDIT_PLAN["inventory"])
_audit_selection = pd.DataFrame(AUDIT_PLAN["rows"])
display(_audit_selection.groupby("source_id")[["representative", "geometry_stress", "review_stress"]].sum())
print("Panel totals can overlap. Each unique frame is inferred once.")
'''

RUN = '''# 12F.2 — Run/resume, or reopen the planned report without inference.
if RUN_PIPELINE_AUDIT:
    AUDIT_RESULTS = pipeline_audit.run(AUDIT_PLAN, FRAMES, DATA_PIN, CONFIG,
                                       max_new_frames=AUDIT_MAX_NEW_FRAMES)
else:
    try:
        AUDIT_RESULTS = pipeline_audit.load_report(AUDIT_DIRECTORY)
    except FileNotFoundError:
        print("No saved audit yet. Set RUN_PIPELINE_AUDIT=True in 12F.1, then rerun 12F.1 and 12F.2.")

if AUDIT_RESULTS is not None:
    print("Status:", AUDIT_RESULTS["status"])
    if not AUDIT_RESULTS["status"]["complete"]:
        print("PARTIAL SAMPLE: resume the run before comparing the complete planned sample.")
    _summary = AUDIT_RESULTS["stage_summary"]
    _rep = _summary.loc[_summary.cohort.eq("representative")]
    print("1. BROADER SAMPLE: weighted geometric recall opportunity within each source.")
    display(_rep[["source_id", "stage", "frames", "components", "weighted_GT",
                  "potential_recall50_pct", "potential_recall75_pct"]].round(2))

    print("2. ACTUAL FINAL DETECTIONS: score-ordered matching, including false positives.")
    display(_rep.loc[_rep.stage.str.startswith("final_"), [
        "source_id", "stage", "score_recall50_pct", "score_recall75_pct",
        "precision50_pct", "FP50_per_frame"]].round(3))

    print("3. STAGE LOSSES: losses/recoveries can coexist; rows are not additive causes.")
    _loss = AUDIT_RESULTS["stage_losses"]
    display(_loss.loc[_loss.cohort.eq("representative"), [
        "source_id", "from_stage", "to_stage", "IoU", "eligible_weighted_GT",
        "lost_pct_of_prior_covered", "lost_pct_of_all_GT", "recovered_weighted_GT"]].round(2)
        if not _loss.empty else _loss)

    print("4. PAIRED REFINEMENT: proposal's GT kept fixed, rather than changing targets after regression.")
    _refinement = AUDIT_RESULTS["regression_summary"]
    display(_refinement.loc[_refinement.cohort.eq("representative")].round(3)
            if not _refinement.empty else _refinement)
    print("5. RANKING: compare competing boxes assigned to the same GT.")
    _ranking = AUDIT_RESULTS["ranking_summary"]
    display(_ranking.loc[_ranking.cohort.eq("representative")].round(2)
            if not _ranking.empty else _ranking)

    print("6. CATEGORY SLICES: representative frames only; categories overlap.")
    _categories = AUDIT_RESULTS["category_summary"]
    _interesting_stages = ["rpn_all", "roi_before_nms", "final_native_floor", "final_conf_0.50"]
    display(_categories.loc[_categories.stage.isin(_interesting_stages), [
        "source_id", "category", "stage", "frames", "potential_recall50_pct",
        "potential_recall75_pct", "FP50_per_frame"]].round(2)
        if not _categories.empty else _categories)

    print("7. SEPARATE STRESS PANELS: use these for explanation, not population estimates.")
    display(_summary.loc[_summary.cohort.ne("representative") & _summary.stage.isin(_interesting_stages), [
        "cohort", "source_id", "stage", "frames", "potential_recall50_pct", "potential_recall75_pct"]].round(2))

    print("RECORDING COMPONENT CHECK: look for concentration in a few recordings.")
    _components = AUDIT_RESULTS["component_summary"]
    display(_components.loc[_components.stage.eq("final_native_floor"), [
        "source_id", "component_uid", "frames", "score_recall50_pct", "score_recall75_pct",
        "FP50_per_frame"]].round(2))

    print("8. EXACT FRAMES TO REVIEW: full list saved as review_queue.csv.")
    display(AUDIT_RESULTS["review_queue"][[
        "source_id", "video_id", "centre_frame", "split", "case_id", "representative", "GT",
        "no_rpn50_GT", "nms_tight_lost_GT", "ranking_reversal_GT", "better_box_suppressed_GT",
        "FP50_at_0_50", "FP50_at_0_90"]].head(20))
    print("Exact suppression pairs (scores, boxes and GT overlaps): suppression_events.csv")
    print("Report location:", AUDIT_RESULTS["directory"])
'''

PLOT = '''# 12F.3 — Optional saved plot. No inference and no training.
if AUDIT_RESULTS is None:
    print("Run or load 12F.2 first.")
else:
    import matplotlib.pyplot as plt
    _plot_order = ["anchors", "rpn_decoded_all", "rpn_before_nms", "rpn_all",
                   "roi_decoded_all", "roi_before_nms", "final_native_floor"]
    _plot_names = ["Raw anchors", "RPN regression", "RPN pre-NMS", "RPN output",
                   "RoI regression", "RoI pre-NMS", "Final output"]
    _plot_data = AUDIT_RESULTS["stage_summary"]
    _plot_data = _plot_data.loc[_plot_data.cohort.eq("representative")]
    _sources = sorted(_plot_data.source_id.unique())
    fig, axes = plt.subplots(1, len(_sources), figsize=(7 * len(_sources), 4.5), squeeze=False)
    for ax, source in zip(axes[0], _sources):
        part = _plot_data.loc[_plot_data.source_id.eq(source)].set_index("stage").reindex(_plot_order)
        for column, label in [("potential_recall50_pct", "IoU >= 0.50"), ("potential_recall75_pct", "IoU >= 0.75")]:
            ax.plot(range(len(_plot_order)), part[column], marker="o", label=label)
        ax.set_title(source)
        ax.set_xticks(range(len(_plot_order)), _plot_names, rotation=30, ha="right")
        ax.set_ylabel("Weighted geometric recall opportunity (%)")
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.25)
        ax.legend()
    _partial = "PARTIAL — " if not AUDIT_RESULTS["status"]["complete"] else ""
    fig.suptitle(_partial + "Fixed validation sample — candidate availability, not stage accuracy or mAP")
    fig.tight_layout()
    _plot_path = Path(AUDIT_RESULTS["directory"]) / "pipeline_opportunity.png"
    fig.savefig(_plot_path, dpi=160, bbox_inches="tight")
    plt.show()
    print("Saved:", _plot_path)
'''

READING = """### How to use 12F to choose one experiment

Read the broader sample by source first, then category slices and stress panels.
Do not combine stress rows with representative rows or count overlapping categories
as independent groups. `selection_inventory.csv` shows every sampled component.

- **Before RoI:** raw anchors are starting geometry, not predictions. Compare
  `rpn_decoded_all` -> `rpn_topk_before_size_score` -> `rpn_before_nms` ->
  `rpn_after_nms_uncapped` -> `rpn_all`. This separates objectness top-K, size/score
  filtering, RPN NMS and the RPN count cap. A missing proposal alone does not
  establish a backbone problem; regression can recover from a low-IoU proposal.
- **Refinement:** `regression_pairs.csv` compares the same proposal before and
  after adjustment against its original best GT. `positive_like` means inference
  proposal IoU>=0.50, not the exact training sampling/assignment. Inspect losses
  and recoveries as well as mean IoU change. Boxes can switch their best GT.
- **Confidence and suppression:** `ranking_summary.csv` compares same-best-GT
  candidates with IoU>=0.50. A reversal means the highest-confidence candidate is
  at least 0.05 IoU worse than the best candidate. This is conditional on at least
  two eligible candidates, not a global probability-calibration metric. Strict
  score reversals and quality gaps between equal-scoring boxes are reported
  separately, so score saturation is not mistaken for a strict preference.
  `suppression_events.csv` records the suppressed box, a native-kept suppressor,
  both scores, mutual IoU and their overlaps with the affected GT. Equal-score ties
  and different best-GT assignments are flagged; GT assignment is an identity proxy.
- **Opportunity:** `potential_recall*` uses **exact maximum-cardinality one-to-one
  matching**, ignoring scores. It is the geometric recall available in the saved
  boxes at that stage. It does not certify correct classification or achievable
  mAP. The older 12C uses greedy IoU matching, so the two matching metrics can
  differ in ambiguous cases. Actual final recall instead uses score-ordered
  matching; official mAP remains in section 9.
- **Detection versus localisation:** preserve both IoU 0.50 and 0.75. A tight box
  replaced by a loose one may retain recall at 0.50 while losing it at 0.75.
  Large numbers of unselected candidates are expected; do not call all of them
  detector false positives. Final FP/frame is provided separately, including
  annotated-empty frames. Empty annotations do not guarantee true absence.

Decide from repeatable patterns: accurate candidates ranking poorly support a
scoring-objective experiment; poor geometry supports regression work; missing
proposals support RPN/anchor investigation; valid overlapping animals suppressed
support suppression work. Check exact frames and annotation ambiguity before
attributing a cause. No intervention is automatically chosen by these cells.

**Files survive kernel closure.** The report saves selection/inventory, provenance,
status, per-frame JSON, all displayed tables and the optional plot. Anchor/RPN
early-stage measurements are saved; full raw anchor arrays are intentionally not.
Final native-floor predictions are also exported for the existing custom-cache
viewer; unscanned frames must remain marked unprocessed.

To reopen a saved report without dataset loading or inference, run the notebook's
first import/setup cell, then:

```python
from video_pipeline import detector_pipeline_audit as pipeline_audit
AUDIT_RESULTS = pipeline_audit.load_report(r"PASTE THE PRINTED REPORT DIRECTORY")
```

Then run the display part of 12F.2 (starting at `if AUDIT_RESULTS is not None`) or
inspect `AUDIT_RESULTS["stage_summary"]` directly. To resume inference, prepare the
same settings in 12F.1 and enable `RUN_PIPELINE_AUDIT`. Different settings, weights,
code or hardware receive another fingerprinted directory. No results are implied
until you run the scan and its status says `complete=True`.
"""


def main():
    for source in (CONFIG, RUN, PLOT):
        ast.parse(source)
    path = ROOT / "notebooks/detector_model_comparison.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if TAG not in c.get("metadata", {}).get("tags", [])]
    index = next(i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("## 13."))
    additions = []
    for suffix, kind, source in (("intro", "markdown", INTRO), ("config", "code", CONFIG),
                                  ("run", "code", RUN), ("plot", "code", PLOT),
                                  ("reading", "markdown", READING)):
        cell = dict(id="mobilenet-broad-audit-" + suffix, cell_type=kind,
                    metadata={"tags": [TAG]}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        additions.append(cell)
    notebook["cells"] = cells[:index] + additions + cells[index:]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Inserted 12F before section 13; all other cells and outputs preserved.")


if __name__ == "__main__":
    main()
