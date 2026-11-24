"""Append the cached matched-condition audit, preserving every existing cell."""
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_experiment_rankingloss.ipynb"
MARKER = "## 13. ChimpACT versus PanAf: matched-condition audit"


def md(text):
    return dict(cell_type="markdown", id="cond-"+sha256(text.encode()).hexdigest()[:12],
                metadata={}, source=text.strip().splitlines(keepends=True))


def code(text):
    return dict(cell_type="code", id="cond-"+sha256(text.encode()).hexdigest()[:12],
                metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(keepends=True))


CELLS = [
md('''
## 13. ChimpACT versus PanAf: matched-condition audit

**Question:** Does ChimpACT remain worse when comparing similar chimp counts,
sizes and box-overlap conditions? Single chimp and separated crowds are controls;
they are not assumed difficult. Heavy occlusion is a separate, visually assessed
condition. This is diagnostic validation analysis, not a new unseen test.

The following cells are self-contained: run from here without rerunning training.
They read the selected original-control and ranking **epoch-20** prediction caches.
Both use all native detections down to .001 and max 100 for COCO **AP50:95**.
No weights, loss, NMS, training sampler or checkpoint selection are changed.

Default switches read the report already generated. Enable a build switch only
to reconstruct it; building uses CPU, existing predictions and cached images.
'''),
code('''
from pathlib import Path
import importlib
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image as DisplayImage

_here = Path.cwd().resolve()
CONDITION_PROJECT = next(p for p in (_here, *_here.parents)
    if (p / "notebooks/video_pipeline/mobilenet_condition_comparison.py").is_file())
if str(CONDITION_PROJECT / "notebooks") not in sys.path:
    sys.path.insert(0, str(CONDITION_PROJECT / "notebooks"))
from video_pipeline import mobilenet_condition_comparison as conditions
conditions = importlib.reload(conditions)
BUILD_CONDITION_REPORT = False
BUILD_CONDITION_VISUALS = False
CONDITION_REPORT = (conditions.build(CONDITION_PROJECT) if BUILD_CONDITION_REPORT
                    else conditions.open_report(CONDITION_PROJECT))
print("Report:", CONDITION_REPORT["directory"])
print("Selected checkpoints: original control epoch 20 and ranking epoch 20")
print("No training or model inference is run by these cells.")
'''),
md('''
## 14. Dataset mixture, shared conditions and AP50:95

The automatic groups are mutually exclusive: empty; one chimp; two disjoint GT
boxes; at least three disjoint GT boxes; light box intersection; substantial
box overlap. Substantial overlap means intersection / **smaller box area ≥ .30**.
Rectangular boxes can intersect without chimp silhouettes occluding one another.
These are **geometry proxies**, not verified occlusion labels.
Counts refer to **labelled** chimps. Visual inspection below found a partial chimp
missing from one native annotation, so one box does not certify one visible chimp.

1. `full_validation` describes the original population. Saved benchmark AP stays unchanged.
2. `spaced` retains frames at least .4 seconds apart per video. ChimpACT is labelled
   every ten frames; PanAf is more densely labelled. Spacing reduces that imbalance
   and adjacent-frame redundancy, but does not make frames independent.
3. `matched` uses equal numbers from each source within shared cells of geometry,
   chimp count (1, 2, 3–4, 5+) and smallest GT relative area (<1%, 1–4%, ≥4%).
4. `matched_strict` additionally matches any edge box (outer 1%) and mean image
   brightness (<.25, .25–.5, ≥.5). Brightness is a rough proxy, not a lighting diagnosis.

Selection uses no predictions. Within cells it rotates recordings, then clips,
then seeded frames. Unmatched conditions are excluded **only from the matched
comparison**. Small matched pools and weak recording support must stay visible.
Pooled AP is recomputed from detections, never averaged across condition APs.
'''),
code('''
CONDITION_COUNTS = conditions.overview(CONDITION_REPORT)
display(CONDITION_COUNTS.round(2))

CONDITION_METRICS = CONDITION_REPORT["metrics"]
display(CONDITION_METRICS.loc[CONDITION_METRICS.condition.eq("all"),
    ["subset", "method", "source", "frames", "GT", "videos", "recordings", "AP50_95", "AP50", "AP75"]].round(2))
display(conditions.source_gaps(CONDITION_REPORT).query("condition == 'all'").round(2))
print("Strict-match sensitivity to three prediction-blind frame selections (not confidence intervals):")
_sensitivity = CONDITION_REPORT["matching_sensitivity"].pivot(
    index=["seed", "method"], columns="source", values="AP50_95").reset_index()
_sensitivity["PanAf_minus_ChimpACT_pp"] = _sensitivity.panaf500_chimp - _sensitivity.chimpact
display(_sensitivity.round(2))

print("Matched common support (zero retained means no comparison is possible in that cell):")
display(CONDITION_REPORT["matching_support"])
fig = conditions.plot_report(CONDITION_REPORT)
plt.show()
'''),
code('''
# Same conditions separately: controls versus overlap, including sample support.
_conditions_of_interest = ["single", "two_separated", "crowded_separated", "substantial_box_overlap"]
display(CONDITION_METRICS.loc[
    CONDITION_METRICS.condition.isin(_conditions_of_interest)
    & CONDITION_METRICS.subset.isin(["spaced", "matched_strict"]),
    ["subset", "condition", "source", "method", "frames", "GT", "recordings", "support", "AP50_95", "AP75", "AR100"]].round(2))
'''),
md('''
## 15. Which targets are missed, and does the pattern span recordings?

Frame AP above keeps all GT. Here we additionally inspect **target recall**:
predictions first match one-to-one against **every GT in the frame**, then we
count hits for overlapping, non-overlapping, small and edge GT. One box cannot
count for two chimps. A target is overlap-flagged when it participates in a pair
with intersection / smaller area ≥ .30; other conditions can co-occur.

Recall at IoU .75 stresses localisation; IoU .50 is also reported. Score .5 is a
fixed diagnostic operating point, **not AP** and not a tuned deployment threshold.
The .001 rows show low-score coverage. A .5-to-.001 improvement can suggest
confidence issues, but final cached boxes cannot identify the responsible pipeline
stage or recover proposals removed by NMS.

Intervals resample whole recording components 1,000 times. They describe recall
variation, **not uncertainty on AP or a causal source effect**. ChimpACT has only
three validation recording components, so even these intervals are fragile;
fewer than three contributing recordings receives no interval. Inspect each
recording rather than treating thousands of adjacent frames as independent trials.
'''),
code('''
TARGET_RECALL = CONDITION_REPORT["target_recall"]
display(TARGET_RECALL.loc[TARGET_RECALL.score_cutoff.eq(.5),
    ["source", "method", "target", "GT", "recordings", "recall50", "recall75", "recall75_lo", "recall75_hi"]].round(2))

# Change this to "all", "small", "edge" or "no_box_overlap" if useful.
RECORDING_TARGET = "box_overlap"
_recordings = CONDITION_REPORT["recording_recall"].query(
    "target == @RECORDING_TARGET and score_cutoff == 0.5").copy()
_recordings["recall75"] = 100 * _recordings.hit75 / _recordings.GT
display(_recordings[["source", "component_uid", "method", "GT", "recall75"]].round(2))

display(TARGET_RECALL.loc[TARGET_RECALL.target.eq("box_overlap"),
    ["source", "method", "score_cutoff", "GT", "recordings", "recall50", "recall75"]].round(2))
'''),
md('''
## 16. Recheck the actual difficult cases, with annotations

Reuse the earlier SM/CR/OV/ED/LL/BG examples and D1–D4/C1. Their selection was
diagnostic, so their success/failure rates **cannot estimate population AP**.
New single/crowd/overlap candidates are selected from geometry without seeing
model scores, avoiding deliberate error selection for those additions.

The review table records an **assistant visual inspection**, tied to exact frame
and image SHA. It does not claim friend confirmation or visibility ground truth.
An overlap example may legitimately contain chimp-on-chimp occlusion: that is
often the mechanism. For a relatively isolated example, avoid additional very
small targets, edge clipping, severe darkness and obstruction by structures.
Keep realistic mixed cases too, but label their confounds.

**Heavy external occlusion cannot be measured reliably from box overlap.**
We review visible evidence in the example frames; the full population remains
unlabelled for that attribute. This notebook does not invent a heavy-occlusion AP.
Uncertain cases and possible annotation problems are flagged, not silently removed
from the original validation benchmark.

Visual colours: cyan native GT; lime prediction matched at IoU .50; magenta
unmatched prediction. GT indices link review comments to the actual chimp.
Only predictions ≥.5 are displayed; AP above uses the native .001 cache floor.
'''),
code('''
if BUILD_CONDITION_VISUALS:
    _visual_context = conditions.load(CONDITION_PROJECT)
    conditions.render_gallery(_visual_context, CONDITION_REPORT)
    conditions.reviewed_target_results(_visual_context, CONDITION_REPORT)
CASE_REVIEW = conditions.review_table(CONDITION_REPORT)
display(CASE_REVIEW[["case_id", "source", "previous_tag", "review_status", "verdict", "focus_GT", "confounds", "notes"]])
print("Counts on named reviewed targets only; selected examples cannot estimate population occlusion performance:")
display(pd.read_csv(CONDITION_REPORT["directory"] / "reviewed_target_results.csv"))

# Each exact frame has a saved original-control/ranking comparison.
print("Available cases:", ", ".join(CASE_REVIEW.case_id))
'''),
code('''
# Edit this list and rerun to inspect any of the 31 reviewed frames. No inference.
CASE_IDS_TO_VIEW = ["CHECK_chimpact_0", "NEW_chimpact_crowded_separated_1",
                    "NEW_chimpact_substantial_box_overlap_1", "OV01"]
for CASE_TO_VIEW in CASE_IDS_TO_VIEW:
    _case = CASE_REVIEW.loc[CASE_REVIEW.case_id.eq(CASE_TO_VIEW)].iloc[0]
    with pd.option_context("display.max_colwidth", None):
        display(_case[["case_id", "verdict", "focus_GT", "confounds", "notes"]].to_frame("review"))
    display(DisplayImage(filename=str(CONDITION_REPORT["directory"] / "visuals" / (CASE_TO_VIEW + ".png"))))
'''),
md('''
## 17. How to interpret this diagnostic

**Observed on this completed run (seed-42 matching):** the original control's
PanAf–ChimpACT AP50:95 gap is 15.24 points on the spaced pool, 9.98 after basic
matching, and 7.78 after matching brightness/edge flags too (352 frames per
source). Thus measured condition mixture matters, but a residual difference
remains. Strict overlap matching retains only 44 frames per source, spanning
two ChimpACT and seven PanAf recording components. These limits prevent a
definitive source-effect claim. The alternative matching seeds above check
whether the result depends strongly on which eligible frames were chosen.

At score .5, original-control IoU-.75 target recall is **65.53% without substantial
box overlap versus 10.96% with it on ChimpACT**; PanAf is 64.60% versus 36.26%.
These are associated differences, not a controlled estimate of occlusion damage.
Separated ChimpACT crowds have AP50:95 40.43%, versus 50.95% for single-labelled
chimp frames, so crowd controls should not automatically be assumed easy.
Their remaining size/visibility/annotation differences matter.

For visuals, start with `CHECK_chimpact_0` (single control),
`NEW_chimpact_crowded_separated_1` (separated-crowd control),
`NEW_chimpact_substantial_box_overlap_1` (large, interior overlapping chimps),
then `OV01`/`D3` (genuine but mixed post obstruction). The first automatically
chosen ChimpACT single example and BG01 are explicitly rejected as clean controls.
The original-versus-ranking full-validation result remains essentially neutral;
small matched-subset gains do not replace that primary result.

- If the source AP gap shrinks after matching, the measured condition mixture
  accounts for part of the descriptive difference. This is not a causal decomposition.
- If a gap remains, source-specific appearance, visibility, annotation conventions,
  recording conditions and unmeasured size differences within bins may still matter.
- If overlap recall is poor across recordings in both models, that supports a
  targeted overlap/localisation investigation. A scene can be crowded but easy
  when the animals are separated. Crowded controls test this distinction.
- If strict matching leaves very few PanAf overlap frames or recordings, report
  the limitation: it cannot establish that source differences disappear for overlap.
- Reviewed heavy-occlusion examples show mechanisms and annotation caveats.
  They do not establish prevalence or a general occlusion penalty without a
  representative, explicitly visibility-labelled subset.

Use this evidence to choose one next experiment; do not retune on friend-labelled
external evaluation frames. This analysis does not change the completed ranking
experiment's primary AP50:95 conclusion or prove that overfitting caused every error.
'''),
]


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if any(MARKER in "".join(c["source"]) for c in notebook["cells"]):
        raise SystemExit("Condition audit already appended; no cells changed.")
    notebook["cells"].extend(CELLS)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"Appended {len(CELLS)} cells to {NOTEBOOK}")


if __name__ == "__main__":
    main()
