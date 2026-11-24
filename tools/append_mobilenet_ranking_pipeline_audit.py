"""Append the completed paired audit without changing earlier notebook cells."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_experiment_rankingloss.ipynb"
MARKER = "## 18. Paired pipeline audit: what did the ranking loss change?"


def md(text):
    return dict(cell_type="markdown", id="paired-"+sha256(text.encode()).hexdigest()[:12],
                metadata={}, source=text.strip().splitlines(keepends=True))


def code(text):
    return dict(cell_type="code", id="paired-"+sha256(text.encode()).hexdigest()[:12],
                metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(keepends=True))


CELLS = [
md('''
## 18. Paired pipeline audit: what did the ranking loss change?

**Decision:** identify one useful next intervention without another training run.
Compare the frozen original-control and ranking epoch-20 checkpoints on identical
images, tracing proposals, refinement, scores and native NMS. Then observe actual
native training-mode proposal sampling in disposable probes, with no optimiser.

These cells are self-contained. Defaults reopen the completed audit and figures;
they do not repeat inference or training. Existing training helpers/checkpoints
and sections 1–17 remain unchanged. Only original train/validation data is used.
'''),
code('''
from pathlib import Path
import importlib
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image as DisplayImage, Markdown
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

_paired_here = Path.cwd().resolve()
PAIRED_PROJECT = next(p for p in (_paired_here, *_paired_here.parents)
    if (p / "notebooks/video_pipeline/mobilenet_ranking_pipeline_audit.py").is_file())
if str(PAIRED_PROJECT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PAIRED_PROJECT / "notebooks"))
from video_pipeline import mobilenet_ranking_pipeline_audit as paired_audit
from video_pipeline import mobilenet_ranking_pipeline_visuals as paired_visuals
paired_audit = importlib.reload(paired_audit)
paired_visuals = importlib.reload(paired_visuals)

RUN_PAIRED_AUDIT = False
REBUILD_PAIRED_VISUALS = False
PAIRED_REPORT = (paired_audit.run(PAIRED_PROJECT) if RUN_PAIRED_AUDIT
                 else paired_audit.open_report(PAIRED_PROJECT))
if REBUILD_PAIRED_VISUALS:
    paired_visuals.build_visuals(PAIRED_REPORT)
print("Paired audit:", PAIRED_REPORT["directory"])
display(pd.Series(PAIRED_REPORT["status"], name="completed audit").to_frame())
'''),
md('''
## 19. The sample and what the comparison can establish

There are **64 training and 64 validation images**, 32 per source/split.
Within each source/split: 16 overlap frames, 8 single-labelled-chimp frames and
8 separated-multi-chimp frames. TRAIN/VAL pairs match source, scene category,
chimp-count bin, smallest-chimp relative-area bin and any-edge flag. Frames are
at least .4 seconds apart within each video and selection rotates recordings.
Eight previously reviewed validation examples are additional illustrations.

Selection uses annotations, not scores or failures. Overlap is intentionally
enriched. This is a **conditional mechanism sample**, not a representative AP
benchmark or a prevalence estimate. Matching is coarse; visibility, appearance
and annotation differences remain. Recording groups do not cross TRAIN/VAL.

The identical-image model comparison uses ordinary **eval mode** on both splits,
with the same native FP32/512 preprocessing. This is the train-to-validation
ordering check. Separate **training-mode** probes use native physical batch 2,
deterministic .5 flips and two sampler-seed repeats at each frozen checkpoint.
Their actual sampled indices and appended-GT origins are observed; native losses
are checked against an unobserved forward, and every tensor/buffer/RNG is restored.
Two repeats are not independent new images or additional training seeds.

The training-mode control probe applies the ranking rule hypothetically to its
native outputs. Neither these probes nor inference rules reconstruct which pairs
were encountered historically during the completed training run.
'''),
code('''
display(PAIRED_REPORT["inventory"])
display(PAIRED_REPORT["selected"].groupby(["main", "split", "source_id"]).agg(
    frames=("sample_id", "size"), recordings=("component_uid", "nunique")))

_selection_columns = ["pair_id", "split", "source_id", "cohort", "n_gt", "count_bin", "size_bin", "any_edge", "component_uid"]
display(PAIRED_REPORT["selected"].loc[PAIRED_REPORT["selected"].main, _selection_columns].head(12))
'''),
md('''
## 20. Where accurate candidate boxes disappear

The curves show **maximum one-to-one candidate recall at IoU .75**: how many GT
instances could be covered by distinct boxes, ignoring confidence order within
that stage. They are not AP and not deployable oracle accuracy. A single merged
box cannot count for two animals. IoU .50 is also saved in the tables.

`rpn_all` is the actual proposal pool entering RoI refinement (after RPN filtering).
`roi_decoded_all` contains all refined boxes; `roi_before_nms` applies native score
and size filters; `roi_after_nms_uncapped` applies native final NMS; native final
adds the detection cap. The final score-.5 stage adds the display cutoff.
Differences across successive stages describe availability changes, not a unique
causal decomposition: refinement can recover or lose coverage.

The failure table classifies each final score-.5 missed GT by a stated rule.
Most categories use per-target availability; assignment conflicts are separate.
Therefore do not subtract its counts from the maximum-matching curves as though
the two decompositions were identical. Recording tables expose heterogeneity.
'''),
code('''
STAGE_COHORT = "all"  # also "overlap", "single", "separated_multi"
_stages = PAIRED_REPORT["stage_summary"]
display(_stages.loc[_stages.cohort.eq(STAGE_COHORT),
    ["split", "source", "method", "stage", "frames", "recordings", "GT", "potential_recall50", "potential_recall75", "score_recall75"]].round(2))
fig = paired_visuals.plot_stages(PAIRED_REPORT, STAGE_COHORT)
plt.show()

_failure = PAIRED_REPORT["failure_breakdown"].groupby(
    ["split", "source_id", "method", "failure"], as_index=False)["size"].sum()
_failure["percent_GT"] = 100 * _failure["size"] / _failure.groupby(
    ["split", "source_id", "method"])["size"].transform("sum")
display(_failure.round(2))
display(DisplayImage(filename=str(PAIRED_REPORT["directory"] / "failure_categories.png")))
print("Sensitivity across all ten COCO IoU thresholds (not AP):")
display(DisplayImage(filename=str(PAIRED_REPORT["directory"] / "iou_sensitivity.png")))
'''),
md('''
## 21. Ordering transfer, harmful competitors and actual loss eligibility

**First table: paired eval ordering.** For each GT, find its best-quality accurate
candidate and highest-score looser candidate that competes under NMS, with both
refined IoUs at least .5 and a quality gap at least .1. Compare correct score order
only on GTs with a qualifying pair in **both models**, reporting that denominator.
Ties are separate. These are model-local candidate pools, not identical proposals
across models. Training/validation are both evaluated in eval mode here.

**Second/third tables: scope of actual NMS losses.** Restrict to GTs with a distinct
pre-NMS accurate match that lose every IoU-.75 box at NMS. For the highest-quality
lost box, trace the actual native suppressor. Check the original-proposal foreground
matching, same-GT assignment, refined assignment agreement and quality gates.
"In scope" here means hypothetical geometry with all inference proposals available:
it does **not** prove training sampling or historical exposure. Exclusion flags can
co-occur, so their counts must not be summed as disjoint error categories.
Accurate boxes for two different animals can be mutually incompatible under hard
NMS even with ideal score ordering.

**Fourth/fifth tables: actual native training-mode sampling.** These record the
implemented loss's exact chosen pairs on genuine sampled RPN-origin foregrounds.
GT-appended proposals and background samples remain under native losses but are
excluded from ranking. Recorded pair identities/counts/penalties reproduce the
actual promotion-loss function. Eligibility rates describe these focused fresh
probes only. Their logits/margins are not directly interchangeable with the eval
probability-ordering percentages above.
'''),
code('''
display(PAIRED_REPORT["paired_ordering"].query("cohort == 'all'").round(2))

_scope = PAIRED_REPORT["loss_scope_summary"].groupby(
    ["split", "source", "method"], as_index=False)[
    ["lost_targets", "in_scope_geometry", "accurate_other_animal_conflicts", "score_ties"]].sum()
_scope["in_scope_percent"] = 100 * _scope.in_scope_geometry / _scope.lost_targets
display(_scope.round(2))
display(PAIRED_REPORT["scope_exclusion_reasons"].groupby(
    ["split", "source_id", "method", "reason"], as_index=False)["size"].sum())
display(PAIRED_REPORT["probe_summary"].round(2))
display(PAIRED_REPORT["probe_exclusions"])
display(DisplayImage(filename=str(PAIRED_REPORT["directory"] / "ordering_and_scope.png")))
'''),
code('''
# Conditional check: the loss has relevant pairs but little ordering improvement.
from video_pipeline import mobilenet_ranking_gradient_probe as paired_gradient
RUN_PAIRED_GRADIENT_PROBE = False
GRADIENT_PROBE = (paired_gradient.run(PAIRED_REPORT) if RUN_PAIRED_GRADIENT_PROBE
                  else paired_gradient.load(PAIRED_REPORT))
display(GRADIENT_PROBE["summary"].round(3))
print("16 training images per checkpoint; no optimiser updates.")
print("Ratios concern shared RoI box-head/classifier parameters only.")
print("Endpoint gradients cannot establish the historical cause or an optimal loss weight.")
'''),
code('''
# Are results concentrated in one recording? These are conditional sample rates.
display(PAIRED_REPORT["recording_summary"].query("split == 'val'").round(2))
'''),
md('''
## 22. Two fixed, training-free postprocessing replays

Replay the existing linear and Gaussian Soft-NMS implementations on the exact
same saved pre-NMS candidate boxes: native IoU threshold, Gaussian sigma .5,
score floor .001 and maximum 100 detections. GT never enters postprocessing.
This reuses the earlier idea as a paired diagnostic; it is not a new trained model.
Method reference: [Bodla et al., Soft-NMS, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.html).

Primary metric is **COCO AP50:95** on the selected sample, with AP50/AP75/AR100
and fixed-score FP/recall as secondary checks. These enriched-sample APs cannot
replace full-validation results or select a new checkpoint. Score decay changes
calibration, so fixed-score-.5 FP and recall do not represent matched operating
points. A promising replay needs full-validation evaluation and a practical
precision/recall and latency check before deployment.
'''),
code('''
POSTPROCESS_REPLAY = PAIRED_REPORT["postprocessing_replay"]
display(POSTPROCESS_REPLAY.loc[POSTPROCESS_REPLAY.split.eq("val") & POSTPROCESS_REPLAY.cohort.eq("all"),
    ["source", "method", "postprocess", "frames", "GT", "AP50_95", "AP50", "AP75", "AR100", "recall75_at_score05", "FP50_per_frame_at_score05"]].round(3))
display(POSTPROCESS_REPLAY.loc[POSTPROCESS_REPLAY.split.eq("val") & POSTPROCESS_REPLAY.cohort.eq("overlap"),
    ["source", "method", "postprocess", "frames", "GT", "AP50_95", "AP75", "AR100"]].round(3))
display(DisplayImage(filename=str(PAIRED_REPORT["directory"] / "offline_postprocessing.png")))
'''),
md('''
## 23. Annotated mechanism examples, with model-local candidate IDs

Each figure follows the **same annotated animal** through original RPN seeds,
refined candidates and native final detections for both checkpoints. Candidate
indices are local to each model. They are not matched proposal IDs across models.

Yellow: focus GT. Cyan: other native GT. Lime: best pre-NMS candidate for the focus
animal. Red: its actual native NMS suppressor, if removed. Magenta: final detections
at score .5. IoUs in these overlays refer to the named focus GT; an accurate box
for another animal can therefore show a low IoU to this target.

The scope statement is hypothetical inference geometry, not a claim of historical
training exposure. A candidate with low original-proposal IoU can become a good
refined box, while remaining outside the foreground-only training ranking rule.
`AUTO_` cases are deliberately error-selected illustrations. Earlier section-16
visual reviews remain available for the reused cases and their confounds.
'''),
code('''
PAIRED_EXAMPLES = paired_audit.read(PAIRED_REPORT["directory"] / "visual_examples.json")
display(pd.DataFrame(PAIRED_EXAMPLES))
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame(paired_audit.read(PAIRED_REPORT["directory"] / "visual_review_notes.json")))

# Edit this list to inspect any saved example. No model inference is needed.
PAIRED_CASES_TO_VIEW = ["NEW_chimpact_substantial_box_overlap_1", "OV01", "AUTO_NMS_scope"]
for _paired_case in PAIRED_CASES_TO_VIEW:
    display(DisplayImage(filename=str(PAIRED_REPORT["directory"] / "visuals" / (_paired_case + ".png"))))
'''),
md('''
## 24. Documentation and presentation notes

The following notes describe this completed, frozen-checkpoint diagnostic. They
distinguish observations from interpretations and proposed next steps. The full
validation AP50:95 result of the ranking experiment remains the primary outcome.
'''),
code('''
_notes = paired_audit.read(PAIRED_REPORT["directory"] / "presentation_notes.json")
display(Markdown(_notes["markdown"]))
'''),
]


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if any(MARKER in "".join(c["source"]) for c in notebook["cells"]):
        raise SystemExit("Paired audit already appended; no earlier cells changed")
    for cell in CELLS:
        if cell["cell_type"] == "code": compile("".join(cell["source"]), "paired audit cell", "exec")
    notebook["cells"].extend(CELLS)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"Appended {len(CELLS)} cells to {NOTEBOOK}")


if __name__ == "__main__": main()
