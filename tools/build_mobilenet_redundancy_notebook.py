"""Build a standalone CPU inventory notebook; never overwrite saved user results."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_training_redundancy_inventory.ipynb"


def md(text):
    return dict(cell_type="markdown", id="inventory-"+sha256(text.encode()).hexdigest()[:12], metadata={}, source=text.strip().splitlines(keepends=True))


def code(text):
    return dict(cell_type="code", id="inventory-"+sha256(text.encode()).hexdigest()[:12], metadata={}, execution_count=None, outputs=[], source=text.strip().splitlines(keepends=True))


CELLS = [
md('''
# Training-frame redundancy inventory

**Decision:** is there enough redundancy to justify a reduced-compute training
experiment, and does informed selection offer a plausible advantage over random
selection at the same budget?

This is a **CPU-only, training-only inventory** of the frozen 20,326 training
JPEGs. No model is instantiated, no detector forward or gradient is computed,
and no training/validation selection, sampler, checkpoint or existing notebook is
modified. The repository package may import PyTorch, but this inventory does not
use it for computation. Validation recording IDs are read only to verify split
disjointness; validation and friend-labelled images are not examined here.

All pixel descriptors come from JPEGs verified against the original image ledger.
They are cached in small resumable shards. Defaults read the completed results.
For a complete rebuild, set both `BUILD_INVENTORY` and `REBUILD_VISUALS` to `True`.
Visual similarity is a **redundancy proxy**, not proof of equal learning value or
preserved AP. This notebook screens whether a pilot is worth spending time on.
'''),
code('''
from pathlib import Path
import sys
import pandas as pd
from IPython.display import display, Image as DisplayImage, Markdown

HERE = Path.cwd().resolve()
INVENTORY_PROJECT = next(p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_training_redundancy.py").is_file())
if str(INVENTORY_PROJECT / "notebooks") not in sys.path:
    sys.path.insert(0, str(INVENTORY_PROJECT / "notebooks"))
from video_pipeline import mobilenet_training_redundancy as redundancy
from video_pipeline import mobilenet_redundancy_visuals as inventory_visuals

BUILD_INVENTORY = False
REBUILD_VISUALS = False
REPORT = redundancy.run(INVENTORY_PROJECT) if BUILD_INVENTORY else redundancy.open_report(INVENTORY_PROJECT)
if REBUILD_VISUALS:
    inventory_visuals.build(INVENTORY_PROJECT)
_visual_stamp = redundancy.read(REPORT["directory"] / "visual_identity.json")
if (_visual_stamp["report"] != REPORT["status"]["identity"]
        or _visual_stamp["visual_helper_sha256"] != redundancy.file_hash(inventory_visuals.__file__)):
    raise ValueError("Visual report code changed: set REBUILD_VISUALS=True and rerun this cell")
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 80)
print("Inventory:", REPORT["directory"])
display(pd.Series(REPORT["status"], name="completed CPU inventory").to_frame())
'''),
md('''
## 2. What is already in the training set?

The sources have different condition mixtures. Categories are mutually exclusive
GT-box geometry groups, not certified occlusion labels. Substantial box overlap
means intersection / smaller box area ≥.30. All GT/track IDs are native labels.

The current sampler draws 15,264 images **with replacement**, with equal expected
source exposure. Therefore it does not visit every training frame once per epoch.
The table below separates repetition of the exact same sample ID from similarity
between different neighbouring frames. Repeated IDs are not necessarily wasted
updates: weights and stochastic augmentation can change between presentations.
'''),
code('''
FRAMES = REPORT["frame_inventory"]
display(FRAMES.groupby("source_id").agg(frames=("sample_id", "size"), clips=("video_id", "nunique"),
    recordings=("component_uid", "nunique"), annotated_instances=("n_gt", "sum"),
    small_frame_fraction=("any_small", "mean"), edge_frame_fraction=("any_edge", "mean")))
_mix = FRAMES.groupby(["source_id", "group"]).size().rename("frames").reset_index()
_mix["percent_within_source"] = 100 * _mix.frames / _mix.groupby("source_id").frames.transform("sum")
display(_mix.round(2))
display(pd.read_csv(REPORT["directory"] / "temporal_spacing.csv").round(3))
_config = redundancy.read(INVENTORY_PROJECT / redundancy.REFERENCE / "identity.json")["config"]
_native_draws = int(_config["draws_per_epoch"])
_repeat = []
for _source, _part in FRAMES.groupby("source_id"):
    _unique = len(_part) * (1 - (1 - .5 / len(_part)) ** _native_draws)
    _repeat.append(dict(source=_source, pool=len(_part), expected_draws=_native_draws/2,
                        expected_unique_sample_IDs=_unique, expected_repeat_presentations=_native_draws/2-_unique))
display(pd.DataFrame(_repeat).round(1))
'''),
md('''
## 3. What is considered a candidate duplicate?

Compare each frame with the **last retained anchor in the same video**, at most
two seconds away. A removed frame must itself match that anchor; A≈B and B≈C
does not allow dropping C if A differs from C. No cross-clip/recording merge occurs.

All gates must pass: same annotated identities/count; same box-geometry category,
smallest-size bin and edge flag; similar matched box locations and overlap;
similar whole scene **and every annotated chimp crop**. Crops are taken from
native JPEGs before reducing to 32×32 RGB descriptors. The hash checks compare
64 coarse grayscale gradients; RGB differences are mean absolute error /255.

Strict, balanced and exploratory limits were declared before inspecting results.
Small targets use the strict safeguards under every profile. This cannot certify
pose equivalence or identify unlabelled animals. It is deliberately conservative
about annotated changes, yet thumbnail features can still miss meaningful detail.
'''),
code('''
display(pd.DataFrame(redundancy.PROFILES).T)
print("All profiles retain changed annotated identities/counts and condition/size/edge categories.")
display(REPORT["redundancy_summary"].round(2))
display(DisplayImage(filename=str(REPORT["directory"] / "inventory_summary.png")))
'''),
md('''
## 4. Is redundancy concentrated in particular conditions or recordings?

Raw anchor-only compression can alter the scene mixture, so anchors are **not**
automatically a proposed training set. The candidate budget preview in section 5
restores proportional recording/condition/size/edge quotas instead. Inspect the
variation below before assuming every recording can be reduced by the same amount.
'''),
code('''
display(pd.read_csv(REPORT["directory"] / "condition_redundancy.csv").query("profile == 'balanced'").round(2))
RECORDING_REDUNDANCY = pd.read_csv(REPORT["directory"] / "recording_redundancy.csv")
display(RECORDING_REDUNDANCY.query("profile == 'balanced'").sort_values("redundant_percent", ascending=False).head(20).round(2))
display(DisplayImage(filename=str(REPORT["directory"] / "recording_variation.png")))
'''),
md('''
## 5. Could reduced budgets preserve comparable visual coverage?

Two screening budgets use approximately 50% and 75% of native image presentations,
rounded down to a complete effective batch. Both sources receive equal draws.
For each source, quotas are proportional within occupied recording/condition/
size/edge strata, with minimum one and no count above the available population.

The random control draws **without replacement** within the same quotas. The
informed preview uses up to 80% distinct-cluster anchors distributed across clips
and time, with the remainder sampled randomly from remaining frames. No validation
or model losses choose frames. The preview is not activated in any trainer.

The original full-budget expectation accounts for replacement. Reduced random
expectations use exact finite-population probabilities; the diversity expectation
conditions on its deterministic core and random remainder. The best-case bound
is limited by available groups and the same quotas. A seed-42 preview is also
saved. These quantities measure **visual groups visited**, not equal gradients,
optimisation progress, AP, or guaranteed generalisation.

The first multi-epoch calculation assumes the diverse core is fixed and random
exploration refreshes. It exposes a weakness: revisiting that core slows exploration
of other groups. A second, explicitly revised calculation selects the core's
distinct visual groups uniformly afresh each epoch within the SAME quotas, then
fills the remaining draws randomly without replacement. Its frame representative
can refresh too. This variant has no mandatory clip/time ordering; it is an
analytical alternative, not an activated training sampler. Both calculations show
1-, 5- and 25-epoch group coverage, which still cannot establish learning value.

The runtime estimate uses the completed ranking run's measured training/validation
times, keeps the historical epoch count and full-validation cadence
fixed, scales training time linearly, and excludes selection overhead. It is a
projection, not a benchmark of a new training loop.
'''),
code('''
_columns = ["profile", "requested_fraction", "source", "total_draws", "optimizer_updates", "clusters",
    "full_native_expected_clusters", "reduced_random_expected_clusters", "diversity_expected_clusters",
    "stratified_best_case_clusters", "diversity_vs_full_native_percent", "selected_recordings"]
display(REPORT["budget_projection"][_columns].round(2))
display(DisplayImage(filename=str(REPORT["directory"] / "budget_coverage.png")))
display(pd.read_csv(REPORT["directory"] / "multi_epoch_coverage.csv").query("profile == 'balanced'").round(2))
print("Revised coverage check: refresh distinct groups each epoch instead of freezing the core")
display(pd.read_csv(REPORT["directory"] / "refreshed_core_coverage.csv").query("profile == 'balanced'").round(2))
display(REPORT["runtime_projection"].round(2))
'''),
md('''
## 6. Does the candidate preview preserve coverage?

These are source-conditional percentages. The source draw mix itself stays 50/50.
Rare-stratum minimums can create small shifts; the random and informed arms share
the same quotas. Counts refer to annotated instances, not distinct animals.
All candidate IDs must belong to the frozen TRAIN pool. No training manifest is
rewritten and no frames are deleted. Candidate previews can be regenerated by seed.
'''),
code('''
DRIFT = pd.read_csv(REPORT["directory"] / "selection_condition_drift.csv")
display(DRIFT.query("profile == 'balanced' and fraction == 0.5").round(2))
_quota = REPORT["quota_coverage"].query("profile == 'balanced' and fraction == 0.5")
display(_quota.groupby("source").agg(selected_draws=("quota", "sum"), occupied_strata=("quota", "size"),
    recordings=("component_uid", "nunique"), maximum_stratum_size=("original_frames", "max")))
'''),
md('''
## 7. Inspect actual retained-versus-omitted training frames

Examples include seeded random accepted pairs, accepted pairs nearest a threshold,
and near-misses retained by the balanced rule. They illustrate the selector's
behaviour; this deliberately mixed review sample cannot estimate a population
false-merge rate. Boxes are GT annotations, not model predictions: yellow marks
the focus animal, cyan the others. The lower panels show the matched animal with the largest
crop-appearance difference, at native crop detail with context.

Look for head/limb pose changes, different partial visibility, foreground detail,
annotation changes and newly visible unlabelled animals. Similar background or
track identity alone is insufficient. The review notes distinguish visually
near-duplicate pairs from risky/uncertain omissions; neither certifies learning
equivalence. All examples here are TRAIN frames, not the previous validation cases.
'''),
code('''
EXAMPLES = pd.read_csv(REPORT["directory"] / "visual_examples.csv", keep_default_na=False)
with pd.option_context("display.max_colwidth", None):
    display(EXAMPLES[["example_id", "selection_role", "candidate_merge", "seconds", "min_box_iou", "crop_mae", "review_status", "review_notes"]])

PREFERRED_EXAMPLES = ["balanced_chimpact_seeded_random", "strict_panaf500_chimp_seeded_random",
                      "balanced_chimpact_near_miss", "exploratory_panaf500_chimp_borderline"]
EXAMPLES_TO_VIEW = [x for x in PREFERRED_EXAMPLES if x in set(EXAMPLES.example_id)]
if not EXAMPLES_TO_VIEW:
    EXAMPLES_TO_VIEW = EXAMPLES.example_id.head(4).tolist()
for EXAMPLE_ID in EXAMPLES_TO_VIEW:
    display(DisplayImage(filename=str(REPORT["directory"] / "visuals" / (EXAMPLE_ID + ".png"))))
'''),
md('''
## 8. Is a training pilot justified?

The saved notes distinguish a worthwhile compute-budget pilot from evidence that
informative selection itself adds value. A reduction in candidate duplicates does
not establish maintained performance. The two reduced-budget arms must share
updates, learning-rate schedules, initialisation, augmentation and evaluation.
Their comparison with the full-budget reference deliberately changes compute.
The existing full-budget model remains a reference; full original validation is
used to measure AP50:95, including ChimpACT and false-positive trade-offs.
'''),
code('''
display(Markdown(redundancy.read(REPORT["directory"] / "decision_notes.json")["markdown"]))
'''),
]


if __name__ == "__main__":
    if NOTEBOOK.exists(): raise SystemExit("Inventory notebook already exists; refusing to overwrite results")
    for cell in CELLS:
        if cell["cell_type"] == "code": compile("".join(cell["source"]), "inventory notebook cell", "exec")
    notebook = dict(cells=CELLS, metadata=dict(kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.11")), nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print("Created", NOTEBOOK)
