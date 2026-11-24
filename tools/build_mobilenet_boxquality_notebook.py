"""Build the full MobileNet quality-loss experiment against a saved baseline."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def md(source):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=source.strip().splitlines(keepends=True)))


def code(source):
    source = source.strip() + "\n"
    ast.parse(source)
    CELLS.append(dict(cell_type="code", metadata={}, source=source.splitlines(keepends=True), execution_count=None, outputs=[]))


md("""# Faster R-CNN MobileNet — quality-aware classification loss

**Question:** Can we improve the ranking of accurately localised individual-chimp
boxes by changing the existing detector's classification supervision?

Section 12F found useful tight candidates being removed during final selection.
On its representative sample, IoU>=0.75 geometric recall opportunity fell from
73.5% to 48.8% for ChimpACT and from 76.6% to 63.9% for PanAf across final NMS.
These are diagnostic sample measurements, not full-validation AP scores.

This notebook starts chimp training at **epoch 0 from the same COCO-pretrained
initialisation as the original control**, including its seeded two-class head.
It trains one modified-loss model using the original recipe and compares its
selected best checkpoint with the **saved epoch-20 MobileNet control**.
The saved baseline is loaded for evaluation and is never retrained or overwritten.
It reuses `video_pipeline` for square
RGB preprocessing, frozen manifests, sampling, MobileNet construction, COCO
evaluation, stage tracing and the existing three-panel video viewer.

All new outputs go under **`notebooks/work/mobilenet_boxquality_artifacts/`**.
Original datasets, comparison helpers, parent checkpoints and old reports are
read-only. This experiment does not use actions, track IDs or interpolated boxes,
does not follow a newer CURRENT release, and does not inspect test footage.

The data, initialisation, optimisation schedule, validation, checkpoint selection
and early stopping match the control's protocol. The intended experimental change
is the RoI classification objective. The historical control need not finish or
select its best checkpoint at the same epoch as this model. One seed and possible
cross-run numerical differences limit the strength of a general improvement claim.
Earlier pilots/continuations remain separate and are not resumed into this run.
""")

md("""## 1. Setup

Use the same **cvdl kernel/environment** as `detector_model_comparison.ipynb`.
No new packages or pretrained downloads are needed. This is a standalone notebook;
no variables or live kernel from the seven-model notebook are required.
""")
code("""from pathlib import Path
import copy
import importlib
import sys
import pandas as pd
from IPython.display import display, Image

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_boxquality.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import mobilenet_boxquality as boxq
from video_pipeline import mobilenet_boxquality_eval as boxq_eval
boxq = importlib.reload(boxq)
boxq_eval = importlib.reload(boxq_eval)
""")

md("""## 2. Paths, training budget and run switches

Start with all expensive switches **False**. Enable a phase when you are ready.
The training recipe is read directly from the original control's run_config.json:
**30-epoch maximum**, SGD LR **0.005**, StepLR factor **0.1 after 15 epochs**,
FP32, physical batch 2, effective batch 16 and 15,264 source-balanced draws/epoch.
All original parameters remain trainable, with the same normalisation and flips.

Full validation runs after **every epoch**. Best-checkpoint selection uses strict
improvement of equal-source mean mAP, just as the control did. Early stopping has
five initial epochs, patience 5 and min_delta 0.001 in AP units 0–1 (0.1 percentage
point). The control stopped at epoch 25 and selected epoch 20; this model may differ.
`EVALUATION_EPOCH="best"` automatically selects its best checkpoint after training
finishes. A numeric epoch is available for explicitly exploratory inspection.

The previous notebook snapshot, including its saved pilot outputs, is retained in
`notebooks/work/mobilenet_boxquality_artifacts/pilot_archive/`.
""")
code("""EXPERIMENT_NAME = "quality_loss_epoch0_seed42_v1"
ARTIFACT_ROOT = PROJECT_ROOT / "notebooks/work/mobilenet_boxquality_artifacts" / EXPERIMENT_NAME
SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
SOURCE_DIR = SUITE_ROOT / "continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
AUDIT_REFERENCE_DIR = SUITE_ROOT / "compatible_analysis_v1/78fe7681766b/mobilenet_pipeline_audit_v1/27b405b90e52c98d"
EXPECTED_PARENT_SHA256 = boxq.EXPECTED_PARENT_SHA256  # The epoch-20 weights diagnosed in 12F.
INITIALISATION = "pretrained_epoch0"  # Epoch-20 weights are evaluation-only.
PRETRAINED_WEIGHTS = bench.weight_paths(PROJECT_ROOT, SUITE_ROOT)["fasterrcnn_mobile"]
IMAGE_ROOT_OVERRIDE = None  # Optional relocated, byte-identical frozen JPEG directory.
DEVICE = "cuda"            # Explicitly choose "cpu" if necessary.

TRAIN_SETTINGS = boxq.settings_from_control(SOURCE_DIR)
# Recovery/reporting controls only; the control's scientific training recipe is retained.
TRAIN_SETTINGS.update(checkpoint_every_updates=100, monitor_frames_per_source=128,
    evaluation_shard_frames=64)

TRAIN_TO_EPOCH = TRAIN_SETTINGS["max_epochs"]
EVALUATION_EPOCH = "best"          # Best full-validation macro mAP, after early stop/cap.
CONTROL_METHOD = "reference"      # Saved comparison MobileNet; no new control training.
SELECTED_TRAIN_ARMS = ["quality_ce"]
EVALUATION_METHODS = [CONTROL_METHOD, *SELECTED_TRAIN_ARMS]
SESSION_MINUTES = None          # Optional active session limit, checked at update boundaries.
MAX_NEW_VALIDATION_SHARDS = None # Optional partial evaluation budget PER METHOD; None finishes.
MAX_NEW_AUDIT_FRAMES = None      # Optional partial audit budget PER METHOD; None finishes.

VERIFY_ALL_IMAGES = False
RUN_SMOKE_TEST = False
RUN_TRAINING = False
RUN_MONITOR_EVALUATION = False
RUN_FULL_VALIDATION = False
RUN_PIPELINE_AUDIT = False
RUN_VIDEO_REPORT = False
RUN_LATENCY = False
RUN_EXPORT = False
OPEN_VIDEO_VIEWER = False

display(bench.environment(ARTIFACT_ROOT, seed=TRAIN_SETTINGS["seed"]))
print("Maximum modified-model optimiser updates:", TRAIN_TO_EPOCH * TRAIN_SETTINGS["draws_per_epoch"] // TRAIN_SETTINGS["effective_batch"])
print("Control: saved comparison MobileNet (reference), no retraining")
print("New model: original pretrained initialisation, chimp epoch 0; cap:", TRAIN_TO_EPOCH)
print("Primary evaluation checkpoint:", EVALUATION_EPOCH)
display(pd.DataFrame([TRAIN_SETTINGS]))
""")

md(r"""## 3. What changes in the loss?

Here, classification means **chimp versus background within the detector**.

| Run | Starting weights | RoI classification objective | Inference |
|---|---|---|---|
| `reference` (saved control) | Original COCO initialisation; trained earlier | Original CE; selected epoch 20 | Ordinary native Faster R-CNN |
| `quality_ce` (new experiment) | Same original COCO initialisation at chimp epoch 0 | Detached IoU soft-target CE throughout training | Ordinary native Faster R-CNN |

The native sampler assigns proposals to GT and appends GT proposals exactly as
before. For a **positive sampled proposal**, decode its chimp box, clip it as at
inference, and calculate its IoU with **that proposal's assigned individual GT**:

\[
q=\operatorname{stopgrad}(\operatorname{IoU}(b_{\mathrm{refined}},b_{\mathrm{assigned\ GT}})).
\]

Background samples retain `q=0`. The existing two-logit classifier receives the
soft target `[1-q, q]`, equivalent to:

\[
L_{\mathrm{class}}=-q\log p-(1-q)\log(1-p).
\]

A positive box with IoU 0.55 therefore has foreground target 0.55 rather than 1;
a box with IoU 0.90 has target 0.90. This encourages confidence to reflect how
well a box fits an individual, including when chimp features span nearby animals.
It does not explicitly count chimps and does not guarantee improved ranking.

**Stop-gradient matters:** classification must not optimise its target by sending
gradients through decoded coordinates. RPN objectness, RPN regression and the RoI
Smooth-L1 regression loss are unchanged. No layers or parameters are added.
Quality diagnostics are collected during training. Empty sampled RoIs
contribute differentiable zero RoI losses; native RPN losses are still retained.

The shared backbone/FPN can adapt, so the new objective can also indirectly change
proposals and geometry. This is a **training-objective change**, not an architecture
change or the previous separately trained frozen quality branch. It adapts the
joint quality/classification idea from [GFL](https://arxiv.org/abs/2006.04388);
it does not implement the complete GFL detector or its focal/distributional losses.
""")

md("""## 4. Pin the source checkpoint, data and diagnostic sample

The saved epoch-20 control has a SHA256 guard and is used only for evaluation.
The pretrained file is checked against the control's recorded initial-weight SHA.
The original factory and seed reconstruct its initial two-class predictor, and an
immutable epoch-0 model snapshot is saved before any training. Data comes from
the comparison's frozen CSV/pin, not `CURRENT.json`.
Train/validation recording components must be disjoint. ChimpBehave is not added
in this experiment, because doing so would also change the data.

The monitor uses the representative portion of the saved 12F sample (normally
128 validation frames/source). Monitor COCO AP is an **unweighted fixed-subset
learning signal**, not a source-population estimate or the full benchmark. Full
validation supplies every epoch's model-selection metrics. The stage audit reuses the exact 408
frames and its separate representative/stress panels, including population weights.
""")
code("""CONTEXT = boxq.prepare(PROJECT_ROOT, SUITE_ROOT, SOURCE_DIR, ARTIFACT_ROOT,
    device=DEVICE, settings=TRAIN_SETTINGS, audit_reference=AUDIT_REFERENCE_DIR,
    image_root_override=IMAGE_ROOT_OVERRIDE, expected_parent_sha256=EXPECTED_PARENT_SHA256,
    control_method=CONTROL_METHOD, train_arms=SELECTED_TRAIN_ARMS,
    initialisation=INITIALISATION, pretrained_weights=PRETRAINED_WEIGHTS)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("Saved evaluation control:", CONTEXT["source"] / "best.pt")
print("Control selected epoch / SHA:", CONTEXT["identity"]["parent_epoch"], CONTEXT["identity"]["parent_checkpoint_sha256"])
print("TRAINING START EPOCH:", CONTEXT["identity"]["training_start_epoch"])
print("Pretrained initialisation:", CONTEXT["pretrained_weights"])
print("Initial model snapshot:", CONTEXT["initial_snapshot"])
print("Frozen build:", CONTEXT["pin"]["build"])
print("Resolution / precision:", CONTEXT["config"]["resolution"], CONTEXT["config"]["precision"])
print("This experiment's outputs:", RUN_DIRECTORY)
print("Comparison design:", boxq.comparison_metadata(CONTEXT))
if tuple(EVALUATION_METHODS) != boxq.evaluation_methods(CONTEXT):
    raise ValueError("Evaluation methods must match the pinned control and training plan.")

display(pd.DataFrame([dict(pool=name, source=source, frames=len(group),
    videos=group.video_id.nunique(), recording_components=group.component_uid.nunique())
    for name, rows in [("train", CONTEXT["train"]), ("validation", CONTEXT["val"]),
                       ("monitor", CONTEXT["monitor"]), ("audit", CONTEXT["audit_rows"])]
    for source, group in rows.groupby("source_id")]))
display(boxq.training_status(CONTEXT))

def check_plan():
    if (TRAIN_SETTINGS != CONTEXT["settings"] or DEVICE != CONTEXT["device"] or
        SOURCE_DIR.resolve() != CONTEXT["source"] or ARTIFACT_ROOT.resolve() != CONTEXT["root"] or
        SUITE_ROOT.resolve() != CONTEXT["suite"] or
        CONTROL_METHOD != CONTEXT["identity"]["control_method"] or
        INITIALISATION != CONTEXT["identity"]["initialisation"]["mode"] or
        PRETRAINED_WEIGHTS.resolve() != CONTEXT["pretrained_weights"] or
        tuple(SELECTED_TRAIN_ARMS) != boxq.training_arms(CONTEXT) or
        tuple(EVALUATION_METHODS) != boxq.evaluation_methods(CONTEXT)):
        raise RuntimeError("Settings changed after planning. Rerun section 4.")
    boxq.check_context(CONTEXT)

def report_epoch():
    try:
        return boxq.resolve_epoch(CONTEXT, EVALUATION_EPOCH)
    except FileNotFoundError as error:
        print(error)
        return None

if VERIFY_ALL_IMAGES:
    display(bench.verify_images(CONTEXT["frames"], PROJECT_ROOT / CONTEXT["pin"]["reference"]))
else:
    print("Optional full inventory scan skipped. JPEG hashes are still checked when images are used.")
""")

md("""## 5. Smoke test before committing training time

Enable `RUN_SMOKE_TEST` first. The test uses temporary copies of the reconstructed
epoch-0 initialisation and a small foreground/background batch. It checks the unmodified
native implementation against the observed control. It checks identical initial
inference outputs, finite losses/gradients, unchanged direct regression/RPN losses,
and equal parameter counts. It performs no optimiser update and saves no trained
checkpoint. Source weights remain untouched.
""")
code("""if RUN_SMOKE_TEST:
    check_plan()
    SMOKE_RESULTS = boxq.smoke_test(CONTEXT)
    display(SMOKE_RESULTS)
else:
    print("Set RUN_SMOKE_TEST=True in section 2, then run this cell.")
""")

md("""## 6. Train, stop and resume the full modified-loss run

Set `RUN_TRAINING=True`. Only `quality_ce` is trained by default; `reference` is
the saved baseline and is not a trainable arm. Train from epoch 0 to early stopping
or the 30-epoch cap, using the original control's policy.
Rerunning this cell resumes the same full experiment, rather than starting over.

- Recovery is saved every **100 optimiser updates** by default and before full
  validation. It includes model/BN buffers, SGD momentum, StepLR state, RNG, draw cursor,
  partial losses and committed history. A restart replays at most the unsaved block.
- A private DataLoader RNG and original draw positions preserve sampled RoIs and
  horizontal flips when resuming. Gradient accumulation is saved only at complete
  update boundaries; partial gradients are never treated as a finished update.
- Completed epochs get immutable `epochs/epoch_XXXX.pt` files. `last.pt` is rolling
  recovery. The latest committed epoch takes precedence over an older recovery file.
- `SESSION_MINUTES` requests a graceful session stop. For another graceful stop,
  create an empty file named `STOP` in `RUN_DIRECTORY/models/<arm>/`; remove it to
  resume. Kernel interruption/power loss can require replaying uncommitted work.
- Run one kernel per arm/output folder. Active epoch timing excludes powered-off
  downtime; uncommitted/replayed work is not a precise total electricity-cost log.

Each epoch validates on **all 22,044 frozen validation frames**. Validation is
more expensive than the pilot's subset, and is needed to match the control's
selection policy. Validation shards resume after interruption. The selected best
checkpoint is recorded in `selected_checkpoint.json` and `best.pt`; `last.pt` is
recovery, not the selected model. Early-stop counters and scheduler state resume too.
""")
code("""check_plan()
if RUN_TRAINING:
    if tuple(SELECTED_TRAIN_ARMS) != boxq.training_arms(CONTEXT):
        raise ValueError("Training arms changed after planning. Rerun section 4.")
    for arm in SELECTED_TRAIN_ARMS:
        print("Starting/resuming:", arm)
        status = boxq.train(CONTEXT, arm, to_epoch=TRAIN_TO_EPOCH, session_minutes=SESSION_MINUTES)
        display(status)
        arm_status = status.loc[status.arm.eq(arm)].iloc[0]
        completed = int(arm_status.completed_epochs)
        if bool(arm_status.get("finished", False)):
            print("Completed by the original training policy; selected epoch:", boxq.selected_epoch(CONTEXT, arm))
        elif completed < TRAIN_TO_EPOCH:
            print("Session stopped before its target. Rerun to resume before moving to the next arm.")
            break
else:
    display(boxq.training_status(CONTEXT))
    print("Training disabled. Set RUN_TRAINING=True when ready.")
print("Default evaluation epoch:", report_epoch())
""")

md("""## 7. Inspect the learning curves and quality supervision

All displayed AP values are percentages (0–100). `loss_classifier` is not directly
comparable across hard/soft targets: soft targets have a nonzero entropy floor.
`hard_CE_reference` applies the original hard-label CE to each model's logits;
`classification_excess_CE` subtracts that run's training-target entropy. Interpret
these alongside AP rather than choosing a model from its smallest total loss.

Inspect quality-bin counts: a training pool dominated by near-perfect positive
boxes may offer limited supervision for the ambiguous boxes we care about. Bin
counts are RoI observations, not independently annotated chimps. A confidence
shift alone is not failure; final recall at comparable FP/frame matters.

The epoch history now contains **full-validation metrics**, `validation_scope`,
`val_seconds` and the learning rate used for that epoch. Epochs 1–15 use 0.005;
epochs 16 onward use 0.0005. Check the saved stopping/selection status as well.
""")
code("""histories = []
for arm in boxq.training_arms(CONTEXT):
    history_path = RUN_DIRECTORY / "models" / arm / "history.csv"
    if history_path.is_file() and history_path.stat().st_size > 3:
        histories.append(pd.read_csv(history_path).assign(arm=arm))
HISTORY = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
if HISTORY.empty:
    print("No complete training epoch yet. Recovery status:")
    display(boxq.training_status(CONTEXT))
else:
    display(HISTORY[["arm", "epoch", "chimpact_AP75", "panaf500_chimp_AP75", "source_macro_AP50_95",
        "loss_classifier", "training_target_entropy", "classification_excess_CE", "hard_CE_reference",
        "loss_box_reg", "mean_positive_quality", "mean_positive_score", "mean_background_score",
        "train_seconds", "val_seconds", "learning_rate", "validation_scope"]].round(4))
    display(HISTORY[["arm", "epoch", "positive_rois", "background_rois",
        "quality_bin_0_025", "quality_bin_025_050", "quality_bin_050_075", "quality_bin_075_100"]])
    curves = boxq_eval.training_plots(CONTEXT)
    if curves:
        display(Image(filename=str(curves)))
""")

md("""## 8. Quick monitor comparison

Enable `RUN_MONITOR_EVALUATION` to compare the selected model on the small fixed
subset. This is optional; training/checkpoint selection already uses full validation.
The comparison includes the original reference model's predictions. The baseline
needs no training checkpoint in this notebook. Read-only reopening loads tables without
reconstructing a model. Missing epochs/caches remain explicitly unavailable.
""")
code("""check_plan()
MONITOR_REPORT = None
if RUN_MONITOR_EVALUATION and report_epoch() is not None:
    MONITOR_REPORT = boxq_eval.evaluate(CONTEXT, "monitor", epoch=EVALUATION_EPOCH,
        methods=EVALUATION_METHODS, run=True, max_new_shards=MAX_NEW_VALIDATION_SHARDS)
else:
    try:
        MONITOR_REPORT = boxq_eval.load_evaluation(CONTEXT, "monitor", epoch=EVALUATION_EPOCH)
    except FileNotFoundError:
        print("No saved monitor report yet. Enable RUN_MONITOR_EVALUATION after the desired epochs commit.")
if MONITOR_REPORT is not None:
    print(MONITOR_REPORT["status"])
    display(MONITOR_REPORT["comparison"].round(3))
""")

md("""## 9. Full frozen-validation evaluation

Enable `RUN_FULL_VALIDATION` after training finishes. `EVALUATION_EPOCH="best"`
resolves the selected checkpoint, including when early stopping finishes before 30.
The same 22,044 validation frames and COCO evaluator used in the comparison notebook
are used here. Existing reference predictions are reused only after checking their
checkpoint, implementation, configuration, complete frame coverage and GT metadata.
The selected model's validation cache from training is reused after verification;
the saved baseline cache is also reused when compatible. No retraining occurs here.

Predictions are committed in small shards (64 frames by default). An interrupted
evaluation resumes missing shards. A changed checkpoint cannot reuse stale shards.
`MAX_NEW_VALIDATION_SHARDS` can limit one session per method; partial coverage is
labelled and is not scored as a completed validation set.
""")
code("""check_plan()
FULL_REPORT = None
if RUN_FULL_VALIDATION and report_epoch() is not None:
    FULL_REPORT = boxq_eval.evaluate(CONTEXT, "full_validation", epoch=EVALUATION_EPOCH,
        methods=EVALUATION_METHODS, run=True, max_new_shards=MAX_NEW_VALIDATION_SHARDS)
else:
    try:
        FULL_REPORT = boxq_eval.load_evaluation(CONTEXT, "full_validation", epoch=EVALUATION_EPOCH)
    except FileNotFoundError:
        print("No saved full-validation report yet. Enable RUN_FULL_VALIDATION when ready.")
if FULL_REPORT is not None:
    print(FULL_REPORT["status"])
    display(FULL_REPORT["comparison"].round(3))
    if not FULL_REPORT["status"]["complete"]:
        print("INCOMPLETE COMPARISON: finish the missing arm/cache before choosing a winner.")
""")

md("""## 10. Compare AP, confidence trade-offs and videos

**Predeclared targeted metric:** ChimpACT AP75. Also inspect AP50–95/AP50 by source
and equal-source macro AP, so one environment cannot conceal regression elsewhere.
The control is **`reference`: the saved comparison MobileNet at epoch 20**.
`delta_vs_control_*` columns report changes against it. `selected_epoch` records
each model's chosen checkpoint; different selected epochs are expected under the
same training/selection policy. Both models started at chimp epoch 0 from the
same pretrained initialisation. This is a single-seed loss-objective experiment
against a historical control, rather than extra fine-tuning of its selected weights.

The confidence sweep uses the same greedy-IoU operating-point counts as the earlier
notebook. FP/frame budgets are derived from **reference@0.90**, not a newly invented
project requirement. The report provides per-source thresholds and a separate
single shared threshold chosen by equal-source macro FP/frame. These are grid-based
validation choices. Recalibrate thresholds because the quality-aware score has a
different meaning; identical confidence cutoffs need not give comparable errors.
""")
code("""REPORT_SCOPE = "full_validation"  # Explicitly choose "monitor" for provisional subset results.
SELECTED_REPORT = FULL_REPORT if REPORT_SCOPE == "full_validation" else MONITOR_REPORT
if SELECTED_REPORT is None:
    print("Run/load the chosen evaluation section first.")
else:
    print("Scope:", SELECTED_REPORT["status"]["scope"], "| Status:", SELECTED_REPORT["status"])
    display(SELECTED_REPORT["comparison"].round(3))
    display(SELECTED_REPORT["operating_points"].round(4))
    comparison_plot = boxq_eval.comparison_plots(SELECTED_REPORT)
    if comparison_plot:
        display(Image(filename=str(comparison_plot)))

if RUN_VIDEO_REPORT and SELECTED_REPORT is not None and SELECTED_REPORT["prediction_files"]:
    VIDEO_RESULTS = boxq_eval.video_report(CONTEXT, SELECTED_REPORT)
    display(VIDEO_RESULTS.sort_values(["source_id", "video_id", "method"]).round(3))
    print("Saved per_video.csv. All GT in each video's exported frames is retained when scoring.")
""")

md("""## 11. Repeat the same pipeline audit after training

Enable `RUN_PIPELINE_AUDIT` to compare the same 408 frames from 12F. The original
reference traces can be copied read-only when code, hardware, packages and frame
fingerprints match; trained models receive new inference with native-output parity
checks. The empty-proposal edge case is supported. Completed frame traces resume.

Read **representative** results by source first; stress panels remain separate.
Check ranking reversals, tight-box recall opportunity before/after NMS, paired
refinement and annotation ambiguity. A changed loss can alter shared features and
proposals too, so do not assume every improvement came solely from final scoring.
Diagnostic confidence 0.50/0.90 rows are not matched operating points.
""")
code("""check_plan()
PIPELINE_REPORT = None
if RUN_PIPELINE_AUDIT and report_epoch() is not None:
    PIPELINE_REPORT = boxq_eval.pipeline_audit(CONTEXT, epoch=EVALUATION_EPOCH,
        methods=EVALUATION_METHODS, run=True, max_new_frames=MAX_NEW_AUDIT_FRAMES)
else:
    try:
        PIPELINE_REPORT = boxq_eval.load_pipeline(CONTEXT, epoch=EVALUATION_EPOCH)
    except FileNotFoundError:
        print("No saved pipeline comparison yet. Enable RUN_PIPELINE_AUDIT after training.")

if PIPELINE_REPORT is not None:
    print(PIPELINE_REPORT["status"])
    stages = PIPELINE_REPORT["stage_summary"]
    if not stages.empty:
        display(stages.loc[stages.cohort.eq("representative") & stages.stage.isin(
            ["rpn_all", "roi_decoded_all", "roi_before_nms", "final_native_floor"]), [
            "method", "source_id", "stage", "frames", "potential_recall50_pct", "potential_recall75_pct"]].round(2))
    for table in ["ranking_summary", "regression_summary"]:
        values = PIPELINE_REPORT[table]
        if not values.empty:
            print(table)
            display(values.loc[values.cohort.eq("representative")].round(3))
    print("Exact boxes/scores and per-GT details remain in each method's JSON/CSV report folder.")
""")

md("""## 12. Review GT, baseline and quality-aware detections together

This reuses the existing `MergedVideoReview` and its pause/next-labelled/next-FP/
next-FN controls. GT comes from the **frozen detector export**, even if a newer
dataset release exists. Unsampled frames stay annotation-unavailable; they are not
invented negatives. The viewer excludes test videos. Training videos can be viewed,
but predictions remain unavailable unless a cache actually covers those frames.

Choose `VIEW_CACHE_SCOPE="audit"` for the quick 408-frame comparison and pre-NMS
candidates, or `"full_validation"` for denser saved final detections. Pre-NMS boxes
are candidates with duplicates, not final detector accuracy. Model/confidence
changes pause playback. Close an old viewer before opening another.
""")
code("""VIEW_CACHE_SCOPE = "audit"  # "audit" or "full_validation"
VIEW_VIDEO_ID = None        # Or e.g. "chimpact/Azibo_ObsChimp_2016_05_29_d_clip_1000_2000"
VIEW_START_FRAME = None     # Original zero-based source frame; choose a processed frame.

if OPEN_VIDEO_VIEWER:
    selected_view = PIPELINE_REPORT if VIEW_CACHE_SCOPE == "audit" else FULL_REPORT
    if selected_view is None or not selected_view["prediction_files"]:
        print("Run/load the selected cache scope first; no inference is triggered by the viewer.")
    else:
        if "BOXQUALITY_VIEWER" in globals():
            BOXQUALITY_VIEWER.close()
        BOXQUALITY_VIEWER = boxq_eval.make_viewer(CONTEXT, selected_view["prediction_files"],
            video_id=VIEW_VIDEO_ID, frame=VIEW_START_FRAME)
        display(BOXQUALITY_VIEWER.ui)
else:
    print("Set OPEN_VIDEO_VIEWER=True when the chosen prediction caches are ready.")
""")

md("""## 13. Same-machine latency check

Enable `RUN_LATENCY` after the modified checkpoint exists. The saved baseline is
loaded from the comparison folder. The same preprocessed CPU tensors
are used for each method, with method order rotated between repetitions. This
measures **CPU tensor -> GPU transfer -> native forward/NMS -> CPU detections**.
JPEG decoding/resizing, tracking and behaviour classification are excluded, so
do not compare these numbers directly with a differently defined pipeline FPS.

Inspect per-repetition timings as well as the aggregate median/p95, particularly
if power/performance mode or GPU load changes. The architecture is unchanged, but
candidate-score distributions can still change postprocessing cost.
""")
code("""if RUN_LATENCY and report_epoch() is not None:
    check_plan()
    missing = [m for m in EVALUATION_METHODS if m != "reference" and
               not boxq.checkpoint_path(CONTEXT, m, EVALUATION_EPOCH).is_file()]
    if missing:
        print("Commit the selected epoch first:", missing)
    else:
        LATENCY_REPORT = boxq_eval.benchmark(CONTEXT, epoch=EVALUATION_EPOCH,
            methods=EVALUATION_METHODS, frames_per_source=8, repetitions=3, warmup=5)
        display(LATENCY_REPORT["summary"].round(3))
        display(LATENCY_REPORT["per_repetition"].round(3))
        print("Saved:", LATENCY_REPORT["directory"])
else:
    print("Latency disabled.")
""")

md("""## 14. Export native detector weights

The portable export contains ordinary Faster R-CNN MobileNet weights and configuration,
without optimiser/RNG state or an additional quality head. Full training/recovery
checkpoints remain in this experiment's model folders. Confidence should be chosen
from validation for your operating requirement, rather than copied blindly from
the previous model.

Later inference can use the reusable helpers below. `rgb` must be an RGB uint8
array; returned boxes are in that original image's pixels, not 512-space:

```python
detector = boxq_eval.load_export(EXPORTS["quality_ce"], device=DEVICE)
prediction = boxq_eval.predict_rgb(detector, rgb, confidence=chosen_validation_threshold)
```
""")
code("""if RUN_EXPORT and report_epoch() is not None:
    check_plan()
    ready = [arm for arm in boxq.training_arms(CONTEXT) if boxq.checkpoint_path(CONTEXT, arm, EVALUATION_EPOCH).is_file()]
    if ready:
        EXPORTS = boxq_eval.export_weights(CONTEXT, epoch=EVALUATION_EPOCH, methods=ready)
        display(pd.DataFrame([dict(method=m, checkpoint=str(p)) for m, p in EXPORTS.items()]))
    else:
        print("No trained checkpoint at the selected epoch yet.")
else:
    print("Export disabled. Enable RUN_EXPORT after selecting the comparison epoch.")
""")

md("""## 15. How to run and interpret this experiment

1. Run setup, constants and planning (sections 1–4). Inspect the parent SHA, frozen
   data counts and output folder. Existing source files are never written.
2. Enable `RUN_SMOKE_TEST`, rerun section 2 and section 5. Both initial models must
   agree at inference; losses/gradients must be finite.
3. Enable `RUN_TRAINING`, keep `TRAIN_TO_EPOCH=30`, and run section 6. Only
   `quality_ce` trains, from original pretrained initialisation at epoch 0. Full
   validation and the control's early-stopping policy run each epoch. Inspect section 7.
4. Enable `RUN_MONITOR_EVALUATION` for the quick check, then `RUN_FULL_VALIDATION`
   for the selected-best comparison (`EVALUATION_EPOCH="best"`). Both baseline and modified-model
   predictions must cover the full frozen validation set before comparison.
5. Run the pipeline audit and viewer. Confirm that any AP75 improvement also has
   a plausible explanation in box ranking/selection, with successful controls.
6. Measure latency and export. Keep test/external final-report footage untouched
   while choosing losses, checkpoints or confidence thresholds.

**Changing constants:** switches, session limits, partial-evaluation budgets and
`TRAIN_TO_EPOCH` can change without restarting the experiment. Keep the latter
within the original `max_epochs` ceiling.
For the main completed experiment keep `TRAIN_TO_EPOCH=30` and
`EVALUATION_EPOCH="best"`; a lower runtime target is a resumable partial session,
not a replacement for the matched stopping/selection policy.
Changing training hyperparameters, data, initial weights, code or device creates
a different fingerprinted run. Use a clear new `EXPERIMENT_NAME` for a new hypothesis.
The default physical batch 2 retains the original small-batch BatchNorm behaviour;
this experiment does not
also introduce a normalisation experiment.

**Reopening:** rerun setup/planning with the same settings. Training resumes from
`last.pt` or a newer committed epoch; evaluation resumes missing shards. Saved CSVs,
JSON traces, histories, checkpoints, plots and exports survive kernel closure.
Turn expensive switches off when only reading saved reports. Model seeds/draws and
software/device identities are recorded; GPU numerical/NMS ties need not be bitwise
identical across environments. Timings are observed active costs, not architecture-
only throughput measurements or wall-clock time including a powered-off laptop.

**Selection:** use best full-validation equal-source mean mAP, exactly as the
original control. ChimpACT AP75 remains our targeted diagnostic metric; it does
not silently replace the control's selection rule. Compare per-source/macro mAP,
AP75/AP50, recall at comparable FP/frame and
the same stage diagnostic. A global score shift or smaller raw soft-target loss
is not sufficient. If the gain is small, inspect components/examples and repeat a
seed if time permits before claiming a robust improvement. Applying an established
quality-supervision principle with a justified chimp-domain hypothesis is the
contribution; this notebook does not claim to invent the general method.

**Attribution:** the experiment now changes the classification objective throughout
chimp training, retaining the original initialisation, data and training/selection
recipe. The original control is reused, not retrained. Software/hardware numerical
differences and a single seed still limit broad claims. Earlier continuation/pilot
results answer different questions and stay in their own output folders.
""")


def main():
    path = ROOT / "notebooks/mobilenet_boxquality.ipynb"
    if path.is_file() and path.stat().st_size:
        old = json.loads(path.read_text("utf-8"))
        if any(c.get("outputs") for c in old.get("cells", [])):
            raise RuntimeError("Notebook has saved results. Edit cells explicitly rather than overwriting them with the builder.")
    for i, cell in enumerate(CELLS):
        cell["id"] = f"mobilenet-boxquality-{i:02d}"
    notebook = dict(cells=CELLS, metadata=dict(
        kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.10")), nbformat=4, nbformat_minor=5)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {path.name}: {len(CELLS)} cells, all code syntax checked.")


if __name__ == "__main__":
    main()
