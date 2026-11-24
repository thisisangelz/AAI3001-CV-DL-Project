"""Build the standalone frozen-control external-evaluation notebook."""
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


md("""# MobileNet control — external evaluation on human-reviewed ChimpBehave

**Question:** How well does the original Faster R-CNN MobileNet control generalise
to Friend 1 and Friend 2's manually reviewed ChimpBehave frames?

Use the saved **epoch-20** control from the completed `mobile_gpu_v1` continuation.
It stopped after epoch 25. Its recorded training/validation data contains ChimpACT
and PanAf only. This notebook checks frame/video/component separation and never
fits or selects weights. It evaluates ordinary native Faster R-CNN inference.

**Existing reviewer confirmation:** on 21 November 2026, the user confirmed that
every visible chimp was checked in the intended evaluation frames. That confirmation
is saved with this experiment. Original approval files and dataset splits stay intact.

**Loss caveat:** the original control saved training loss and validation AP, **not
validation loss**. Section 4 displays the real historical curves. Section 10 can
measure fresh, comparable no-update losses at the fixed checkpoint; these are
separate measurements, not recovered per-epoch validation losses.

New outputs: `notebooks/work/mobilenet_external_evaluation_artifacts/`.
Use the existing **cvdl** kernel; no installations or weight downloads are required.
""")

md("""## 1. Setup

Standalone setup: no live variables from either training notebook are needed.
Imports and configuration do not launch inference. Keep costly switches off when
reopening to read saved results.
""")
code("""from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import display

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_external_evaluation.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import mobilenet_external_evaluation as external
external = importlib.reload(external)
""")

md("""## 2. Paths, reviewed scope and run switches

- **Friend 1:** default `edited_frames` includes frames with saved corrections,
  additions or coverage edits. Each frame retains the original focal boxes plus
  all approved corrections. Untouched frames elsewhere in a clip are excluded.
  `export_approved_frames` restricts scope to the legacy 147 approved frames;
  `all_clip_frames` expands to complete clips and should be used only when that
  whole-clip scope was reviewed. Scope changes create a different experiment.
- **Friend 2:** submitted annotations from 40 unique clips. The repeated batch
  is deduplicated. This delivery's positions 1..N map to decoded positions 0..N-1;
  percentage boxes become pixel xyxy, with linear keyframe interpolation and
  enabled/disabled visibility boundaries. Interpolated boxes are identified.
- **Repeated parent frames:** inclusive clip endpoints can overlap. All occurrences
  of a repeated `(parent recording, parent frame)` are excluded before inference;
  the exclusions are saved for inspection. No annotation is chosen based on results.
- **Threshold:** 0.50 is a fixed reporting cutoff, matching the original table.
  AP uses the full native score range (minimum score 0.001), not this display cutoff.
  Choose all settings before looking at external scores. Do not optimise them here.

`FRAME_STRIDE=1` evaluates every selected reviewed frame. Larger strides create
separate, explicitly thinned experiments. Defaults never run the full workload.
""")
code("""EXPERIMENT_NAME = "control_epoch20_reviewed_v1"
SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
SOURCE_DIR = SUITE_ROOT / "continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work/mobilenet_external_evaluation_artifacts" / EXPERIMENT_NAME
DEVICE = "cuda"                 # Explicitly change to "cpu" if necessary.

FRIEND1_SCOPE = "edited_frames"
FRAME_STRIDE = 1
CONFIDENCE_THRESHOLD = 0.50      # Fixed before external results; never tuned on this test.
INFERENCE_BATCH = 4
SHARD_FRAMES = 64               # Reruns reuse completed prediction shards.
DIAGNOSTIC_FRAMES_PER_SOURCE = 64
LOSS_REPEATS = 3                # Repeat native random proposal/anchor sampling.
REVIEW_COMPLETENESS_CONFIRMATION = external.CONFIRMATION

RUN_SMOKE_TEST = False
RUN_IMAGE_EXPORT = False
RUN_EXTERNAL_INFERENCE = False
RUN_TRAIN_DIAGNOSTIC = False
BUILD_REPORTS = False
RUN_LOSS_DIAGNOSTICS = False
OPEN_VIDEO_VIEWER = False

MAX_NEW_EXPORT_VIDEOS = None    # e.g. 5 to limit one export session; rerun to resume.
MAX_NEW_PREDICTION_SHARDS = None # e.g. 10; partial predictions are never a final score.
MAX_NEW_LOSS_BATCHES = None     # e.g. 20; rerun to resume the same diagnostic.

display(bench.environment(OUTPUT_ROOT, seed=42))
print("Frozen checkpoint:", SOURCE_DIR / "best.pt")
print("Original model and reviewed source files are read-only inputs.")
""")

md("""## 3. Pin the control, annotations and independent evaluation manifest

This checks the known epoch-20 checkpoint SHA256, original training identity,
package/code compatibility, frozen dataset, reviewer-file hashes and actual
annotation geometry. It fails if CURRENT has moved away from this frozen build.

The external manifest is separate from the master train/validation/test labels.
An old master `train` label on a ChimpBehave clip does not imply that this detector
saw it: only its actual selected ChimpACT/PanAf development pool matters here.
Video IDs, video hashes and recording components must be disjoint from that pool.
This establishes separation within this project, not a worldwide duplicate search.

Preparation reads annotations and probes video metadata; it does not export all
images or run a model. It writes only this new experiment's manifests/provenance.
""")
code("""CONTEXT = external.prepare(PROJECT_ROOT, SUITE_ROOT, SOURCE_DIR, OUTPUT_ROOT,
    device=DEVICE, friend1_scope=FRIEND1_SCOPE, stride=FRAME_STRIDE,
    threshold=CONFIDENCE_THRESHOLD, batch_size=INFERENCE_BATCH, shard_frames=SHARD_FRAMES,
    diagnostic_frames_per_source=DIAGNOSTIC_FRAMES_PER_SOURCE, loss_repeats=LOSS_REPEATS,
    confirmation=REVIEW_COMPLETENESS_CONFIRMATION)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("Run directory:", RUN_DIRECTORY)
print("Selected control epoch:", CONTEXT["audit"]["best_epoch"])
print("Checkpoint SHA256:", CONTEXT["audit"]["best_sha256"])
print("Original development sources:", sorted(CONTEXT["development"].source_id.unique()))
print(REVIEW_COMPLETENESS_CONFIRMATION)
display(pd.read_csv(RUN_DIRECTORY / "review_counts.csv"))
print("Excluded repeated parent-frame occurrences:", len(CONTEXT["excluded"]))
display(CONTEXT["excluded"][["native_video_id", "centre_frame", "recording_group", "parent_frame", "reviewer"]])
display(CONTEXT["external"][["native_video_id", "centre_frame", "reviewer", "num_chimps", "annotation_basis"]].head())

def check_plan():
    expected = (FRIEND1_SCOPE, FRAME_STRIDE, CONFIDENCE_THRESHOLD, INFERENCE_BATCH,
                SHARD_FRAMES, DIAGNOSTIC_FRAMES_PER_SOURCE, LOSS_REPEATS, DEVICE)
    identity = CONTEXT["identity"]
    actual = (identity["friend1_scope"], identity["frame_stride"], identity["threshold"],
              identity["inference_batch"], identity["shard_frames"],
              identity["diagnostic_frames_per_source"], identity["loss_repeats"], identity["device"])
    if expected != actual or SOURCE_DIR.resolve() != CONTEXT["source"]:
        raise RuntimeError("Settings changed after preparation. Rerun section 3.")
    external.check_context(CONTEXT)
""")

md("""## 4. Original training history and selected validation reference

The left panel is the training loss averaged over source-balanced, augmented
batches while weights were changing. The right panel is full-validation mAP.
They measure different quantities and have separate axes. **No historical
validation-loss curve exists in these artifacts.** Only selected/latest weights
were retained, so a complete per-epoch loss curve cannot be reconstructed.

The original selected validation reference is 38.55% ChimpACT mAP50:95, 53.66%
PanAf mAP50:95 and 46.11% equal-source mean. Section 9 rescores matching cached
predictions rather than importing the earlier epoch-12 model's results.
""")
code("""check_plan()
history_figure, ORIGINAL_HISTORY = external.plot_history(CONTEXT)
display(history_figure)
import matplotlib.pyplot as plt
plt.close(history_figure)
SELECTED_HISTORY = ORIGINAL_HISTORY.loc[ORIGINAL_HISTORY.epoch.eq(20)].copy()
display(SELECTED_HISTORY[["epoch", "train_loss", "chimpact_AP50_95", "panaf500_chimp_AP50_95", "source_macro_AP50_95"]])
print("Historical AP columns above are fractions (0–1); plotted/report AP is percent (0–100).")
print("Historical validation loss: not recorded.")
""")

md("""## 5. Export reviewed external images (resumable)

Enable `RUN_IMAGE_EXPORT` for the full export. Original videos are decoded in
zero-based frame order; timestamps, dimensions and original video SHA256 are
checked. Original-resolution JPEG quality 95 matches the training/validation
export recipe. This can create tens of thousands of images and use several GB.

Per-video hash ledgers are committed after successful export. An interrupted
uncommitted video is replayed; existing committed images are checked before reuse.
Original media and the shared ChimpACT/PanAf image store are never rewritten.
""")
code("""check_plan()
IMAGE_STATUS = external.export_images(CONTEXT, run=RUN_IMAGE_EXPORT,
    max_new_videos=MAX_NEW_EXPORT_VIDEOS)
display(pd.DataFrame([IMAGE_STATUS]))
if not IMAGE_STATUS["complete"]:
    print("Enable RUN_IMAGE_EXPORT and rerun to export/resume the missing images.")
""")

md("""## 6. Small GPU interface smoke test

Enable `RUN_SMOKE_TEST` before a long run. This exports one representative frame
per reviewer, checks native predictions and loss forwards, and verifies that all
model parameters/buffers and the source checkpoint remain unchanged. It does no
backward pass and reports no accuracy conclusion. No full image export is needed.
""")
code("""check_plan()
if RUN_SMOKE_TEST:
    display(external.smoke_test(CONTEXT))
elif (RUN_DIRECTORY / "smoke_test.json").is_file():
    display(external.read(RUN_DIRECTORY / "smoke_test.json"))
else:
    print("Smoke test disabled. Set RUN_SMOKE_TEST=True to check two reviewed frames.")
""")

md("""## 7. Full frozen-control external inference

After the image export, enable `RUN_EXTERNAL_INFERENCE`. Inference keeps the
original 512×512 square resize, native proposal/NMS behaviour, score floor and
100-detection cap, returning boxes to original pixel coordinates. No fitting,
augmentation or confidence tuning occurs. Predictions include zero-detection frames.

Reruns reuse complete 64-frame shards. `MAX_NEW_PREDICTION_SHARDS` limits a session
without changing the declared population. Section 9 refuses incomplete coverage.
""")
code("""check_plan()
EXTERNAL_PREDICTIONS = external.predict(CONTEXT, "external",
    run=RUN_EXTERNAL_INFERENCE, max_new_shards=MAX_NEW_PREDICTION_SHARDS)
display(pd.DataFrame([EXTERNAL_PREDICTIONS["status"]]))
if not EXTERNAL_PREDICTIONS["status"]["complete"]:
    print("External inference is incomplete. Do not interpret partial frames as the final test score.")
""")

md("""## 8. Optional training-set detection diagnostic

Enable `RUN_TRAIN_DIAGNOSTIC` to evaluate a fixed, seeded uniform frame sample
from each original training source using the **same inference path**. It reuses
the existing frozen JPEGs and never changes the model. The selected frame list
is saved in `train_diagnostic_manifest.csv` before predictions.

This helps compare detection behaviour across train, validation and external data.
It is a small sample, not full-training AP; it should not be reported as if it
had the precision or coverage of the full validation/external evaluation.
""")
code("""check_plan()
TRAIN_PREDICTIONS = external.predict(CONTEXT, "train_diagnostic",
    run=RUN_TRAIN_DIAGNOSTIC, max_new_shards=MAX_NEW_PREDICTION_SHARDS)
display(pd.DataFrame([TRAIN_PREDICTIONS["status"]]))
""")

from add_mobilenet_recording_gap_check import cells as recording_gap_cells
CELLS.extend(recording_gap_cells())

md("""## 9. Detection metrics, reviewer results and parent recordings

After full external inference, enable `BUILD_REPORTS`. It reads the matching
epoch-20 validation prediction cache and computes the common COCO metrics again.
It never runs validation inference or writes into the original analysis folders.

AP50:95, AP50, AP75, AR100 and precision/recall/F1 are displayed as **percent**.
Operating-point counts use the project's original greedy IoU≥0.50 matching at
the frozen confidence cutoff; COCO AP has its own standard matching procedure.
Unsupported AP-small is NaN. Empty frames remain in FP/frame counts.

Read the original validation sources separately and as their equal-source mean;
read external results pooled, by reviewer and by parent recording. Reviewer
subsets contain different scenes and sizes, so differences do not establish
reviewer quality. Neighbouring video frames are correlated: a large frame count
is not the number of independent scenes. No independent-frame confidence interval
is claimed. Report the chosen scope/stride and parent-recording coverage.
""")
code("""check_plan()
REPORTS = external.report(CONTEXT, run=BUILD_REPORTS)
COMPARISON = REPORTS["comparison"]
if COMPARISON.empty:
    print("No final report yet. Finish section 7, then set BUILD_REPORTS=True.")
else:
    columns = ["scope", "group", "frames", "GT", "AP50_95", "AP50", "AP75", "AR100",
               "precision50", "recall50", "F1_50", "FP_per_frame", "TP", "FP", "FN"]
    display(COMPARISON.reindex(columns=columns).round(3))
    display(REPORTS["external_by_recording"].round(3))
    chart = COMPARISON.loc[~COMPARISON.scope.eq("train_diagnostic_sample")].copy()
    labels = chart.scope + " / " + chart.group
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.barh(labels, chart.AP50_95)
    ax.set(xlabel="mAP50:95 (%)", xlim=(0, 100), title="Frozen epoch-20 control: validation and external data")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    for suffix in ("png", "svg"):
        fig.savefig(RUN_DIRECTORY / "figures" / ("validation_external_comparison." + suffix), dpi=180)
    display(fig)
    plt.close(fig)
""")

md("""## 10. Optional fresh train / validation / external loss measurements

Enable `RUN_LOSS_DIAGNOSTICS` for a **fixed-checkpoint**, fixed-sample comparison.
It exports only the required external diagnostic images if necessary. Defaults
use 64 frames/source and three stochastic sampler repetitions. The external
sample is uniform over the selected reviewed frames, so long clips contribute
more frames; the saved manifest makes that weighting explicit.

All three pools use the same JPEG95/512-square inputs, no horizontal flips,
physical batch 2, no gradients or parameter updates, frozen normalisation/dropout,
and native training RPN/RoI target sampling. Loss sampling differs from inference.
Module modes, buffers and random-generator state are restored after each forward.
Loss components and repeat variation are saved separately. Reruns resume committed
batches; the summary appears only when every declared batch is complete.

**Interpretation:** these fresh losses can be compared within this protocol.
They are not directly interchangeable with historical training loss, which used
augmentation, source-balanced draws and changing weights/normalisation state.
Neither a raw loss gap nor a single source's AP drop isolates overfitting.
""")
code("""check_plan()
if RUN_LOSS_DIAGNOSTICS:
    display(external.export_images(CONTEXT, rows=CONTEXT["external_diagnostic"], run=True))
LOSS_RESULTS = external.loss_diagnostics(CONTEXT, run=RUN_LOSS_DIAGNOSTICS,
    max_new_batches=MAX_NEW_LOSS_BATCHES)
display(pd.DataFrame([LOSS_RESULTS["status"]]))
if not LOSS_RESULTS["summary"].empty:
    display(LOSS_RESULTS["summary"].round(5))
    losses = LOSS_RESULTS["summary"]
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.barh(losses.scope + " / " + losses.source, losses.total_loss,
            xerr=losses.total_loss_repeat_std, capsize=3)
    ax.set(xlabel="Fresh native total loss (mean ± sampler-repeat SD)",
           title="Fixed epoch-20 checkpoint; identical no-update loss protocol")
    ax.invert_yaxis()
    fig.savefig(RUN_DIRECTORY / "figures/fixed_checkpoint_losses.png", dpi=180)
    display(fig)
    plt.close(fig)
""")

md("""## 11. Review ground truth, missed animals and false positives

Enable `OPEN_VIDEO_VIEWER` to inspect reviewed GT and cached control predictions.
The viewer reuses the existing pause/step, FP/FN navigation, zoom, crop and export
controls. It runs no inference. Unselected/unprocessed frames are unavailable,
not empty ground truth. Changing a viewing cutoff does not change the frozen
reporting threshold or select a better checkpoint.

Use the viewer to document representative failure cases. If these external
results start guiding architecture/threshold/augmentation choices, treat that
portion as development data and reserve another untouched test portion by parent
recording for a future claim of generalisation.
""")
code("""VIEW_VIDEO_ID = None  # Or e.g. "chimpbehave/Colebe4_9_154" if evaluated.
if "external_viewer" in globals():
    external_viewer.close()
if OPEN_VIDEO_VIEWER:
    check_plan()
    external_viewer = external.open_viewer(CONTEXT, EXTERNAL_PREDICTIONS["records"], VIEW_VIDEO_ID)
    display(external_viewer.ui)
else:
    print("Prediction viewer disabled. Enable OPEN_VIDEO_VIEWER after section 7.")
""")

md("""## 12. Run order and conclusions you can support

1. Run sections 1–4 with the expensive switches off. Check epoch **20**, scope,
   annotation counts, exclusions, device and the output directory.
2. Set `RUN_SMOKE_TEST=True` and rerun section 6. Check unchanged-state results.
3. Set `RUN_IMAGE_EXPORT=True`; run section 5 until complete.
4. Set `RUN_EXTERNAL_INFERENCE=True`; run section 7 until complete.
5. Optionally enable section 8's fixed training sample. Then set
   `BUILD_REPORTS=True` and run section 9 for complete detection comparisons.
6. Optionally enable section 10's no-update losses and section 11's viewer.
   On reopening, set costly switches False and reuse the saved run.

The saved identity freezes weights, annotations, frame population, thresholds,
code, environment and diagnostic protocol. Changed scientific settings get a
different run fingerprint. Use one active kernel per output folder. Interrupts
replay the uncommitted video/prediction shard/loss batch. No original checkpoint,
history, annotation file, frozen split or shared development JPEG is modified.

**What the result means:** this is an external generalisation test of the original
control. Lower ChimpBehave performance can reflect domain shift (background,
viewpoint, animal size/crowding or annotation style), as well as learned shortcuts.
Training loss decreasing while validation AP deteriorates is a warning sign;
compare the actual curves and sampled training AP rather than assuming that an
external drop alone proves overfitting. The selected epoch is frozen using the
original validation data, not whichever epoch happens to score best externally.

No retraining is necessary. A historical per-epoch validation-loss plot cannot be
manufactured from the available artifacts. Keep the original history and fresh
fixed-checkpoint measurements labelled separately in your report.
""")


def main():
    path = ROOT / "notebooks/mobilenet_external_evaluation.ipynb"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if any(c.get("outputs") for c in old.get("cells", [])):
            raise RuntimeError("Notebook has saved outputs; edit explicitly instead of rebuilding it.")
    for i, cell in enumerate(CELLS):
        cell.setdefault("id", f"mobilenet-external-{i:02d}")
    notebook = dict(cells=CELLS, metadata=dict(kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.10")), nbformat=4, nbformat_minor=5)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {path.name}: {len(CELLS)} cells; all code cells passed syntax checks.")


if __name__ == "__main__":
    main()
