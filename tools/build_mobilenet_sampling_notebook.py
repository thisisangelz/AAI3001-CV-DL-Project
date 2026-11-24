"""Build the isolated MobileNet recording-balanced sampling experiment notebook."""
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


md("""# MobileNet experiment — recording-balanced training exposure

**Question:** Does balancing exposure to recording components improve the MobileNet
detector's generalisation to the original held-out ChimpACT/PanAf recordings?

The existing recording-balanced evaluation found a substantial train–validation
gap. That does not by itself identify the cause. This experiment tests **one
training intervention** using the same available frames:

| Arm | Source selection | Within-source selection |
|---|---|---|
| `source_frame` | Equal ChimpACT/PanAf probability | Uniform over admitted frames; original sampler |
| `source_component` | Same equal source probability | Uniform component, then uniform frame |

Components are the existing `component_uid` split units: ChimpACT parent recording
groups and conservatively linked PanAf viewpoints. Both arms start at **chimp
epoch 0 from the same original COCO weights and seeded prediction head**. The
trained epoch-20 control is historical context; it does not initialise training.

Only sampling probabilities change between the matched arms. Native loss, model,
FP32, 512-square inputs, flip augmentation, physical batch 2, effective batch 16,
15,264 draws/epoch, SGD and LR schedule are preserved. No new data is needed.
The original temporal selection remains: ChimpACT's admitted labelled frames and
PanAf training's >=0.4-second thinning. Behaviour labels do not filter chimp boxes.

This notebook uses only the frozen original **train/validation** pool. It neither
loads ChimpBehave frames nor evaluates test/holdout data. New outputs belong to
`notebooks/work/mobilenet_experiment_sampling_artifacts/`. Original models,
datasets, helpers and earlier reports are read-only. **Training is off by default.**
""")

md("""## 1. Setup

Use the existing **cvdl** kernel. This is standalone: no live variables from the
comparison, box-quality or external-evaluation notebooks are required. No package
installations or pretrained downloads are performed.
""")
code("""from pathlib import Path
import copy
import importlib
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_sampling_experiment.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import mobilenet_sampling_experiment as sampling
sampling = importlib.reload(sampling)
""")

md("""## 2. Experiment phase, budget and switches

**Start in `pilot` mode.** Both arms use a fixed 1,024-frame-per-source recording-
balanced validation monitor each epoch, plus all 22,044 validation frames at
epochs 3, 6, 9, …, 30. The monitor reports progress; **it never selects weights**.
Pilot best weights are chosen only among committed scheduled full-val epochs.
No early stopping is driven by the noisy monitor. Start with a six-epoch budget;
it screens early behaviour and is not evidence about full convergence.

`TRAIN_TO_EPOCH` is a session target, not a different initialisation or restart.
Pilot targets must be multiples of three. Change 6 to 12 to extend both existing
arms in the same run. The immutable maximum remains the control's 30 epochs.

**`confirmation` mode** creates a separate run from the original epoch-0 weights.
It restores full validation **every epoch**, strict-best equal-source mAP50:95
selection, and the original minimum-five-epoch/patience-5/min_delta-0.001 stopping
policy. Both matched arms are enabled by default; the saved historical control
is additional context. Do not compare a six-epoch pilot with a 25-epoch historical
control and attribute the difference to sampling.

Runtime defaults preserve the original physical batch and FP32 behaviour. The
optional speed benchmark tests workers/validation batching on disposable models;
it never silently changes your settings. `workers=0` is a portable starting point.
Persistent loaders retain training image-verification caches across epochs, and
validation keeps one loader across its shards. Heavy proposal/quality observers,
per-batch quality statistics and per-video/latency reports are absent.
""")
code("""EXPERIMENT_NAME = "recording_balance_seed42_v1"
SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
CONTROL_DIR = SUITE_ROOT / "continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work/mobilenet_experiment_sampling_artifacts" / EXPERIMENT_NAME
DEVICE = "cuda"                  # Explicitly choose "cpu" if needed.
PHASE = "pilot"                  # Later: "confirmation" (fresh run, full-val stopping).
SELECTED_ARMS = ["source_frame", "source_component"]
TRAIN_TO_EPOCH = 6 if PHASE == "pilot" else 30

EXECUTION = copy.deepcopy(sampling.RUNTIME)
EXECUTION.update(workers=0, validation_batch=4, pin_memory=True,
    checkpoint_updates=100, prediction_shard_frames=256, log_every_updates=25)
MONITOR_FRAMES_PER_SOURCE = 1024

RUN_SMOKE_TEST = False
RUN_SPEED_BENCHMARK = False
RUN_TRAINING = False
RUN_COMPARISON_REPORT = False
RUN_GENERALISATION_CHECK = False
RUN_HISTORICAL_REFERENCE = False
OPEN_VIDEO_VIEWER = False

SESSION_MINUTES = None              # Optional active time limit per arm/session.
MAX_NEW_VALIDATION_SHARDS = None    # Optional partial validation budget per scope.
VIEW_VIDEO_ID = None

display(bench.environment(OUTPUT_ROOT, seed=42))
print("Phase:", PHASE, "| Requested target:", TRAIN_TO_EPOCH, "| Arms:", SELECTED_ARMS)
print("Maximum training draws to this target:", len(SELECTED_ARMS) * TRAIN_TO_EPOCH * 15264)
print("Changing runtime/phase/scientific settings creates a separate fingerprinted run.")
""")

md("""## 3. Freeze data, original initialisation and comparison identity

Checks the original control, code/package compatibility, released COCO weight
hash, dataset fingerprints and recording-disjoint train/validation assignment.
All existing shared JPEGs are referenced; no video decoding or image export is
needed. Images are hash-checked on first use and again if their file stamp changes.

A seeded immutable epoch-0 snapshot is saved once and loaded unchanged by both
arms. Its native architecture has no added head or objective. The empty-RoI
edge-case correction used by the completed control is retained.
""")
code("""CONTEXT = sampling.prepare(PROJECT_ROOT, SUITE_ROOT, CONTROL_DIR, OUTPUT_ROOT,
    phase=PHASE, runtime=EXECUTION, monitor_per_source=MONITOR_FRAMES_PER_SOURCE, device=DEVICE)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("New run:", RUN_DIRECTORY)
print("TRAINING START EPOCH: 0")
print("Initial snapshot:", RUN_DIRECTORY / "initialisation/epoch_0000.pt")
display(sampling.read(RUN_DIRECTORY / "initialisation/epoch_0000.json"))
display(pd.DataFrame([dict(pool=name, source=source, frames=len(group),
    recording_components=group.component_uid.nunique(), chimp_boxes=int(group.num_chimps.sum()))
    for name in ["train", "val", "monitor"]
    for source, group in CONTEXT[name].groupby("source_id")]))
display(sampling.status(CONTEXT))

def check_plan():
    if (PHASE != CONTEXT["identity"]["phase"] or EXECUTION != CONTEXT["runtime"]
            or DEVICE != CONTEXT["device"] or CONTROL_DIR.resolve() != CONTEXT["control"]
            or not SELECTED_ARMS or len(set(SELECTED_ARMS)) != len(SELECTED_ARMS)
            or not set(SELECTED_ARMS) <= set(sampling.ARMS)):
        raise RuntimeError("Settings changed after planning. Rerun sections 2–3.")
    sampling.check_context(CONTEXT)
""")

md("""## 4. Inspect expected and actual sampling exposure before training

Original source-frame sampling gives a component influence proportional to its
number of admitted frames. Component sampling gives each component the same
probability within its source. The equivalent per-frame weight is
`1 / (components_in_source * frames_in_component)`; source masses remain equal.
Both samplers draw with replacement and use seed+epoch deterministic streams.

The tables show a full seeded epoch without running a detector. Expected values
are probabilities; actual counts fluctuate. All boxes in a sampled frame remain.
Recording balancing also changes the mixture of empty/crowded scenes: this is
measured rather than silently corrected with a second sampling intervention.
Small boxes, backgrounds and difficult scenes are not separately oversampled.
""")
code("""check_plan()
SAMPLING_SOURCES = pd.read_csv(RUN_DIRECTORY / "sampling_sources.csv")
SAMPLING_COMPONENTS = pd.read_csv(RUN_DIRECTORY / "sampling_components.csv")
display(SAMPLING_SOURCES.round(3))
display(SAMPLING_COMPONENTS.sort_values(["source", "pool_frames", "arm"], ascending=[True, False, True]).head(20).round(2))
fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
for ax, source in zip(axes, sorted(CONTEXT["train"].source_id.unique())):
    table = SAMPLING_COMPONENTS.loc[SAMPLING_COMPONENTS.source.eq(source)]
    order = table.loc[table.arm.eq("source_frame")].sort_values("expected_draws", ascending=False).component_uid
    for arm in sampling.ARMS:
        values = table.loc[table.arm.eq(arm)].set_index("component_uid").loc[order]
        ax.plot(range(1, len(values)+1), values.expected_draws, label=arm)
    ax.set(title=source, xlabel="Component rank by original exposure", ylabel="Expected draws per epoch")
    ax.grid(alpha=.2); ax.legend()
(RUN_DIRECTORY / "figures").mkdir(exist_ok=True)
fig.savefig(RUN_DIRECTORY / "figures/sampling_exposure.png", dpi=180)
display(fig); plt.close(fig)
""")

md("""## 5. Smoke test and optional runtime benchmark

Enable `RUN_SMOKE_TEST` first: a disposable model checks a positive/empty-image
native forward/backward, finite gradients, inference and original-sampler draw
parity. No experiment training checkpoint is written.

The optional short benchmark compares workers 0/2 and validation batches 4/8.
It includes image loading, checks and native training updates on disposable
models. Validation timing includes loader startup; short timings are estimates,
not guaranteed long-run savings. An errored profile remains an error. It does
not change FP32, physical training batch 2, effective batch 16 or the data recipe.

If a profile is reliably faster, edit `EXECUTION` and rerun sections 2–3 **before
training either arm**. Both arms then share the same new execution identity.
Do not run benchmarks concurrently with training or video playback.
""")
code("""check_plan()
if RUN_SMOKE_TEST:
    display(sampling.smoke_test(CONTEXT))
elif (RUN_DIRECTORY / "smoke_test.json").is_file():
    display(sampling.read(RUN_DIRECTORY / "smoke_test.json"))
else:
    print("Smoke test disabled; enable RUN_SMOKE_TEST before a long run.")

if RUN_SPEED_BENCHMARK:
    display(sampling.benchmark(CONTEXT).round(3))
elif (RUN_DIRECTORY / "runtime_benchmark.csv").is_file():
    display(pd.read_csv(RUN_DIRECTORY / "runtime_benchmark.csv").round(3))
else:
    print("Optional runtime benchmark disabled.")
""")

md("""## 6. Train or resume the matched arms

Enable `RUN_TRAINING`. Arms run sequentially from the same initial weights with
fresh SGD. Existing completed work is reused. Within-epoch recovery includes
weights/BN, optimiser, scheduler, random generators, exact draw cursor and loss
sums. Checkpoints commit at complete effective-batch updates, normally every 100
updates. An interruption can replay work since the last committed update.

Training completion is checkpointed **before validation**. If validation is
interrupted, rerunning resumes its prediction shards without retraining the epoch.
Epoch weights are retained for later inspection. Only scheduled full-validation
scores select checkpoints. Pilot monitor scores do not reset patience or select.

Create a `STOP` file in the printed arm directory for an update-boundary stop;
remove it to continue. `SESSION_MINUTES` limits active sessions. Partial validation
can be bounded using `MAX_NEW_VALIDATION_SHARDS`; return it to None to finish.
If an arm stops before its target, the notebook waits for it before starting the
next arm. Use one active kernel per run folder.

This cell does no pipeline tracing, latency benchmark, video reporting, external
evaluation or fresh loss probes. It retains essential loss/validation/timing logs.
""")
code("""check_plan()
if RUN_TRAINING:
    for arm in SELECTED_ARMS:
        print("Arm:", arm, "| Recovery folder:", RUN_DIRECTORY / "models" / arm)
        TRAIN_STATUS = sampling.train(CONTEXT, arm, to_epoch=TRAIN_TO_EPOCH,
            session_minutes=SESSION_MINUTES, max_new_validation_shards=MAX_NEW_VALIDATION_SHARDS)
        display(TRAIN_STATUS)
        if TRAIN_STATUS["completed_epochs"] < TRAIN_TO_EPOCH and not TRAIN_STATUS["finished"]:
            print("Session/validation incomplete. Resume this arm before moving on.")
            break
else:
    print("Training disabled. Enable RUN_TRAINING when ready.")
display(sampling.status(CONTEXT))
""")

md("""## 7. Learning curves, timing and completed checkpoint selection

Training loss is native total detection loss. Monitor/full-val AP use separate
curves because their populations differ. All AP is percent. No historical
validation-loss curve is fabricated. Saving many checkpoints does not imply they
all received full validation in pilot mode.

Use measured epoch times to budget remaining work; early epochs, disk checks,
worker startup and other GPU activity can affect timings. A smaller pilot target
is a partial session of the same run, not convergence or automatic rejection of
an idea that may improve later.
""")
code("""check_plan()
display(sampling.status(CONTEXT))
history_figure = sampling.plot_history(CONTEXT)
display(history_figure); plt.close(history_figure)
for arm in SELECTED_ARMS:
    path = RUN_DIRECTORY / "models" / arm / "history.csv"
    if path.is_file():
        history = pd.read_csv(path)
        if not history.empty:
            display(history.tail(6).round(4))
            print(arm, "logged training hours:", round(history.train_seconds.sum()/3600, 2),
                "| validation hours:", round(history.val_seconds.sum()/3600, 2))
            remaining = max(0, TRAIN_TO_EPOCH - int(history.epoch.max()))
            if remaining:
                estimate = remaining * (history.train_seconds + history.val_seconds).tail(3).mean()/60
                print("Rough minutes to requested session target:", round(estimate, 1), "(validation schedule varies)")
""")

md("""## 8. Full-validation comparison at the matched budget

Enable `RUN_COMPARISON_REPORT` after both arms reach the requested target. It
reuses full-val prediction shards at each arm's eligible best checkpoint, chosen
by the original **equal-source mAP50:95** criterion. Pilot compares eligible full
checks through the same budget (initially epochs 3 and 6). Selecting the modified
arm by AP50:75 while selecting the control by mAP50:95 would confound the test.

**AP50:75 is the primary report metric:** mean COCO AP over IoU .50/.55/.60/.65/.70/.75,
not the mean of AP50 and AP75. mAP50:95, AP75, per-source results and deltas remain.
Positive deltas are percentage points. Do not interpret a partial run as a final
comparison. A small early pilot difference needs full-budget confirmation.

The optional historical table reuses the saved epoch-20 control's full validation
cache with no inference. It is explicitly **full-budget historical context**, not
a matched six-epoch pilot control. No ChimpBehave results guide selection here.
""")
code("""check_plan()
COMPARISON = sampling.report(CONTEXT, arms=SELECTED_ARMS, through=TRAIN_TO_EPOCH,
    run=RUN_COMPARISON_REPORT)
if COMPARISON.empty:
    print("No comparison yet. Finish both arms, enable RUN_COMPARISON_REPORT, then rerun.")
else:
    display(COMPARISON.round(3))

HISTORICAL_REFERENCE = sampling.historical_reference(CONTEXT, run=RUN_HISTORICAL_REFERENCE)
if not HISTORICAL_REFERENCE.empty:
    print("Historical full-budget context; not a matched pilot comparison:")
    display(HISTORICAL_REFERENCE.round(3))
""")

md("""## 9. Optional confirmation of the generalisation gap

Run this only for a promising candidate or after full confirmation. It evaluates
the same fixed recording-balanced 512 frames/source/split for each selected arm.
Validation predictions are reused; each model needs inference only on 1,024
training frames. The code neither updates the model nor recomputes training losses.

The existing gap diagnostic reports mean component mAP50:95 and a 95% interval
resampling components rather than individual frames. Components containing no
annotated chimps have undefined component AP; they remain in pooled AP/FP counts.
ChimpACT validation has only three components, limiting uncertainty estimates.

**Success is higher held-out AP with acceptable per-source/recording trade-offs.**
A smaller gap caused only by lower training AP is not success. Sampling may also
change scene/background exposure; a gain would not uniquely prove memorisation.
""")
code("""check_plan()
GAP_COMPARISON = sampling.generalisation_check(CONTEXT, arms=SELECTED_ARMS,
    through=TRAIN_TO_EPOCH, run=RUN_GENERALISATION_CHECK)
if GAP_COMPARISON.empty:
    print("Optional generalisation check disabled or not generated yet.")
else:
    display(GAP_COMPARISON.round(3))
""")

md("""## 10. Optional cached validation viewer

Review GT and selected-arm predictions using the same native viewer as previous
notebooks. Both sampler outputs are available in the source menus. No inference
or external/test video is used. The viewing confidence cutoff does not select
weights or rewrite comparison metrics. Close this viewer before timing a run.
""")
code("""if "sampling_viewer" in globals():
    sampling_viewer.close()
if OPEN_VIDEO_VIEWER:
    check_plan()
    sampling_viewer = sampling.viewer(CONTEXT, arms=SELECTED_ARMS,
        through=TRAIN_TO_EPOCH, video_id=VIEW_VIDEO_ID)
    display(sampling_viewer.ui)
else:
    print("Viewer disabled. Enable it after a completed comparison if useful.")
""")

md("""## 11. Run order and next decision

1. Run sections 1–4. Check epoch-0 initialisation, counts and sampler distributions.
2. Enable `RUN_SMOKE_TEST`; run section 5. Optionally benchmark runtime profiles.
   Apply a faster profile to both arms via sections 2–3 before training.
3. In pilot mode, keep both arms and `TRAIN_TO_EPOCH=6`. Enable `RUN_TRAINING` and
   run section 6. Resume interrupted sessions with identical settings/output root.
4. Read sections 7–8. Enable `RUN_COMPARISON_REPORT` after both arms reach target.
   If more pilot time is justified, increase the target to 12 in the same run.
5. For a promising result, set `PHASE="confirmation"`, `TRAIN_TO_EPOCH=30`, rerun
   sections 2–3, then smoke/train/report. This starts separately at epoch 0 and
   restores the original full-validation stopping policy. Both arms give the
   strongest matched comparison; historical epoch-20 metrics are context.
6. Run optional gap checks/viewer only when needed. Leave expensive switches off
   when reopening saved results. No automatic full training is started by setup.

| Result | Decision |
|---|---|
| Better validation AP across components, acceptable source trade-offs | Consider adopting the sampler after confirmation |
| Training AP declines but validation is unchanged | Reduced gap alone is insufficient |
| Small/uncertain early pilot difference | Extend a matched budget or confirm; six epochs cannot establish convergence |
| Worse validation performance | Keep the control; this balancing policy did not help under the tested recipe |
| One source helps and another suffers | Assess the intended application and recording-level regressions explicitly |

Recovery files: `models/<arm>/last.pt`, epoch snapshots and history/status. A
pending-validation epoch resumes without replaying training. Predictions and
metric tables are fingerprinted/sharded. Reports are keyed by requested budget
and arm set. Changing the scientific/runtime identity creates a new run; changing
only the pilot session target or session limits resumes the same run.

Original temporal thinning, annotations and frozen splits stay fixed. This
experiment tests redistribution of existing training exposure, not adding data,
creating new environments, or explaining every cause of the generalisation gap.
""")


def main():
    path = ROOT / "notebooks/mobilenet_experiment_sampling.ipynb"
    if path.is_file() and path.stat().st_size:
        old = json.loads(path.read_text(encoding="utf-8"))
        if any(c.get("outputs") for c in old.get("cells", [])):
            raise RuntimeError("Notebook has saved results; edit explicitly instead of rebuilding it.")
    for i, cell in enumerate(CELLS): cell["id"] = f"mobilenet-sampling-{i:02d}"
    notebook = dict(cells=CELLS, metadata=dict(kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.10")), nbformat=4, nbformat_minor=5)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Built {path.name}: {len(CELLS)} cells; all code cells syntax checked.")


if __name__ == "__main__": main()
