"""Fill the user's empty budget notebook; refuse to replace existing work."""
import ast
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_experiment_budget.ipynb"
CELLS = []


def md(text):
    text = text.strip()+"\n"
    CELLS.append(dict(cell_type="markdown", id=sha256(text.encode()).hexdigest()[:12], metadata={}, source=text.splitlines(keepends=True)))


def code(text):
    text = text.strip()+"\n"; ast.parse(text)
    CELLS.append(dict(cell_type="code", id=sha256(text.encode()).hexdigest()[:12], metadata={},
        source=text.splitlines(keepends=True), execution_count=None, outputs=[]))


md('''# MobileNet experiment: reduced training budget and informative selection

**Question:** Can we preserve original-validation **AP50:95** while reducing
training cost, and does informative selection help more than random sampling?

| Arm | Selection each epoch | Role |
|---|---|---|
| Existing native-loss full-budget control | Original equal-source draws with replacement | Historical performance/cost reference |
| `budget_random` | Fresh random frames without replacement within shared quotas | Reduced-compute control; run this first |
| `budget_informed` | Fresh distinct strict visual groups, random representative, random exploration | Tests the added value of informative selection |

Both new arms use **11,440 images / 715 effective updates per epoch** at the default
75% budget, versus the original 15,264 / 954. Both start at chimp epoch 0 from the
same original pretrained weights and seeded two-class head. Native losses, flip
augmentation, square RGB 512 inputs, FP32, physical batch 2, effective batch 16,
SGD, gradient clipping and the epoch-15 LR drop are retained. The ranking loss
and earlier equal-recording sampler are not used.

**Matched fixed budget: 25 epochs per new arm**, matching the completed control
history's length. The original run allowed 30 epochs and stopped at 25 through
patience. Here adaptive early stopping is disabled for both new arms so their
update budgets remain equal. Full validation on all 22,044 original frames runs
after every epoch; strict-best equal-source AP50:95 still selects checkpoints.
A shorter session target is unfinished work, not a completed experiment.

Only frozen original ChimpACT/PanAf TRAIN data chooses frames. Friend-labelled
and test data do not enter training or checkpoint selection. Similarity groups
are an imperfect visual proxy, not proof of equal learning value. This experiment
tests efficiency; it does not by itself demonstrate a fix for overfitting.

Training and expensive optional phases are **off by default**. Previous notebooks,
checkpoints and helper fingerprints stay intact. All outputs are isolated under
`notebooks/work/mobilenet_experiment_budget_artifacts/`.
''')

md('''## 1. Setup

Use the existing **cvdl** kernel. No installation, download or variables from a
different notebook are required. The completed training-only inventory is reused.
''')
code('''from pathlib import Path
import copy
import importlib
import sys
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (HERE, *HERE.parents)
    if (p / "notebooks/video_pipeline/mobilenet_budget_experiment.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import mobilenet_budget_experiment as budget
budget = importlib.reload(budget)
''')

md('''## 2. Experiment settings and switches

The 0.5 AP-point tolerances below are **predeclared practical targets**, not
confidence intervals or a statistical non-inferiority test. Inspect runtime and
false-positive trade-offs too. They are recorded before any new results exist.

Scientific/runtime settings belong to the run identity. Changing them creates a
separate run. Session limits, training switches and `TRAIN_TO_EPOCH` can change
when resuming the same run. Keep `EXPERIMENT_NAME`, `BUDGET`, runtime and device
unchanged to continue existing checkpoints.

The default reuses the earlier environment-pinned workers-2 / validation-batch-4
profile when valid; otherwise it reports a fallback to workers 0 / batch 4.
Batch 8 is not adopted because its previous parity check failed. Profile reuse
is not a new throughput benchmark. Preflight checks current loader/flip ordering.
''')
code('''EXPERIMENT_NAME = "budget75_seed42_v1"
SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
CONTROL_DIR = SUITE_ROOT / "continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work/mobilenet_experiment_budget_artifacts" / EXPERIMENT_NAME
DEVICE = "cuda"
BUDGET = copy.deepcopy(budget.DEFAULTS)
# fraction=.75, strict groups, .8 informed core, 25 fixed epochs;
# <=.5 AP-point loss in source-macro AP50:95 AND ChimpACT as practical targets.
USE_VERIFIED_RUNTIME = True
EXECUTION, RUNTIME_PROVENANCE = budget.runtime_profile(PROJECT_ROOT, device=DEVICE,
    use_verified=USE_VERIFIED_RUNTIME)
EXECUTION.update(checkpoint_updates=25, prediction_shard_frames=256, log_every_updates=25)

RUN_PREFLIGHT = False
RUN_RANDOM_TRAINING = False
RUN_INFORMED_TRAINING = False
RUN_COMPARISON_REPORT = False
RUN_EXPORT = False
EXPORT_ARM = "budget_random"

TRAIN_TO_EPOCH = BUDGET["epochs"]
SESSION_MINUTES = None
STOP_AFTER_UPDATES = None
MAX_NEW_VALIDATION_SHARDS = None
CLEAR_STOP_FILES = False

display(budget.bench.environment(OUTPUT_ROOT, seed=42))
display(pd.DataFrame([BUDGET]))
display(pd.DataFrame([EXECUTION]))
display(RUNTIME_PROVENANCE)
''')

md('''## 3. Freeze the dataset, sampling plan and original initialisation

Checks the native historical control, original pretrained file, exact frozen
train/validation pools, recording-disjoint splits, image ledger and completed
inventory identity. Both arms share exactly the same epoch-0 tensor state.
The trained control and ranking checkpoints never initialise either arm.

Every occupied recording/condition/size/edge stratum receives a proportional
quota with at least one frame, capped by its population. Source totals are equal.
This preserves approximate original recording exposure instead of equalising
recording weights. Random and informed arms use identical quotas.
''')
code('''CONTEXT = budget.prepare(PROJECT_ROOT, SUITE_ROOT, CONTROL_DIR, OUTPUT_ROOT,
    budget=BUDGET, runtime=EXECUTION, runtime_provenance=RUNTIME_PROVENANCE, device=DEVICE)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("Run directory:", RUN_DIRECTORY)
display(budget.read(RUN_DIRECTORY / "initialisation/epoch_0000.json"))
display(budget.status(CONTEXT))
display(pd.DataFrame([dict(split=split, source=source, frames=len(group),
    recordings=group.component_uid.nunique(), chimp_boxes=int(group.num_chimps.sum()))
    for split in ["train", "val"] for source, group in CONTEXT[split].groupby("source_id")]))
print("Original maximum:", CONTEXT["native_config"]["max_epochs"],
      "| observed historical epochs:", CONTEXT["identity"]["reference_completed_epochs"],
      "| fixed new-arm epochs:", CONTEXT["config"]["max_epochs"])

def check_plan():
    if (BUDGET != CONTEXT["budget"] or EXECUTION != CONTEXT["runtime"]
            or DEVICE != CONTEXT["device"] or OUTPUT_ROOT.resolve() != CONTEXT["output"]
            or CONTROL_DIR.resolve() != CONTEXT["control"]):
        raise RuntimeError("Settings changed after preparation. Rerun sections 2-3.")
    budget.check_context(CONTEXT)
''')

md('''## 4. Inspect sampling before training

Under `budget_informed`, up to 80% of each quota chooses **distinct strict visual
groups uniformly**, then a random frame within each chosen group. Remaining
draws sample uniformly from remaining frames without replacement. Both group
choice and representatives refresh every epoch; there is no frozen 80% core.
The final order is shuffled. Rare strata with quota 1 use random exploration.

The local selection RNG is separate from the detector RNG. Every actual training
epoch writes its exact indices and sequence hash under `sampling/<arm>/`.
Recovery verifies and reuses the same sequence. Below, epochs 1 and 2 are previews;
they perform no training or detector inference. A group count is not an AP score.
''')
code('''check_plan()
PREVIEWS = []
for PREVIEW_EPOCH in (1, 2):
    PREVIEW, CONDITIONS = budget.sampling_preview(CONTEXT, epoch=PREVIEW_EPOCH)
    PREVIEWS.append(PREVIEW)
display(pd.concat(PREVIEWS, ignore_index=True))
display(CONDITIONS.round(3))
display(CONTEXT["quotas"].groupby("source").agg(draws=("quota", "sum"),
    strata=("quota", "size"), recordings=("component_uid", "nunique")))
SAMPLING_FIGURE, AX = plt.subplots(figsize=(9, 4), layout="constrained")
pd.concat(PREVIEWS).query("epoch == 1").pivot(index="source", columns="arm", values="visual_groups").plot.bar(ax=AX, rot=0)
AX.set(title="Epoch-1 preview: distinct strict visual groups", ylabel="Groups represented", xlabel="Source")
plt.show()
''')

md('''## 5. Disposable preflight

Enable `RUN_PREFLIGHT=True`, rerun section 2 and this section once before training.
It checks positive/empty native loss and finite gradients, original initial-state
identity, actual worker/flip/data ordering and a physical batch-4 prediction.
It performs **zero optimiser updates** and leaves experiment checkpoints untouched.
Preflight is identity-bound and does not need repeating after every interruption.
''')
code('''check_plan()
if RUN_PREFLIGHT:
    display(budget.preflight(CONTEXT))
elif (RUN_DIRECTORY / "preflight.json").exists():
    display(budget.read(RUN_DIRECTORY / "preflight.json"))
else:
    print("Enable RUN_PREFLIGHT and rerun this section before training.")
''')

md('''## 6. Train or resume the reduced random control

Enable **only `RUN_RANDOM_TRAINING` first**, then run this cell. Defaults continue
to all 25 epochs. A smaller `TRAIN_TO_EPOCH`, time limit or update limit pauses
the session while leaving the experiment unfinished. Full validation must finish
before an epoch enters history or can select a checkpoint.

**Interrupt/resume:** use the notebook's Interrupt/Stop execution control whenever
needed. `last.pt` holds weights/BatchNorm, optimiser, scheduler, RNG, draw cursor,
loss sums, history and pending validation. Recovery writes every 25 effective
updates and at the end of training each epoch. A hard interrupt replays at most
24 completed updates plus the current update since the latest durable save;
it never saves partially accumulated gradients or half-updated BatchNorm state.
An interrupted save keeps the previous atomic checkpoint, so up to 25 updates
may replay if interrupted during that save. A kernel/process crash
can also resume from that checkpoint after reopening the notebook.

Completed validation shards are retained; an unfinished shard (up to 256 images)
may replay. A pending validation epoch **does not retrain its completed updates**.
The LR scheduler advances only after the full epoch/validation commit.

To resume after a kernel restart: run sections 1-3 with identical settings, keep
preflight off if already passed, then run this cell with training enabled. Do not
change `EXPERIMENT_NAME` or delete artifacts. There is no need to load weights
manually. A run lock prevents both arms training simultaneously in this run.

For a graceful pause, set `SESSION_MINUTES`, `STOP_AFTER_UPDATES`, or create the
printed arm-specific `STOP` file from another terminal/notebook. It is checked
after effective updates and between validation shards. A busy kernel cannot run
another cell to create STOP until its training call ends. Remove a STOP request
by setting `CLEAR_STOP_FILES=True` and rerunning this cell before continuing.
''')
code('''check_plan()
RANDOM_STOP = budget.model_dir(CONTEXT, "budget_random") / "STOP"
print("Graceful STOP file:", RANDOM_STOP)
if CLEAR_STOP_FILES:
    RANDOM_STOP.unlink(missing_ok=True)
if RUN_RANDOM_TRAINING:
    display(budget.train(CONTEXT, "budget_random", to_epoch=TRAIN_TO_EPOCH,
        session_minutes=SESSION_MINUTES, stop_after_updates=STOP_AFTER_UPDATES,
        max_new_validation_shards=MAX_NEW_VALIDATION_SHARDS))
else:
    print("Random training disabled. Enable RUN_RANDOM_TRAINING to train/resume.")
display(budget.status(CONTEXT))
''')

md('''## 7. Train or resume informed selection at the same budget

After the random run, switch `RUN_RANDOM_TRAINING=False` and
`RUN_INFORMED_TRAINING=True`. This arm starts independently from the same
pretrained epoch 0; it never continues the random arm's learned weights.
Interrupt/resume works exactly as in section 6. Keep all scientific settings and
the 25-epoch total unchanged. Compare completed arms, not unequal partial sessions.
''')
code('''check_plan()
INFORMED_STOP = budget.model_dir(CONTEXT, "budget_informed") / "STOP"
print("Graceful STOP file:", INFORMED_STOP)
if CLEAR_STOP_FILES:
    INFORMED_STOP.unlink(missing_ok=True)
if RUN_INFORMED_TRAINING:
    display(budget.train(CONTEXT, "budget_informed", to_epoch=TRAIN_TO_EPOCH,
        session_minutes=SESSION_MINUTES, stop_after_updates=STOP_AFTER_UPDATES,
        max_new_validation_shards=MAX_NEW_VALIDATION_SHARDS))
else:
    print("Informed training disabled. Enable RUN_INFORMED_TRAINING to train/resume.")
display(budget.status(CONTEXT))
''')

md('''## 8. Training progress, validation AP50:95 and measured cost

History contains only committed full-validation epochs. Native training loss is
measured on each arm's selected, augmented batches, so different losses can partly
reflect different sampled data; do not read them as a fixed-sample overfitting test.
No validation-loss curve is invented or recalculated here.

`recorded_work_seconds` totals committed training, validation and selection work.
`active_session_seconds` also includes loading, checkpoint overhead and work
replayed after handled interruptions. An unclosed journal after a process crash
makes that session timing incomplete. Time spent with the notebook closed is not
counted. Historical timings exclude some overhead and may use a different runtime;
the percentage comparison is approximate, not a fresh paired speed benchmark.
Preparation/preflight and the previous CPU inventory are separate one-off costs.
''')
code('''check_plan()
display(budget.status(CONTEXT))
for ARM in budget.ARMS:
    HISTORY = budget.model_dir(CONTEXT, ARM) / "history.csv"
    if HISTORY.exists():
        print(ARM)
        display(pd.read_csv(HISTORY).tail(8).round(4))
display(budget.runtime_table(CONTEXT).round(3))
HISTORY_FIGURE = budget.plot_history(CONTEXT)
plt.show()
''')

md('''## 9. Final comparison and practical safeguards

Enable `RUN_COMPARISON_REPORT` after **both arms finish 25 epochs**. The final
report refuses an incomplete arm. It reuses each selected checkpoint's complete
validation cache and the compatible historical epoch-20 control predictions;
it does not train the full-budget control again.

Primary comparison: source-macro AP50:95 and **ChimpACT AP50:95**. Secondary:
PanAf, AP50/AP75/AR100, fixed-threshold detection counts and empty-frame false
alarms. The practical screen applies the predeclared 0.5 AP-point tolerances.
Passing it alone does not establish statistical equivalence, reliability across
seeds or acceptable false-positive trade-offs. Inspect cost and safeguards.
The new arms are matched to each other; the full-budget reference remains a
single historical run with potentially different execution/overhead.
''')
code('''check_plan()
COMPARISON = budget.comparison(CONTEXT, run=RUN_COMPARISON_REPORT)
if not COMPARISON.empty:
    display(COMPARISON.round(3))
    FINAL_REPORT = RUN_DIRECTORY / "reports/final"
    display(pd.read_csv(FINAL_REPORT / "guardrails.csv").round(4))
    display(pd.read_csv(FINAL_REPORT / "runtime.csv").round(3))
    display(pd.read_csv(FINAL_REPORT / "practical_screen.csv"))
else:
    print("No final comparison yet. Complete both arms, then enable RUN_COMPARISON_REPORT.")
''')

md('''## 10. Interpret the result and export a selected native model

- Random preserves acceptable AP at lower measured cost: a simpler efficient base.
- Informed preserves more AP at the same budget: selection earns its complexity.
- Both lose too much AP: keep the full budget; visual coverage did not establish
  sufficient learning. Do not compensate by silently extending the epoch budget.
- Small gains from one seed remain provisional. Efficiency can be a successful
  outcome even if AP does not increase. Assess targeted occlusion/overlap
  augmentation separately after choosing the training setup.

Optional export writes the selected ordinary native detector state and provenance
for `EXPORT_ARM`. It does not deploy or change any viewer defaults. Detailed
per-recording audits, latency tests and further friend-dataset comparisons can
wait until the experiment identifies a candidate worth examining.
''')
code('''check_plan()
if RUN_EXPORT:
    EXPORTED = budget.export(CONTEXT, EXPORT_ARM, run=True)
    print("Exported:", EXPORTED)
else:
    print("Export disabled. Set RUN_EXPORT=True after the selected arm finishes.")
''')


if __name__ == "__main__":
    if NOTEBOOK.exists() and NOTEBOOK.stat().st_size:
        previous = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        if any("".join(c.get("source", [])).strip() or c.get("outputs") for c in previous.get("cells", [])):
            raise SystemExit("Refusing to overwrite existing notebook work/results")
    notebook = dict(cells=CELLS, metadata=dict(kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.11")), nbformat=4, nbformat_minor=5)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    print("Filled", NOTEBOOK, "with", len(CELLS), "cells")
