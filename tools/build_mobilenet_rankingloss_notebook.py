"""Author the standalone full-policy ranking-loss experiment notebook."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CELLS=[]


def md(text):
    CELLS.append(dict(cell_type="markdown",metadata={},source=(text.strip()+"\n").splitlines(keepends=True)))


def code(text):
    text=text.strip()+"\n";ast.parse(text)
    CELLS.append(dict(cell_type="code",metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[]))


md("""# MobileNet experiment: promotion-only box-quality ranking loss

**Question:** Can a targeted training penalty improve held-out **AP50:95** by
promoting accurately localised chimp boxes above looser NMS competitors?

This is a **full-policy experiment**, starting at chimp epoch 0 from the original
COCO-pretrained weights and seeded two-class head. The trained epoch-20 control
is a read-only historical comparison, **never the training initialisation**.

Keep the frozen original train/validation pool, original source-balanced frame
sampler, native classification/RPN/box losses, flip augmentation, FP32, 512-square
inputs, physical batch 2, effective batch 16, SGD and original LR schedule.
Add only the promotion-only ranking term described below. It adds no inference
head, parameters or postprocessing change.

**Full validation on all 22,044 frames runs after every epoch.** Strict-best
equal-source AP50:95 selects the checkpoint. The original 30-epoch maximum,
five-epoch initial period, patience 5 and min_delta .001 (AP units 0-1) apply.
There is no pilot monitor or three-epoch validation shortcut in this notebook.

Only original ChimpACT/PanAf train/validation data is admitted. ChimpBehave and
test/holdout data stay outside training and model selection. Outputs are isolated
under `notebooks/work/mobilenet_experiment_rankingloss_artifacts/`.
**Training and expensive optional phases are disabled by default.**
""")

md("""## 1. Setup

Use the existing **cvdl** kernel. No installation, pretrained download or live
variables from another notebook are required. This helper is separate from the
earlier experiments, so their code fingerprints and checkpoints remain intact.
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
    if (p / "notebooks/video_pipeline/mobilenet_ranking_experiment.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import mobilenet_ranking_experiment as ranking
ranking = importlib.reload(ranking)
""")

md("""## 2. Full experiment settings and switches

`TRAIN_TO_EPOCH=30` means run the original stopping policy, not force 30 epochs:
it may finish earlier through the original patience rule. A smaller session
target is a partial session, not a different selection protocol or final result.

Runtime options are separate from the scientific recipe. The default uses a
profile measured on this computer with matching helper/environment fingerprints.
To benchmark on a different computer, set `USE_VERIFIED_RUNTIME=False` to use
portable workers 0 / validation batch 4, run sections 1-3 and the optional runtime
benchmark in section 5, then set it True and rerun sections 2-3 **before training**.
Changing runtime or loss settings creates a different run; it does not silently
change or resume an incompatible run. Physical training batch and FP32 stay fixed.
""")
code("""EXPERIMENT_NAME = "ranking_seed42_v1"
SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
CONTROL_DIR = SUITE_ROOT / "continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work/mobilenet_experiment_rankingloss_artifacts" / EXPERIMENT_NAME
DEVICE = "cuda"
TRAIN_TO_EPOCH = 30

RANKING = copy.deepcopy(ranking.LOSS_DEFAULTS)
# Fixed recorded defaults; do not change settings halfway through a run.
# 2 native-only epochs, then half/full ranking weight in epochs 3/4.

USE_VERIFIED_RUNTIME = True
EXECUTION = (ranking.verified_runtime(OUTPUT_ROOT, device=DEVICE)
    if USE_VERIFIED_RUNTIME else copy.deepcopy(ranking.RUNTIME))
EXECUTION.update(checkpoint_updates=100, prediction_shard_frames=256, log_every_updates=25)

RUN_PREFLIGHT = False
INCLUDE_TRAINED_CONTROL_PROBE = False  # Optional training-frame diagnostic only, never initialisation.
RUN_RUNTIME_BENCHMARK = False
RUN_TRAINING = False
RUN_COMPARISON_REPORT = False
RUN_GENERALISATION_CHECK = False
OPEN_VIDEO_VIEWER = False
RUN_EXPORT = False

SESSION_MINUTES = None
MAX_NEW_VALIDATION_SHARDS = None
VIEW_VIDEO_ID = None

display(ranking.bench.environment(OUTPUT_ROOT, seed=42))
display(pd.DataFrame([RANKING]))
display(pd.DataFrame([EXECUTION]))
print("Full validation every epoch; original selection/stopping; target:", TRAIN_TO_EPOCH)
""")

md("""## 3. Freeze the dataset, initial weights and experiment identity

This checks the original selected control, released pretrained weight hash,
package/code compatibility, recording-disjoint development splits and existing
JPEG ledger. It reconstructs the same original pretrained epoch-0 tensor state
and asserts its canonical hash. It does not load the trained control into training.

Cached image verification checks each JPEG on first use and again after file
stamp changes. Loaders use persistent workers when the selected profile has
workers > 0. An existing compatible run resumes its complete saved state.
""")
code("""CONTEXT = ranking.prepare(PROJECT_ROOT, SUITE_ROOT, CONTROL_DIR, OUTPUT_ROOT,
    ranking=RANKING, runtime=EXECUTION, device=DEVICE)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("Run directory:", RUN_DIRECTORY)
display(ranking.read(RUN_DIRECTORY / "initialisation/epoch_0000.json"))
display(ranking.status(CONTEXT))
display(pd.DataFrame([dict(split=split, source=source, frames=len(group),
    recording_components=group.component_uid.nunique(), chimp_boxes=int(group.num_chimps.sum()))
    for split in ["train", "val"] for source, group in CONTEXT[split].groupby("source_id")]))

if USE_VERIFIED_RUNTIME:
    benchmark_pointer = ranking.read(OUTPUT_ROOT / "runtime_benchmarks/LATEST.json")
    benchmark_directory = Path(benchmark_pointer["directory"])
    ranking.atomic_json(dict(benchmark_directory=str(benchmark_directory), selected_runtime=EXECUTION,
        benchmark_identity=ranking.read(benchmark_directory / "identity.json")),
        RUN_DIRECTORY / "runtime_profile_provenance.json")
    display(pd.read_csv(benchmark_directory / "results.csv").round(4))

def check_plan():
    if (RANKING != CONTEXT["ranking"] or EXECUTION != CONTEXT["runtime"]
            or DEVICE != CONTEXT["device"] or CONTROL_DIR.resolve() != CONTEXT["control"]
            or OUTPUT_ROOT.resolve() != CONTEXT["output"]):
        raise RuntimeError("Settings changed after planning. Rerun sections 2-3.")
    ranking.check_context(CONTEXT)
""")

md("""## 4. What the additional loss does

For each training image, consider **native foreground samples originating from
RPN proposals**, not GT-appended samples. Native GT-appended samples still take
part in ordinary classification and box losses.

Decode/detach their refined boxes, clip to the image, and measure IoU against
their original assigned GT. Exclude boxes whose refined best GT is another
animal. For each GT choose its best eligible tighter box, then the highest-score
looser competitor satisfying all gates:

- Same image and originally assigned GT; both refined IoUs >= .50.
- Better IoU >= .75 and quality gap >= .10.
- Mutual box IoU exceeds the **native final NMS threshold**.
- At most one pair per GT, including at strict IoUs above .75.

Let `s = chimp_logit - background_logit`. The pair penalty is
`relu(margin + stopgrad(s_loose) - s_tight)`, with margin .2 logit units.
It directly promotes the tighter score without directly demoting the looser
foreground box. Quality, geometry and pair selection are detached. Loss is
averaged over eligible GTs within each image, then over **all** images (pair-free
images contribute zero). The total is **native losses + scheduled_weight * rank**.

Shared features still receive gradients, so other performance can change. The
conservative gates/weight are not a guarantee of no trade-offs. Warmup/ramp belong
to the loss intervention; the original optimiser/LR schedule is unchanged.

No proposal traces, IoU histograms or per-video statistics run inside training.
Only the scalar losses and pair counts needed to establish that the term is
active are accumulated on GPU and transferred periodically/at commits.
""")
code("""check_plan()
schedule = pd.DataFrame([dict(epoch=e, ranking_weight=ranking.loss_weight(RANKING, e)) for e in range(1, 9)])
display(schedule)
print("At a ranking weight of zero, the model must match native losses and gradients.")
print("Losses from the original run are native totals; compare them with train_native_loss, not train_total_loss.")
""")

md("""## 5. Disposable preflight and optional speed benchmark

Enable `RUN_PREFLIGHT` once before a long run. It verifies real positive/empty
image forward/backward, zero-weight native loss/gradient parity, exact sampler
parity, and a synthetic promotion-only gradient route. Training-frame probes
report natural pair coverage and the configured auxiliary/native gradient ratio.
No optimizer step or experiment checkpoint is written.

`INCLUDE_TRAINED_CONTROL_PROBE=True` optionally probes a **temporary** copy of the
trained control on original training frames. It is useful for checking pairs at
a learned detector, but never changes the fresh experiment's initialisation.
Its gradient ratio is a heuristic, not a guarantee at future epochs. Epoch-0 pair
scarcity alone does not establish that the term will remain inactive.

The optional runtime benchmark uses disposable original-init models, preserves
the live run and checks actual batch-4 versus batch-8 validation outputs. Its
short timing estimates include limitations from startup/caching/thermal state.
The chosen profile applies only after rerunning sections 2-3; never mid-run.
""")
code("""check_plan()
if RUN_PREFLIGHT:
    display(ranking.preflight(CONTEXT, include_trained_control_probe=INCLUDE_TRAINED_CONTROL_PROBE))
elif (RUN_DIRECTORY / "preflight.json").is_file():
    display(ranking.read(RUN_DIRECTORY / "preflight.json"))
else:
    print("Enable RUN_PREFLIGHT and rerun this section before training.")
coverage_path = RUN_DIRECTORY / "preflight_pair_coverage.csv"
if coverage_path.is_file():
    coverage = pd.read_csv(coverage_path)
    display(coverage.round(5))
    if coverage.eligible_pairs.sum() == 0:
        print("No pairs in this probe. Check the optional trained-control probe and epoch counts before interpreting any ranking effect.")
if RUN_RUNTIME_BENCHMARK:
    display(ranking.benchmark(CONTEXT).round(4))
    print("To adopt the verified profile, rerun sections 2-3 before training.")
""")

md("""## 6. Train or resume the full experiment

Enable `RUN_TRAINING` after preflight. Only the ranking model trains. It starts
from original pretrained epoch 0, or resumes its own `last.pt` with weights,
BatchNorm buffers, optimiser, scheduler, RNG, draw cursor, loss sums and timing.
Recovery commits occur every 100 complete effective-batch updates by default.

Every epoch runs **full validation**, followed by the original strict-best
selection and distinct min-delta patience update. Early stopping may finish
before 30. End-of-training for an epoch is durably committed before validation;
partial prediction shards resume without repeating the trained epoch.

Create `models/ranking/STOP` for a graceful stop after the next complete update;
remove it to resume. Session and validation-shard limits are optional recovery
controls. Run only one active kernel for this output directory.
""")
code("""check_plan()
if RUN_TRAINING:
    TRAIN_STATUS = ranking.train(CONTEXT, to_epoch=TRAIN_TO_EPOCH,
        session_minutes=SESSION_MINUTES, max_new_validation_shards=MAX_NEW_VALIDATION_SHARDS)
    display(TRAIN_STATUS)
    if not TRAIN_STATUS["finished"]:
        print("Partial session. Resume with identical settings; a partial run is not a final full-policy result.")
else:
    print("Training disabled. Enable RUN_TRAINING after the preflight passes.")
display(ranking.status(CONTEXT))
""")

md("""## 7. Learning curves, loss components, pair activity and timing

Primary validation curves are full-source and equal-source **AP50:95**. The
historical control curve is context from the original run. No validation-loss
curve is fabricated. Native and native-plus-ranking training loss are separate.

Eligible/violating pair counts are **occurrences during sampled training**, not
unique animals or validation failure counts. Warmup deliberately records zero
ranking work. If counts remain zero after warmup, the ranking term is inactive;
do not describe the run as evidence that an active ranking objective failed.
""")
code("""check_plan()
history_figure = ranking.plot_history(CONTEXT)
display(history_figure); plt.close(history_figure)
history_path = RUN_DIRECTORY / "models/ranking/history.csv"
if history_path.is_file() and history_path.stat().st_size > 2:
    HISTORY = pd.read_csv(history_path)
    display(HISTORY.tail(10).round(5))
    print("Logged training hours:", round(HISTORY.train_seconds.sum()/3600, 2),
          "| full-validation hours:", round(HISTORY.val_seconds.sum()/3600, 2))
    print("Current status:", ranking.status(CONTEXT))
else:
    print("No committed full-validation epochs yet.")
""")

md("""## 8. Selected full-experiment checkpoint versus the original control

Enable `RUN_COMPARISON_REPORT` after training finishes by the original stopping
policy. This reuses full-validation caches for the selected ranking checkpoint
and original selected epoch-20 control. **There is no control retraining**.
Both use native inference/hard NMS. Soft-NMS is a separate later evaluation,
not a simultaneous change in this loss experiment.

Read equal-source AP50:95 and both source rows first. Positive deltas favour
ranking; units are percentage points. AP50, AP75 and AR100 help identify trade-
offs. AP50:75 may appear as a secondary cached statistic, not the primary metric.

This is a single-seed historical-control comparison under the same original
training/selection recipe. Runtime/GPU and floating-point execution can differ;
it is not an exact new paired control run or a statistical significance test.
""")
code("""check_plan()
COMPARISON = ranking.report(CONTEXT, run=RUN_COMPARISON_REPORT)
if COMPARISON.empty:
    print("No final report yet. Finish training and enable RUN_COMPARISON_REPORT.")
else:
    columns = ["method", "selected_epoch", "source", "frames", "AP50_95", "AP50", "AP75", "AR100",
               "delta_vs_control_AP50_95", "delta_vs_control_AP50", "delta_vs_control_AP75"]
    display(COMPARISON[columns].round(3))
""")

md("""## 9. Optional post-training generalisation check

Enable this only after a promising completed run. It compares both selected
models on identical recording-balanced 512 frames/source/split. Full validation
predictions are reused; training-subset inference is cached separately. No
training losses or model updates are computed here.

The reported gap is training minus validation **mean recording-component
AP50:95**; it differs from pooled/full-val AP. Bootstrap intervals describe each
gap, not the difference between models. ChimpACT has only three validation
components. A smaller gap caused solely by worse training performance is not
success; higher held-out AP with acceptable source trade-offs is the main goal.
""")
code("""check_plan()
GAP_COMPARISON = ranking.generalisation_check(CONTEXT, run=RUN_GENERALISATION_CHECK)
if GAP_COMPARISON.empty:
    print("Optional post-training gap check disabled or not generated yet.")
else:
    display(GAP_COMPARISON.round(3))
""")

md("""## 10. Optional cached video comparison

This opens the familiar native viewer using already saved final validation
predictions. It performs no proposal trace or latency audit. The display cutoff
does not select model weights or rewrite AP. Keep the viewer closed while timing
training. Detailed stage/per-video diagnostics can follow if the final result
justifies them; they are intentionally absent from the training loop.
""")
code("""if "ranking_viewer" in globals():
    ranking_viewer.close()
if OPEN_VIDEO_VIEWER:
    check_plan()
    ranking_viewer = ranking.viewer(CONTEXT, video_id=VIEW_VIDEO_ID)
    display(ranking_viewer.ui)
else:
    print("Viewer disabled.")
""")

md("""## 11. Optional export of the selected native detector

After a completed experiment, export an isolated bundle for later deployment.
It contains ordinary Faster R-CNN weights and preprocessing metadata. Ranking
is training-only; inference needs neither GT annotations nor a ranking module.
No deployment, cloud resource or latency run is started here.
""")
code("""check_plan()
EXPORTED_BUNDLE = ranking.export(CONTEXT, run=RUN_EXPORT)
if EXPORTED_BUNDLE is not None:
    print("Exported:", EXPORTED_BUNDLE)
else:
    print("Export disabled.")
""")

md("""## 12. Run order and interpretation

1. Use cvdl. Run sections 1-4 and check **original pretrained epoch 0**, the
   frozen counts, loss schedule and verified runtime profile.
2. Enable `RUN_PREFLIGHT`, rerun section 2 (settings unchanged otherwise), then
   section 5. Check native parity, pair activity and gradient ratios. Optional
   trained-control probing is diagnostic only; the experiment remains fresh.
3. Set `RUN_PREFLIGHT=False`, `RUN_TRAINING=True`, keep `TRAIN_TO_EPOCH=30`, rerun
   section 2 and run section 6. Recovery uses the same run identity. Full
   validation runs every epoch, with the original checkpoint/stopping policy.
4. Inspect section 7. A partial session is resumable; do not publish it as the
   completed full-policy comparison.
5. After completion enable `RUN_COMPARISON_REPORT`, rerun section 2 and section 8.
   Optional gap/viewer/export phases follow. Leave all expensive switches off
   when reopening saved results. Keep external friend-labelled data for the
   final frozen-model assessment.

**Success:** improved original-validation AP50:95, acceptable per-source/AP50/
recall and false-positive trade-offs, and useful ranking activity. A lower total
loss alone does not establish improvement. The auxiliary gradient is bounded by
its configured weight/normalisation, not guaranteed to leave other tasks unchanged.

The method is a task-specific adaptation of established quality-ranking ideas,
not a claim to invent ranking losses. Original control, earlier experiments,
datasets and cached annotation files are read-only. Training helpers/data/runtime
are fingerprinted. Editing them creates a separate run rather than silently
resuming incompatible checkpoints.
""")


def main():
    path=ROOT/"notebooks/mobilenet_experiment_rankingloss.ipynb"
    if path.exists() and path.stat().st_size:
        previous=json.loads(path.read_text(encoding="utf-8"))
        if any(c.get("outputs") for c in previous.get("cells",[])):
            raise RuntimeError("Notebook has results; edit it explicitly rather than rebuilding.")
    for i,cell in enumerate(CELLS):cell["id"]=f"mobilenet-ranking-{i:02d}"
    notebook=dict(cells=CELLS,metadata=dict(kernelspec=dict(display_name="Python (cvdl)",language="python",name="python3"),
        language_info=dict(name="python",version="3.10")),nbformat=4,nbformat_minor=5)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print("Built",path.name,"with",len(CELLS),"cells; all code syntax checked.")


if __name__=="__main__":main()
