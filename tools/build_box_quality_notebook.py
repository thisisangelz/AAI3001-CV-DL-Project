"""Create the separate frozen-MobileNet quality-head experiment notebook."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def md(text):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=text.strip().splitlines(keepends=True)))


def code(text):
    text = text.strip() + "\n"
    ast.parse(text)
    CELLS.append(dict(cell_type="code", metadata={}, source=text.splitlines(keepends=True),
                      execution_count=None, outputs=[]))


md("""# Faster R-CNN MobileNet — a learned box-quality head

Our diagnostics found well-localised individual-chimp boxes receiving lower class
confidence than poorer boxes. Native NMS can then remove the more useful boxes.
Soft-NMS preserved more tight candidates, with modest AP gains on 104 selected frames.

This experiment adds a **small learned quality branch** to the selected 512-resolution
MobileNet detector. The original backbone, FPN, RPN, classifier and box regressor stay
frozen. The new branch predicts a refined box's maximum IoU with a chimp GT box.
At inference it sees only visual features and box geometry; **GT is not an input**.

This is a practical adaptation of [IoU-Net / IoU-guided NMS](https://arxiv.org/abs/1807.11590),
using existing TorchVision RoIAlign and frozen box-head features. It is not a claim
to invent IoU prediction or a reproduction of that paper's complete architecture.
We do not implement Precise RoI Pooling or iterative coordinate refinement.

Original datasets, source checkpoints, splits and comparison reports remain read-only.
This is a detector experiment: track IDs, action labels and interpolated crops are not
used. The dataset is pinned to the same v3 detector pool; v4/CURRENT changes are not followed.
""")

md("""## 1. Setup and explicit run switches

Use the same environment as `detector_model_comparison.ipynb`; no new packages or
downloads are required. Start with every expensive switch off. Enable one phase at
a time. Keep the laptop plugged in for the cache/full-validation phases.
""")
code("""from pathlib import Path
import copy
import importlib
import sys
import pandas as pd
from IPython.display import display

PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / "notebooks/video_pipeline/box_quality_head.py").is_file())
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import box_quality_head as quality
from video_pipeline import box_quality_evaluation as quality_eval
quality = importlib.reload(quality)
quality_eval = importlib.reload(quality_eval)

SUITE_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
ANALYSIS_ROOT = SUITE_ROOT / "compatible_analysis_v1/78fe7681766b"
QUALITY_ROOT = PROJECT_ROOT / "notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1"
REVIEW_STAGE_DIRECTORY = ANALYSIS_ROOT / "mobilenet_stage_diagnostic_v1/00ac7ea0df42c0d8"
IMAGE_ROOT_OVERRIDE = None  # Only for relocated, identical frozen JPEGs.
DEVICE = "cuda"            # Explicitly choose "cpu" if required; extraction is slower.

RUN_FEATURE_CACHE = False
RUN_QUALITY_TRAIN = False
RUN_REVIEW_EVALUATION = False
RUN_FULL_VALIDATION = False
RUN_QUALITY_LATENCY = False
RUN_EXPORT_BUNDLE = False

CACHE_CONFIG = copy.deepcopy(quality.CACHE_DEFAULTS)
HEAD_CONFIG = copy.deepcopy(quality.HEAD_DEFAULTS)
# Defaults: 2,048 train frames/source; 128 monitor frames/source;
# up to 128 training RoIs/frame; 32-frame cache shards.
# Head: hidden=256, batch=2048, AdamW lr=0.001, max_epochs=20, patience=4.
STOP_AFTER_QUALITY_EPOCH = None  # Optional total committed epochs; None resumes to normal stopping.
QUALITY_SESSION_MINUTES = None  # Optional session budget, checked between complete epochs.

display(bench.environment(QUALITY_ROOT, seed=HEAD_CONFIG["seed"]))
""")

md("""## 2. Pin the baseline and select separate train/monitor/review pools

The selected MobileNet continuation's best weights are audited through the original
comparison loader. Frames and labels come from its immutable exported manifest.
No model is loaded by this planning cell.

Training uses 2,048 distinct frames per source, distributed across recording groups
and their videos. This is an explicit, practical head-training subset of the frozen
training pool. The frozen detector itself was trained using the original recipe.
The monitor uses 128 validation frames per source and separate recording components.
The five manually reviewed clips form an additional diagnostic pool, not training data.

Training candidates are sampled without replacement across four IoU ranges to avoid
only learning from the easiest or most numerous low-quality boxes. Validation and
review retain ALL eligible candidates; their GT never chooses which features to retain.
""")
code("""QUALITY_CONTEXT = quality.prepare(
    PROJECT_ROOT, SUITE_ROOT, ANALYSIS_ROOT, QUALITY_ROOT,
    device=DEVICE, cache_config=CACHE_CONFIG, head_config=HEAD_CONFIG,
    review_stage=REVIEW_STAGE_DIRECTORY, image_root_override=IMAGE_ROOT_OVERRIDE)

print("Frozen baseline:", QUALITY_CONTEXT["source"])
print("Baseline selected epoch:", QUALITY_CONTEXT["audit"]["best_epoch"])
print("Baseline SHA256:", QUALITY_CONTEXT["audit"]["best_sha256"])
print("Head run:", QUALITY_CONTEXT["run_dir"])
print("Base resolution:", QUALITY_CONTEXT["config"]["resolution"])
display(pd.DataFrame([{
    "pool": name, "source": source, "frames": len(rows),
    "videos": rows.video_id.nunique(), "recording_components": rows.component_uid.nunique()
} for name, pool in QUALITY_CONTEXT["pools"].items()
  for source, rows in pool["rows"].groupby("source_id")]))
display(quality.cache_status(QUALITY_CONTEXT))
print("Train features have an upper bound of about 2.2 GB at these defaults;")
print("actual size depends on how many eligible candidates exist. Monitor/review add storage.")

def check_quality_plan():
    if (QUALITY_CONTEXT["head_config"] != HEAD_CONFIG or
        QUALITY_CONTEXT["cache_config"] != CACHE_CONFIG or
        QUALITY_CONTEXT["device"] != DEVICE or
        QUALITY_CONTEXT["root"] != QUALITY_ROOT.resolve() or
        QUALITY_CONTEXT["suite"] != SUITE_ROOT.resolve() or
        QUALITY_CONTEXT["analysis"] != ANALYSIS_ROOT.resolve()):
        raise RuntimeError("Settings changed after planning. Rerun section 2 before this phase.")
""")

md("""## 3. What changes in the architecture and scoring?

```text
RGB image -> frozen MobileNet/FPN -> frozen proposals/classifier/regressor
                                             |
                                      refined candidate boxes
                                             |
FPN features -> RoIAlign at REFINED boxes -> frozen existing box-head -> 1024 features
                                                                        |
                              six normalized box coordinates/sizes -----+
                                                                        |
                                          trainable LayerNorm + MLP -> predicted quality
                                                                        |
                       original class confidence + predicted quality -> suppression
```

The quality branch has **266,241 trainable parameters** at hidden=256. Its labels
are continuous IoU values, including zero for boxes with no overlap and frames
with no annotated chimps. Smooth-L1 regression learns those values. The base model
never receives gradients, and its BatchNorm/statistics stay in evaluation mode.

We compare four fixed methods using the same candidate boxes and detection limits:

| Method | Geometry selection | Final confidence |
|---|---|---|
| Native hard NMS | Original class confidence | Original confidence |
| Linear Soft-NMS | Updated class confidence | Decayed confidence |
| `quality_keep_score` | Predicted quality | Selected box's original confidence |
| `quality_cluster_score` | Predicted quality | Maximum original class score among the selected box and boxes it suppresses |

The second quality variant follows IoU-Net's confidence-clustering idea and is the
predeclared main method. It tests whether a tighter box can retain the evidence
that an object exists in its overlapping group. Groups can contain nearby animals;
this is a hypothesis to evaluate, not a guarantee of improvement. Scores are not
calibrated probabilities. We do not blindly multiply old confidence by quality.
Coordinate refinement, missing proposals and newly labelled animals are outside
this experiment. The inherited native score floor still limits the candidate pool.
""")

md("""## 4. Extract frozen features once; resume at shard boundaries

Set `RUN_FEATURE_CACHE=True` and run this cell. Each 32-image shard is committed
atomically, with its frame schedule and checksum. Closing/interruption only loses
the unfinished shard. Rerunning skips completed shards. Source JPEGs are checked
against the original image ledger before extraction.

Features are float32 and streamed from disk during training. The frozen detector
is not loaded during head training. Cache files are kept below QUALITY_ROOT,
outside all original dataset folders. No validation/test labels become training
features, targets, normalization statistics or training samples.
""")
code("""check_quality_plan()
if RUN_FEATURE_CACHE:
    QUALITY_CACHE_INVENTORY = quality.extract_caches(QUALITY_CONTEXT, ("train", "monitor"))
    display(QUALITY_CACHE_INVENTORY.groupby("pool").sum(numeric_only=True))
else:
    print("Feature extraction disabled. Enable RUN_FEATURE_CACHE for the first run.")
display(quality.cache_status(QUALITY_CONTEXT))
""")

md("""## 5. Train only the small quality head

After both train and monitor caches are complete, set `RUN_FEATURE_CACHE=False`
and `RUN_QUALITY_TRAIN=True`, then run the next cell. The optimizer receives only
quality-head parameters. Training gives each cached frame equal total loss weight.
Source counts are balanced. No augmentation, backbone changes or detector-loss
changes are introduced in this initial experiment.

Each epoch is selected/evaluated on the separate validation monitor. The primary
criterion is **equal-source mAP50:95 of `quality_cluster_score`**, not training loss.
AP75, IoU-prediction MAE and correlation are also recorded. Selection is validation
development, not an untouched final test. Early stopping uses patience=4.
An initial untrained-head monitor result is saved as an extra control; improvements
should be assessed against arbitrary untrained reranking as well as native NMS.

`checkpoints/epoch_XXXX.pt` files are immutable commits containing the head,
optimizer, history, selected best epoch and run identity. Rerunning resumes after
the latest committed epoch; interruption mid-epoch replays that epoch. A limit
of 2 commits at most two total epochs; change it back to None to continue.
Changing a head recipe creates another run while reusing compatible features.
""")
code("""check_quality_plan()
if RUN_QUALITY_TRAIN:
    QUALITY_HISTORY = quality.fit(
        QUALITY_CONTEXT, stop_after_epoch=STOP_AFTER_QUALITY_EPOCH,
        session_minutes=QUALITY_SESSION_MINUTES)
else:
    QUALITY_HISTORY = quality.history(QUALITY_CONTEXT)
    print("Head training disabled; reading saved history.")
display(QUALITY_HISTORY)
_initial_control = QUALITY_CONTEXT["run_dir"] / "initial_monitor.json"
if _initial_control.is_file():
    import json
    print("Untrained-head control on the same monitor:")
    display(pd.DataFrame([json.loads(_initial_control.read_text())]))
if not QUALITY_HISTORY.empty:
    print("Selected head checkpoint:", quality.best_checkpoint(QUALITY_CONTEXT))
""")
code("""if not QUALITY_HISTORY.empty:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].plot(QUALITY_HISTORY.epoch, QUALITY_HISTORY.train_loss, label="Train Smooth-L1")
    axes[0].plot(QUALITY_HISTORY.epoch, QUALITY_HISTORY.source_macro_MAE, label="Monitor IoU MAE")
    axes[0].set(xlabel="Committed epoch", ylabel="Loss / error")
    axes[0].legend()
    axes[1].plot(QUALITY_HISTORY.epoch, QUALITY_HISTORY.source_macro_AP50_95, label="Monitor mAP")
    axes[1].plot(QUALITY_HISTORY.epoch, QUALITY_HISTORY.source_macro_AP75, label="Monitor AP75")
    axes[1].set(xlabel="Committed epoch", ylabel="AP (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(QUALITY_CONTEXT["run_dir"] / "training_curves.png", dpi=150)
    display(fig)
    plt.close(fig)
""")

md("""## 6. Revisit the exact 104 diagnostic frames with the selected head

Set `RUN_QUALITY_TRAIN=False` and `RUN_REVIEW_EVALUATION=True`. This creates a
small review feature cache if missing, predicts quality, and compares all four
methods. Native predictions are recomputed alongside the new branch using the
same frozen weights/preprocessing; native-output parity is checked on every image.

The head has never trained on these frames. They still belong to validation and
were deliberately selected after inspecting baseline failures, so the result is
a diagnostic case study. Use the full-validation section before adopting a method.
""")
code("""check_quality_plan()
QUALITY_REVIEW = None
try:
    QUALITY_REVIEW = quality_eval.evaluate_pool(
        QUALITY_CONTEXT, "review", run=RUN_REVIEW_EVALUATION)
except FileNotFoundError as exc:
    print(exc)
if QUALITY_REVIEW is not None:
    print("Saved review:", QUALITY_REVIEW["directory"])
    display(QUALITY_REVIEW["comparison"].round(2))
    display(QUALITY_REVIEW["operating_points"].round(4))
    print("Quality prediction diagnostics:", QUALITY_REVIEW["quality_diagnostic"])
""")

md("""## 7. Evaluate the complete frozen validation set

Enable `RUN_FULL_VALIDATION=True` once the head experiment is ready. This streams
**all 22,044 frozen validation images**, rather than only reviewed clips or the
monitor. It saves resumable 32-frame prediction shards. It does not store another
large frozen-feature cache. Native NMS, linear Soft-NMS and both quality variants
are evaluated from identical candidates. Test/holdout remain excluded.

The operating-point table uses a common threshold grid and a budget derived from
native NMS's actual equal-source FP/frame at confidence 0.90 on this evaluated
pool. This is a **comparison setting**, not a project requirement. Each method
chooses its own cutoff meeting that budget. The grid estimate and per-source counts
are saved. The endpoint above 1 denotes no detections and guarantees a feasible
zero-FP option. Assess source-specific weaknesses as well as the macro average.

This phase is longer than cached head training/review. Interrupted runs resume
missing prediction shards. No full-validation scores are published until every
required frame is present. Reopening a complete report does not run inference.
""")
code("""check_quality_plan()
QUALITY_FULL_VAL = None
try:
    QUALITY_FULL_VAL = quality_eval.evaluate_full_validation(
        QUALITY_CONTEXT, run=RUN_FULL_VALIDATION)
except FileNotFoundError as exc:
    print(exc)
if QUALITY_FULL_VAL is not None:
    print("Saved full validation:", QUALITY_FULL_VAL["directory"])
    display(QUALITY_FULL_VAL["comparison"].round(2))
    display(QUALITY_FULL_VAL["operating_points"].round(4))
""")

md("""## 8. Check actual added inference cost on this machine

Set `RUN_FULL_VALIDATION=False` and `RUN_QUALITY_LATENCY=True`. The benchmark
alternates native and quality-cluster inference on the same held-out RGB images,
with warm-up and three repetitions. It includes resize, tensor conversion, transfer,
forward pass, quality extraction/prediction, suppression and returned boxes. JPEG
decode, tracking and behaviour classification are excluded. GT is not supplied.

This prototype retains the native forward/postprocessing to obtain frozen feature
hooks, then applies the new selection. Timing includes that overhead. Report it
as measured prototype latency, not an optimized deployment or cross-machine comparison.
""")
code("""check_quality_plan()
if RUN_QUALITY_LATENCY:
    QUALITY_LATENCY = quality_eval.benchmark(QUALITY_CONTEXT, images_per_source=8, repetitions=3)
    display(QUALITY_LATENCY.round(3))
else:
    print("Optional same-machine latency benchmark disabled.")
""")

md("""## 9. Export a portable combined checkpoint

Only after inspecting the results, enable `RUN_EXPORT_BUNDLE=True`. The new bundle
contains frozen detector weights, selected quality-head weights and preprocessing/
scoring metadata. It does not overwrite the original detector. Inference requires
the custom quality-head loader; this is not a stock TorchVision-only checkpoint.
""")
code("""check_quality_plan()
if RUN_EXPORT_BUNDLE:
    QUALITY_BUNDLE = quality_eval.export_bundle(QUALITY_CONTEXT)
    print("Portable weights:", QUALITY_BUNDLE)
    # Later: detector = quality_eval.load_bundle(QUALITY_BUNDLE, device=DEVICE)
    # result = detector.predict_rgb(rgb_uint8_image, confidence=0.5)
else:
    print("Combined-weight export disabled.")
""")

md("""## 10. Read the results, preserve controls and reopen safely

- Compare mAP/AP75, per-source recall at the matched FP budget and actual latency.
  Good quality-regression loss/correlation alone does not establish detector improvement.
- `quality_keep_score` versus native tests geometry selection. Comparing it with
  `quality_cluster_score` tests the added confidence-clustering rule with the same head.
  Linear Soft-NMS remains the fixed inference-only control.
- Native GT ambiguity/incompleteness affects the IoU targets and reported errors.
  This notebook does not repair annotations or certify full-scene coverage.
- The frozen backbone can limit the quality features; a failed branch is still an
  informative controlled experiment. Do not claim novelty for IoU-Net's method or
  assume the branch must outperform the baseline.
- Keep seeds, pool/frame IDs, head recipes, source checkpoint hashes and cache
  identities in the report. Training epoch times describe head-only training, not
  a fresh end-to-end detector run. Add extraction cost when reporting total effort.
- Retain test/external reviewed footage for final reporting after development choices.

On reopening, leave all switches False and run setup/planning. Existing features,
immutable head checkpoints, history/curves, predictions, metrics and bundles remain
on disk. Turn on only the phase to resume. Feature caches are needed to continue
head training, but a combined export does not need them for inference.

Changing data/feature construction creates a new cache; changing head settings
creates a new head run while preserving compatible caches. Same-environment seeds
and epoch-boundary schedules are fixed; bitwise GPU equivalence across different
hardware/library versions is not promised.
""")


def main():
    path = ROOT / "notebooks/detector_box_quality_head.ipynb"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert previous.get("metadata", {}).get("quality_notebook_generator") == 1
        assert all(not c.get("outputs") and c.get("execution_count") is None for c in previous["cells"]), \
            "Preserve the executed notebook; edit its cells instead of regenerating it"
    for i, cell in enumerate(CELLS):
        cell["id"] = f"quality-head-{i:02d}"
    notebook = dict(nbformat=4, nbformat_minor=5, cells=CELLS, metadata=dict(
        quality_notebook_generator=1, kernelspec=dict(display_name="Python (cvdl)", language="python", name="python3"),
        language_info=dict(name="python", version="3.12")))
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Created", path)
    comparison = ROOT / "notebooks/detector_model_comparison.ipynb"
    old = json.loads(comparison.read_text(encoding="utf-8"))
    tag = "box-quality-head-pointer-v1"
    cells = [c for c in old["cells"] if tag not in c.get("metadata", {}).get("tags", [])]
    insert_at = next(i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("## 13."))
    pointer = dict(id="box-quality-head-pointer", cell_type="markdown", metadata={"tags": [tag]}, source=[
        "## 12E. Continue with the learned box-quality head\n",
        "\n",
        "Open [detector_box_quality_head.ipynb](detector_box_quality_head.ipynb). It keeps this\n",
        "comparison fixed and adds a separately identified, frozen-MobileNet quality branch.\n",
        "The new notebook provides resumable feature extraction/head-only training, the same\n",
        "104-frame review, optional full validation, latency checks and combined-weight export.\n",
        "Start with its setup/planning cells; enable one run phase at a time.\n"])
    old["cells"] = cells[:insert_at] + [pointer] + cells[insert_at:]
    comparison.write_text(json.dumps(old, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Added a section 12E link; existing comparison cells/outputs preserved.")


if __name__ == "__main__":
    main()
