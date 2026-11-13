"""Append the next experiment without rewriting any existing notebook cell/output."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb"
AUDIT = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/context_crop_authoring"


def cell(kind, source, identity):
    result = dict(cell_type=kind, id=identity, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
    return result


CELLS = [
    cell("markdown", """## 15. Next training experiment: targeted crop and context augmentation

**Run only this new section, in order, using the `cvdl` kernel.** Earlier training and evaluation cells do not need to run again. The experiment has its own folder: `merged512_v3_contextcrop20_v1`.

The question is whether a modest number of closer, varied-context training views improves small-chimp and overlapping-chimp detection on unseen recording groups. It may reduce dependence on familiar backgrounds. This is a hypothesis to test; augmentation does not guarantee less overfitting or recover visual evidence hidden by severe occlusion.

We will **keep the model trainable**. The longer, repeated freezing benchmark showed only a small saving, so freezing is not part of this experiment. Start afresh from the **same generic RF-DETR Small weights** as the baseline, rather than continuing the baseline's epoch-12 checkpoint. Recovery from this experiment's own saved checkpoint is automatic.

| Setting | This experiment |
|---|---|
| Data | Exact frozen v3 training pool and validation frames; recording groups preserved |
| Input / batches | 512; training batch 4 × accumulation 4 = effective 16; validation batch 8 |
| Sampling | Same seed 42, source-balanced replacement sampler; 15,264 draws per epoch; coverage tracked |
| Maximum epochs | **30 total, including resumed epochs** |
| Early stopping | Eligible from epoch **6**; patience 5; meaningful improvement 0.001 AP |
| Selection | Best EMA checkpoint by the existing equal-source mean validation AP50–95 |
| Optimization | Same learning rates, scheduler, weight decay and EMA as the 512 baseline |
| Change | Attempt a safe targeted crop on **20% of training draws**; other draws use native augmentation |

**Review notes:** P3 chimps are visible at **frame 17**. You consider **G2 fine**. These findings are recorded in the experiment notes; no frozen labels are edited. Earlier P3 frames have not been newly adjudicated here. Validation remains the source's native annotation benchmark, so visually real but unlabelled animals can still count as false positives.
""", "context-crop-intro"),
    cell("markdown", """### 15.1. Configure the isolated experiment

This cell loads and verifies the saved 512 baseline's frozen manifest, initialization and environment. It creates new metadata, without exporting videos again or starting GPU training. Keep the experiment name/settings fixed when resuming; a changed recipe needs a new experiment name.

All expensive actions below have their own switch, initially `False`. A saved baseline prediction cache will be reused for the later comparison.
""", "context-crop-setup-help"),
    cell("code", """from pathlib import Path
import importlib
import json
import sys
import pandas as pd
from IPython.display import display, Image

CROP_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "notebooks/video_pipeline").is_dir())
if str(CROP_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(CROP_ROOT / "notebooks"))
from video_pipeline import rfdetr_context_crop as context_crop
from video_pipeline import rfdetr_merged as crop_merged
from video_pipeline import rfdetr_merged_data as crop_data
from video_pipeline.pilot import plot_pilot
context_crop = importlib.reload(context_crop)

CROP_EXPERIMENT = "merged512_v3_contextcrop20_v1"
CROP_BASELINE = "merged512_v3_draw75_v1"
CROP_DIR, CROP_CONFIG, CROP_ROWS, CROP_PRETRAINED = context_crop.configure(
    CROP_ROOT, baseline_name=CROP_BASELINE, name=CROP_EXPERIMENT)
CROP_BASELINE_DIR = crop_merged.artifact_dir(CROP_ROOT, CROP_BASELINE)
CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)

display(crop_data.frame_counts(CROP_ROWS))
display(pd.DataFrame([
    {"setting": "Resolution", "value": CROP_CONFIG["resolution"]},
    {"setting": "Training draws / epoch", "value": CROP_CONFIG["sampler"]["epoch_draws"]},
    {"setting": "Maximum epochs", "value": CROP_CONFIG["stopping"]["max_epochs"]},
    {"setting": "First early-stopping check", "value": CROP_CONFIG["stopping"]["first_eligible_epoch"]},
    {"setting": "Crop attempt probability", "value": CROP_CONFIG["crop_policy"]["probability"]},
]))
print("Experiment:", CROP_DIR)
print("Generic initialization:", CROP_PRETRAINED)
print("P3:", CROP_CONFIG["review_notes"]["P3"])
print("G2:", CROP_CONFIG["review_notes"]["G2"])
""", "context-crop-setup"),
    cell("markdown", """### 15.2. Inspect the crop policy before training

The sampler still draws from the **entire** training pool with the same source balance. On 20% of draws, the policy attempts a closer view around either a small box (shorter side below 64 pixels at the normal 512 input size) or a connected group of substantially overlapping boxes. Geometry is only a proxy for difficult examples; it is not an age or occlusion label.

The crop retains the whole selected overlap group, uses variable context margins, approximately preserves the original aspect ratio and excludes very tight/near-full-frame windows. It rejects crops that newly truncate **any annotated box**. Other chimps may be fully outside the crop. If no safe candidate exists, the draw falls back to the original pipeline. Therefore **20% attempted is not 20% actually applied**; the table below estimates the applied fraction from the first 512 sampled draws.

For an applied crop, the native random resize/crop branch is replaced by the targeted crop and resize to 512. The usual horizontal flip and normalization remain; it does not crop a second time. Original-resolution JPEG decoding retains detail before zooming. All other draws use the native pipeline. Validation preprocessing is unchanged.

The examples deliberately force successful crops to make them inspectable; they do not represent the expected frequency. Green boxes are ground truth, orange is the crop window. Check that the crops keep useful context and whole overlapping animals. This CPU preview loads only a few cached JPEGs.
""", "context-crop-preview-help"),
    cell("code", """CROP_PREVIEW_RATES, CROP_PREVIEW_PATH = context_crop.policy_preview(
    CROP_ROWS, CROP_CONFIG["crop_policy"], CROP_CONFIG["seed"], CROP_DIR / "figures/preflight")
display(CROP_PREVIEW_RATES.round(3))
display(Image(filename=str(CROP_PREVIEW_PATH)))
print("Preview saved:", CROP_PREVIEW_PATH)
""", "context-crop-preview"),
    cell("markdown", """### 15.3. Prepare the shared export and run a brief interface check

Set `CROP_PREPARE_DATA=True` once. This verifies the existing exported JPEGs and writes this experiment's COCO indexes pointing to them. It does **not** decode all videos or duplicate the image store. Reading/hash verification can still take a few minutes on this laptop; rerunning is safe.

Then set `CROP_RUN_SMOKE=True`. The optional smoke check uses **16 training frames, 8 validation frames, 32 draws × 2 epochs** in a separate `_smoke` folder. It stops after epoch 1, rebuilds the trainer, resumes epoch 2, checks recovery state and reloads the selected EMA checkpoint. It tests interfaces/recovery, not model quality. Expect startup overhead plus a brief GPU run, rather than full epochs. A passed result is reused if this cell is rerun.
""", "context-crop-smoke-help"),
    cell("code", """CROP_PREPARE_DATA = False  # Set True to verify/reuse the existing exported images.
CROP_RUN_SMOKE = False     # Set True to run/reuse the isolated stop/resume test.

if CROP_PREPARE_DATA:
    context_crop.prepare_export(CROP_DIR, CROP_CONFIG, CROP_ROWS)
    print("Shared export ready.")
else:
    print("Export preparation disabled. Enable it before the first full training session.")

if CROP_RUN_SMOKE:
    CROP_SMOKE_DIR = context_crop.smoke_check(CROP_ROOT, CROP_CONFIG, CROP_ROWS, CROP_PRETRAINED)
    print("Smoke artifacts:", CROP_SMOKE_DIR)
else:
    print("Smoke test disabled.")
""", "context-crop-smoke"),
    cell("markdown", """### 15.4. Train, stop cleanly and resume

Set `CROP_RUN_TRAIN=True` after inspecting the preview and preparing the export. Training starts from the same generic initialization; later invocations automatically resume **this experiment's** `last.ckpt`. A finished/early-stopped run is reused. Progress bars show training and validation.

**Saving:** after every completed training **and validation** epoch, the existing atomic checkpoint mechanism saves model/EMA, optimizer, scheduler, RNG, early-stopping state, sampling coverage and crop audit state. The selected best EMA is saved separately. Histories, estimated remaining time and crop application summaries are updated alongside it.

**Planned breaks:** optionally set `CROP_SESSION_HOURS` to a positive number, or `CROP_STOP_AFTER_EPOCH` to an absolute future epoch. These limits finish the current epoch and validation, save, then stop. They are session controls; they do not reduce the 30-epoch experiment budget or change its recipe. The time limit can be exceeded by the remaining epoch and validation time.

**Unplanned stop:** a kernel interruption, crash or shutdown resumes from the **last completed epoch** and repeats the unfinished epoch. Work before the first completed checkpoint is not recoverable. This does not claim exact mid-epoch recovery. Leave time for the checkpoint write before closing the kernel.

For an on-demand clean stop while the kernel is busy, create the empty `STOP_AFTER_EPOCH` file at the path printed below using a terminal/file manager. The trainer checks it after the next epoch checkpoint. An ordinary queued notebook cell cannot signal a busy kernel immediately. Clear the marker with the control cell before resuming.
""", "context-crop-train-help"),
    cell("code", """# This control cell can also be rerun after restarting the kernel and section 15.1.
CROP_STOP_REQUEST = None  # None: inspect; "request": create marker; "clear": remove marker.
CROP_STOP_MARKER = CROP_DIR / "STOP_AFTER_EPOCH"
if CROP_STOP_REQUEST == "request":
    context_crop.request_stop(CROP_DIR)
elif CROP_STOP_REQUEST == "clear":
    CROP_STOP_MARKER.unlink(missing_ok=True)
elif CROP_STOP_REQUEST is not None:
    raise ValueError('Use None, "request", or "clear".')
print("Stop marker:", CROP_STOP_MARKER)
print("Pending stop request:", CROP_STOP_MARKER.exists())
# This command can be pasted into a separate PowerShell terminal DURING training.
print("PowerShell clean-stop command:")
print("New-Item -ItemType File -Force -Path '" + str(CROP_STOP_MARKER).replace("'", "''") + "'")
""", "context-crop-stop-control"),
    cell("code", """CROP_RUN_TRAIN = False          # Set True to start/resume this new experiment.
CROP_SESSION_HOURS = None       # Example: 2.0; checked after each completed epoch.
CROP_STOP_AFTER_EPOCH = None    # Example: 3; total completed epochs, not 3 additional epochs.

CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if CROP_RUN_TRAIN:
    context_crop.train(CROP_RUN, CROP_ROWS, CROP_DIR, CROP_PRETRAINED,
                       session_hours=CROP_SESSION_HOURS, stop_after_epoch=CROP_STOP_AFTER_EPOCH)
    CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
else:
    print("Training disabled. Enable CROP_RUN_TRAIN when ready.")
print("Recovery checkpoint:", CROP_RUN.latest)
print("Selected best EMA:", CROP_RUN.best)
""", "context-crop-train"),
    cell("markdown", """### 15.5. Inspect training progress and actual augmentation use

This cell reads saved history; it does not run inference or training. Rerun after a clean session stop or after training finishes. AP uses a 0–1 scale, so a 0.01 change is one percentage point. Compare source-specific validation AP as well as the equal-source mean; pooled scores alone are dominated by the larger PanAf validation set.

The loss plot is useful for trends, but training now sees altered crops and validation does not. A smaller train–validation loss gap alone cannot establish improvement. Compare the **best selected validation checkpoint**, localization/AP75, source-specific recall and difficult cases. The actual crop-rate table checks whether enough safe crops were applied to test the idea. `retained` in the detailed crop CSV refers to the targeted-crop decision, before any ordinary fallback augmentation.
""", "context-crop-progress-help"),
    cell("code", """import matplotlib.pyplot as plt

CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if CROP_RUN.history:
    plot_pilot(CROP_RUN, CROP_DIR / "figures")
    CROP_HISTORY = pd.DataFrame(CROP_RUN.history)
    CROP_BASELINE_HISTORY = pd.read_csv(CROP_BASELINE_DIR / "models/rfdetr_small/pilot_history.csv")
    display(CROP_HISTORY.tail(8).round(4))
    crop_metric = "val_AP50_95"
    crop_available = [c for c in [crop_metric, "chimpact_AP50_95", "panaf500_chimp_AP50_95"]
                      if c in CROP_HISTORY and c in CROP_BASELINE_HISTORY]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for crop_label, crop_history in [("Baseline 512", CROP_BASELINE_HISTORY), ("Targeted crop", CROP_HISTORY)]:
        for crop_column in crop_available:
            axes[0].plot(crop_history.epoch, crop_history[crop_column],
                         label=f"{crop_label}: {crop_column}")
        axes[1].plot(crop_history.epoch, crop_history.train_loss, label=crop_label + " train")
        axes[1].plot(crop_history.epoch, crop_history.val_loss, "--", label=crop_label + " val")
        axes[2].plot(crop_history.epoch, (crop_history.train_seconds + crop_history.val_seconds) / 60,
                     label=crop_label)
    for crop_ax, crop_title, crop_ylabel in zip(axes, ["Validation AP by epoch", "Native loss trends", "Training + validation time"],
                                               ["AP (0–1)", "Loss", "Minutes"]):
        crop_ax.set(title=crop_title, xlabel="Completed epoch", ylabel=crop_ylabel)
        crop_ax.grid(alpha=.2); crop_ax.legend(fontsize=7)
    CROP_CURVE_PATH = CROP_DIR / "figures/baseline_crop_history.png"
    fig.savefig(CROP_CURVE_PATH, dpi=130); plt.show(); plt.close(fig)
else:
    print("No completed training epochs yet.")

CROP_AUDIT_PATH = CROP_DIR / "crop_audit/application_by_epoch.csv"
if CROP_AUDIT_PATH.exists() and CROP_RUN.history:
    display(pd.read_csv(CROP_AUDIT_PATH).tail(12).round(3))
    print("Per-draw crop rectangles and fallback reasons:", CROP_DIR / "crop_audit")
print("Coverage ledgers:", CROP_DIR / "sampling")
print("Time estimates:", CROP_RUN.directory / "time_estimate.json")
""", "context-crop-progress"),
    cell("markdown", """### 15.6. Compare the selected EMA against the 512 baseline

Run this after the experiment finishes. Set `CROP_RUN_VALIDATION=True` once to evaluate the **new selected EMA** on all frozen validation frames. This is an additional full validation pass and can take substantial time; it is not necessary after every epoch/session. Keep it `False` to reuse compatible saved predictions. The baseline uses its existing cache and is never retrained here. Neither training nor this comparison uses held-out test data.

The checkpoints are selected independently under the same validation rule, so they can come from different epochs. Look for higher source-mean AP50–95 and AP75 without a substantial regression on either source. At the fixed 0.5 operating threshold, inspect FP/FN and recall; a few qualitative improvements do not outweigh broad regressions. The new metrics folder includes `frame_errors.csv` and `per_video.csv` for follow-up inspection using the existing viewer.

Afterward, rerun the section-13 fit diagnostic **pointing to the new experiment/checkpoint**, using the same fixed training subset, validation preprocessing and scoring settings as before. Do not mutate the old baseline's saved plan. That provides a comparable augmentation-free train-versus-validation check. The same P3/G2 notes apply when reviewing native-label mismatches. Keep the test set untouched while choosing the next iteration.

A single-seed ablation can support a practical next decision; small metric differences may be run variability. Training may take slightly longer per draw because targeted views decode original JPEG detail. Use actual epoch times above before projecting a full 30-epoch budget. Do not add freezing, label changes or extra reweighting to this run: that would change the question being tested.
""", "context-crop-evaluation-help"),
    cell("code", """CROP_RUN_VALIDATION = False  # Full validation inference for the new selected EMA.
CROP_REFRESH_VALIDATION = False
CROP_PREDICTIONS, CROP_COMPARISON = {}, pd.DataFrame()
CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if not CROP_RUN.best.exists():
    print("No selected checkpoint yet; evaluation is pending.")
elif not CROP_RUN.progress.finished:
    print("Training has not finished. Use the epoch history for now; compare selected checkpoints after completion.")
else:
    CROP_PREDICTIONS, CROP_COMPARISON = context_crop.evaluate(
        CROP_CONFIG, CROP_ROWS, CROP_DIR, run=CROP_RUN_VALIDATION, refresh=CROP_REFRESH_VALIDATION)
    if not CROP_COMPARISON.empty:
        display(CROP_COMPARISON.reindex(columns=["model", "scope", "frames", "AP50_95", "AP50", "AP75",
                                                "precision50", "recall50", "TP", "FP", "FN"]).round(4))
        if set(CROP_PREDICTIONS) == {"baseline_512", "contextcrop_512"}:
            crop_pivot = CROP_COMPARISON.pivot(index="scope", columns="model", values=["AP50_95", "AP50", "AP75"])
            crop_delta = pd.DataFrame({m + "_delta_pp": 100 * (crop_pivot[m]["contextcrop_512"] - crop_pivot[m]["baseline_512"])
                                       for m in ["AP50_95", "AP50", "AP75"]})
            print("Candidate minus baseline, percentage points:")
            display(crop_delta.round(3))
            crop_delta.to_csv(CROP_DIR / "metrics/baseline_delta_percentage_points.csv")
    print("Comparison and error-navigation CSVs:", CROP_DIR / "metrics")
""", "context-crop-evaluation"),
]


def main():
    raw = NOTEBOOK.read_bytes(); text = raw.decode("utf-8"); before = json.loads(text)
    if any(c.get("id") == "context-crop-intro" for c in before["cells"]):
        raise RuntimeError("Section 15 already exists; refusing duplicate append")
    start = re.search(r'"cells"\s*:\s*\[', text).end() - 1
    _, end = json.JSONDecoder().raw_decode(text, start)
    prefix = text[:end - 1].rstrip(); whitespace = text[len(prefix):end - 1]
    body = "\n".join(" " + line for line in json.dumps(CELLS, ensure_ascii=False, indent=1).splitlines()[1:-1])
    modified = prefix + ",\n" + body + whitespace + text[end - 1:]
    after = json.loads(modified); n = len(before["cells"])
    assert after["cells"][:n] == before["cells"]
    assert {k: v for k, v in before.items() if k != "cells"} == {k: v for k, v in after.items() if k != "cells"}
    assert modified.startswith(prefix)
    AUDIT.mkdir(parents=True, exist_ok=True)
    backup = AUDIT / "notebook_before_append.ipynb"
    if backup.exists() and backup.read_bytes() != raw: raise RuntimeError("Before-append backup differs")
    backup.write_bytes(raw); NOTEBOOK.write_bytes(modified.encode("utf-8"))
    audit = dict(original_cells=n, appended_cells=len(CELLS), total_cells=len(after["cells"]),
                 original_cells_and_outputs_identical=True, original_metadata_identical=True,
                 original_prefix_bytes_preserved=True, original_sha256=hashlib.sha256(raw).hexdigest(),
                 updated_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest())
    (AUDIT / "append_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__": main()
