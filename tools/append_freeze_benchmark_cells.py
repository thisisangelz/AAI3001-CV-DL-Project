"""Append section 14 while preserving every existing notebook cell and metadata."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb"
AUDIT = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/freeze_speed_authoring"


def cell(kind, source, identity):
    result = dict(cell_type=kind, id=identity, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
    return result


CELLS = [
    cell("markdown", """## 14. Brief native-training speed test: mild encoder freezing

Run **only this new section**, in order, in the **cvdl** kernel. Earlier training/validation cells do not need to run again. This is a **timing-only** comparison of the existing 512 recipe against freezing the input embeddings and first **two of twelve** image-encoder blocks. The later blocks, projector and detector stay trainable. It does not implement the proposed new targeted crop policy or measure whether freezing improves accuracy/overfitting.

Each trial starts from a fresh disposable copy of the same saved **epoch-12 EMA weights**, with new optimizer/EMA state. It performs real native forward/backward, AdamW updates, gradient accumulation and EMA at **batch 4 / accumulation 4 / effective batch 16**, with current native augmentation. Both policies replay identical ordered training draws; CPU augmentation randomness is locked per draw. No updated weights are saved. Production weights, histories, datasets and predictions are read-only.

Defaults: **4 warm-up + 16 measured optimizer updates per trial**, one paired **unfrozen / frozen** comparison. This is 320 draws per trial and 640 draws overall. Expect roughly **4-7 minutes for the benchmark**, plus CPU preparation, depending on startup/cooling and laptop workload. The benchmark driver has a **10-minute wall-time bound**; it stops its own worker on interruption/timeout and retains completed trial results. The earlier laptop probe's AC-power, temperature and memory headroom limits are reused; GPU clocks/power settings are not changed.

This default is a quick speed screen, not a robust repeated benchmark. For an opposite-order confirmation, set `FREEZE_REPEATS=2` and `FREEZE_MAX_TOTAL_SECONDS=1200`; that runs **unfrozen / frozen / frozen / unfrozen** and can take approximately twice as long. Startup is excluded from the epoch throughput estimate but included in the benchmark's own wall-time bound.

CPU imports/integrity checks took about **two minutes** in the authoring check. Allow roughly **6-9 minutes including preparation** for the default comparison; this varies with disk/cache and laptop conditions.
""", "freeze-speed-intro"),
    cell("code", """from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import Image, display

FREEZE_PROJECT_ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    if (p / "notebooks/video_pipeline/rfdetr_freeze_benchmark.py").is_file()), None)
if FREEZE_PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project, using the cvdl kernel.")
if str(FREEZE_PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(FREEZE_PROJECT_ROOT / "notebooks"))
print("Preparing pinned benchmark inputs on CPU. First imports/integrity checks can take about two minutes; no training runs in this cell.", flush=True)
from video_pipeline import rfdetr_freeze_benchmark as freeze_bench
freeze_bench = importlib.reload(freeze_bench)

FREEZE_EXPERIMENT = "merged512_v3_draw75_v1"
FREEZE_EARLY_BLOCKS = 2
FREEZE_WARMUP_UPDATES = 4
FREEZE_MEASURED_UPDATES = 16
FREEZE_REPEATS = 1
FREEZE_MAX_TOTAL_SECONDS = 600
FREEZE_RUN_DIR = FREEZE_PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts" / FREEZE_EXPERIMENT
FREEZE_PLAN = freeze_bench.prepare(
    FREEZE_RUN_DIR, freeze_blocks=FREEZE_EARLY_BLOCKS,
    warmup_updates=FREEZE_WARMUP_UPDATES, measured_updates=FREEZE_MEASURED_UPDATES,
    repeats=FREEZE_REPEATS, max_total_seconds=FREEZE_MAX_TOTAL_SECONDS)
display(pd.DataFrame(FREEZE_PLAN.trials))
display(FREEZE_PLAN.workload)
print("Saved stable training minutes/epoch:", round(FREEZE_PLAN.history["stable_train_seconds"] / 60, 2))
print("Saved stable validation minutes/epoch:", round(FREEZE_PLAN.history["stable_validation_seconds"] / 60, 2))
print("Saved optimizer updates/epoch:", FREEZE_PLAN.history["optimizer_steps_per_epoch"])
print("Separate benchmark outputs:", FREEZE_PLAN.directory)
""", "freeze-speed-prepare"),
    cell("markdown", """### Run or reuse the bounded comparison

Set `RUN_FREEZE_BENCHMARK=True`, then run the next cell. A progress bar covers warm-up and measured optimizer updates; startup/cooling is shown as a stage. Each trial has its own log and progress JSON. Other GPU workloads can distort timings, so use comparable laptop conditions.

Completed trials/results are cached. After interruption, run the same settings again: completed trials are reused and the interrupted trial starts fresh. `FORCE_FREEZE_BENCHMARK=True` reruns the timing trials. The brief test cannot establish long-duration thermal performance or validation quality. Validation time is taken from the completed run, so there is no full-validation rerun here.
""", "freeze-speed-run-help"),
    cell("code", """RUN_FREEZE_BENCHMARK = False  # Change to True to run the disposable GPU training trials.
FORCE_FREEZE_BENCHMARK = False
FREEZE_RESULT = freeze_bench.run(
    FREEZE_PLAN, enabled=RUN_FREEZE_BENCHMARK, force=FORCE_FREEZE_BENCHMARK)
""", "freeze-speed-run"),
    cell("code", """FREEZE_ESTIMATE_EPOCHS = 17  # Change this and rerun only this cell for another epoch budget.
FREEZE_SPEED_REPORT = None
if FREEZE_RESULT is None:
    print("Enable the new benchmark cell first; earlier training cells do not need to run.")
else:
    FREEZE_SPEED_REPORT = freeze_bench.summarise(
        FREEZE_PLAN, FREEZE_RESULT, estimate_epochs=FREEZE_ESTIMATE_EPOCHS)
    print("Benchmark completion:", FREEZE_RESULT["status"])
    print("Calibration uses your saved steady training and validation times; it assumes comparable laptop conditions.")
    if not FREEZE_SPEED_REPORT["summary"].empty:
        display(FREEZE_SPEED_REPORT["summary"][[
            "variant", "completed_repeats", "seconds_per_optimizer_update", "measured_images_per_second",
            "direct_train_minutes_per_epoch", "calibrated_train_minutes_per_epoch",
            "unchanged_validation_minutes_per_epoch", "calibrated_total_minutes_per_epoch",
            "estimated_epochs", "estimated_steady_hours", "training_time_reduction_percent",
            "whole_epoch_time_reduction_percent", "max_peak_allocated_mib", "trainable_parameters", "frozen_parameters"
        ]].round(3))
        print("Paired repeat results; agreement in direction matters. These are not confidence intervals:")
        display(FREEZE_SPEED_REPORT["paired"].round(3))
        print("Individual trial checks and precision:")
        display(FREEZE_SPEED_REPORT["trials"].reindex(columns=[
            "label", "status", "precision", "optimizer_updates_completed", "mean_update_seconds",
            "peak_allocated_mib", "max_temperature_c", "frozen_weights_unchanged",
            "frozen_prefix_output_requires_grad", "reason"]).round(3))
        import matplotlib.pyplot as plt
        fit_times = FREEZE_SPEED_REPORT["summary"]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(fit_times.variant, fit_times.calibrated_train_minutes_per_epoch, label="Training")
        ax.bar(fit_times.variant, fit_times.unchanged_validation_minutes_per_epoch,
            bottom=fit_times.calibrated_train_minutes_per_epoch, label="Validation (historical, unchanged)")
        ax.set(ylabel="Estimated minutes per epoch", title="Historically calibrated steady-epoch estimate")
        ax.legend(); fig.tight_layout()
        freeze_figure = FREEZE_PLAN.directory / "epoch_time_estimate.png"
        fig.savefig(freeze_figure, dpi=130); plt.close(fig)
        display(Image(filename=str(freeze_figure)))
    for freeze_note in FREEZE_SPEED_REPORT["notes"]:
        print("-", freeze_note)
    print("Detailed results:", FREEZE_PLAN.directory)
""", "freeze-speed-results"),
    cell("markdown", """### How to use the estimate

- `seconds_per_optimizer_update` includes all four mini-batches, backward passes, the optimizer and EMA. Warm-up updates are excluded. Higher images/second is better.
- `direct_train_minutes_per_epoch` scales the short trial to the saved **954 updates / 15,264 draws**. It can differ from the full run because a brief subset, cache state and synchronization differ.
- `calibrated_train_minutes_per_epoch` applies the measured frozen/unfrozen time ratio to your saved stable training time. Adding the unchanged historical validation time gives `calibrated_total_minutes_per_epoch`.
- `estimated_steady_hours` multiplies that total by `FREEZE_ESTIMATE_EPOCHS`. It excludes startup/checkpoint overhead and does not predict early stopping or the stalls seen in some original epochs. Changing the epoch budget only needs the results cell rerun.
- A single pair is a quick screen. If the saving appears worthwhile, use two opposite-order repeats to check it. Opposite directions or a very small saving mean the timing evidence is weak. A repeat range is not a statistical confidence interval.
- Freezing does not avoid the encoder's forward pass, and validation remains unchanged. A sizeable training-stage gain can therefore give a smaller whole-epoch gain.
- This tests **speed only**. Keep mild freezing only if a later validation comparison protects per-source AP/AP75, ChimpACT overlap recall and PanAf small-animal recall. The current targeted-crop proposal is not enabled by this section.

These cells leave the original notebook cells, saved training checkpoint, split and labels unchanged. Only isolated benchmark metadata, timings, logs and figures are written.
""", "freeze-speed-interpret"),
]


def main():
    raw = NOTEBOOK.read_bytes(); text = raw.decode("utf-8"); before = json.loads(text)
    if any(c.get("id") == "freeze-speed-intro" for c in before["cells"]):
        raise RuntimeError("Section 14 already exists; refusing to append duplicates")
    start = re.search(r'"cells"\s*:\s*\[', text).end() - 1
    _, end = json.JSONDecoder().raw_decode(text, start)
    prefix = text[:end - 1].rstrip(); whitespace = text[len(prefix):end - 1]
    body = "\n".join(" " + line for line in json.dumps(CELLS, ensure_ascii=False, indent=1).splitlines()[1:-1])
    modified = prefix + ",\n" + body + whitespace + text[end - 1:]
    after = json.loads(modified)
    n = len(before["cells"])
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
