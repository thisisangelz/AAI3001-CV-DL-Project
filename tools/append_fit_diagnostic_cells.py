"""Append the fit probe without rewriting any existing notebook cell or metadata."""
import ast
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb"
AUDIT = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/fit_gap_authoring"


def markdown(source, cell_id):
    return dict(cell_type="markdown", id=cell_id, metadata={}, source=source.splitlines(keepends=True))


def code(source, cell_id):
    ast.parse(source)
    return dict(cell_type="code", execution_count=None, id=cell_id, metadata={}, outputs=[], source=source.splitlines(keepends=True))


new_cells = [
    markdown("""## 13. Fixed-checkpoint train versus validation diagnostic

Run **only these new cells, in order**, in the **cvdl** kernel; earlier cells do not need to run again. This restores the saved `merged512_v3_draw75_v1` **epoch-12 EMA** checkpoint independently. It never trains, changes labels/splits, or overwrites the original validation predictions.

The default selects up to **1,000 frames per source per split**, without replacement, covering every recording block. It balances blocks and spreads selection across GT difficulty strata/videos, with at most one frame per one-second video bin. This is a diagnostic sample, not an unbiased estimate of full-dataset performance. Sampling uses GT only and is frozen before inference. The full pool remains unchanged.

Two comparisons are reported: **broad** recording-covering samples, and **matched** samples with identical train/validation frame counts in joint bins of minimum chimp box size, crowding and box overlap. The matched sample can be smaller and can omit blocks; the coverage table shows what it actually retains. Matching does not control background, lighting, true visibility, or every object's size.

On the current data, defaults select **2,000 training + 1,600 cached validation frames**. Matched samples contain **620 ChimpACT + 817 PanAf frames in each split**, covering all blocks. Preparation and scoring are CPU work. Only the missing training predictions need GPU inference, one image at a time, without backpropagation.
""", "fit-gap-intro"),
    code("""from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import Image, display

FIT_PROJECT_ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    if (p / "notebooks/video_pipeline/rfdetr_fit_diagnostic.py").is_file()), None)
if FIT_PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project, using the cvdl kernel.")
if str(FIT_PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(FIT_PROJECT_ROOT / "notebooks"))
from video_pipeline import rfdetr_fit_diagnostic as fit_diag
fit_diag = importlib.reload(fit_diag)

FIT_EXPERIMENT = "merged512_v3_draw75_v1"
FIT_EXPECTED_BEST_EPOCH = 12
FIT_FRAMES_PER_SOURCE = 1000       # Upper bound per source per split; every block must fit.
FIT_SEED = 42
FIT_TEMPORAL_BIN_SECONDS = 1.0     # One frame per time bin, not a guarantee of independence.
FIT_DEVICE = "cuda"
FIT_RUN_DIR = FIT_PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts" / FIT_EXPERIMENT
FIT_PLAN = fit_diag.prepare(
    FIT_RUN_DIR, per_source=FIT_FRAMES_PER_SOURCE, seed=FIT_SEED,
    temporal_bin_seconds=FIT_TEMPORAL_BIN_SECONDS, expected_best_epoch=FIT_EXPECTED_BEST_EPOCH)
display(FIT_PLAN.coverage)
print("New training predictions:", FIT_PLAN.runtime["new_training_frames"])
print("Validation predictions reused:", FIT_PLAN.runtime["validation_frames_reused"])
print(f"Past inference+JPEG-load timings imply ~{FIT_PLAN.runtime['estimated_inference_minutes']:.1f} minutes on "
      f"{FIT_PLAN.runtime['original_gpu']}; allow extra time for loading, verification and CPU scoring.")
print("This estimate is for the recorded GPU, not CPU inference. The progress bar supplies a live ETA.")
print("Separate diagnostic outputs:", FIT_PLAN.output_dir)
""", "fit-gap-prepare"),
    markdown("""### Run or resume the inference-only probe

Set `RUN_FIT_INFERENCE=True` below once, then run this cell. Default runtime is approximately **3-6 minutes** on the laptop under comparable conditions, based on saved timings; startup, disk activity and GPU availability can change it. There is no training or full-validation rerun.

Progress is saved in small atomic chunks, including completed images when interrupted normally. Rerun with the same settings to resume. Completed matching caches work even when the switch is `False`. Keep the exported JPEG image store available. Use the cvdl GPU kernel; CUDA failures do not silently start a long CPU run. A smaller `FIT_FRAMES_PER_SOURCE` (e.g. 500) is faster but weakens per-block/slice evidence and creates a separate sample/cache.
""", "fit-gap-run-help"),
    code("""RUN_FIT_INFERENCE = False  # Change to True to generate only the missing training predictions.
FIT_RECORDS = fit_diag.infer(
    FIT_PLAN, run=RUN_FIT_INFERENCE, device=FIT_DEVICE, checkpoint_every=25)
""", "fit-gap-infer"),
    markdown("""### Read the evidence before choosing a change

The next cell generates **matched and broad AP50:95/AP75, precision/recall, misses and empty-frame false alarms**, plus train-minus-validation gaps. AP uses all saved scores down to 0.01; operating counts use confidence 0.5 / IoU 0.5, as in section 9. A positive AP gap means better performance on seen training images, not proof of its cause or a severity classification. Missing rates mean insufficient data, not zero errors.

The following cells show object-size/crowding/overlap recall with GT counts, recording-level results, and high-error examples from both splits. Object recall is matched against all GT before slicing; other real chimps are never relabelled as background just because they fall outside a size bin. Counts below 30 GT are flagged for cautious interpretation. The gallery is deliberately selected for errors and does not show their prevalence.
""", "fit-gap-read-help"),
    code("""FIT_REPORT = None
if FIT_RECORDS is None:
    print("Finish the new inference cell first; previous training/validation cells do not need to run.")
else:
    FIT_REPORT = fit_diag.report(FIT_PLAN, FIT_RECORDS)
    FIT_METRICS = FIT_REPORT["tables"]["metrics"]
    FIT_RATE_COLUMNS = ["AP50_95", "AP50", "AP75", "precision50", "recall50", "empty_false_alarm_rate"]
    FIT_METRIC_COLUMNS = ["source_id", "split", "frames", "blocks", "GT", "AP50_95", "AP75",
        "precision50", "recall50", "FP", "FN", "empty_frames", "empty_false_alarm_frames", "empty_false_alarm_rate"]
    for fit_cohort in ["matched", "broad"]:
        print(f"{fit_cohort.upper()} cohort: diagnostic scores, not full-validation benchmark scores")
        display(FIT_METRICS.loc[FIT_METRICS.cohort.eq(fit_cohort), FIT_METRIC_COLUMNS].style.format(
            {k: "{:.1%}" for k in FIT_RATE_COLUMNS}, na_rep="undefined"))
    print("Matched train-minus-validation gaps, in percentage points; inspect counts and slices too.")
    display(FIT_REPORT["tables"]["gaps"].loc[lambda x: x.cohort.eq("matched")].style.format(
        {"train": "{:.1%}", "val": "{:.1%}", "train_minus_val_pp": "{:+.2f}"}, na_rep="undefined"))
    print("CSV tables, PNG figures, selection manifest and interpretation guide:", FIT_REPORT["directory"])
""", "fit-gap-metrics"),
    code("""if FIT_REPORT is not None:
    FIT_SLICES = FIT_REPORT["tables"]["object_recall"]
    for fit_source in sorted(FIT_PLAN.selected.source_id.unique()):
        print(fit_source, "- matched object recall; compare GT counts before interpreting differences")
        fit_slice = FIT_SLICES.loc[FIT_SLICES.cohort.eq("matched") & FIT_SLICES.source_id.eq(fit_source)]
        display(fit_slice.pivot(index=["dimension", "bin"], columns="split", values=["GT", "recall50", "recall75"]).round(3))
    print("Residual object-size distributions after frame matching (not guaranteed identical):")
    display(FIT_REPORT["tables"]["object_size_distribution"].loc[lambda x: x.cohort.eq("matched")].round(3))
    print("Lowest sampled validation recording AP; low_support marks fewer than 30 GT instances:")
    display(FIT_REPORT["tables"]["recording_metrics"].loc[lambda x: x.split.eq("val")]
        .sort_values("AP50_95").head(12)[["source_id", "component_uid", "frames", "GT", "AP50_95", "recall50", "FP", "FN", "low_support"]])
    print("High-error frames from BOTH splits; use video_id, frame and timestamp to review original labels:")
    display(FIT_REPORT["tables"]["frame_errors"].groupby(["source_id", "split"], sort=True).head(3)[
        ["source_id", "split", "video_id", "frame", "timestamp_seconds", "GT", "TP", "FP", "FN"]])
""", "fit-gap-slices"),
    code("""if FIT_REPORT is not None:
    for fit_figure in FIT_REPORT["figures"]:
        display(Image(filename=str(fit_figure)))
""", "fit-gap-figures"),
    markdown("""### What would justify the next experiment?

- **Training performs well on small/overlapping chimps, comparable validation cases perform poorly:** investigate recording diversity, sampling and regularisation. A gap alone cannot distinguish background memorisation from recording-domain differences.
- **Both splits struggle on those cases:** inspect visible detail and annotation consistency, then consider targeted crop/detail or example-quality changes. Stronger regularisation alone may make this worse.
- **Recall50 is reasonable but AP75/recall75 is weak:** inspect box extent and separation; threshold changes cannot repair localisation.
- **Supposedly empty frames generate many detections:** inspect the original annotations before adding hard negatives. P3's opening frames remain an annotation-review priority.
- **Broad and matched comparisons disagree:** inspect the composition/count tables; do not claim the broad gap is all overfitting. Matched frame bins are still coarse, and per-recording samples can be small.

Use these diagnostic results to propose one change. Keep the frozen recording split, existing baseline and test/holdout data untouched. Training AP describes fit to seen examples and must not select a replacement checkpoint. This section measures detection performance, not a freshly comparable training/validation criterion loss; postprocessed caches lack the full outputs needed to reconstruct that loss.
""", "fit-gap-next-decision"),
]


def main():
    original = NOTEBOOK.read_bytes()
    text = original.decode("utf-8")
    notebook = json.loads(text)
    if any(c.get("id") == "fit-gap-intro" for c in notebook["cells"]):
        raise RuntimeError("Diagnostic cells are already appended; refusing to append duplicates")
    match = re.search(r'"cells"\s*:\s*\[', text)
    _, end = json.JSONDecoder().raw_decode(text, match.end() - 1)
    close = end - 1
    prefix = text[:close].rstrip()
    whitespace = text[len(prefix):close]
    new_body = "\n".join(" " + line for line in json.dumps(new_cells, ensure_ascii=False, indent=1).splitlines()[1:-1])
    modified = prefix + ",\n" + new_body + whitespace + text[close:]
    parsed = json.loads(modified)
    n = len(notebook["cells"])
    assert parsed["cells"][:n] == notebook["cells"]
    assert {k: v for k, v in parsed.items() if k != "cells"} == {k: v for k, v in notebook.items() if k != "cells"}
    assert modified.startswith(prefix)
    AUDIT.mkdir(parents=True, exist_ok=True)
    backup = AUDIT / "notebook_before_append.ipynb"
    if backup.exists() and backup.read_bytes() != original:
        raise RuntimeError("Existing before-append backup differs; review before making another edit")
    backup.write_bytes(original)
    NOTEBOOK.write_bytes(modified.encode("utf-8"))
    audit = dict(original_cells=n, appended_cells=len(new_cells), total_cells=len(parsed["cells"]),
                 original_sha256=hashlib.sha256(original).hexdigest(),
                 appended_sha256=hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
                 existing_cells_identical=True, notebook_metadata_identical=True,
                 original_prefix_bytes_preserved=True, inference_started=False)
    (AUDIT / "append_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
