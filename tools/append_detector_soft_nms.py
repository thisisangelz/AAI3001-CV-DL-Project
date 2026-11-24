"""Add section 12D after the stage diagnostic without altering existing cells."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "mobilenet-soft-nms-control-v1"

INTRO = """## 12D. Soft-NMS control — reuse the saved section 12C candidates

This compares **saved native hard NMS**, **linear Soft-NMS**, and **Gaussian
Soft-NMS** on the exact same sampled validation frames. It is a CPU-only cached
control: **no training, model loading, detector inference, or GPU is needed**.
The original section 12C report, checkpoints and annotations remain read-only.

Set `RUN_SOFT_NMS_CONTROL=True` in the next cell and run it. If you have restarted
the kernel, this cell can find the project and your existing 104-frame stage
report independently. If another section 12C plan is active, that plan is used;
`SOFT_NMS_STAGE_DIRECTORY` can also be set explicitly to a completed report folder.

Keep the initial settings fixed: linear uses the native IoU threshold (0.5), and
Gaussian uses sigma 0.5. These are two explicit variants rather than a parameter
search. Both inherit the native candidate score floor (0.001) and final detection
limit (100). The highest UPDATED score is selected after every decay. Box
coordinates are unchanged. Reference: [Soft-NMS](https://arxiv.org/abs/1704.04503).

Each method's predictions and results are saved before the next method starts.
Reopening/repeating the same settings reuses them. A changed source or setting
gets a new output folder inside the stage report, preserving earlier runs.
"""

CODE = '''from pathlib import Path
import sys
import importlib
from IPython.display import display

PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / "notebooks/video_pipeline/detector_soft_nms.py").is_file())
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_soft_nms as soft_control
soft_control = importlib.reload(soft_control)

RUN_SOFT_NMS_CONTROL = False  # True: compute/reuse. False: read saved results only.
SOFT_NMS_METHODS = ("linear", "gaussian")
SOFT_NMS_SIGMA = 0.5         # Gaussian only; linear inherits the native IoU cutoff.
SOFT_NMS_CUTOFFS = (0.01, 0.10, 0.50, 0.90)  # Descriptive confidence counts.
SOFT_NMS_STAGE_DIRECTORY = (
    Path(STAGE_PLAN["directory"]) if "STAGE_PLAN" in globals() else
    PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
    / "compatible_analysis_v1/78fe7681766b/mobilenet_stage_diagnostic_v1/00ac7ea0df42c0d8"
)

SOFT_NMS_PLAN = soft_control.prepare(
    SOFT_NMS_STAGE_DIRECTORY, methods=SOFT_NMS_METHODS, sigma=SOFT_NMS_SIGMA,
    confidence_thresholds=SOFT_NMS_CUTOFFS)
print("Input stage report:", SOFT_NMS_STAGE_DIRECTORY)
print("Saved control:", SOFT_NMS_PLAN["directory"])
print("Scope: selected section 12C frames only; NOT the full validation set.")

SOFT_NMS_RESULTS = None
if RUN_SOFT_NMS_CONTROL:
    SOFT_NMS_RESULTS = soft_control.run(SOFT_NMS_PLAN)
else:
    try:
        SOFT_NMS_RESULTS = soft_control.load_report(SOFT_NMS_PLAN["directory"])
    except FileNotFoundError:
        print("No saved results yet. Set RUN_SOFT_NMS_CONTROL=True and rerun this cell.")

if SOFT_NMS_RESULTS is not None:
    print("Status:", SOFT_NMS_RESULTS["status"])
    _soft_table = SOFT_NMS_RESULTS["comparison"]
    print("Equal-source average WITHIN THIS SELECTED SAMPLE; AP is 0–100.")
    display(_soft_table.loc[_soft_table.scope.eq("source_macro"), [
        "method", "frames", "GT", "AP50_95", "AP50", "AP75", "delta_AP50_95", "delta_AP75",
        "coverage75_pct", "tight_lost", "mean_detections"]].round(2))
    print("Individual sampled clips; AP changes are percentage points vs native NMS:")
    display(_soft_table.loc[_soft_table.scope.eq("case"), [
        "group", "method", "frames", "GT", "AP50_95", "AP75", "delta_AP50_95", "delta_AP75",
        "coverage75_pct", "tight_lost", "mean_detections"]].round(2))
    print("Per-source counts at common numeric confidence cutoffs (not matched FP budgets):")
    _soft_counts = SOFT_NMS_RESULTS["confidence_counts"]
    display(_soft_counts.loc[_soft_counts.scope.eq("source"), [
        "group", "method", "threshold", "recall50_pct", "precision50_pct", "FP_per_frame",
        "TP", "FP", "FN"]].round(3))
'''

READING = """### What this control can establish

1. Start with **AP75 and AP50:95**, then inspect each case rather than relying on
   the small-sample average. Positive deltas indicate improvement on identical
   selected frames. These are not new full-validation or whole-video scores.
2. Inspect **`tight_lost`** and **`coverage75_pct`**. Are tight individual boxes
   retained? More boxes can improve coverage while adding duplicate detections
   and hurting AP; coverage alone is insufficient.
3. Check false positives and precision alongside recall. Soft-NMS reduces scores,
   so the old 0.90 cutoff is not an equivalent operating point. The cutoff table
   is descriptive; recalibrate on validation if a variant is taken forward.
4. Keep C1 as a successful comparison. Judge whether changes preserve its useful
   detections as well as helping D1–D4. Predictions still depend on native GT
   completeness and box conventions; apparent false positives need interpretation.

`comparison.csv` contains case/source/AP summaries and baseline deltas.
`confidence_counts.csv` contains TP/FP/FN at each displayed cutoff.
`predictions/*.json` contain final boxes and scores, suitable for custom viewer
caches. Soft exports also retain candidate indices and original unmodified scores.
`methods/*.json`, `identity.json`, `provenance.json`, `status.json` and README make
the control reopenable. The input stage report is not changed.

Soft-NMS **cannot create missing proposals, tighten coordinates or raise a box's
original classification score**. It tests whether less abrupt suppression helps.
A higher retained-box count or geometric coverage is not proof of a better
detector. If promising, assess it on the complete frozen validation set before
making a final decision. This cached CPU control does not measure end-to-end FPS.
"""


def main():
    ast.parse(CODE)
    path = ROOT / "notebooks/detector_model_comparison.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if TAG not in c.get("metadata", {}).get("tags", [])]
    assert any("".join(c.get("source", [])).startswith("## 12C.") for c in cells), "Add section 12C first"
    insert_at = next(i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("## 13."))
    added = []
    for suffix, kind, source in (("intro", "markdown", INTRO), ("run", "code", CODE),
                                  ("reading", "markdown", READING)):
        cell = dict(id="mobilenet-soft-nms-" + suffix, cell_type=kind,
                    metadata={"tags": [TAG]}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        added.append(cell)
    notebook["cells"] = cells[:insert_at] + added + cells[insert_at:]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Inserted section 12D after section 12C and before section 13.")


if __name__ == "__main__":
    main()
