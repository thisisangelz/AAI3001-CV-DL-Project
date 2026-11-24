"""Insert only the owned section 12C cells; preserve existing notebook outputs."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "mobilenet-stage-diagnostic-v1"

INTRO = """## 12C. Diagnose MobileNet proposals, refinement, scoring and suppression

Run this after the section 12B viewer, before section 13. This is **inference only**
using the selected `fasterrcnn_mobile` best checkpoint from section 8C, including
the continuation when selected there. It uses the same frozen JPEGs and square
RGB preprocessing. No optimizer is created; checkpoints and annotations stay read-only.

The default sample is **20 evenly spaced labelled frames per video plus its
reviewed frame**: D1 390, D2 620, D3 150, D4 101 and successful comparison C1 310.
Deduplication means the total is at most 105. A setting of 0 selects only those
five reviewed frames. Only validation is accepted. These clips contain mixed
conditions, so this is a diagnostic sample rather than a clean crowding benchmark.

Set `RUN_STAGE_DIAGNOSTIC=True` to run. Leave the notebook's training and general
evaluation switches off. Sections 9–12 and the viewer do not need to be rerun for
this cell; it needs the setup/data cells and the section 8C source selection.
Every completed frame is saved immediately. The same plan resumes missing frames;
completed scans reload without model inference. Changed settings, weights, images,
code or hardware select a new report folder rather than overwriting earlier results.
"""

CODE = '''# Requires setup/data and section 8C; no training/evaluation run is needed.
import importlib
import pandas as pd
from IPython.display import display
from video_pipeline import detector_stage_diagnostic as stage_diag
stage_diag = importlib.reload(stage_diag)

_stage_required = ("FRAMES", "DATA_PIN", "CONFIG", "SOURCE_DIRS", "ANALYSIS_ROOT", "DEVICE")
_stage_missing = [name for name in _stage_required if name not in globals()]
if _stage_missing:
    raise RuntimeError("Run setup/data and section 8C first. Missing: " + ", ".join(_stage_missing))

RUN_STAGE_DIAGNOSTIC = False  # True: run/resume. False: read saved traces only.
STAGE_FRAMES_PER_VIDEO = 20   # 0: reviewed frame only; 20: up to 105 frames total.
STAGE_CASE_IDS = ["D1", "D2", "D3", "D4", "C1"]
STAGE_DEVICE = DEVICE        # Usually "cuda"; choose "cpu" explicitly if needed.
STAGE_THRESHOLDS = (0.01, 0.10, 0.50, 0.90)  # Diagnostic display cutoffs, not tuning.

STAGE_PLAN = stage_diag.prepare(
    SOURCE_DIRS["fasterrcnn_mobile"], FRAMES, DATA_PIN, CONFIG,
    ANALYSIS_ROOT / "mobilenet_stage_diagnostic_v1",
    device=STAGE_DEVICE, frames_per_video=STAGE_FRAMES_PER_VIDEO,
    cases={key: stage_diag.DEFAULT_CASES[key] for key in STAGE_CASE_IDS},
    thresholds=STAGE_THRESHOLDS)

print("Selected checkpoint:", STAGE_PLAN["source"])
print("Checkpoint epoch:", STAGE_PLAN["identity"]["checkpoint_epoch"])
print("Selected labelled frames:", len(STAGE_PLAN["rows"]))
print("Saved report:", STAGE_PLAN["directory"])
STAGE_RESULTS = None
if RUN_STAGE_DIAGNOSTIC:
    STAGE_RESULTS = stage_diag.run(STAGE_PLAN, FRAMES, DATA_PIN, CONFIG)
else:
    try:
        STAGE_RESULTS = stage_diag.load_report(STAGE_PLAN["directory"])
    except FileNotFoundError:
        print("No saved traces yet. Set RUN_STAGE_DIAGNOSTIC=True and rerun this cell.")

if STAGE_RESULTS is not None:
    print("Report status:", STAGE_RESULTS["status"])
    print("Coverage: each GT has any suitable box; matched recall: one box per animal.")
    display(STAGE_RESULTS["summary"][[
        "case_id", "stage", "frames", "GT", "mean_boxes", "coverage50_pct",
        "matched_recall50_pct", "coverage75_pct", "matched_recall75_pct"]].round(2))
    print("The exact frames reviewed in our discussion:")
    display(STAGE_RESULTS["focus"][[
        "case_id", "centre_frame", "stage", "GT", "boxes", "covered_50", "matched_50", "matched_75"]])
    print("GT coverage losses across stages; evidence flags can overlap:")
    display(STAGE_RESULTS["coverage_losses"])
'''

READING = """### Read the stage diagnostic before choosing a modification

- **`rpn_top100` versus `rpn_all`:** Does each GT have a reasonable candidate,
  and is it among the highest-ranked proposals? These are proposals **after RPN
  NMS**, so a miss can include filtering inside RPN. It does not prove a backbone failure.
- **`roi_decoded_all`:** Are individual foreground boxes available after box
  refinement, before score filtering and final NMS? A drop in geometric coverage
  from RPN is evidence to investigate refinement. Refinement can also recover a
  usable box from a proposal below the chosen IoU.
- **`roi_before_nms` → `roi_after_nms_uncapped`:** A drop identifies GT coverage
  lost during final suppression. Separating the subsequent count limit avoids
  attributing every removed detection to NMS.
- **`final_native_floor` → `final_conf_*`:** Which geometrically useful final
  boxes are lost at display confidence thresholds? Recovered detections can bring
  extra false positives. Changing these diagnostic cutoffs does not recalculate AP.
- **IoU .50 versus .75:** High coverage at .50 but low coverage at .75 suggests
  the available boxes are not tight enough for stricter localisation.

**Coverage is not detection recall:** one candidate may overlap multiple GT
animals. `matched_recall*` requires one-to-one matches. Numerous RPN candidates
and decoded boxes are expected; their unmatched counts are not ordinary detector
false positives. The coverage-loss flags are comparisons, not mutually exclusive
causal labels. Native GT completeness and box conventions remain limitations.

The report folder saves `stage_summary.csv`, `frame_metrics.csv`,
`reviewed_frame_metrics.csv`, `gt_diagnostics.csv`, `coverage_loss_counts.csv`,
`identity.json`, `provenance.json`, `selected_frames.csv`, `status.json`, a README,
and all individual frame traces. `roi_before_nms_predictions.json` and
`final_native_floor_predictions.json` can be loaded as custom viewer caches;
they cover only the scanned frames. All coordinates are original-video pixels.
The trace includes the feature-map shapes, native NMS settings and detection limit.
Normal-output parity must pass before each frame can be saved.

Use **the report's `complete` status** before comparing all five clips. Partial
reports can be inspected and resumed. Keep successful C1 frames alongside the
failures when deciding whether a proposed change helps without adding new errors.
"""


def main():
    ast.parse(CODE)
    path = ROOT / "notebooks/detector_model_comparison.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if TAG not in c.get("metadata", {}).get("tags", [])]
    insert_at = next(i for i, c in enumerate(cells)
                     if "".join(c.get("source", [])).startswith("## 13."))
    additions = []
    for suffix, kind, source in (("intro", "markdown", INTRO), ("run", "code", CODE),
                                  ("reading", "markdown", READING)):
        cell = dict(id="mobilenet-stages-" + suffix, cell_type=kind,
                    metadata={"tags": [TAG]}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        additions.append(cell)
    notebook["cells"] = cells[:insert_at] + additions + cells[insert_at:]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Inserted section 12C after the viewer and before section 13.")


if __name__ == "__main__":
    main()
