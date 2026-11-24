"""Insert section 8A without rebuilding or clearing an executed notebook."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELL_MARKDOWN = """## 8A. Confirm the train–validation gap across recordings

This modest check uses **512 frames per source per split** (about 2,048 total),
with the frozen epoch-20 checkpoint and the same inference settings throughout.
Only the original **ChimpACT/PanAf train and validation** pools are used.
Validation predictions are reused; only the selected training frames need inference.

Every original **recording component** is included. These are the leakage-safe
groups of related recordings already used for splitting. The frame budget is
distributed approximately equally between components, with draws spread across
each component's timeline; short components return unused capacity to the others.
Thus long recordings cannot dominate just because they supply more frames.

The first table shows sampled pooled mAP and the **equal-component mean AP**.
The second compares the train and validation component means. Its approximate
95% bootstrap interval resamples whole components separately within each split,
not individual frames. A positive `gap_pp` means training AP is higher; an interval
entirely above zero supports a gap across the sampled recordings. It is an interval
for the **component-mean difference**, not for pooled mAP or a proof of overfitting.

AP is in percent and gaps are percentage points. Components with no GT chimps
have undefined AP and are excluded from component AP means, but remain in pooled
AP and false-positive counts. ChimpACT validation has **only three independent
components**: extra frames do not add new scenes, and its interval is exploratory.
This balances recording coverage, not every aspect of scene/annotation difficulty.

Run sections 1–3 first, then this cell. It needs no ChimpBehave inference, no
retraining and no rerun of the full external evaluation. Training predictions
resume in 64-frame shards. Existing cells, outputs and reports are preserved;
the new manifests, per-component table and summaries are saved separately.
"""

CELL_CODE = """from video_pipeline import mobilenet_generalisation_gap as gap_check
gap_check = importlib.reload(gap_check)

RUN_RECORDING_GAP_CHECK = True    # False reopens completed caches without new inference.
GAP_FRAMES_PER_SOURCE_SPLIT = 512
GAP_SEED = 42
GAP_MAX_NEW_SHARDS = None         # Optional session cap; rerun to resume.

check_plan()
GAP_PLAN = gap_check.prepare(CONTEXT, budget=GAP_FRAMES_PER_SOURCE_SPLIT, seed=GAP_SEED)
print("Separate gap-check outputs:", GAP_PLAN["directory"])
print("Original ChimpACT/PanAf train/val only; validation predictions are reused.")
display(GAP_PLAN["coverage"])
GAP_RESULT = gap_check.run(GAP_PLAN, enabled=RUN_RECORDING_GAP_CHECK,
    max_new_shards=GAP_MAX_NEW_SHARDS)
print(GAP_RESULT["status"])
if not GAP_RESULT["status"]["complete"]:
    print("Partial inference: rerun this cell to finish. No final gap is reported yet.")
else:
    print("Recording-balanced samples: AP in percent; FP_per_frame is a rate.")
    display(GAP_RESULT["summary"].round(3))
    print("Train minus validation component-mean AP; gaps and intervals are percentage points.")
    display(GAP_RESULT["gaps"].round(3))
    print("Per-component details:", GAP_PLAN["directory"] / "per_recording.csv")
    print("An interval above zero supports a generalisation gap for this sample, not a definitive cause.")
    print("Few validation components, especially ChimpACT's three, limit the strength of the conclusion.")
"""


def cells():
    ast.parse(CELL_CODE)
    return [dict(id="mobilenet-recording-gap-md", cell_type="markdown", metadata={},
                 source=CELL_MARKDOWN.strip().splitlines(keepends=True)),
            dict(id="mobilenet-recording-gap-code", cell_type="code", metadata={},
                 source=(CELL_CODE.strip() + "\n").splitlines(keepends=True), execution_count=None, outputs=[])]


def main():
    path = ROOT / "notebooks/mobilenet_external_evaluation.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    additions = cells()
    own_ids = {c["id"] for c in additions}
    original_cells = [c for c in notebook["cells"] if c.get("id") not in own_ids]
    old = {c["id"]: c for c in notebook["cells"] if c.get("id") in own_ids}
    for c in additions:
        if c["id"] in old and c["source"] == old[c["id"]]["source"]:
            c.update(old[c["id"]])
    index = next(i for i, c in enumerate(original_cells) if "".join(c["source"]).startswith("## 9."))
    notebook["cells"] = original_cells[:index] + additions + original_cells[index:]
    # Assert every pre-existing cell (including saved outputs) is unchanged.
    assert [c for c in notebook["cells"] if c.get("id") not in own_ids] == original_cells
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Added section 8A; all existing cells, outputs and execution counts preserved.")


if __name__ == "__main__":
    main()
