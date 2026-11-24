"""Add the epoch-12 historical-control follow-up without rebuilding saved work."""
import ast
import json
from pathlib import Path


def update_notebook(notebook):
    cells = notebook["cells"]

    def replace(index, source):
        cell = cells[index]
        source = source.strip() + "\n"
        if cell["cell_type"] == "code":
            ast.parse(source)
        if "".join(cell["source"]) != source:
            cell["source"] = source.splitlines(keepends=True)
            if cell["cell_type"] == "code":
                cell["execution_count"], cell["outputs"] = None, []

    setup = "".join(cells[2]["source"])
    if "mobilenet_sampling_reference" not in setup:
        setup += "from video_pipeline import mobilenet_sampling_reference as sampling_reference\nsampling_reference = importlib.reload(sampling_reference)\n"
    replace(2, setup)
    replace(3, """## 2. Resume the balanced model to epoch 12

This follow-up reuses the **existing pilot run**. Only `source_component` trains,
resuming its saved model, optimiser, scheduler and RNG from epoch 6. The new
`source_frame` control stays at epoch 6. Keep the phase, experiment name and
runtime settings unchanged so section 3 finds the existing run.

Sections 8 and 9 compare the **fixed epoch-12 checkpoints of both models**. The
original control is loaded from its retained epoch-12 `best.pt`, rather than the
later epoch-20 continuation. No checkpoint is chosen using this comparison.
The reference helper is separate from the fingerprinted trainer so this update
does not invalidate the six completed epochs.

Set **`RUN_TRAINING = True`**, then run sections 1-9 in order. Setup itself does
not train. Both reporting switches below are enabled for after training. The
original control needs evaluation inference once, including full validation,
but no training. Cached predictions are reused on later runs.
""")
    config = "".join(cells[4]["source"])
    config = config.replace('SELECTED_ARMS = ["source_frame", "source_component"]', 'SELECTED_ARMS = ["source_component"]')
    config = config.replace('TRAIN_TO_EPOCH = 6 if PHASE == "pilot" else 30', 'TRAIN_TO_EPOCH = 12 if PHASE == "pilot" else 30')
    if "USE_ORIGINAL_EPOCH12_REFERENCE" not in config:
        config = config.replace('EXECUTION = copy.deepcopy(sampling.RUNTIME)',
            'USE_ORIGINAL_EPOCH12_REFERENCE = True\nORIGINAL_EPOCH12_DIR = SUITE_ROOT / "models/fasterrcnn_mobile"\n\nEXECUTION = copy.deepcopy(sampling.RUNTIME)')
    config = config.replace('RUN_COMPARISON_REPORT = False', 'RUN_COMPARISON_REPORT = True')
    config = config.replace('RUN_GENERALISATION_CHECK = False', 'RUN_GENERALISATION_CHECK = True')
    config = config.replace('RUN_TRAINING = True', 'RUN_TRAINING = False')
    config = config.replace('print("Maximum training draws to this target:", len(SELECTED_ARMS) * TRAIN_TO_EPOCH * 15264)',
        'print("Training resumes completed work; only selected arms receive updates.")')
    replace(4, config)
    replace(6, """CONTEXT = sampling.prepare(PROJECT_ROOT, SUITE_ROOT, CONTROL_DIR, OUTPUT_ROOT,
    phase=PHASE, runtime=EXECUTION, monitor_per_source=MONITOR_FRAMES_PER_SOURCE, device=DEVICE)
RUN_DIRECTORY = CONTEXT["run_dir"]
print("Run directory:", RUN_DIRECTORY)
print("Existing checkpoints are resumed; epoch 0 is only the original initialisation.")
display(sampling.status(CONTEXT))

ORIGINAL_REFERENCE = None
if USE_ORIGINAL_EPOCH12_REFERENCE:
    bench.require(PHASE == "pilot" and TRAIN_TO_EPOCH == 12 and SELECTED_ARMS == ["source_component"],
        "This follow-up trains only source_component to 12 in the existing pilot.")
    ORIGINAL_REFERENCE = sampling_reference.prepare(CONTEXT, ORIGINAL_EPOCH12_DIR, epoch=12)
    print("Read-only original control:", ORIGINAL_REFERENCE["checkpoint"])
    print("Comparison: original epoch 12 versus balanced epoch 12; no control training.")
    print("Reference reports:", ORIGINAL_REFERENCE["run_dir"])

display(pd.DataFrame([dict(pool=name, source=source, frames=len(group),
    recording_components=group.component_uid.nunique(), chimp_boxes=int(group.num_chimps.sum()))
    for name in ["train", "val", "monitor"]
    for source, group in CONTEXT[name].groupby("source_id")]))

def check_plan():
    if (PHASE != CONTEXT["identity"]["phase"] or EXECUTION != CONTEXT["runtime"]
            or DEVICE != CONTEXT["device"] or CONTROL_DIR.resolve() != CONTEXT["control"]
            or not SELECTED_ARMS or len(set(SELECTED_ARMS)) != len(SELECTED_ARMS)
            or not set(SELECTED_ARMS) <= set(sampling.ARMS)):
        raise RuntimeError("Settings changed after planning. Rerun sections 2-3.")
    if USE_ORIGINAL_EPOCH12_REFERENCE:
        bench.require(ORIGINAL_REFERENCE is not None and PHASE == "pilot" and TRAIN_TO_EPOCH == 12
            and SELECTED_ARMS == ["source_component"]
            and ORIGINAL_EPOCH12_DIR.resolve() == ORIGINAL_REFERENCE["source"],
            "Reference settings changed. Rerun sections 2-3.")
    elif ORIGINAL_REFERENCE is not None:
        raise RuntimeError("Reference mode changed. Rerun sections 2-3.")
    sampling.check_context(CONTEXT)
""")
    replace(11, """## 6. Resume training only the balanced arm

Enable `RUN_TRAINING` in section 2. `SELECTED_ARMS` contains only
`source_component`, so the saved new control is not extended. The existing
balanced run resumes its complete optimiser/scheduler/RNG state and trains only
the remaining epochs up to 12; completed epochs are not repeated.

Recovery and validation caching are unchanged. Full validation runs at epochs
9 and 12, with the small monitor at other epochs. Interrupted training or
validation can be resumed by rerunning this cell with identical settings.
""")
    replace(15, """## 8. Original epoch 12 versus balanced epoch 12

With `USE_ORIGINAL_EPOCH12_REFERENCE = True`, this evaluates the **fixed epoch-12
weights for both models** on all 22,044 original validation frames. It does not
use either arm's best earlier checkpoint. The original control is read-only and
requires inference, not retraining. The balanced model's epoch-12 validation
predictions are reused from training.

**AP50:75 is the primary report metric** (mean AP at six IoU thresholds .50-.75).
Positive `delta_vs_original_*` values favour balanced sampling; units are
percentage points. Per-source results, mAP50:95 and AP75 are also shown.
The reproduction table compares the freshly evaluated original checkpoint with
its historical logged mAP50:95. This is a historical control under the same
recipe; the execution path and training GPU differ from the current pilot.

If reference mode is disabled, the original matched-arm report remains available.
""")
    replace(16, """check_plan()
if USE_ORIGINAL_EPOCH12_REFERENCE:
    COMPARISON = sampling_reference.report(CONTEXT, ORIGINAL_REFERENCE,
        through=TRAIN_TO_EPOCH, run=RUN_COMPARISON_REPORT)
else:
    COMPARISON = sampling.report(CONTEXT, arms=SELECTED_ARMS, through=TRAIN_TO_EPOCH,
        run=RUN_COMPARISON_REPORT)
if COMPARISON.empty:
    print("No comparison yet. Complete epoch 12 and enable RUN_COMPARISON_REPORT.")
else:
    display(COMPARISON.round(3))
if USE_ORIGINAL_EPOCH12_REFERENCE:
    reproduction = ORIGINAL_REFERENCE["run_dir"] / "original_metric_reproduction.csv"
    if reproduction.is_file():
        print("Original checkpoint: recorded versus reevaluated mAP50:95 (%)")
        display(pd.read_csv(reproduction).round(4))
""")
    replace(17, """## 9. Compare the generalisation gap at the same fixed epoch

This applies the same fixed recording-balanced 512 frames/source/split to the
original epoch-12 control and balanced epoch-12 model. Full-val predictions are
reused; each model also needs inference on 1,024 training frames. No model is
updated and no training loss is recalculated.

`gap_pp` is training minus validation mean component mAP50:95.
**Negative `delta_gap_vs_original_pp` means a smaller gap** for balanced sampling.
Read that together with section 8: lower training AP alone is not an improvement.
The 95% intervals describe each model's gap, not the significance of the change
between models. ChimpACT has only three validation components.
""")
    replace(18, """check_plan()
if USE_ORIGINAL_EPOCH12_REFERENCE:
    GAP_COMPARISON = sampling_reference.generalisation_check(CONTEXT, ORIGINAL_REFERENCE,
        through=TRAIN_TO_EPOCH, run=RUN_GENERALISATION_CHECK)
else:
    GAP_COMPARISON = sampling.generalisation_check(CONTEXT, arms=SELECTED_ARMS,
        through=TRAIN_TO_EPOCH, run=RUN_GENERALISATION_CHECK)
if GAP_COMPARISON.empty:
    print("Gap check disabled or not generated yet. Complete training and enable its switch.")
else:
    display(GAP_COMPARISON.round(3))
""")
    viewer = "".join(cells[20]["source"])
    if 'if OPEN_VIDEO_VIEWER and USE_ORIGINAL_EPOCH12_REFERENCE:' not in viewer:
        viewer = viewer.replace('if OPEN_VIDEO_VIEWER:\n',
            'if OPEN_VIDEO_VIEWER and USE_ORIGINAL_EPOCH12_REFERENCE:\n    print("The existing viewer selects pilot best checkpoints. Keep it off for this fixed-epoch comparison.")\nelif OPEN_VIDEO_VIEWER:\n')
    replace(20, viewer)
    replace(19, """## 10. Optional cached validation viewer

The original viewer uses pilot best-checkpoint selection. It stays disabled for
this fixed-epoch historical comparison; sections 8 and 9 contain its intended
quantitative results. With reference mode disabled, the earlier viewer remains
available for the current pilot arms. No external/test video is used.
""")
    replace(21, """## 11. Run this follow-up

1. In section 2 change only **`RUN_TRAINING = True`**. Keep pilot mode, the
   experiment name, runtime, `SELECTED_ARMS = ["source_component"]`, target 12 and
   `USE_ORIGINAL_EPOCH12_REFERENCE = True` as configured.
2. Run sections 1-3. Section 3 should find the existing run and show six completed
   epochs for each arm. It separately audits the saved original epoch-12 control.
3. Run sections 4-6. Only balanced sampling continues through epoch 12. The new
   control remains at six epochs. Do not change to confirmation mode to resume.
4. Run sections 7-9. Section 8 compares fixed epoch-12 full-validation AP; section
   9 compares the same recording-balanced train/validation diagnostic. Original
   control inference is cached, so reopening reports does not repeat it.
5. After completion set `RUN_TRAINING = False` when reopening results.

The epoch-12 comparison is predeclared rather than chosen using its outcome.
Higher validation AP with acceptable source/recording trade-offs is the main
success criterion. A narrower gap caused only by lower training AP is insufficient.
The historical and current runs share the recipe and seed, but differ in
execution and training GPU; this is not an exact simultaneous control rerun.
Original files and the completed six-epoch pilot reports are preserved. Recovery
still uses `models/source_component/last.pt` in the existing pilot run.
""")
    return notebook


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/mobilenet_experiment_sampling.ipynb"
    notebook = update_notebook(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Updated epoch-12 follow-up; training remains disabled until enabled in section 2.")


if __name__ == "__main__":
    main()
