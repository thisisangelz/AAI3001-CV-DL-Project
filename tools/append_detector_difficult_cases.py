"""Build the CPU difficult-video report and add a self-contained notebook section.

Run from the project environment. Existing notebook cells and dataset folders are
preserved. Re-running replaces only this tool's owned section.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'notebooks'))
from video_pipeline import detector_difficult_cases as hard


def cell(kind, text, outputs=None):
    result = dict(cell_type=kind,id='hard-'+hashlib.sha256(text[:100].encode()).hexdigest()[:12],
                  metadata=dict(owner='detector_difficult_cases_v1'),source=text.strip().splitlines(keepends=True))
    if kind=='code':
        ast.parse(text)
        result.update(execution_count=None,outputs=outputs or [])
    return result


def table(frame):
    return dict(output_type='display_data',metadata={},data={
        'text/plain':frame.to_string(index=False),
        'text/html':frame.to_html(index=False,na_rep='—',float_format=lambda x:f'{x:.2f}')})


def update_notebook(report):
    relative = report['directory'].parent.relative_to(PROJECT).as_posix()
    setup = f'''from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import display

PROJECT_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
                     if (p / "notebooks/video_pipeline/detector_difficult_cases.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project checkout.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
if "hard_case_review" in globals():
    hard_case_review.close()
from video_pipeline import detector_difficult_cases as hard_cases
hard_cases = importlib.reload(hard_cases)

# This frozen analysis supplies the evaluated checkpoints and cached predictions.
HARD_CASE_ANALYSIS_ROOT = PROJECT_ROOT / "{relative}"
HARD_CASE_OUTPUT_DIR = HARD_CASE_ANALYSIS_ROOT / "{report['directory'].name}"
HARD_CASE_MODELS = ["fasterrcnn_mobile", "yolo26n", "fasterrcnn_resnet", "rfdetr_small"]
RUN_BUILD_HARD_CASE_REPORTS = False  # CPU only; the saved report has already been built.
HARD_CASE_INITIAL_ID = "CR01"       # Any case ID printed below, e.g. SM01, LL01, BG01.
HARD_CASE_FULL_CONTEXT = False      # Default navigation stays on assessed case frames.
HARD_CASE_DISPLAY_WIDTH = 1120
'''
    load = '''if RUN_BUILD_HARD_CASE_REPORTS:
    HARD_CASE_REPORT = hard_cases.build_report(
        HARD_CASE_ANALYSIS_ROOT, HARD_CASE_OUTPUT_DIR, models=HARD_CASE_MODELS, per_type=2)
else:
    HARD_CASE_REPORT = hard_cases.load_report(HARD_CASE_OUTPUT_DIR)

HARD_VIDEO_LIST = HARD_CASE_REPORT["cases"]
display(HARD_VIDEO_LIST[["case_id", "difficulty_label", "source_id", "native_video_id",
                         "scored_frames", "available_scored_frames", "source_frames", "recommended_frame"]]
        .rename(columns={"scored_frames": "assessed_frames"}))
print("Saved report:", HARD_CASE_REPORT["directory"])
print("All cases are validation videos. No training or new detector inference is run.")
'''
    stats = '''MOBILE_HARD_STATS = HARD_CASE_REPORT["mobile"]
display(MOBILE_HARD_STATS[["case_id", "evaluation_scope", "scored_frames", "AP50_95", "recall_pct", "precision_pct",
                          "TP", "FP", "FN", "FP_per_frame", "hard_recall_pct",
                          "empty_alarm_pct", "hard_GT", "low_hard_support"]]
        .style.format(precision=2, na_rep="—"))

# All four models are scored on exactly the same frames. Change the metric to
# "AP50_95", "hard_recall_pct", "FP_per_frame" or "empty_alarm_pct" as needed.
HARD_CASE_COMPARISON_METRIC = "recall_pct"
HARD_CASE_SELECTED = HARD_CASE_REPORT["metrics"].query("operating_point == 'selected'")
HARD_CASE_COMPARISON = HARD_CASE_SELECTED.pivot(
    index="case_id", columns="model", values=HARD_CASE_COMPARISON_METRIC)
HARD_CASE_COMPARISON = HARD_CASE_COMPARISON.reindex(HARD_VIDEO_LIST.case_id)
display(HARD_CASE_COMPARISON.rename(columns=hard_cases.MODEL_LABELS)
        .style.format(precision=2, na_rep="—"))
print("Metric:", HARD_CASE_COMPARISON_METRIC)
print("AP uses saved low-score predictions; fixed-threshold counts use each model's selected threshold.")
print("For empty cases, inspect empty_alarm_pct / empty_FP_per_frame. Hard-object recall is undefined.")

# Context only: these whole-video counts also include frames that fail the SM/CR
# geometry rules. They are deliberately separate from the main case statistics.
MOBILE_WHOLE_VIDEO_STATS = HARD_CASE_REPORT["whole_metrics"].query(
    "model == 'fasterrcnn_mobile' and operating_point == 'selected'")
display(MOBILE_WHOLE_VIDEO_STATS.loc[
    MOBILE_WHOLE_VIDEO_STATS.case_id.isin(["SM01", "SM02", "CR01", "CR02"]),
    ["case_id", "evaluation_scope", "scored_frames", "AP50_95", "recall_pct", "hard_recall_pct"]]
    .style.format(precision=2, na_rep="—"))
'''
    viewer = '''# This wraps dataset_from_manifest, prediction_source_from_records and
# compare_video from video_pipeline.viewer. video_viewer.ipynb need not be run.
if "hard_case_review" in globals():
    hard_case_review.close()
hard_case_review = hard_cases.DifficultVideoReview(
    HARD_CASE_REPORT, video_case=HARD_CASE_INITIAL_ID,
    full_context=HARD_CASE_FULL_CONTEXT, display_width=HARD_CASE_DISPLAY_WIDTH)
display(hard_case_review.ui)
'''
    shortcuts = '''# Optional shortcuts. The Case selector and native viewer controls do the same.
# hard_case_review.select_case("LL01")
# hard_case_review.show_model("fasterrcnn_mobile")
# hard_case_review.compare_models("fasterrcnn_mobile", "rfdetr_small")
# hard_case_review.viewer.jump_error("FN")
# hard_case_review.viewer.jump_error("FP")
# hard_case_review.viewer.seek(100)       # Exact original zero-based source frame.
# hard_case_review.viewer.watch_original()
# hard_case_review.viewer.screenshot()
# hard_case_review.viewer.export_clip(start_frame=0, end_frame=200)
# hard_case_review.close()
'''
    catalog = report['cases'][['case_id','difficulty_label','source_id','native_video_id','scored_frames','available_scored_frames','source_frames','recommended_frame']].rename(columns={'scored_frames':'assessed_frames'})
    mobile = report['mobile'][['case_id','evaluation_scope','scored_frames','AP50_95','recall_pct','precision_pct','TP','FP','FN','FP_per_frame','hard_recall_pct','empty_alarm_pct','hard_GT','low_hard_support']]
    selected = report['metrics'].query("operating_point == 'selected'")
    comparison = selected.pivot(index='case_id',columns='model',values='recall_pct').reindex(report['cases'].case_id).rename(columns=hard.MODEL_LABELS)
    comparison = comparison.reset_index()
    whole = report['whole_metrics'].query("model == 'fasterrcnn_mobile' and operating_point == 'selected'")
    whole = whole.loc[whole.case_id.isin(['SM01','SM02','CR01','CR02']),
        ['case_id','evaluation_scope','scored_frames','AP50_95','recall_pct','hard_recall_pct']]
    cells = [
        cell('markdown','''## 12A. Difficult validation videos — statistics and interactive review
This is a focused diagnostic study for the four shortlisted detectors, with **MobileNet**
as the main review target. Twelve distinct videos are selected: two per difficulty.
**Revision 2 replaces the SM/CR examples and measures them on exact non-overlapping-box
frame subsets.** The previous mixed cases remain saved in `difficult_video_cases_v1`.
The report and viewer reuse the existing prediction caches; no training or new GPU
inference is required. Run this section independently of sections 9–12 once its saved
report exists. The standalone video_viewer notebook is not an execution dependency.

The first statistics and comparison tables below have already been populated. To open
the interactive viewer, run the setup, load/report and viewer cells in this section.
'''),
        cell('code',setup),
        cell('markdown','''### Case definitions and limits
- **SM:** one or two GT boxes, no positive box intersections, and at least one box
  below 1% of image area. Small targets must be away from the outer 1% image margin.
  The selected clips have been visually checked; size alone does not prove distance or age.
- **CR:** at least three GT chimps and no positive intersections between their boxes.
  This isolates multiple animals from box overlap; vegetation/shadows/edges can still matter.
- **OV:** two GT boxes overlap by at least 30% of the smaller box's area. This is
  an overlap/contact proxy, not a verified occlusion annotation.
- **ED:** a GT box reaches the outer 1% image margin. This is an edge proxy.
- **LL:** three sampled frames have low average luminance, or are near-monochrome
  and dim. This video-level proxy needs visual confirmation; it is not a per-frame night label.
- **BG:** clips contain at least 30 GT-empty scored frames; examples prioritise
  MobileNet's unmatched detections in those frames. Verify native annotation coverage visually.

SM/CR are fixed, visually reviewed replacements selected for clearer geometry. Both SM
clips are PanAf and belong to different recording groups; CR contains one clip per source.
The other eight cases retain the prior MobileNet-failure selection. All video IDs remain
unique, and each pair has distinct recording components. Related clips across categories
can share a recording; `component_uid` remains in the saved catalog. These are **purposeful
diagnostics**, not an unbiased benchmark or untouched final test.

The main SM/CR statistics use only frames meeting those rules. The catalog distinguishes
`assessed_frames` from `available_scored_frames`. Other categories use all native scored
frames. `whole_video_metrics.csv` preserves full-video context, and `evaluation_frames.csv`
records the exact assessed frames. ChimpACT is sparse; no interpolation is performed.
'''),
        cell('code',load,[table(catalog),dict(output_type='stream',name='stdout',text=f'Saved CPU diagnostic report: {report["directory"]}\n12 validation clips; original datasets, checkpoints and histories remain unchanged.\n')]),
        cell('markdown','''### Read the statistics
`AP50_95` is COCO mAP on the explicitly assessed frames using saved low-score predictions
(0–100). For SM/CR this is **subset AP**, not whole-video AP. The separate whole-video
table is contextual and can include other difficulties.
Precision, recall, TP/FP/FN and FP/frame use each model's **section-9 selected threshold**.
The 0.20 equal-source mean FP/frame budget is illustrative; it is not enforced on each
difficult clip separately. A nonzero AP and zero recall at a strict threshold can both be valid.

`hard_recall_pct` matches predictions against **all** GT before selecting the difficult
objects. For LL it covers the whole scored video because the lighting proxy is video-level.
For BG the relevant quantities are `empty_alarm_pct` and `empty_FP_per_frame`; object recall
on GT-empty frames is undefined. `low_hard_support` flags fewer than 30 target box observations.
Counts are box/frame observations, not independent chimp identities or independent scenes.
The full `metrics.csv` also contains a separate common-confidence-0.5 comparison.

**Initial visual checks:** BG01 frame 29 has apparent animal/body-part content despite
having no native GT boxes. Its 39.33% alarm rate is an unmatched-prediction statistic
against those annotations, **not proof that all those detections are background errors**.
Inspect annotation completeness and the whole sequence before drawing that conclusion.
Some ChimpACT boxes are small or nested, so check individual annotated animals before
interpreting every missed box as a separate visible chimp. LL01 is visibly monochrome
night footage; its zero recall is at MobileNet's strict 0.90 threshold, while its AP is
nonzero. Common-confidence mode helps distinguish thresholding from localisation failure.

Saved verification screenshots and frame-alignment checks are in the report's
`verification/` folder. These spot checks do not certify annotation quality throughout a clip.
'''),
        cell('code',stats,[table(mobile),table(comparison),table(whole),dict(output_type='stream',name='stdout',text='Main tables use the assessed case frames. The final four-row table is whole-video context. Comparison metric: recall_pct at reported per-model thresholds.\n')]),
        cell('markdown','''### Inspect the selected videos with the existing viewer
Choose a case; the viewer starts at a frame showing the selected condition/error.
**GT vs MobileNet** is the default. The Left/Right menus can compare any loaded models,
including RF-DETR Small. In reported-threshold mode, each prediction source is prefiltered
at its own score threshold; the shared confidence slider is hidden to avoid applying an
unfair common cutoff. Choose common-confidence mode for an explicitly exploratory view.

Use exact **Shared** navigation, FN/FP jumps and box crops. By default, only the assessed
frames are selectable, so the SM/CR review stays on the same subset as its statistics.
Enable **Allow raw context outside case subset** to inspect other source frames as raw
context. Labels/predictions outside the subset are deliberately not loaded in this view,
even where native annotations exist. Watch-original opens continuous video playback.
No track IDs or actions are fabricated for this detector review. Watch-original playback,
screenshots and clip export use the reusable video_pipeline.viewer functions. Exports stay
inside this report's `viewer_exports` folder. Re-running the cell closes the old decoder.
'''),
        cell('code',viewer),cell('code',shortcuts),
    ]
    path = PROJECT/'notebooks/detector_model_comparison.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    notebook['cells'] = [c for c in notebook['cells'] if c.get('metadata',{}).get('owner')!='detector_difficult_cases_v1']
    position = next(i for i,c in enumerate(notebook['cells']) if ''.join(c.get('source',[])).startswith('## 13.'))
    notebook['cells'][position:position] = cells
    payload=(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n').encode('utf-8')
    hard.bench.rf.atomic_write(path,lambda p:p.write_bytes(payload))
    print('Updated notebook section 12A:',path,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--analysis',type=Path,default=PROJECT/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b')
    args=parser.parse_args()
    report=hard.build_report(args.analysis)
    update_notebook(report)
    print(report['mobile'][['case_id','native_video_id','recall_pct','FP_per_frame','hard_recall_pct','empty_alarm_pct']].to_string(index=False),flush=True)


if __name__=='__main__':main()
