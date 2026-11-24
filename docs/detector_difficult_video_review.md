# Difficult validation videos in the detector comparison

Notebook section **12A** selects and scores twelve distinct validation clips, two
per difficulty, and opens them through the existing `video_pipeline.viewer` API.
It is a diagnostic extension of the frozen seven-model comparison, not a new
dataset split or an independent test. Source datasets and trained checkpoints
are read-only. No detector inference or training is required.

## Open the saved results

Run the setup cell and the load/report cell in section 12A, then its statistics
and viewer cells. Sections 9–12 do not need to be rerun. The report was built in
advance and survives closing the kernel. The viewer itself requires a live
notebook kernel with the same dependencies as `video_viewer.ipynb`; that example
notebook is not an execution dependency.

The default report lives beneath the selected comparison analysis:

`difficult_video_cases_v2/`

Revision 2 replaces the four SM/CR cases with visually reviewed examples whose
assessed frames have no intersecting GT boxes. The previous mixed-difficulty
report remains in `difficult_video_cases_v1/`; its case IDs and statistics should
not be confused with this revision.

It contains the catalog, complete metrics, a MobileNet summary, scored-frame
manifests, per-video prediction exports, selection inventories and hashed
provenance. `README.md` inside the report lists the chosen video IDs and summary
statistics. `metrics.csv` retains both selected-threshold and common-0.5 counts.
It uses the exact assessed case frames. `whole_video_metrics.csv` separately
retains context from all available native scored frames in each selected video.

## Constants

| Constant | Purpose |
| --- | --- |
| `HARD_CASE_ANALYSIS_ROOT` | Frozen comparison supplying the input manifests and model caches. |
| `HARD_CASE_OUTPUT_DIR` | Derived diagnostic report; keep it inside this analysis. |
| `HARD_CASE_MODELS` | Defaults to MobileNet, YOLO26 Nano, ResNet-50 v2 and RF-DETR Small. MobileNet is required for discovery. |
| `RUN_BUILD_HARD_CASE_REPORTS` | Leave False to read existing results. True builds a missing report on CPU. |
| `HARD_CASE_INITIAL_ID` | The case opened initially; default `CR01`. |
| `HARD_CASE_FULL_CONTEXT` | Defaults False so navigation stays on assessed frames. True permits raw context outside the assessed subset, without loading excluded GT/predictions. |
| `HARD_CASE_DISPLAY_WIDTH` | Viewer width; default 1120. |
| `HARD_CASE_COMPARISON_METRIC` | Pivot-table value, for example `recall_pct`, `AP50_95`, `hard_recall_pct`, `FP_per_frame` or `empty_alarm_pct`. |

Changing selection/metric code, inputs or models requires a new output folder;
the configuration guard prevents silent mixing. Existing complete reports are
loaded without repeating expensive scoring. `tools/append_detector_difficult_cases.py`
can build the report and recreate only its owned notebook section.

## Definitions and selection

- **SM:** one or two GT boxes, no positive box intersections, and at least one
  box below 1% of image area. All small targets must be away from the outer 1%
  image margin. This is a size proxy, not a verified distance or age label.
- **CR:** at least three GT boxes and no positive box intersections.
- **OV:** box intersection covers at least 30% of the smaller box's area.
- **ED:** a box reaches the outer 1% image margin.
- **LL:** low luminance, or dim near-monochrome content, in three evenly spaced
  sampled frames. This is a video-level photometric proxy needing visual review.
- **BG:** at least thirty scored frames have native empty GT; selection favours
  MobileNet's unmatched predictions on those frames.

The revised SM/CR examples are fixed after visual review. SM01 is `BpmRf39Jin`
(starts at frame 1); SM02 is `iHoQnejOQm` (frame 0). They belong to different
recording groups. The previously suggested `lZ92AFz6sT` shares SET-09 with
`BpmRf39Jin`, so it is not the second example. CR01 is
`Azibo_ObsChimp_2017_05_27_b_clip_4000_5000` (frame 600), and CR02 is `pbMMPocj0m`
(frame 299). Other categories retain the previous error-focused examples.
Videos are unique across categories and each pair uses distinct recording
components. Different categories may share a recording component, so twelve
clips do not imply twelve independent recordings.

These are deliberately difficult/error-focused examples. Their average score is
not a new overall validation estimate. Geometry alone cannot establish true
occlusion, age or animal visibility. Boxes near an edge need not be truncated.

## Statistics

Main SM/CR metrics cover only native scored frames meeting the revised rules.
Other cases use all available native scored frames in their videos. The catalog
distinguishes assessed `scored_frames` from `available_scored_frames` and total
`source_frames`. `evaluation_frames.csv` records exact assessed rows;
`selected_frames.csv` retains all native scored rows for the selected videos.
Native empty annotations require visual confirmation of completeness.
Intermediate raw frames do not create extra labels or detector observations.

AP50–95/AP50/AP75 use all saved low-score predictions and are expressed on a
0–100 scale. For SM/CR these are subset AP values, not whole-video AP. The
separate whole-video table includes other conditions and must be labelled as
context. Fixed-threshold precision/recall/F1 and TP/FP/FN use the selected
operating point (or the separately named common-0.5 mode). Matching uses IoU
at least 0.5 and includes all GT before slicing difficult objects. Consequently,
other correctly detected animals do not become false positives in a size slice.

For LL, hard-object recall covers the whole scored clip because lighting is a
video-level proxy. For BG, hard-object recall is undefined; use
`empty_alarm_pct` and `empty_FP_per_frame`. A clip can also contain positive
frames, whose ordinary recall remains defined. Counts are box observations,
not distinct chimp identities. Support below thirty hard objects is flagged.

The illustrative 0.20 equal-source mean FP/frame constraint comes from section 9.
It is not enforced separately on these purposively selected clips and is not a
project acceptance requirement. A positive AP with zero recall at a strict
display threshold is possible and is not a contradiction.

## Viewer

The Case selector opens the video at a relevant assessed frame. Default
navigation stays inside the assessed subset. Previous/next case,
native source-panel menus, exact shared-frame navigation, FN/FP jumps, box crops,
watch-original playback, screenshots and clip export reuse the existing viewer.
Recreating or switching the viewer closes its previous decoder.

In reported-threshold mode, each detector is prefiltered at its own saved score
threshold and the common confidence slider is hidden. Thus model-to-model views
do not impose an unfair shared score cutoff. Common-confidence mode is explicitly
exploratory; the saved tables retain their named operating points.

No actions or persistent IDs are fabricated for this detection review. Optional
raw context outside the subset has no loaded GT/predictions, including native
scored rows deliberately excluded by the case rule. Coverage messages describe
what is loaded, not proof that native annotations never existed. Default hold is zero. Any optional
bounded-hold mode in the native viewer remains an approximation, not additional
GT or predictions and not a source of extra diagnostic counts.

When a model appears to find an unlabelled chimp, flag a potential annotation
issue instead of assuming the unmatched prediction is wrong. Corrections belong
in a separately versioned dataset release. Do not train on these validation
examples while claiming the original held-out validation protocol is unchanged.

Initial visual review found apparent animal/body-part content in BG01 frame 29,
although its native GT contains no boxes. Its 39.33% GT-empty-frame alarm rate
therefore needs an annotation-completeness audit before being interpreted as a
background false-positive rate. The old CR02 (`HgfBn8AhP0`, retained in v1) also
had unmatched detections in 17 of its 18 GT-empty frames. Some ChimpACT boxes are small
or nested; inspect their correspondence to individual animals. LL01 is visibly
monochrome night footage. Its zero recall at confidence 0.90 does not mean it has
no lower-confidence detections; its AP remains nonzero.

## Verification

`tests/test_detector_difficult_cases.py` checks deterministic two-per-type
selection, exclusion of intersecting boxes from refined cases, full-GT matching
before hard-object slicing, undefined empty-object
recall, sparse viewer coverage, score floors and absence of fabricated IDs.
The actual generated cases are also checked against source video hashes and
saved prediction identities before report completion.
`tools/verify_detector_difficult_cases.py` additionally decodes all twelve actual
videos at their recommended frames, compares them with frozen frame JPEGs,
checks the viewer's TP/FP/FN against the report, and exercises score modes,
model panels, raw/sparse context and decoder cleanup. Seven screenshots and the
verification results are saved beneath the report's `verification/` directory.
