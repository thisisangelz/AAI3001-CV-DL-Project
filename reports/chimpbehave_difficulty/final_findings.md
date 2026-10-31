# ChimpBehave difficulty audit: final findings

The agreed two-set review is complete: 40 clips from 40 distinct segments and 40 distinct source recordings. This is a difficulty-screening audit of ChimpBehave only. No source videos, labels, official folds or merged dataset files were changed. No clips were excluded.

## Deliverables and interpretation

- final_review_table.csv: all 40 reviewed clips, observations, recorded concerns, recommendations and all five original fold assignments.
- final_reviewed_concerns.csv: the 19 rows with at least one recorded concern or characteristic. These are not 19 confirmed bad examples or model failures. V10 records a visible action transition with supporting label evidence.
- final_analysis.json: counts, screening settings and limitations.
- final_provenance.json: input and output SHA-256 hashes for checking which source records produced this report.

P01-P20 identify the initial pilot; V01-V20 identify the fresh validation review. A clip is a short model-input interval, a segment is its parent annotated interval, and a source recording can contain many segments. The CSV keeps all three identifiers.

## Screening method

The saved scan covered 9,187 clips. It recorded 0 clips with implemented technical-check failures and 888 review candidates. Zero technical flags does not establish absence of all visual, annotation or leakage problems.

The code measured sharpness with Laplacian variance, image-to-image motion, annotation geometry, frame/decode validity and extreme brightness/darkness. Quality measurements sampled frames 0, 5, 10, 15 and 19 of each 20-frame clip. Sharpness and dynamic-action motion flags used the bottom 5% within the relevant existing action label. Ground-truth labels helped interpret measurements; this was not a trained difficulty model. No Cleanlab or classifier predictions were used.

| Automatic warning | Flagged clips |
|---|---:|
| relatively_low_sharpness_for_label | 463 |
| conflicting_label_boundary_interval | 207 |
| annotation_crosses_image_boundary | 223 |
| relatively_little_visual_motion_for_dynamic_label | 53 |

Warning counts overlap. Low relative sharpness or motion selects a tail of the dataset even when actions remain recognizable. A box crossing an image edge does not establish actual body truncation. Shared annotation boundaries do not establish an incorrect action.

## Initial pilot: primary-warning usefulness

Twenty clips were chosen from different sources/segments, with five examples per primary warning and varied labels. This was deliberate selection, not a random prevalence sample. The reviewer judged the selected primary warning acceptable in 16 clips and a real problem in 4. A primary warning judged acceptable can coexist with a separate occlusion or label concern.

| Primary warning | Acceptable | Real problem |
|---|---:|---:|
| relatively_low_sharpness_for_label | 5 | 0 |
| annotation_crosses_image_boundary | 5 | 0 |
| conflicting_label_boundary_interval | 3 | 2 |
| relatively_little_visual_motion_for_dynamic_label | 3 | 2 |

- P07: persistent upper-body occlusion. Climbing evidence was reported only in the longer context, not in the short clip.
- P08: standing in the short clip, walking later in the context; about one third of the body obscured. The walking label needs timing review.
- P14: supplied label hanging, but the reviewer describes climbing upwards. This separate concern remains despite an acceptable image-boundary warning.
- P16: substantial front-half occlusion, but stepping and body displacement remain visible in the short clip. Occlusion alone does not justify exclusion.
- P19: a clearly visible sitting-to-horizontal-jump transition. The supplied label is running; jumping is not a separate class in this seven-label package. The correct treatment requires action-definition review.
- P20: no upward movement reported in the short clip, despite climbing in the context. Good visibility does not resolve missing short-clip label evidence.

## Fresh validation review

Seed 42 selected 10 flagged and 10 unflagged clips from 20 sources not used in the pilot, then mixed presentation order. Screening-group assignments were kept separate until all reviews were complete. Existing labels and context videos were available to the reviewer.

| Recorded assessment | Flagged (10) | Unflagged (10) |
|---|---:|---:|
| No visibility difficulty reported | 5 | 8 |
| Mild visibility difficulty | 4 | 1 |
| Substantial visibility difficulty | 1 | 1 |
| Supplied action evidence present | 9 | 10 |
| Supplied action evidence unclear | 1 | 0 |

V14 was unflagged yet had approximately half its body hidden behind a wall. V03 also had unflagged partial wall occlusion. The screening therefore does not cover all occlusion concerns. Both sitting actions remained recognizable to the reviewer. Flagged V12 had substantial occlusion but sitting was identifiable from the short clip alone.

V02 was unobstructed but showed apparent standing in the short clips and climbing in the context, leaving the supplied walking label uncertain. V10 showed the onset of climbing in the short interval; its transition is an observed characteristic, not itself a fault. V18 had confirmed image-edge leg truncation. V19 had partial head occlusion and slight reported camera shake.

The groups have different action mixtures:
- Flagged: climbing_down 1, sitting 3, standing 1, walking 5.
- Unflagged: climbing_up 1, sitting 7, standing 1, walking 1.

These are quota-selected groups with one clip per source, not representative random samples. Do not interpret the comparison as model accuracy, screening precision/recall or dataset-wide difficulty prevalence. Running and hanging were absent from this fresh review.

## Reviewed concern and characteristic table

This compact view shows fold 1 only. Both CSV tables preserve the exact assignments for folds 1-5. No validation membership was supplied in the original fold files; the table does not invent one.

| Review | Existing label | Fold 1 | Visibility severity recorded | Concern or characteristic |
|---|---|---|---|---|
| P06 | hanging | train | not_recorded | object_occlusion |
| P07 | climbing_up | test | substantial | object_occlusion; action_transition; label_concern; temporal_context_mismatch |
| P08 | walking | train | mild | object_occlusion; label_concern; temporal_context_mismatch |
| P10 | running | train | not_recorded | possible_target_cut_off |
| P12 | climbing_up | train | not_recorded | object_occlusion |
| P14 | hanging | train | not_recorded | label_concern |
| P16 | walking | train | substantial | object_occlusion |
| P18 | climbing_down | train | not_recorded | object_occlusion |
| P19 | running | test | none | action_transition; label_concern; possible_unrepresented_action |
| P20 | climbing_up | train | none | temporal_context_mismatch; label_concern |
| V02 | walking | train | none | temporal_context_mismatch; label_concern |
| V03 | sitting | train | mild | object_occlusion |
| V06 | walking | train | mild | object_occlusion |
| V10 | climbing_up | train | none | action_transition |
| V12 | sitting | train | substantial | object_occlusion |
| V14 | sitting | train | substantial | object_occlusion |
| V16 | climbing_down | train | mild | partial_occlusion_unspecified |
| V18 | walking | test | mild | target_cut_off |
| V19 | standing | train | mild | object_occlusion; camera_shake |

Categories overlap. The source observations and notes remain in the full CSV. A missing structured severity or evidence field means not recorded, not a negative finding.

## Recommended disposition

1. Keep the original dataset unchanged. Preserve useful occluded or partially truncated examples when the action remains visible; do not remove all 888 candidates or all 19 rows above.
2. Retain concern/visibility tags as separate metadata. Substantial occlusion and action recognizability are different measurements.
3. Keep P07, P08, P14, P19, P20 and V02 pending annotation/timing or action-definition adjudication. Do not automatically relabel them using context or model suggestions.
4. Treat short-clip evidence as the basis for a short-clip model. Longer context explains transitions but cannot supply movement absent from the actual input interval.
5. Use the existing folds only as recorded membership. If a future experiment needs a new train/validation/test partition, decide it separately after review and group related clips by source; this audit creates no new splits.
6. Improve any future screen with a targeted occlusion/overlap/tracking check if required. Current sharpness, motion and box-boundary rules are partial screening aids; V14 shows an occlusion miss.
7. If the team later wants to claim model difficulty, evaluate held-out model predictions and compare errors with these tags after freezing audit decisions. This audit has not measured model failures.
8. Stop manual review at the agreed 40 clips. No third set is planned. Further checks require a specific new question rather than an open-ended review loop.

## Limitations and reproducibility

This aggregation uses the saved human-review records; it does not independently verify the videos. The CSVs reflect one reviewer, with observations structured by the assistant. Visibility severity is descriptive, not a calibrated probability. Nine pilot entries lack an explicit structured assessment-basis field and fifteen lack a separate severity field; their narrative observations were preserved without inventing missing values.

The automatic screen does not establish overlapping-chimp frequency, target-box/tracking correctness, watermark/background shortcuts, source overlap or a leakage-free dataset. No model predictions or Cleanlab results were imported from earlier experiments.

To reproduce the aggregation: use the exact input files and hashes in final_provenance.json; identify rows by review set and review_number; join validation screening groups by review_number and verify clip_name; copy observations and official folds; select concern rows where semicolon-separated problem_types is nonempty; count categories with overlap; count warning_decision only for the pilot primary-warning table. Keep missing structured fields as not_recorded. Recommendations are advisory and do not alter source records.

The saved scan archive fingerprint is d2066ec29b4fc8598fac26242e4a507d4928242b832f1275d64eedccf04f73f6. This report carries that recorded fingerprint; it does not rehash the archive or reopen the videos.

Input paths and hashes, selection seed, measurement settings and script fingerprints are recorded in the JSON files. All input files were hash-checked before report publication.
