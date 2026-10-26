# ChimpBehave post-audit follow-up

Scope: ChimpBehave only. Created 2026-10-23T10:26:27.991462+00:00. Seed 42. Reused the completed first audit; **did not rerun the full audit, full decode or pHash search**. Sources, native folds and all first-audit outputs are read-only. This package creates review evidence and a second evaluation **proposal**, not a cleaned dataset. Reviewer decision/notes columns remain blank for the team.

## 1. Executive Summary

| Issue | Severity | Status | Evidence | Next action |
|---|---|---|---|---|
| Native within-fold recording dependence | HIGH | CONFIRMED | {'1': 7, '2': 12, '3': 15, '4': 17, '5': 10} | Keep benchmark separate from proposed unseen-recording evaluation |
| Exact versus similar inputs | MEDIUM | CANDIDATE | 42 curated cases, zero exact selected RGB pairs, zero exact file pairs | Review images; low pHash is not a duplicate/leakage verdict |
| Raw OOB geometry | MEDIUM | CONFIRMED | {'MODERATE': 1100, 'MILD': 469, 'SEVERE': 124} | Approve a derivative handling policy after severe-case review |
| Exact duplicate source rows | LOW | CONFIRMED | 2 extra rows, zero conflicts | Unique derivative indices only, keep raw labels unchanged |
| Native missing OOF coverage | MEDIUM | CONFIRMED | 12 always-training miniclips | Do not substitute training confidence for held-out evidence |
| Recording-grouped alternative | INFORMATIONAL | PROPOSAL ONLY | 50 prefixes, 9187/9187 test once, zero prefix overlap | Review and approve before any modelling |
| Rare class support | HIGH | CONFIRMED | hanging;climbing_up;climbing_down;running | Report per-class support and recording concentration |

## 2. Cross-Fold Review

`CROSS_FOLD_REVIEW.csv` contains **42** nonredundant source-event pairs: **{'OVERLAPPING_SOURCE_INTERVAL': 5, 'ADJACENT_SOURCE_INTERVAL': 12, 'VISUAL_SIMILARITY_CANDIDATE': 16, 'PARENT_SEQUENCE_DEPENDENCE': 9}**. Priorities: all five crossing one-frame overlaps, 12 representative crossing adjacency cases, eight pHash-distance-zero cases, eight lowest nonzero candidates, then same-original/shared-recording context cases. One selected native fold per physical source-event pair avoids repeated presentation of the same pair just because it crosses two folds. All pairs have verified opposite roles **within the same native fold**, not merely normal CV rotation. Similarity pHash was recomputed only for these shortlisted frame pairs, not a dataset search. The prior bounded nearest-neighbour candidate set is not the universe of all near-duplicate footage.

Every pair has a lossless PNG under `cross_fold_visual_review/`, with source-local frame/time, native label, fold, role, recording prefix, interval relation and pHash. Unscaled source RGB panels are pasted at 1:1 into visibly labelled AUDIT margins; no source frame is resized/altered in individual pair sheets. Scaled navigation overviews are explicitly marked. `CROSS_FOLD_VISUAL_REVIEW_INDEX.csv` records the corresponding raw decoded RGB hashes.

Exact full-file video/miniclip duplicates remain **0**, inherited from the exhaustive first-audit hashes. Exact RGB among these selected frame pairs: **0**. The absence is bounded to selected/sampled pixels, not proof against all repeated content. Low pHash remains **MEDIUM / CANDIDATE**, not automatically LEAKAGE or EXACT_DUPLICATE. Interval and prefix categories describe confirmed structure, not a final label-quality decision.

Targeted visual inspection covered all 42 cross-fold pairs, all 11 source-boundary overlap pairs and all 32 OOB examples through labelled scaled overview sheets, with full-resolution lossless individual PNGs available for team review. Several pairs show strongly similar enclosure context or poses, including stationary/hanging scenes, but no selected exact RGB match was found computationally. Boundary pairs often have different framing despite a shared lineage source index, so source-interval overlap is not identical cropped input. Different whole-clip labels at a boundary remain candidate transition ambiguity rather than a confirmed wrong label. OOB examples show real edge truncation of visible chimps; severe examples include a chimp exiting the right edge and boxes extending past the left edge. Small overshoots do not justify declaring an example unusable. Blur/combing, enclosure poles and physical occlusion are visible in some source frames. The red raw-box and blue image-boundary overlays make overshoot visible on the extended grey AUDIT canvas. No box or source video was changed. These observations do not replace the team's adjudication: reviewer_decision and reviewer_notes remain blank in both review CSVs.

## 3. Bounding-Box Review

MILD **469**, MODERATE **1100**, SEVERE **124**, FULLY_OUTSIDE **0**, total **1693** primary OOB boxes across 124 original segments. None has a majority of its area outside. Maximum outside fraction 32.84%; maximum edge overshoot 164.89px.

These are descriptive review thresholds, not biological/statistical quality cutoffs. Evaluated in this order:

1. FULLY_OUTSIDE: zero visible area / outside fraction >=1 (none observed).
2. IN_BOUNDS: no overshoot and outside fraction <=0 (not present in the OOB input).
3. SEVERE: maximum edge overshoot **>50px OR outside-area fraction >=10%**.
4. MILD: maximum edge overshoot **<=2px**, below the severe fraction threshold.
5. MODERATE: remaining OOB, therefore **>2px and <=50px with outside fraction <10%**.

The severe fraction rule takes precedence even for a tiny box with <=2px overshoot; all current mild cases are below 10%. A 50px overshoot with <10% outside is moderate; exactly 10% is severe. These fixed pixel thresholds apply to this source's 1920x1080 frames and should not be transferred blindly to another resolution. The first audit's `serious_>2px` label was just an overshoot bin; the current moderate/severe subdivision does not imply new corrupted boxes.


All 1693 primary OOB records are in `BBOX_OOB_REVIEW.csv`. Selected **32** visual cases: **{'SEVERE': 8, 'MILD': 12, 'MODERATE': 12}**, covering available labels, strongest fractions, strongest pixel overshoots and different source events. Each selected coordinate was reconfirmed against its raw JSON and original-local frame. Red raw boxes and blue image boundary are review overlays on extended grey canvases, not clipped/corrected annotations. Worst measurements are not asserted to be unusable. `BBOX_POLICY_OPTIONS.md` compares raw-preserving A, derivative-crop-only B and severity-drop C. Prefer B only for later approved derivative generation; no option was applied. The hypothetical C exposure is tabulated by class, not executed.

## 4. Duplicate Labels

**2 exact extra rows**, **0 conflicting sample assignments**, **1023 source rows versus 1021 unique labelled source segments**. A row-iterating loader could overweight repeats; a unique-ID/physical-file index need not. `DUPLICATE_LABEL_POLICY.md` gives exact sample IDs and source line numbers. Proposed future exact-row deduplication is an index policy, not a modification to labels.csv and not an implementation silently applied to a training loader.

## 5. Never-Held-Out Samples

**12** native samples train in all five folds and test in none. Native test concatenation therefore covers **9175/9187**. `NEVER_HELD_OUT_POLICY.md` lists all 12 with native memberships and proposed test folds. No samples were deleted or forced into official test folds. The alternative assigns every eligible clip once, so the 12 acquire a possible future held-out role naturally with their recording group. No probabilities were generated.

## 6. Native vs Parent-Grouped CV

| protocol | fold | test_groups | train_groups | train_miniclips | test_miniclips | test_fraction | parent_overlap_count |
|---|---|---|---|---|---|---|---|
| native_full | 1 | 15 | 42 | 7352 | 1835 | 0.1997387612931316 | 7 |
| native_full | 2 | 15 | 47 | 7352 | 1835 | 0.1997387612931316 | 12 |
| native_full | 3 | 17 | 48 | 7352 | 1835 | 0.1997387612931316 | 15 |
| native_full | 4 | 19 | 48 | 7352 | 1835 | 0.1997387612931316 | 17 |
| native_full | 5 | 18 | 42 | 7352 | 1835 | 0.1997387612931316 | 10 |
| parent_grouped_5fold_proposal | 1 | 9 | 41 | 7257 | 1930 | 0.21007946010667247 | 0 |
| parent_grouped_5fold_proposal | 2 | 10 | 40 | 7324 | 1863 | 0.20278654620659628 | 0 |
| parent_grouped_5fold_proposal | 3 | 12 | 38 | 7395 | 1792 | 0.19505823446173942 | 0 |
| parent_grouped_5fold_proposal | 4 | 10 | 40 | 7359 | 1828 | 0.19897681506476542 | 0 |
| parent_grouped_5fold_proposal | 5 | 9 | 41 | 7413 | 1774 | 0.1930989441602264 | 0 |

The proposal holds each of **50 prefixes** out exactly once. Parent overlap **0/0/0/0/0**, test-once coverage **9187/9187**, training-four-times coverage **9187/9187**, never-held-out **0**. Fold test sizes **1774..1930** and test group counts **9..12**. No validation split. The search explored 32 deterministic starts with up to 6000 swaps/moves each; objective components, candidate losses and limitations are recorded. This is not a proof of optimality and uses no model scores.

`NATIVE_VS_PARENT_GROUPED.md` explains tradeoffs. Official/native comparability and unseen-recording-context generalisation are different questions. This proposal does not replace native folds or establish unseen-subject performance. There are nine apparent subject tokens; five subject-grouped folds are numerically possible, but hanging/running each have only four supporting tokens, so five positive subject-disjoint test folds for all classes are impossible. No subject-grouped split was created.

## 7. Class Feasibility

| native_label | miniclips | supporting_original_segments_with_miniclips | recording_prefixes | apparent_subject_tokens | native_train_counts | native_test_counts | grouped_train_counts | grouped_test_counts | grouped_positive_test_folds | descriptive_category |
|---|---|---|---|---|---|---|---|---|---|---|
| sitting | 7090 | 401 | 48 | 9 | 5672;5672;5672;5672;5672 | 1418;1418;1418;1418;1418 | 5590;5641;5687;5684;5758 | 1500;1449;1403;1406;1332 | 5 | ADEQUATE |
| standing | 993 | 139 | 35 | 8 | 795;795;795;795;795 | 198;198;198;198;198 | 795;795;815;772;795 | 198;198;178;221;198 | 5 | ADEQUATE |
| walking | 907 | 290 | 48 | 9 | 726;726;726;726;726 | 181;181;181;181;181 | 729;726;718;731;724 | 178;181;189;176;183 | 5 | ADEQUATE |
| hanging | 100 | 21 | 8 | 4 | 80;80;80;80;80 | 20;20;20;20;20 | 73;79;93;95;60 | 27;21;7;5;40 | 5 | VERY_LIMITED |
| climbing_up | 49 | 21 | 14 | 6 | 40;40;40;40;40 | 9;9;9;9;9 | 38;41;40;40;37 | 11;8;9;9;12 | 5 | VERY_LIMITED |
| climbing_down | 23 | 13 | 11 | 6 | 19;19;19;19;19 | 4;4;4;4;4 | 19;19;19;18;17 | 4;4;4;5;6 | 5 | VERY_LIMITED |
| running | 25 | 10 | 6 | 4 | 20;20;20;20;20 | 5;5;5;5;5 | 13;23;23;19;22 | 12;2;2;6;3 | 5 | VERY_LIMITED |

The ordered, explicitly descriptive support heuristics are in `CLASS_FEASIBILITY_REPORT.md`. All seven labels are present in all proposed test folds, but **hanging; climbing_up; climbing_down; running** remain very limited. Running contributes only 25 clips across six recordings, with half effectively concentrated in one parent (12/25), producing test counts 12,2,2,6,3 in this proposal. Hanging's largest recording supplies 40/100. More balanced native clip counts do not establish independent events. No class was removed or mapped to another taxonomy.

## 8. Source-Interval Overlaps

`SOURCE_INTERVAL_REVIEW.md` and its CSV review all **11** one-frame overlap pairs; **5** cross a native boundary. Both decoded boundary slots exist in every pair (left miniclip frame 19, right frame 0) and correspond to the common source index under the audited provenance. Targeted original/miniclip RGB equality counts are **0 / 0** respectively. Separate crop/resize/encoding domains make filename interval overlap different from exact duplicated input. Transition ambiguity is **MEDIUM / CANDIDATE**, not automatically a wrong action label. Twelve of the 24 existing crossing adjacent pairs are included in the curated set; no source-interval search was repeated.

## 9. Recommendations Before Training

1. **HIGH:** Decide whether to approve the recording-grouped proposal for unseen-recording evaluation/OOF, retaining official native benchmarks separately. Freeze the assignment before any model-score-based choices.
2. **HIGH:** Acknowledge weak rare-class support. Report class/recording support and fold variability; do not discard rare actions to improve headline scores.
3. **MEDIUM:** Team review the 42 pair sheets, all 11 overlap cases and 32 OOB images. Leave digital adjudication explicit in the blank reviewer columns. Approve any derivative bbox policy separately; no automatic clipping/deletion.
4. **LOW:** Approve exact-row handling for a future unique-ID training index, with raw-row lineage. Keep labels.csv and original geometry immutable.
5. **MEDIUM:** Later generate genuinely recording-grouped held-out probabilities only after protocol approval. `NEXT_STEP_CLEANLAB.md` requires stable unique IDs, fixed native order 0..6 and aligned N x 7 probabilities. Cleanlab and inference remain deferred.

### Inputs, reproducibility and preservation

Only ChimpBehave evidence under `C:\Users\user\Desktop\AAI\AAI Y2T1\CVDL\AAI3001-CV-DL-Project\data_audit\chimpbehave_individual` and selected ChimpBehave source frames/bboxes were used. Existing report, shortlist, parent overlap/coverage/mapping/intervals, near candidates, OOB/duplicate-label rows and class distributions were read. No harmonised tables or other dataset contents were used. The first audit's unrelated-metadata exclusions are retained before source traversal. Integrity snapshot covers **30610 files** across native sources (including archives/acquisition sidecars) and **every first-audit output**, including 19k sampled/review images. Current after-task status: **PASS**; `SOURCE_INTEGRITY.json` records content SHA-256, size, mtime and membership before/after. No source cleaning, label edits, recropping/re-encoding of videos, fold mutation, rare-class removal, model training or Cleanlab occurred.

Code `scripts/post_audit_chimpbehave.py`, tests `tests/test_post_audit_chimpbehave.py`. Phases snapshot -> analysis -> reports -> finalize. Snapshot/analysis refuse silently replacing prior outputs. This package is for proposal/review; native source files and the first audit are never output destinations.
