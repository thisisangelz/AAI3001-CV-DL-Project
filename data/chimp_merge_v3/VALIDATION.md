# Chimp Merge v3 validation

Final selected build: `c94a42ccc5d176c515e19327656287bc67e18b180f907108293194b1188efa6d`.

Protocol: `chimp_merge_v3_recording_holdout_action16_background_v2`. Target 70/15/15; original source split labels are provenance only. No old checkpoints or model test scores enter assignment.

## Actual assignment

| Source | Train videos | Validation videos | Test videos | Excluded videos |
|---|---:|---:|---:|---:|
| chimpact | 115 | 19 | 29 | 0 |
| chimpbehave | 715 | 149 | 157 | 0 |
| panaf500_chimp | 249 | 56 | 53 | 1 |
| **Total** | 1079 | 224 | 239 | 1 |

Eligible-video fractions: train 69.97%, validation 14.53%, test 15.50%.

Independent component counts are 16/3/4 ChimpACT, 35/7/8 ChimpBehave and 121/26/26 PanAf. Recording blocks take priority over exact sample percentages. `reports/split_balance.csv` reports all measured volume/condition deviations.

The one unresolved PanAf video, **TPVFqYjKtu**, is retained in the master with split=holdout and excluded from every task view.

## Reviewed PanAf links

The final reviewed CSV is unchanged (SHA-256 `cfabed2ec6dee503f7253dc384531f485d53b40d45a34f3b5c880965767e8c76`). It contains 188 eligible viewpoint IDs in 176 recommended blocks. A subsequent background-only screen compared 17,558 representative pairs outside the original blocks and found three candidates, all approved by the user:

- AUTO-001 ↔ AUTO-004.
- AUTO-001 ↔ SET-11.
- AUTO-022 ↔ AUTO-031.

These connect the original blocks into **173 effective split components**, preserving all exact viewpoint IDs and memberships. All three approved links are in the same final partition as their connected groups. Their decisions and screen thresholds are versioned in `inputs/background_boundary_review.json` and `inputs/related_videos.json`. Earlier candidate releases are preserved; the earlier frozen lock is archived in `split_history/`.

The screen used two representative frames per viewpoint, masked annotated chimps with 10% padding, then required geometrically consistent background SIFT matches in both frames. Human decisions establish conservative blocking. It remains a candidate screen: different lighting, viewpoint changes, brief overlaps, occlusion and imperfect boxes can cause misses. No universal no-leakage or unseen-identity/site claim is made.

## Requested action16 support

Only the requested ChimpACT native16 classes impose hard positive-coverage constraints. All 48 class/split combinations have supported positive windows. External native7/native9 and common-motion tasks remain separate.

| Action | Train windows (recordings) | Validation windows (recordings) | Test windows (recordings) |
|---|---:|---:|---:|
| moving | 1,418 (14) | 766 (2) | 396 (4) |
| climbing | 715 (10) | 181 (1) | 149 (3) |
| resting | 11,722 (15) | 1,318 (2) | 2,987 (4) |
| sleeping | 2,055 (5) | 1,078 (1) | 449 (2) |
| solitary object playing | 4,741 (15) | 1,544 (3) | 1,494 (4) |
| eating | 2,112 (6) | 650 (2) | 319 (3) |
| manipulating object | 418 (9) | 126 (2) | 17 (2) |
| grooming | 2,373 (7) | 588 (1) | 302 (2) |
| being groomed | 2,070 (7) | 588 (1) | 293 (2) |
| embracing | 3,052 (9) | 322 (2) | 311 (2) |
| carrying | 210 (4) | 117 (1) | 28 (1) |
| being carried | 128 (3) | 16 (1) | 24 (1) |
| nursing | 614 (3) | 294 (2) | 68 (1) |
| being nursed | 528 (3) | 196 (1) | 68 (1) |
| playing | 2,444 (7) | 117 (2) | 543 (2) |
| touching | 2,812 (15) | 831 (3) | 552 (3) |

Some rare actions have only one independent held-out recording. Many adjacent windows do not provide many independent observations. Report per-class support and uncertainty clustered by recording. Positive coverage alone does not guarantee precise metrics.

## Missing actions and annotation approvals

Exactly **four ChimpACT instances have empty native action lists**. All four retain valid geometry and tracks, have native/motion eligibility zero and sixteen zero known-mask entries. They are excluded from action stratification and supervision. Their records are in `reports/missing_actions.csv`; manually assigning invented actions is not a prerequisite for splitting.

The inherited annotation alignment/full-scene approvals remain false. Background-group review is complete for the supplied decisions, but it does not validate box alignment or comprehensive full-scene labeling. `training_approved` remains separate from structural eligibility. Complete the decoded annotation/crop review and record real approvals before training. Focal-only ChimpBehave is not silently admitted to full-scene detection.

## Verification evidence

- **13 regression tests passed**, including independent synthetic rebuilds, frozen revisions, original-partition replacement, conservative/duplicate components, stale inputs, masking, temporal boundaries and source protection.
- **17 notebook code cells executed**, with no saved error outputs.
- The notebook performed an **independent fresh full rebuild** of the final approved protocol and required the same build ID and identical output bytes.
- A fresh-process audit verified **577 release payload files** against checksums.
- All **3095 native input fingerprints match v2**. v2's CURRENT pointer is unchanged; no tracked v2 changes were made.
- SQLite integrity and foreign keys passed. Known recording/component/exact-video-hash cross-split overlap is zero. All three newly approved links stay within one partition.
- Retained source-provenance fingerprint comparisons: **2402**, mismatches: **0**.
- The standalone comparison report has 262 representatives and 524 embedded images. Desktop/mobile browser checks verified image display, source filtering, next-group navigation and no horizontal mobile overflow. It needs no external media files or server.

Master index counts: frames **338,627**, instances **390,325**, tracklets **2,483**, videos **1,543**, windows **84,156**.

Task-view row counts are structurally eligible candidates, not approval claims:

| View | Rows |
|---|---:|
| behavior_action16 | 47,174 |
| behavior_motion | 53,120 |
| behavior_native | 78,335 |
| detection_boxes | 196,688 |
| detection_frames | 144,895 |
| tracking_observations | 390,060 |

Machine-readable evidence is in `VERIFICATION.json`; detailed per-source, per-class, split, mask and condition audits are inside the selected release.

The builder uses the standard library. Native sources and v2 remain unchanged. The final release snapshots its inputs and seven canonical/supporting modules. CSV/JSON generation is deterministic for the same inputs; SQLite bytes are additionally tied to the recorded SQLite implementation.

Before model experiments, keep the selected split fixed, complete annotation approvals, and derive normalization/class weights/preprocessing from train only. Tune on validation; reserve test for final evaluation. Keep frames, boxes, tracks, windows, augmentations and caches with their parent split.
