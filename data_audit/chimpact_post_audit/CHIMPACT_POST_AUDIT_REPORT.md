# ChimpACT post-audit follow-up

## 1. Executive Summary

This is a targeted follow-up using the immutable first audit, not a full audit rerun. No source video was decoded again, no global pHash search was repeated, and no dataset outside ChimpACT was used. Raw JSON was read only to validate labels, annotate review references and calculate grouped/rare-class support.

| Finding | Severity | Status | Evidence / action |
| --- | --- | --- | --- |
| Official parent-session sharing | HIGH | CONFIRMED | 11/23 sessions cross splits; preserve official benchmark and assess an additional grouped protocol |
| Similar/adjacent context | MEDIUM | CANDIDATE | 28 curated cases; 26 within pHash<=6. Visual similarity is not duplicate proof |
| Exact video/pixel duplicates | INFORMATIONAL | NO EVIDENCE FOUND | Prior audit zero exact matches; 0 exact pixel matches in curated set |
| Shared legacy action parsers | HIGH | CONFIRMED, FIXED IN CODE | Raw zero retained, names corrected, invalid IDs fail; historical outputs untouched |
| Independent whole-video notebook copy | HIGH | CONFIRMED, STILL UNSAFE | Does not call fixed helper; documented do-not-run warning, not programmatically blocked or edited |
| Grouped evaluation | INFORMATIONAL | PROPOSAL ONLY | Zero shared sessions; not installed or called official |
| Rare-action weakness | HIGH | CONFIRMED | 6 classes cannot cover three isolated splits; feasibility tables required before training |

## 2. Cross-Split Review

**28 cases prepared**, spanning 22 distinct video pairs. 25 adjacent-context cases, 3 separate-range cases; 26 perceptual candidates and 2 structural endpoint cases above the original pHash threshold. Split combinations: `{'test / train': 8, 'test / val': 18, 'train / val': 2}`. The set includes all 19 adjacent cross-split clip relationships, even the two without pHash<=6 candidates. No relation is automatically labelled LEAKAGE. Automatic categories describe only same-session, adjacency, exact pixel equality and threshold facts.

`CROSS_SPLIT_REVIEW.csv` records nominal frame/FPS timestamps, exact RGB SHA-256 equality from the original pre-JPEG hash evidence, pHash distance, inferred source-frame separation, relationship, and exact-frame raw action labels when available. Many endpoint frames (e.g. 999) are not annotated: their status is UNANNOTATED_FRAME, not empty/background. Nearest annotated labels have separately named columns and are NOT attributed to the reviewed frame. Multiple chimps' UUIDs and labels are retained in JSON cells.

Every case has a side-by-side image and index entry. Media are reused from prior sampled JPEGs; only new display copies/captions/padding are created. The original exact hashes were computed before lossy JPEG export, so the hash column does not certify JPEG pixel equivalence. Nominal seconds and source-frame range interpretation are estimates, not independently verified recording timestamps.

All 28 pairs were actually visually inspected on seven overview pages, with CS005 additionally checked at native size. The review found similar/near-continuous enclosure context, and several clear subject-pose differences despite pHash 0. No perceptual pair was promoted to an exact duplicate. CS027–CS028 are structural-only cases at pHash 8, not original <=6 candidates. See VISUAL_REVIEW_OBSERVATIONS.md for the bounded case-group notes. Human reviewer_decision and reviewer_notes fields remain blank by request.

## 3. Legacy Parser

The known raw frame-280 `[0]` case passed before editing. Both `extract_chimpact_actions` and the equivalent per-chimp loop in `notebooks/video_pipeline/chimpact.py` are repaired. parse_action_list remains in the 1..23 namespace; raw r is looked up at r+1. Compatibility is explicit: raw `[0,19]` -> manifest action IDs `[1,20]` -> model indices `[0,19]` -> moving/playing. Empty lists remain empty. Invalid/unmapped IDs raise clearly instead of partially shifting labels.

28 relevant parser/pipeline tests passed, zero failed, including exact raw/list/model index alignment. The initial sandbox run hit temporary-directory access errors; the approved normal-environment rerun passed. `LEGACY_PARSER_IMPACT.md` records 3 executable shared-helper caller paths and one independent unsafe notebook copy. The latter is a remaining decision, not falsely claimed fixed/quarantined. Source references alone do not prove that any particular saved model/cache is corrupted. No historical manifest, target, feature bundle, head, threshold, prediction or caption was regenerated.

Final combined regression run: **38 passed, 0 failed**, comprising 28 parser/pipeline checks and 10 follow-up logic checks. Results: `regression_tests.xml`.

## 4. Official vs Session-Grouped Protocol

Official:

| split | sessions | videos | video_fraction | instances | instance_fraction | action_positives | classes_with_positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 19 | 127 | 77.9% | 44668 | 79.3% | 49896 | 21 |
| val | 9 | 17 | 10.4% | 5658 | 10.0% | 6761 | 22 |
| test | 12 | 19 | 11.7% | 5998 | 10.6% | 7632 | 21 |

Proposed **session_grouped_proposal**:

| split | sessions | videos | video_fraction | instances | instance_fraction | action_positives | classes_with_positives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 16 | 119 | 73.0% | 41668 | 74.0% | 46222 | 23 |
| val | 3 | 22 | 13.5% | 7328 | 13.0% | 9306 | 20 |
| test | 4 | 22 | 13.5% | 7328 | 13.0% | 8761 | 17 |

Official session overlap: 11. Proposed overlap: **0**. The proposal searched 200,000 seeded assignments plus local refinement with size, action and rare-class coverage terms. All clips stay with their parent session. It is not a new official split and has not changed any loader/config. It measures a different generalisation question, so it is not automatically superior for every research aim. See `OFFICIAL_VS_SESSION_GROUPED.md` and `session_grouped_summary.md`.

## 5. Rare-Class Feasibility

Official training absences: ['begging', 'erection']. Official test absences: ['taking object', 'losing object'].

Grouped training absences: []. Grouped validation absences: ['begging', 'being begged from', 'erection']. Grouped test absences: ['aggressing', 'begging', 'being begged from', 'taking object', 'losing object', 'erection'].

Classes supported by fewer than three sessions: aggressing, begging, being begged from, taking object, losing object, erection. The proposal places singleton-support sessions in training to prefer target availability, which prevents held-out positive evaluation of those actions. One positive erection frame in train still does not make the class meaningfully learnable. ADEQUATE/LIMITED/VERY_LIMITED and zero-support statuses use documented descriptive heuristics, not universal power thresholds. `RARE_CLASS_EVALUATION_REPORT.md` covers every action under both protocols with video, session and action-specific temporal-run support. 45 begging positives are not 45 independent events.

## 6. Recommendations Before Training

1. Do not rerun the independently broken whole-video notebook extraction. Decide whether to patch/remove that copied parser in a separate authorised change. Shared parser fixes do not migrate cached artifacts.
2. Review `CROSS_SPLIT_REVIEW.csv` with its images and record human decisions. Keep perceptual similarities as candidates without exact/temporal evidence sufficient for a stronger claim.
3. Decide which research question is primary. Keep official benchmarking; approve/version the separate grouped protocol before fitting or comparing models. Do not duplicate sessions to force rare-class coverage.
4. Agree which classes can support training, threshold calibration and positive test metrics. Preserve all source classes and explicitly report unsupported metrics/very limited support.
5. Separately assess cache/manifest provenance and aligned targets before any requested regeneration. Only afterward design grouped out-of-sample multi-label predictions for a later label-quality phase (`NEXT_STEP_CLEANLAB.md`).

### Preservation and scope

`SOURCE_INTEGRITY.json` verifies raw videos/JSON/action_list, official split definitions and the entire previous audit directory. Existing-code edits are limited to the parser and its relevant existing tests; new code consists of the focused follow-up script and regression tests. No official split, dataset file, old audit result or model artifact is written. Cleanlab/model training/other-dataset analysis: **NO**.

Intentional existing-code changes: `notebooks/video_pipeline/chimpact.py` and `tests/test_video_pipeline.py` only. New code: `scripts/chimpact_post_audit.py`, `tests/test_chimpact_parser_regression.py`, and `tests/test_chimpact_post_audit.py`. No notebook was edited.
