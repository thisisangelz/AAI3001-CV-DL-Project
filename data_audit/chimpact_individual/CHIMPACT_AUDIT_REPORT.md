# ChimpACT individual data audit

## 1. Executive Summary

This is a fresh, ChimpACT-only diagnostic audit of local raw JSON and video files. No data cleaning, split redesign, classifier training, embedding inference or Cleanlab run was performed. All 395 protected source files passed before/after SHA-256, size, mtime and membership checks.

| Issue | Severity | Status | Evidence | Why it matters | Recommended next action |
| --- | --- | --- | --- | --- | --- |
| Parent sessions cross splits | HIGH | CONFIRMED | 11/23 sessions; session_split_overlap.csv | held-out clips do not establish held-out-recording generalisation | review intended benchmark and group-aware evaluation; do not silently replace official splits |
| Temporal neighbours cross splits | MEDIUM | CONFIRMED | {'separate': 162, 'adjacent': 19}; clip_range_relationships.csv | adjacent context can be correlated; adjacency is not duplicate proof | review closest pairs and document source dependence |
| Exact duplicates | INFORMATIONAL | NO EVIDENCE FOUND | all 163 whole-file hashes; 1630 decoded frame hashes | frame check is sampled, not exhaustive | retain evidence and optionally inspect temporal offsets later |
| Perceptually similar frames | MEDIUM | CANDIDATE | 335 cross-split pairs at pHash <= 6 | same enclosure can explain similarity without duplication | review strongest pairs, not automatic deletion |
| Rare/missing action support | HIGH | CONFIRMED | [('begging', 'train'), ('taking object', 'test'), ('losing object', 'test'), ('erection', 'train;val')]; rare_class_concentration.csv | some class metrics cannot represent learnable held-out generalisation | report class supports and session concentration; preserve rare classes |
| Annotation anomalies | MEDIUM | CONFIRMED | 121 diagnostic rows; {'local_id_maps_multiple_originals': 78, 'empty_behavior_list': 4, 'non_scalar_image_dimension': 1, 'simultaneous_local_id_collision': 38} | one instance may trigger multiple checks; candidates are marked separately | review original JSON/frame, without clipping or relabelling |
| Simultaneous local-ID collisions | MEDIUM | CONFIRMED | 38 frame/local-ID groups across 2 clips | a local bbox_id alone can collapse distinct chimp instances | use original UUID plus clip/frame for investigation; do not infer biological IDs |
| Resolution/FPS distributions differ across splits | MEDIUM | CONFIRMED | technical_properties_by_split.csv | technical domain shift can confound action performance | report stratified metrics later; do not call metadata leakage |
| Temporally repeated observations | MEDIUM | CONFIRMED | 1915 exact-label-set runs; track_action_runs.csv | nearby frames are not independent behavioural events | group resampling/evaluation by recording; no invented effective sample size |
| Legacy parser still contains wrong raw-ID handling | HIGH | CONFIRMED | notebooks/video_pipeline/chimpact.py extract_chimpact_actions skips 0 and directly uses action_map[behavior_id] | this checkout can reproduce lost moving and shifted names if that helper is used | audit did not import it; investigate affected callers separately; no fix performed |
| Burned-in text/watermark cues in reviewed sample | INFORMATIONAL | NO EVIDENCE FOUND | 36 selected frames plus their corners, and 12 strongest-pair sheets; VISUAL_REVIEW_NOTES.json | sampled review does not establish dataset-wide absence | review additional periods if later model behaviour suggests shortcuts |

Reproducibility: seed **42**. Ten uniformly spaced zero-based decoded frames per video including endpoints. Exact RGB hashes and DCT pHash are computed before lossy review JPEG encoding. pHash uses 32x32 grayscale, 8x8 low frequencies, DC excluded, Hamming radius <= 6. Seven-block pigeonhole indexing performs exact radius search across splits (8,892 candidate distance calculations), not unbounded naive all-pairs. All numbered counts below were recalculated from current sources.

## 2. Dataset Inventory

Raw source: `C:\Users\user\Desktop\AAI\AAI Y2T1\CVDL\AAI3001-CV-DL-Project\data\ChimpACT_release_v1`. Videos: `videos_full/`; raw annotations: `labels/`; label names: `action_list.txt`. Existing `eval_results/` and `predictions/` under the source root are protected but are not raw audit inputs. No standalone official metadata document was found at the dataset root; raw JSON info/creation fields are blank in the inspected example.

Split membership ONLY is read from `data/old_stuff/ChimpACT_processed/annotations/action/{train,val,test}_action.ava.csv`, cross-checked against AST literal sets `VAL_VIDEOS`/`TEST_VIDEOS` in `notebooks/exploration/fusion_baseline.py` (which attributes them to official create_coco_format.py). The originating official script is not present locally. Do not treat the obsolete CSV action columns as label truth: they were not interpreted. No current manifest was used for labels.

| Split | Videos | Frames | Instances |
| --- | --- | --- | --- |
| train | 127 | 126572 | 44668 |
| val | 17 | 17000 | 5658 |
| test | 19 | 18408 | 5998 |

Inventory: 163 videos, 163 raw JSON files; 161,980 frames sequentially decoded; 0 decode failures. Every video has exactly one annotation file and vice versa; missing/extra pairs, zero-byte source videos/JSONs, duplicate filenames and unexpected extensions within these two raw directories: **0**. `dataset_inventory.csv` records each result. `video_metadata.csv` includes measured geometry/FPS/count/duration, codec, whole-file bitrate estimate, audio/container and decode status. End-of-stream frame count checks cannot certify semantic correctness or identify every decoder-concealed bit error.

## 3. Label and Annotation Integrity

**Indexing PASS:** raw 0 -> moving, 1 -> climbing, 2 -> resting, 22 -> displaying. Raw/model indices stay 0..22; action_list IDs are 1..23 and only name lookup adds one. The known video `Azibo_ObsChimp_2015_11_26_a_clip_1000_2000`, frame 280, original-ID prefix `28a1117a`, has raw `[0]` and resolves to moving. Raw 0 survives in **3,415 instances**. All action counts come directly from raw JSON, not the legacy project parser.

Raw schema is COCO-like: `images` references frame JPEG names; `annotations` references images by global image_id and holds `behaviors`, pixel **XYWH** boxes, local bbox_id, original bbox_id_ori, keypoints and category_id. Category 0 means chimpanzee, not action background. Video frame = numeric JPEG stem x 10, consistent with local conversion code and the regression example. Global image_id is not a video frame. Annotation indices are checked against actual video bounds. The stride is the project's current conversion convention; independent raw extraction documentation is not present locally.

| Metric | Count |
| --- | --- |
| chimp_instances | 56324 |
| action_positives | 64289 |
| single_label_instances | 48710 |
| multi_label_instances | 7610 |
| empty_label_instances | 4 |
| moving_instances | 3415 |

Diagnostic types: `{'local_id_maps_multiple_originals': 78, 'empty_behavior_list': 4, 'non_scalar_image_dimension': 1, 'simultaneous_local_id_collision': 38}`. `annotation_integrity_issues.csv` separates confirmed malformed/boundary cases from size-based candidates. Tiny means shortest side <4 pixels OR area <0.01% of decoded image; huge means area >80%. Out-of-bounds uses exact float coordinates against decoded image dimensions, with no clipping/tolerance correction. Multiple diagnostics can describe the same annotation. `action_combinations.csv` lists all combinations including genuinely empty lists. Empty labels are not inferred resting/background.

All 23 expected raw classes are present. Invalid action IDs, out-of-range/missing frame references, within-file duplicate image/annotation records, duplicate original-track entries at a frame, and all tested bbox anomalies: **0 found**. Checks include missing/non-numeric/non-finite coordinates, negative extents, zero area, outside-image/completely-outside boxes and size candidates. `annotation_check_summary.csv` lists each check explicitly, including zero results. All 163 raw JSON files share the same chimp-category schema and blank contributor/date_created fields.

Local-ID reuse across distinct original UUIDs is recorded as **INFORMATIONAL / CONFIRMED**, not automatically an annotation defect. There are also **38 simultaneous frame/local-ID collisions** in two clips: `Azibo_ObsChimp_2018_07_11_c_clip_0_1000` (local 23; 16 frames) and `Azibo_ObsNatascha_2018_07_16_c_clip_0_1000` (local 23; 22 frames). These are confirmed non-unique local keys, not proof that the underlying chimp boxes/actions are wrong. Preserve clip + original UUID + frame keys. Four truly empty raw behavior lists remain empty; one image has list-valued rather than scalar width. Annotation `id` values also repeat across JSON files (`annotation_identifier_scope.csv`); they are file-scoped record keys, not globally unique chimp identities.

The inspected current `notebooks/video_pipeline/chimpact.py` still contains historical wrong handling in `extract_chimpact_actions` (zero skipped, one-based names looked up with raw IDs). This is a code finding in this checkout, not evidence that any particular saved artifact was trained incorrectly. The audit implements an independent validated parser and changes none of that code.

## 4. Split Leakage / Grouping

23 filename-derived parent sessions; **11 cross splits**. See `session_split_overlap.csv` for every session's train/val/test counts and `clip_range_relationships.csv` for every within-session clip pair. Cross-split relationships: `{'separate': 162, 'adjacent': 19}`. Ranges use half-open [start,end) source-frame interpretation; touching endpoints are adjacent, never overlapping. Gap<=1000 source frames is explicitly marked as a context-neighbour heuristic, not proof of duplication. Seconds estimates are available only when both clips have matching decoded FPS; original source-frame/FPS equivalence is not independently guaranteed.

Same-session membership is confirmed grouping dependence, not proof of identical pixels or label leakage. Official clip-split scores and held-out-session generalisation answer different questions. Do not silently change official benchmark splits; later consider a separately named session-grouped experiment.

Track namespace: 840 distinct bbox_id_ori strings; 0 span clips, 0 span sessions, 0 span splits. `track_id_scope.csv` records reuse. Repeated IDs over time are expected; they are NOT automatically duplicate annotation errors or verified biological identities. Per-frame duplicate tracks and within-clip local/original consistency are audited separately. No documentation was found that establishes cross-recording biological identity semantics.

Filename pattern contains a repeated prefix, `ObsChimp`/`ObsNatascha` token, calendar date and optional session letter followed by clip range. These are **filename-derived identity/session information**, not verified biological IDs, observer/site or enclosure labels. No location/observer semantics are invented.

## 5. Exact Duplicates

Whole-video SHA-256: **0 matching file pairs**, 0 cross-split. Decoded sampled-pixel SHA-256: **0 matching sampled-frame pairs**, 0 cross-split. Empty CSVs still contain headers. These tests are independent of filenames. Exact frame absence applies only to 1630 sampled frames, not all possible offsets or re-encodings.

## 6. Near-Duplicate Candidates

**MEDIUM / CANDIDATE:** 335 cross-split sampled-frame pairs with pHash distance <=6. Distance distribution: `{'0': 31, '2': 74, '4': 103, '6': 127}`. `near_duplicate_frame_candidates.csv` preserves both sources, frame indices, sessions, splits and JPEG paths. Strongest distinct video pairs have side-by-side sheets in `visual_review/near_duplicates/`, indexed by `visual_review_pair_index.csv`.

A low distance is candidate similarity only. Fixed camera, common enclosure and motionless subjects can produce it. All 335 detected pairs are from the same filename-derived parent session, spanning 20 distinct cross-split video pairs. No duplicate deletion or inferred leakage correction was performed. No embeddings or heavyweight vision models were loaded.

## 7. Visual Leakage / Shortcut Cues

INFORMATIONAL / NO EVIDENCE FOUND in the bounded reviewed sample: I inspected the final 36 selected full frames (12 per split), their four-corner crops, and 12 strongest distinct-video candidate-pair sheets. No obvious burned-in timestamps/date strings, camera IDs, enclosure-name text, logos, watermarks, recording indicators, subtitles or annotation-box/skeleton overlays were detected in those source-image samples. The filenames and frame/split labels below each tile were added by the audit, not present in the source pixels. Likewise, black fit-to-cell padding belongs to the review layout, not established source-video borders. This is not a dataset-wide absence claim. CANDIDATE / MEDIUM background shortcut risk: similar concrete walls, rope/log structures, enclosure layouts and camera views recur across splits. Actual model reliance on those backgrounds has not been tested. Sharpness, light and view angle vary; no split-exclusive processing overlay was evident in the reviewed selection.

All 12 inspected candidate sheets have pHash distance 0 but different exact decoded-pixel hashes. Pairs 1-3 and 5,7-12 show very similar subject configurations around adjacent clip endpoints (typically frame 999 versus frame 0), consistent with near-continuous recording context. Pairs 4 and 6 show the same enclosure composition but visible subject-pose differences: a small chimp's head/pose differs despite pHash 0. These examples demonstrate why perceptual equality is not pixel identity or proof of overlapping source intervals. Keep all 335 pairs as CANDIDATE similarity. No pair is promoted to a confirmed duplicate by this review, and no media was deleted or altered.

There are 12 selected videos per split, covering every available resolution/FPS category first and then round-robin across shuffled session strata with seed 42, one middle uniformly sampled frame each. `visual_review_samples.csv` records exact indices/timestamps and paths. Three full-frame sheets, three corner-focused sheets and strongest-pair sheets are available. Black letterbox/pillarbox padding in the **review sheets** is introduced by ImageOps.pad to fit cells and must not be interpreted as a source-video border. This sample cannot establish absence of overlays throughout all videos. OCR was not required or run.

## 8. Metadata and Technical Split Bias

`container_metadata.csv` uses a dependency-free native ISO BMFF atom reader because ffprobe/ffmpeg executables were not found. It reads ftyp brands, movie creation time, handler types/audio presence and recognised udta/meta/ilst tags; unknown udta leaves are retained as text. Camera/GPS/custom metadata coverage is limited, so unrecognised data is not certified absent. Metadata parse errors: 0 videos. Codec is OpenCV FOURCC. Bitrate is whole-file bytes x8/duration, **not** a stream-level measured bitrate.

`technical_properties_by_split.csv` gives each value's split count/fraction and numeric min/median/max. Geometry/FPS/codec/duration differences are **technical bias/domain-shift evidence**, not automatically leakage. Creation/encoder tags existing in a container do not mean they reach the network. The inspected raw-video classifier path (`notebooks/predict_privi_raw_video.py`, `_classify_detections`) reads RGB frames, crops and preprocesses them, and passes tensors to the backbone. Paths/FPS locate samples or calculate time; the inspected head does not consume filename strings/container tags. This bounded static inspection does not certify all other notebooks or downstream users.

| Split | 720x576 | 1280x720 | 50 FPS | Duration median (s) | Whole-file bitrate median (Mbps) |
| --- | --- | --- | --- | --- | --- |
| train | 118 | 9 | 31 | 40.0 | 4.084 |
| val | 8 | 9 | 2 | 40.0 | 7.934 |
| test | 10 | 9 | 2 | 40.0 | 6.501 |

**MEDIUM / CONFIRMED technical split bias:** 1280x720 is 7.1% of training videos, 52.9% of validation and 47.4% of test. The 50-FPS shares are 24.4%, 11.8%, 10.5%, respectively. These are descriptive proportions, not a significance test or demonstrated causal shortcut. Every file reports FOURCC FMP4, no audio track, an unspecified zero movie creation time and the same recognised encoder tag `Lavf59.27.100`; no discriminating split-specific container tag was found in the inspected tag coverage. Camera model, location, title and comments were not present in recognised fields, but arbitrary unrecognised metadata is not certified absent.

## 9. Class Distribution and Rare-Class Concentration

| Action | Train | Val | Test | Total |
| --- | --- | --- | --- | --- |
| moving | 2640 | 264 | 511 | 3415 |
| climbing | 771 | 316 | 126 | 1213 |
| resting | 15438 | 1801 | 2342 | 19581 |
| sleeping | 4616 | 28 | 82 | 4726 |
| solitary object playing | 7135 | 798 | 1174 | 9107 |
| eating | 2515 | 348 | 332 | 3195 |
| manipulating object | 385 | 110 | 169 | 664 |
| grooming | 2549 | 558 | 397 | 3504 |
| being groomed | 2240 | 592 | 354 | 3186 |
| aggressing | 3 | 36 | 1 | 40 |
| embracing | 4022 | 70 | 147 | 4239 |
| begging | 0 | 40 | 5 | 45 |
| being begged from | 1 | 42 | 5 | 48 |
| taking object | 7 | 7 | 0 | 14 |
| losing object | 7 | 7 | 0 | 14 |
| carrying | 270 | 46 | 89 | 405 |
| being carried | 148 | 45 | 36 | 229 |
| nursing | 696 | 200 | 100 | 996 |
| being nursed | 609 | 99 | 100 | 808 |
| playing | 3036 | 474 | 408 | 3918 |
| touching | 2804 | 844 | 1200 | 4848 |
| erection | 0 | 0 | 1 | 1 |
| displaying | 4 | 36 | 53 | 93 |

`rare_class_concentration.csv` covers every class, with <=100 positives and <=2 sessions explicitly marked as heuristics. Missing split support: `[('begging', 'train'), ('taking object', 'test'), ('losing object', 'test'), ('erection', 'train;val')]`. Largest/smallest positive supports are 19,581/1. Very rare metrics can be unstable or unlearnable from the training split. Per-video, per-session and clip-scoped track tables preserve concentration evidence; frame counts must not be presented as independent behavioural events. Multi-label incomplete targets would affect individual class support; this audit retains every valid raw ID without +/-1 shifts to targets.

| Action | Positives | Videos | Sessions | Largest-session share |
| --- | --- | --- | --- | --- |
| aggressing | 40 | 3 | 2 | 92.5% |
| begging | 45 | 2 | 1 | 100.0% |
| being begged from | 48 | 3 | 1 | 100.0% |
| taking object | 14 | 2 | 2 | 50.0% |
| losing object | 14 | 2 | 2 | 50.0% |
| erection | 1 | 1 | 1 | 100.0% |
| displaying | 93 | 3 | 3 | 57.0% |

Seven actions have <=100 positives. Begging has no training positives; erection has only one positive in test and none in train/validation; taking/losing object have no test positives. Begging and being-begged-from occur in one session, so even their positive frame counts are highly dependent. `class_distribution_by_split.csv` includes per-instance prevalence to avoid confusing split-size differences with label shift: sleeping occurs in 10.3% of training instances versus 0.5% validation and 1.4% test; embracing is 9.0%, 1.2%, 2.5%. These descriptive shifts are not label-error proof.

## 10. Temporal Dependence

Annotation image sequence is interpreted at every 10 video frames; actual per-clip gap distributions and approximate annotation FPS use each video's decoded FPS (`temporal_annotation_summary.csv`), not a universal 25 FPS assumption. Total exact-label-set runs: 1,915; runs >=10 sampled observations: 1,082; longest run 100 observations, maximum observed span 39.60 seconds. `track_action_runs.csv` breaks runs on label-set change or a missing 10-frame observation and scopes IDs to clip, so one biological event may be split into many runs. Span is last minus first annotated time, not independently verified behaviour duration. Simultaneous and consecutive observations are correlated. No fake true effective sample size is estimated.

## 11. Cleanlab Readiness

Not run. A later label-quality phase would require corrected **multi-label** targets, stable row IDs and class order, and aligned N x23 probabilities from genuinely **out-of-sample** models (ideally session-grouped out-of-fold predictions with a calibration protocol). Training-example predictions from a model fitted to those examples are not evidence of label errors. Very rare/absent classes require an explicit feasibility decision, not invented probabilities. A suitable multi-label label-quality method could rank suspected missing/spurious action annotations for human review; it cannot by itself establish session leakage, biological identity, definitive duplicates, bbox geometry or all burned-in shortcuts. Later locally available embeddings could support outlier/non-IID/near-duplicate exploration, but none were loaded in this phase.

## 12. Prioritised Recommendations

1. Review confirmed parent-session sharing and nearest cross-split clip ranges. Agree whether official clip-split benchmarking or held-out-session generalisation is the aim. Do not silently overwrite existing splits.
2. Manually inspect strongest pHash candidates, recognising enclosure similarity. Exact matches, if any, take precedence. Record decisions in `MANUAL_REVIEW_SHORTLIST.csv` (blank decision/notes fields).
3. Decide a separately versioned group-aware evaluation protocol only after the evidence review; preserve the official protocol for comparability.
4. Review anomalous raw annotations and current parser callers. Do not automatically clip boxes, reassign empty actions, drop rare classes or regenerate artifacts in this audit.
5. Only then consider session-aware, multi-label out-of-sample model-quality/Cleanlab checks and optional embedding analysis.

### Scope and integrity

Only ChimpACT inputs were used. No other dataset files were inspected, compared, imported or combined. Old audit conclusions were not used. Mapping/labels/splits/source media unchanged; model training, Cleanlab corrections and data cleaning: **NO**. Source evidence: `SOURCE_INTEGRITY.json`. Full machine summary: `audit_summary.json`. All results are isolated in this new audit directory.
