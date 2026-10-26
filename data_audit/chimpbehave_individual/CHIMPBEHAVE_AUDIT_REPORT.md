# ChimpBehave individual data audit

Scope: **ChimpBehave only**. Generated 2026-10-23T10:00:41.962744+00:00. Seed **42**. No cleaning, correction, deduplication, fold changes, model training, embeddings, downloads or Cleanlab. Existing sources read-only. CSV counts always identify their unit (rows, unique segments, miniclips, boxes, pairs or pair-fold records).

## 1. Executive Summary

| Issue | Severity | Status | Evidence | Why it matters | Recommended next action |
|---|---|---|---|---|---|
| Recording sequence shared within train/test | HIGH | CONFIRMED | {'1': 7, '2': 12, '3': 15, '4': 17, '5': 10} | STRUCTURAL_DEPENDENCE: shared appearance/background/temporal context, not automatically exact input leakage | Retain native benchmark; design separately labelled parent-grouped evaluation before training |
| Miniclips never CV-held-out | MEDIUM | CONFIRMED | 12 miniclips; 0 entire represented parents never tested | Incomplete sample-level OOF coverage; auxiliary lists do not repair CV | Decide OOF coverage policy later; no folds changed |
| Duplicate native label rows | LOW | CONFIRMED | 2 extra rows; 0 conflicting sample IDs | Row counts are not unique segment counts; possible repeated weighting in row-based extraction | Review listed rows; do not equate exact repeats with conflicting labels |
| Out-of-bounds raw boxes | MEDIUM | CONFIRMED | partial=1693, full=0; mild <=2px=469 | Severity varies; slight edge overshoot is not necessarily unusable | Inspect largest outside fractions and focal track before choosing any policy |
| Exact file duplicates | MEDIUM | NO EVIDENCE FOUND | 0 original pairs; 0 miniclip pairs | Full SHA-256 equality is independent of filenames | Keep separate from similarity and parent overlap |
| Similar sampled frames across train/test | MEDIUM | CANDIDATE | 1764 qualified pairs; 1985 retained pair-fold records | pHash is not a label/duplicate/leakage verdict | Review side-by-side images; sampled search cannot certify whole-video uniqueness |
| Native class / parent imbalance | HIGH | CONFIRMED | sitting=7090 clips/48 parents; standing=993 clips/35 parents; walking=907 clips/48 parents; hanging=100 clips/8 parents; climbing_up=49 clips/14 parents; climbing_down=23 clips/11 parents; running=25 clips/6 parents | Rare clips can be highly concentrated and temporally correlated | Report per-class support and uncertainty; do not remove rare classes |
| Source integrity | INFORMATIONAL | CONFIRMED | PASS | All protected files compared by content, size, mtime and membership | Preserve sources; review audit artifacts only |
| Burned-in text/overlays | INFORMATIONAL | NO EVIDENCE FOUND | No obvious burned-in metadata detected in the reviewed sample: no obvious source-rendered timestamps, dates, names, filenames, class labels, watermarks, subtitles, detection boxes or skeleton overlays. This is a bounded sampled review, not a dataset-wide absence claim. | Sampled review cannot establish dataset-wide absence | Broaden review if new evidence appears |

## 2. Dataset Inventory

Source root: `C:\Users\user\Desktop\AAI\AAI Y2T1\CVDL\AAI3001-CV-DL-Project\data\chimpbehave`. Actual media directories: `original/` and `miniclips/`; native labels: `labels.csv`; primary boxes: top-level `bboxes/*_bboxes.json`; auxiliary copy: `bboxes/.ipynb_checkpoints/`; definitions: `official_metadata/cross_validation_annotations/chimpbehave/CB_*.txt`. Local extraction code and README were used to interpret native semantics, not as a substitute for checks. `downloads/` contains supplied archives and acquisition sidecars; root download/extraction/verification files are inventoried and protected, not treated as current validation results. No harmonised table or another dataset was used.

Bundled **non-ChimpBehave fold subdirectories** and an unrelated historical protection snapshot were excluded before traversal; no contents from those directories were read or analysed. The integrity scope includes all 11272 discovered ChimpBehave files, including archives and acquisition metadata. `dataset_inventory.csv` lists every protected file. This is intentionally not a claim about excluded unrelated metadata.

- Original videos: **1021**; miniclips: **9187**.
- Label data rows: **1023**; distinct labelled original sample paths: **1021**.
- Bbox JSON: **1021 primary + 1 auxiliary checkpoint**; the auxiliary is audited separately, not counted as additional independent examples.
- Native CV: **5 folds**, each with train/test; **5 additional head-class-balanced variants**, not five extra independent folds. Two `CB_OOD_*` lists are auxiliary definitions; no native validation file exists.
- Full sequential video decoding, not only first-frame opening: **0 failures** out of 10208 files.
- Protected zero-byte files: **0**; unexpected media/bbox extensions: **0**; duplicate basenames: `{}`.
- Fresh reference/label/provenance issues: `{"exact_duplicate_label_row": 2}`. Exact extra label rows are documented, not deleted.

`original_video_metadata.csv` includes parent/subject token, full-decoded frame count, FPS, duration, geometry, codec, whole-file estimated bitrate, size and audio presence. Bitrate includes container/audio overhead and is not an isolated stream bitrate. `miniclip_inventory.csv` and `miniclip_parent_mapping.csv` record source intervals, labels and all protocol memberships.

## 3. Native Label Integrity

| ID | Native label |
|---|---|
| 0 | sitting |
| 1 | standing |
| 2 | walking |
| 3 | hanging |
| 4 | climbing_up |
| 5 | climbing_down |
| 6 | running |

Seven native **single-label** classes verified directly from current labels and fold definitions. Zero is a valid class (`sitting`). No mapping to a common taxonomy was performed. Raw row counts differ from unique segments because **2 extra exact label rows** were independently found. Conflicting label sample IDs: **0**. See `duplicate_label_rows.csv` for source CSV line numbers, `label_integrity_issues.csv` for unknown/missing/malformed labels, missing references, fold-label disagreements and provenance failures. Same-path repeats and conflicting assignments are explicitly separate checks.

## 4. Bounding-Box Integrity

All supplied primary and checkpoint JSONs parsed independently. Geometry uses raw XYXY floats against the corresponding original video's measured dimensions; no source boxes were clipped or changed. `bbox_integrity_issues.csv` records missing/nonnumeric/nonfinite coordinates, negative or zero extent, duplicate frame/track/box records and frame coverage/index problems. IDs repeated across different frames are normal track continuity, not duplicate-ID errors.

| Measure | Primary only | Auxiliary checkpoint |
|---|---|---|
| json_files | 1021 | 1 |
| frame_records | 193372 | 183 |
| boxes | 193372 | 183 |
| valid_strict | 191679 | 183 |
| partially_outside | 1693 | 0 |
| fully_outside | 0 | 0 |
| mild_<=2px | 469 | 0 |
| serious_>2px | 1224 | 0 |
| outside_majority | 0 | 0 |
| zero_area | 0 | 0 |
| negative_extent | 0 | 0 |
| tiny_box | 0 | 0 |
| huge_box | 0 | 0 |
| nonfinite_record | 0 | 0 |
| duplicate_box_same_frame | 0 | 0 |
| duplicate_track_id_same_frame | 0 | 0 |
| track_0_boxes | 193372 | 183 |
| other_track_boxes | 0 | 0 |
| malformed_json | 0 | 0 |
| frame_index_mismatch | 0 | 0 |
| frame_coverage_mismatch_files | 0 | 0 |

Strict valid means finite six-field record, positive extents, in bounds, not tiny/huge and no same-frame duplicate. Categories can overlap and do not sum to total boxes. Tiny heuristic: width or height <4 pixels, or area <16 px². Huge heuristic: raw area >90% of original image; these are review cues, not usability verdicts. Mild OOB is maximum edge overshoot <=2 pixels; serious means >2 pixels, **not automatically unusable**. `out_of_bounds_boxes.csv` reports all edges, visible/outside area fraction, partial/full status, focal-label scope and frame-local native fold roles. Fully outside means positive-area box with zero visible intersection. Track 0 is the focal extraction target; other tracks do not inherit its segment behaviour. Primary malformed JSON count: 0; primary recorded issues: 1693 issue rows (not unique boxes).

Primary OOB affects 124 original segments and 0.876% of supplied primary boxes. Median outside fraction among OOB boxes: 0.71%; maximum: 32.84%; largest edge overshoot: 164.89px. None has a majority of its area outside. See `bbox_oob_by_label.csv` for class-level concentrations. Counts across adjacent frames are correlated, not independent defects.

## 5. Original/Miniclip Provenance

**9187 miniclips resolved** to an original segment, native label, inclusive interval and fold membership. Expected complete 20-frame windows: 9187; missing expected filenames: 0. All mappings are deterministic from actual native names and cross-checked against media/labels/folds, not a many-parent guess.

Highest local recording grouping is a filename prefix such as `Benga1`; an original action segment is e.g. `Benga1_1189_1371.mp4`. Apparent subject `Benga` is a **filename-derived subject identifier**, not verified biological identity. Original-segment source endpoints and miniclip endpoints are inclusive. See `ORIGINAL_VS_MINICLIP_STRUCTURE.md` for crop/re-encode evidence, annotation coordinate domain and tail-frame handling.

## 6. Fold Leakage / Parent-Sequence Dependence

**HIGH / CONFIRMED — STRUCTURAL_DEPENDENCE**, where shown below. Five folds analysed independently; normal rotation of a sample between different folds is NOT called leakage. Shared prefixes/original segments create opportunity for appearance, background and temporal shortcuts but are not proof of exact duplicate input leakage.

| Fold | Shared recording prefixes | Shared original segments | Shared subject tokens |
|---|---|---|---|
| 1 | 7 | 4 | 2 |
| 2 | 12 | 10 | 3 |
| 3 | 15 | 10 | 4 |
| 4 | 17 | 11 | 6 |
| 5 | 10 | 9 | 5 |

`fold_parent_sequence_overlap.csv` includes actual train/test clip lists and labels at recording-prefix, original-segment and subject-token levels, separately for full and head-balanced protocols. `fold_group_inventory.csv` also lists all nonshared groups; `fold_test_group_exposure.csv` quantifies the fraction of test clips whose group occurs in training. Source parent prefixes: 50; represented by miniclips: 50; apparent subject tokens among miniclips: 9. There is no native validation definition, so train/validation or validation/test leakage cannot be evaluated as if one existed.

| fold | train_groups | test_groups | test_clips_with_group_in_training | test_clip_count | fraction_test_clips_group_seen_in_training |
|---|---|---|---|---|---|
| 1 | 42 | 15 | 422 | 1835 | 0.22997275204359674 |
| 2 | 47 | 15 | 1542 | 1835 | 0.8403269754768392 |
| 3 | 48 | 17 | 1328 | 1835 | 0.7237057220708447 |
| 4 | 48 | 19 | 977 | 1835 | 0.532425068119891 |
| 5 | 42 | 18 | 754 | 1835 | 0.4108991825613079 |

| protocol | fold | train_count | test_count | validation_count |
|---|---|---|---|---|
| native_full | 1 | 7352 | 1835 | 0 |
| native_full | 2 | 7352 | 1835 | 0 |
| native_full | 3 | 7352 | 1835 | 0 |
| native_full | 4 | 7352 | 1835 | 0 |
| native_full | 5 | 7352 | 1835 | 0 |
| head_cls_balanced | 1 | 2178 | 543 | 0 |
| head_cls_balanced | 2 | 2178 | 543 | 0 |
| head_cls_balanced | 3 | 2178 | 543 | 0 |
| head_cls_balanced | 4 | 2178 | 543 | 0 |
| head_cls_balanced | 5 | 2178 | 543 | 0 |

Head-balanced variants deliberately cover classes 0,1,2 only. Missing rare-class support there is intentional protocol design, not an accidental seven-class label failure. Parent overlap has been checked on those actual subsets as well. No native split was changed.

## 7. Hold-Out Coverage

Native-full **never held out: 12 miniclips**, of which **12 are always training**. Missing a full-fold assignment: 0. Entire represented recording prefixes never tested: 0 (``). Short originals without complete miniclips are not silently treated as CV samples. `fold_holdout_coverage.csv` contains train/test fold lists, counts, missing folds, unexpected test counts and auxiliary membership per physical miniclip.

Never-held-out native labels: `{"climbing_down": 3, "climbing_up": 4, "walking": 2, "standing": 3}`. These checks are set-based; they do not infer coverage from nominal fold sizes. Auxiliary counts: `{"CB_OOD_all_cls.txt": 9187, "CB_OOD_head_cls.txt": 8990}`. Those lists are not additional independent CV-held-out predictions and do not repair per-sample OOF coverage.

## 8. Exact Duplicates

Full-file SHA-256, reused from this run's pre-audit snapshot: original groups=0, extra files=0, pairs=0; miniclip groups=0, extra files=0, pairs=0. Empty findings still have headered CSVs. Cross-boundary filenames/folds are provided in both exact-file tables.

Exact decoded **full-resolution RGB + shape** hashes were computed **before** lossy thumbnail JPEG export, for 10072 original frames (up to 10 deterministic uniform positions per original) and 9187 middle miniclip frames. Original and resized crop domains are compared separately. Exact equal sampled pairs overall: 0; within-fold opposite-role equal pairs: **0 unique pairs / 0 pair-fold records**. See `exact_duplicate_frames.csv`.

An original frame's role is induced only by its covering child's actual interval, not the union of every child of that original. Uncovered trailing frames receive no fictional CV role. Identical original pixels do not establish identical cropped network inputs. Sampling cannot establish whole-video/frame uniqueness.

## 9. Near-Duplicate Candidates

**MEDIUM / CANDIDATE**. 32x32 grayscale DCT pHash, low 8x8 coefficients, DC bit suppressed, radius **Hamming <=6**. Compared only opposite roles in the same native-full fold and within the same domain (original vs original, miniclip vs miniclip). Seven disjoint hash blocks guarantee index coverage at this radius; true distances are checked afterward. Opposite-role indexed comparisons: 1292388; radius-qualified **unique pairs=1764**, qualified **pair-fold records=3528**.

Candidate CSV is deliberately bounded: nearest 2 qualifying neighbours per sampled frame per native-full fold, union of both endpoints; all qualified pairs counted; tie by stable input order. **Retained 1985 pair-fold records are not the exhaustive qualified-pair count.** Exact-equality flag is independent of pHash. No similarity candidate is automatically called confirmed duplicate leakage or a label error. Strongest diverse pairs are in `visual_review_pair_index.csv` and `visual_review/near_duplicates/`; repeated presentation of the same pixel pair for different folds is avoided. No embeddings/models downloaded.

## 10. Visual Leakage / Shortcut Cues

No obvious burned-in metadata detected in the reviewed sample: no obvious source-rendered timestamps, dates, names, filenames, class labels, watermarks, subtitles, detection boxes or skeleton overlays. This is a bounded sampled review, not a dataset-wide absence claim.

Reviewed 20 original samples with corresponding corner composites, 35 train tiles and 35 test tiles (one per native class per fold), and 32 candidate pairs (21 original-domain, 11 miniclip-domain). Several candidate pairs show visually very similar chimp poses/enclosure backgrounds across a within-fold boundary; they remain similarity candidates, not confirmed duplicate input leakage. Static background occupies much of some original frames, so background-dominated pHash agreement is a limitation. Apparent horizontal combing/blur is visible in several motion examples, including fold-4 training climbing_up/running/walking tiles; flag for quality/domain review rather than automatic deinterlacing or a verified technical cause. Enclosure ropes, poles, window frames, occlusion, variable crop context and occasional multiple visible apes are present. Physical enclosure information signs appear in some backgrounds; this is not evidence of digital filename/label overlays. Grey/white layout borders and AUDIT captions were added outside the source thumbnails for review, not detected in source pixels. Review thumbnails are resized/lossy, so small text and subtle artifacts may be missed. No action correctness or biological identity was inferred from these still images.

20 original samples span distinct recording prefixes where available; train and test sheets each select one middle miniclip frame per class per fold (35 tiles each). Seed 42. Corners are TL/TR/BL/BR from review thumbnails; original review images are resized to at most 640px width, so small text may be missed. Pair sheets show actual source, parent, frame, fold, role and distance. `visual_contact_sample_index.csv` makes the sample reproducible. Grey/white margins and all captions marked AUDIT are audit presentation, not source burned-in content. Crop borders/padding and shared backgrounds must not be conflated with text leakage. No OCR was required. No dataset-wide watermark-absence claim is made.

## 11. Technical / Metadata Bias

`technical_properties_by_fold.csv` reports actual **model-facing miniclips**, not original resolution assigned to every crop: sample counts, distinct values, range, median, mean and frequent values for resolution, FPS, aspect, duration, codec, whole-file bitrate and frames, separately by native-full/head-balanced fold. `technical_split_mean_differences.csv` records train/test numeric differences; absence of a gross geometry signature is not proof against subtler background/domain cues. Original geometries: `{"1920x1080": 1021}`; miniclip geometries: `{"224x224": 9187}`. Parent/child FPS differences: 0.

All model-facing miniclips have observed 224x224 geometry, 25 FPS, 20 frames / 0.8 seconds and OpenCV codec identifier FMP4. **INFORMATIONAL / NO EVIDENCE FOUND** for a split signature from those constant properties. Native-full bitrate standardized mean differences range **0.011..0.351**; none reaches the exploratory moderate threshold 0.5 SD (strong threshold 0.8). `technical_split_bias_assessment.csv` uses pooled population SD for mean differences and total variation for categorical codec; these are descriptive heuristics, not significance tests or proof of no domain shift. Quality/combing and background dependence remain separate visual candidates. No technical feature has been established as directly fed to a model.

All containers inspected using a lightweight native ISO BMFF atom reader because ffprobe was unavailable. It skips media payload, reads brands/handlers/movie creation fields and accessible udta/meta/ilst tags. Audio/brands/parser errors: `{"audio_presence": {"no": 10208}, "brands": {"isom": 10208}, "probe_errors": {"": 10208}}`. Observed tag keys: `["moov/udta/meta/ilst/\u00a9too", "movie_creation_time"]`. Limited parser coverage means no certification that camera/GPS/custom metadata is absent. `container_metadata.csv` provides tags per file; values are container data, **not burned-in pixels**.

Observed accessible tag-value patterns: `{"{\"movie_creation_time\": \"unspecified (zero)\", \"moov/udta/meta/ilst/\\u00a9too\": \"Lavf59.27.100\"}": 10208}`. The zero movie-creation value is unspecified, not a claimed recording date. The Lavf encoder tag identifies software metadata, not a verified camera or biological identity.

Metadata existing does not mean a neural network sees it. The local extraction script reads frames, FPS and bounding boxes and writes cropped video; it does not demonstrate a full downstream training loader. No unrelated training pipeline was inspected. Filename metadata are audit grouping cues, not established model features. Technical property shifts would be **technical split bias/domain shift**, not automatic direct leakage. Review bitrate/content and subject/background dependence before stronger claims.

## 12. Class Distribution

| class_id | label | raw_label_rows | original_videos | original_parent_sequences | miniclips | miniclip_parent_sequences | subject_tokens | largest_parent | largest_parent_share | largest_subject_token | largest_subject_share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | sitting | 456 | 455 | 48 | 7090 | 48 | 9 | Fahamu6 | 0.06220028208744711 | Jacky | 0.24188998589562766 |
| 1 | standing | 154 | 154 | 36 | 993 | 35 | 8 | Jacky6 | 0.1540785498489426 | Jacky | 0.2457200402819738 |
| 2 | walking | 327 | 326 | 48 | 907 | 48 | 9 | Garissa5 | 0.11245865490628446 | Colebe | 0.20837927232635062 |
| 3 | hanging | 24 | 24 | 10 | 100 | 8 | 4 | Colebe8 | 0.4 | Colebe | 0.67 |
| 4 | climbing_up | 27 | 27 | 16 | 49 | 14 | 6 | Jacky8 | 0.20408163265306123 | Garissa | 0.22448979591836735 |
| 5 | climbing_down | 21 | 21 | 15 | 23 | 11 | 6 | Jacky8 | 0.2608695652173913 | Colebe | 0.30434782608695654 |
| 6 | running | 14 | 14 | 7 | 25 | 6 | 4 | Colebe4 | 0.48 | Colebe | 0.64 |

Raw label rows, unique original segments and derived miniclips are different units. Native-fold support and absent classes are explicit in `class_distribution_by_fold.csv` (validation rows are zero because no such definition exists; head-only tail exclusions marked intentional). Parent/subject-token concentration is in `class_distribution_by_parent.csv`. Single-label clip multiplication does not provide independent examples. High class imbalance plus very few parents for rare actions limits generalisation and trustworthy grouped validation; report both class support and recording support rather than aggregate accuracy alone.

## 13. Temporal Dependence

Recording-relative inclusive miniclip pair relationships: `{"all_within_parent_pairs": 1310657, "adjacent": 8300, "overlap": 11, "adjacent_cross_train_test_pairs": 24, "overlap_cross_train_test_pairs": 5, "separate": 1302346}`. Overlap/adjacent counts cover all within-parent pairs; `miniclip_interval_relationships.csv` retains **all overlap and adjacent pairs**, plus only the nearest separate neighbour for each left endpoint. Total separate pairs are counted analytically and not all exported. Opposite-role adjacency/overlap is counted per unique pair having at least one native-full crossing, not summed over folds. Cross-fold numbers in CSV identify exactly which within-fold boundaries are involved.

The 11 observed overlap pairs are one-frame overlaps at differently labelled original-segment boundaries under the native inclusive filename convention. Five of these pairs cross train/test in at least one fold. This is confirmed interval arithmetic but only a **MEDIUM / CANDIDATE** annotation-boundary inconsistency: whole-miniclip labels and independently encoded boundary frames do not establish a wrong action target without reviewing the transition. No labels were changed.

`temporal_parent_summary.csv` gives clips per prefix, source segments, label sets and connected same-label interval clusters: 894 such clusters. Those clusters are descriptive source-interval runs, **not independently verified behavioural events**. Adjacent windows, source overlap and many samples from one action segment mean many clips do not equal many independent actions. No effective-sample-size estimate is invented.

## 14. Cleanlab Readiness

Not run. A later seven-class single-label workflow requires stable unique miniclip IDs, explicitly reviewed target policy (not automatic source rewriting), fixed native order 0..6 above, and an N x 7 probability matrix from genuinely out-of-sample predictions. Prefer **recording-parent-grouped OOF** predictions and document native-fold results separately; do not call predictions on a training sample OOS. Native never-held-out examples require an explicit later coverage decision; rare-parent support can make group splits infeasible and needs transparent reporting. Exact label duplicates affect row weighting, not class names.

Later Cleanlab can flag suspicious labels, outliers and difficult examples; embedding-assisted duplicate-like review is a separate deferred extension. It cannot itself resolve source-parent dependence, fold design, box geometry, biological identity or absence of watermarks. No in-sample confidence should be presented as an independent label audit.

## 15. Prioritised Recommendations

1. **HIGH:** Review `fold_parent_sequence_overlap.csv` and decide what question evaluation answers: native benchmark vs unseen-recording generalisation. Keep those protocols distinct; no split redesign has been performed.
2. **HIGH:** Review rare-action source support and the severe/focal bbox cases before any training. Do not remove rare labels or declare all edge-OOB boxes unusable.
3. **MEDIUM:** Resolve a documented policy for never-held-out samples before later OOF/Cleanlab work; auxiliary membership is not independent hold-out evidence.
4. **MEDIUM:** Inspect candidate pair images and the manual shortlist; validate input-domain equivalence before asserting duplicate leakage. Expand sampled visual coverage if a cue is suspected.
5. **LOW:** Review exact duplicate label rows separately from conflicts; only then propose any downstream row-weighting or derivative-table policy.
6. Preserve all originals and native definitions. Any future cleaning/grouped split should be a separately authorised derivative, with tests and lineage. **This audit made no such changes.**

### Reproduction, safety and limitations

Code: `scripts/audit_chimpbehave_individual.py`; tests: `tests/test_audit_chimpbehave_individual.py`. Run in a fresh audit destination (the snapshot stage refuses an existing nonempty result folder): `python scripts/audit_chimpbehave_individual.py --phase all`. Independent phases are snapshot, media, analysis; finalize requires explicit saved visual-review notes. Stdlib + NumPy/OpenCV/Pillow only; fixed seed; native label/fold ordering retained. Full source hash/size/mtime/membership comparison: **PASS**. Source files 11272; changed files recorded in `SOURCE_INTEGRITY.json`. Integrity scope includes every native media/annotation/fold file, both archives and ChimpBehave acquisition sidecars, excluding only explicitly unrelated bundled metadata.

Full file hashes and sequential decoding are exhaustive for discovered native media. Frame similarity/visual inspection are sampled. Highest recording identity and subject tokens are filename-derived; biological identity and a complete real-world session timebase are not verified. Original/miniclip pixel domains differ. Container/custom-tag coverage is limited. No other dataset was analysed, compared, imported or combined.
