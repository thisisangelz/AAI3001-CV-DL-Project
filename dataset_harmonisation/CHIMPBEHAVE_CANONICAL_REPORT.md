# ChimpBehave canonical annotation report

Created: 2026-10-22T12:25:23.157653+00:00

## Representation and unchanged sources

One row = one labels.csv source row linked to one local focal frame/box. The sequence action is propagated, not newly annotated at frame level. Duplicate source rows are intentionally expanded, never dropped. Raw XYXY float pixels, local track ID 0, original class names and native class IDs are unchanged. No shared/model class ID is invented. Native IDs are dataset-local: ChimpBehave ID 0 means sitting, whereas ChimpACT raw/model ID 0 means moving. Do not combine these integers as shared targets.

Canonical rows: **193,590**; unique video/frame/box instances: **193,372**. The two duplicate label rows contribute **218** additional provenance-linked rows. There remain **1,693** out-of-bounds rows, unchanged. Distinct duplicate source-row indices: 1022 and 1023 (one-based data rows; CSV lines 1023 and 1024). `duplicate_source_row` marks later duplicate occurrences; `source_key_has_duplicate_rows` marks both copies. The complete native label row is recoverable from its source index.

`frame_index` is zero-based within the original sequence, timestamp is seconds = frame/25, and `individual_id` is blank because no global identity field exists. `official_fold` is a JSON list of exact annotation-list memberships for the covering supplied miniclip. Frames outside supplied/official clips have [] and retain their annotations. `split` is blank, not guessed from a fold. Fold memberships overlap across repeated CV runs and must not be summed as independent data.

## Behaviour counts

| Exact original action | Canonical rows incl duplicates | Unique frame/box instances | Original sequences |
|---|---:|---:|---:|
| climbing_down | 707 | 707 | 21 |
| climbing_up | 1235 | 1235 | 27 |
| hanging | 2215 | 2215 | 24 |
| running | 608 | 608 | 14 |
| sitting | 146124 | 145923 | 455 |
| standing | 21367 | 21367 | 154 |
| walking | 21334 | 21317 | 326 |

## Fold distribution of canonical rows

| Official annotation list | Canonical rows |
|---|---:|
| CB_OOD_all_cls | 183940 |
| CB_OOD_head_cls | 180000 |
| CB_test_cv1 | 36700 |
| CB_test_cv1_head_cls_balanced | 10860 |
| CB_test_cv2 | 36700 |
| CB_test_cv2_head_cls_balanced | 10860 |
| CB_test_cv3 | 36700 |
| CB_test_cv3_head_cls_balanced | 10860 |
| CB_test_cv4 | 36700 |
| CB_test_cv4_head_cls_balanced | 10860 |
| CB_test_cv5 | 36900 |
| CB_test_cv5_head_cls_balanced | 10880 |
| CB_train_cv1 | 147240 |
| CB_train_cv1_head_cls_balanced | 43560 |
| CB_train_cv2 | 147240 |
| CB_train_cv2_head_cls_balanced | 43580 |
| CB_train_cv3 | 147240 |
| CB_train_cv3_head_cls_balanced | 43560 |
| CB_train_cv4 | 147240 |
| CB_train_cv4_head_cls_balanced | 43560 |
| CB_train_cv5 | 147040 |
| CB_train_cv5_head_cls_balanced | 43560 |

## Source relationships

1,021 original sequence videos have 1,021 primary bbox JSONs and 1,023 labels.csv rows. The archive supplies 9,187 non-overlapping, 20-frame, cropped miniclips. Those miniclips reuse original sequence footage; they are not extra independent videos or canonical instances. Trailing frames and short sequences lacking miniclips are retained here. The checkpoint bbox JSON is an ancillary copy, not an additional sequence annotation. `annotation_source_file` identifies labels.csv; `bbox_annotation_source_file` plus record/group/box indices identifies the raw spatial annotation.

The focal sequence label is not an exhaustive behaviour label for every chimp visible in the frame. No bbox clipping, duplicate removal, new miniclip creation, resampling, harmonised target, or raw-file edit occurred. See chimpbehave_duplicate_label_row_provenance.csv and chimpbehave_extension_validation.json for machine-readable reconciliation.
