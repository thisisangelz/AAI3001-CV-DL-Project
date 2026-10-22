# ChimpACT canonical annotation report

Source of truth: all raw JSON files in `data/ChimpACT_release_v1/labels/` and the original `action_list.txt`. Historical per-chimp manifests and the currently stale parser are NOT used to decode behaviours.

## Row contract and namespaces

One row = one raw chimp annotation record at one annotated frame. Multi-label fields `raw_action_id`, `model_class_index`, `action_list_id`, and `original_action` are aligned JSON arrays, preserving source order. Nothing is exploded into arbitrary single labels or merged across records. Empty arrays remain `[]` with `label_status=genuinely_empty`; `[0]` is moving, not background.

`model_class_index = raw_action_id` element-wise, and `action_list_id = raw_action_id + 1`. All 23 values are explicitly checked against the action list. A missing/malformed behaviour field aborts rather than becoming empty.

Raw image filename `000028.jpg` maps to video frame 280 (filename index times 10), not image_id and not frame 279. `frame_index` is zero-based, timestamp is frame_index/video_fps. Raw XYWH becomes un-clipped pixel XYXY by x2=x+w and y2=y+h. Original box values and source file/annotation/image indices are retained for traceability. No box cleaning, resampling, or behaviour remapping was performed.

`track_id` is the unchanged `bbox_id_ori`, not a guaranteed cross-video biological identity. The raw local `bbox_id` remains in `local_bbox_id`. Split names use `validation` for source `val`; membership is independently checked between AVA video membership and AST-read project split constants. AVA action columns are NOT used.

## Counts

Chimp instances: **56,324**. Action annotations: **64,289**.

Single-label instances: 48,710. Multi-label instances: 7,610. Genuinely empty: 4.

| Labels per instance | Instances |
|---|---:|
| 0 | 4 |
| 1 | 48,710 |
| 2 | 7,251 |
| 3 | 359 |

## Complete behaviour mapping and distribution

| Raw/model ID | action_list ID | Original action | Instances | Train | Validation | Test |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 1 | moving | 3,415 | 2,640 | 264 | 511 |
| 1 | 2 | climbing | 1,213 | 771 | 316 | 126 |
| 2 | 3 | resting | 19,581 | 15,438 | 1,801 | 2,342 |
| 3 | 4 | sleeping | 4,726 | 4,616 | 28 | 82 |
| 4 | 5 | solitary object playing | 9,107 | 7,135 | 798 | 1,174 |
| 5 | 6 | eating | 3,195 | 2,515 | 348 | 332 |
| 6 | 7 | manipulating object | 664 | 385 | 110 | 169 |
| 7 | 8 | grooming | 3,504 | 2,549 | 558 | 397 |
| 8 | 9 | being groomed | 3,186 | 2,240 | 592 | 354 |
| 9 | 10 | aggressing | 40 | 3 | 36 | 1 |
| 10 | 11 | embracing | 4,239 | 4,022 | 70 | 147 |
| 11 | 12 | begging | 45 | 0 | 40 | 5 |
| 12 | 13 | being begged from | 48 | 1 | 42 | 5 |
| 13 | 14 | taking object | 14 | 7 | 7 | 0 |
| 14 | 15 | losing object | 14 | 7 | 7 | 0 |
| 15 | 16 | carrying | 405 | 270 | 46 | 89 |
| 16 | 17 | being carried | 229 | 148 | 45 | 36 |
| 17 | 18 | nursing | 996 | 696 | 200 | 100 |
| 18 | 19 | being nursed | 808 | 609 | 99 | 100 |
| 19 | 20 | playing | 3,918 | 3,036 | 474 | 408 |
| 20 | 21 | touching | 4,848 | 2,804 | 844 | 1,200 |
| 21 | 22 | erection | 1 | 0 | 0 | 1 |
| 22 | 23 | displaying | 93 | 4 | 36 | 53 |

## Split instance counts

- test: 5,998
- train: 44,668
- validation: 5,658

Historical regression sample: video `Azibo_ObsChimp_2015_11_26_a_clip_1000_2000`, frame 280, original track prefix `28a1117a`: raw `[0]`, model `[0]`, action-list `[1]`, names `["moving"]`. Moving survives in all **3,415** raw-positive instances. All 56,324 CSV records passed a full round-trip check.

Warning: this checkout's `notebooks/video_pipeline/chimpact.py` still discards raw ID 0 and indexes other raw IDs directly against the one-based action list. This independent audit bypasses it. Its source is preserved, not fixed or used to regenerate any historical artifact. New canonical correctness does not repair old features, targets, classifiers, evaluations, or notebook outputs.
