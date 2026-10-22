# PanAf500 chimpanzee-only derivative

Created: 2026-10-21T14:26:32.403902+00:00

## Species method

Species comes from each raw `annotations[].detections[].species` string. Only the exact value `chimpanzee` is retained. `gorilla` is excluded. Missing, null, or unrecognised species is counted as unknown and excluded, never guessed from appearance or neighbouring track labels.

The raw `ape_id` is video-local and is preserved unchanged, including valid ID 0. Species was also checked for consistency within each `(video_id, ape_id)` track. No species class IDs or action ID mappings were invented.

Observed species values: `chimpanzee`: 140,629 instances; `gorilla`: 60,801 instances.
Video-local tracks: 874. Conflicting track species: 0.

## Retained size and exclusions

| Metric | Count |
|---|---:|
| Original videos | 500 |
| Retained video references | 359 |
| Excluded gorilla-only videos | 141 |
| Retained chimp-only videos | 359 |
| Retained mixed chimp/gorilla videos | 0 |
| Videos with unknown species | 0 |
| Original instance annotations | 201,430 |
| Retained chimp instances | 140,629 |
| Excluded gorilla instances | 60,801 |
| Unknown/missing species instances | 0 |
| Frames containing both species | 0 |

## Original splits preserved

| Split | Original videos | Retained videos | Chimp instances | Excluded gorilla instances | Unknown instances |
|---|---:|---:|---:|---:|---:|
| train | 400 | 301 | 112,104 | 42,609 | 0 |
| validation | 25 | 25 | 14,744 | 0 | 0 |
| test | 75 | 33 | 13,781 | 18,192 | 0 |

These are instance-at-frame counts, not unique animals, events, or durations. No frames were resampled and no split membership changed. The official validation split already contains no gorilla videos.

## Raw chimp behaviour distribution

| Original action string | Chimp instance annotations |
|---|---:|
| `sitting` | 49,780 |
| `walking` | 45,221 |
| `standing` | 27,249 |
| `hanging` | 8,546 |
| `climbing_up` | 3,805 |
| `sitting_on_back` | 2,048 |
| `running` | 1,778 |
| `climbing_down` | 1,324 |
| `camera_interaction` | 878 |

All strings above are copied verbatim from `behaviour`. No actions were mapped to ChimpACT. `original_action_id` is blank when no numeric action ID exists in the source, not zero/background.

## Derivative layout and provenance

- `data/PanAf500_chimp/annotations/{train,validation,test}/`: one separate JSON for each retained video. Original frame order and IDs, empty frames, chimp detections, track IDs, behaviour strings, and box values are preserved. Additional frame flags/counts explicitly record gorilla/unknown exclusions.
- `data/PanAf500_chimp/manifests/chimp_video_manifest.csv`: includes every original video, even excluded ones. Use `keep_for_chimp_dataset == true` when selecting training videos. `original_video` is the original filename; `source_video_path` resolves relative to the project root.
- `dataset_harmonisation/panaf500_chimp_annotations.csv`: one chimp instance per frame per row. `source_instance_index` points to the original detection position, not the filtered position.
- `dataset_harmonisation/panaf500_mixed_species_frames.csv`: both-species frames, with original video/annotation references, counts, track IDs, and excluded gorilla boxes. A header-only file means zero cases were observed, not an omitted check.
- `data/PanAf500_chimp/manifests/gorilla_presence_frames.csv`: all original frames containing gorillas, including excluded videos and gorilla-only frames in a retained mixed video. This preserves evidence of excluded gorillas outside the chimp training annotations.
- `data/PanAf500_chimp/manifests/source_integrity_manifest.csv`: original file bytes, modification times, and SHA256 before/after.
- `data/PanAf500_chimp/manifests/filter_validation.json`: machine-readable counts and validation results.

No MP4s were copied, renamed, linked, or modified. The separate derivative contains video references only. A physical video folder is not required for these outputs; any future consumer requiring one should be discussed first.

## Frame/time conventions

Canonical `frame_index` is zero-based: `source_frame_id - 1`. `source_frame_id` preserves the raw one-based value. `timestamp` is elapsed seconds derived as `frame_index / video_fps`, not a raw timestamp or capture time. `timestamp_source` records this derivation. If FPS is unavailable, timestamp is blank, never silently set to zero.

The source `ape_id` is stored as `track_id`. Track IDs must be combined with `video_id` to obtain a dataset-wide key. Numeric zero is a valid ID. Bounding boxes remain raw image-pixel XYXY values, including fractional, negative, or out-of-image coordinates. No box cleaning was performed.

## Mixed-species handling

A video containing annotated chimps and gorillas is retained, even when they appear at different times. Every source frame is retained in its derivative JSON. Only chimp detections enter `detections`; excluded gorillas remain explicitly indicated by `video_contains_gorilla`, `frame_contains_gorilla`, exclusion counts, and the separate presence manifest. A frame with only gorillas becomes an empty chimp detection list with `frame_contains_gorilla = true`, not an unqualified empty frame.

Current result: **0 mixed-species videos and 0 both-species frames**. The branch is exercised by synthetic tests even when the downloaded dataset contains no mixed cases.

Mixed frames may need special handling later for chimp-detector training: visually similar gorillas would otherwise be unlabelled targets/background. Possible later policies include explicit ignore regions or a species-aware detector. No frames were removed and no training policy was applied now.

## Validation and original preservation

Every one of 140,629 canonical rows was checked against its exact raw frame/detection for species, original action/ID, track ID, bbox values, source path, frame offset, timestamp, and gorilla flags. All retained JSON detections were also compared to the exact source chimp subset. Non-chimp canonical rows: 0. Missing video references: 0. Duplicate source-instance keys: 0.

All 1,005 original PanAf500 files were fingerprinted before and after generation. File set, byte sizes, SHA256 values, and modification times were unchanged: **True**. All original gorilla data remains intact under `data/PanAf500/`.

Unknown/missing instance labels: 0. Conflicting track species: 0. No manual appearance-based species classification was used. The method depends on the publisher's species metadata; it does not independently establish biological identity from images.

No ChimpACT label harmonisation or model training was performed.
