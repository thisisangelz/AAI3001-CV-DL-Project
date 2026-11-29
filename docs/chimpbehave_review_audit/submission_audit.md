# ChimpBehave submission audit

> **Scope:** Dated submission audit. Full-scene completeness was confirmed later for the declared external scope; the original approval-field findings below remain historical. See the root README for the final evaluation role. [Project overview](../../README.md).

Audit date: 15 November 2026. This is an audit of the four files in
`data/chimp_merge_v4`, against the frozen v3 build whose ID begins `c94a42cc`.
The submissions have not been applied to that build. Training, dataset inputs,
existing work, and frozen splits have not been changed.

Both submissions contain useful annotations and can be converted into detector
data. Neither delivery establishes exhaustive full-scene review of all its
frames. A one-class detector needs a complete set of chimp boxes on each admitted
image. Track IDs and action labels are optional for this task. Missing animals
affect evaluation too: a correct detection of an unannotated chimp can be scored
as a false positive.

## Friend 1

`friend1_corrections.json` contains 3,950 approved patches across 70 clips:

| Operation | Count |
| --- | ---: |
| Add chimp instance | 3,437 |
| Update existing instance | 366 |
| Set full-scene frame coverage | 147 |

All patches were replayed in memory through the existing v3 native adapter and
correction function, using the actual original annotation files. All 70 videos
passed: no stale source hashes, expected-value conflicts, duplicate patch IDs,
invalid resulting boxes, or same-frame track-ID collisions were found.

There are 3,172 distinct frame positions with at least one patch. The 70 source
clips contain 5,749 frame occurrences in total; those totals do not imply that
all their frames are fully annotated.

`friend1_reviews.json` provides alignment and full-scene approval for exactly
147 frames, matching exactly 147 full-scene coverage patches:

| Clip | Explicitly approved frames | Resulting chimp boxes |
| --- | ---: | ---: |
| Colebe4_9_154 | 146, the entire clip | 292 |
| Colebe6_2498_4130 | 1, zero-based frame 122 | 3 |
| Total | 147 | 295 |

These are the only frames that satisfy the existing ChimpBehave detector
approval requirements after applying these files. The other edits are useful,
but need coverage confirmation and recorded alignment/full-scene approvals.
Their absence could be an incomplete approval export; it does not prove that
the human reviewers did no additional work.

Of the added boxes, 1,387 have no action label and 148 have no track ID. Neither
condition blocks a chimp-only detector. The supplied nonempty action lists are
single-label. Track IDs must be scoped to their video.

See `friend1_by_video.csv` for all 70 clips and their approval counts.

## Friend 2

Both files are Label Studio task exports containing one submitted,
non-cancelled annotation per task. They contain actual annotation results,
including non-focal boxes, rather than only a list of model predictions.
Some submitted regions retain a prediction origin, which is normal for a
model-assisted workflow and does not establish whether they were visually
checked. The `ground_truth: false` UI flag is not itself a rejection of them as
ground truth.

The later file repeats all 20 batch 1 tasks with identical annotation result
content, then adds the 20 batch 16 tasks. The 40 unique clip IDs match the two
lists supplied in the message. Do not count or import the repeated batch twice.

| Unique batch | Clips | Video frames | Duration at 25 fps |
| --- | ---: | ---: | ---: |
| 001 | 20 | 2,613 | 104.52 seconds |
| 016 | 20 | 40,825 | 1,633.00 seconds |
| Total | 40 | 43,438 | 28 minutes 57.52 seconds |

The clips come from 26 parent recordings. There are 100 video rectangle regions,
with region IDs usable as video-local track identifiers. These are not verified
biological identities or a guarantee that fragments across occlusions/re-entry
have been linked.

All stored rectangle keyframes passed finite/positive-size, image-boundary,
frame-range, sequence-order, zero-rotation, and frame/time checks. Clip frame
counts and fps match the local v3 metadata. No exactly duplicated rectangle
regions were found within an annotation.

### Import details

- Read `annotations[].result`; do not substitute embedded pre-review predictions.
- Use `type: videorectangle` for boxes. Choices and text results can repeat the
  same geometry and IDs; they are not additional animals.
- Convert percentage `x, y, width, height` into pixel `xyxy`, using each video's
  actual width and height.
- These specific exports use positions 1 through N. Subtract one to obtain
  the project's zero-based decoded frame index. Comparison with the original
  focal boxes supports this: mean focal IoU across 40 regions is 0.99734 with
  that mapping, versus 0.94744 without it. This is evidence for this delivery,
  not a universal rule for every Label Studio export.
- Respect `enabled` visibility boundaries and interpolate between keyframes.
  Raw sequence entries are not a dense per-frame annotation table.

The [Label Studio export documentation](https://labelstud.io/templates/video_object_detector)
describes keyframe interpolation and its export option. The audit's provisional
linear expansion produces 73,607 box observations across all 43,438 frames,
including 24,967 multi-chimp frames. These are reconstructed candidate counts,
not a claim that 73,607 boxes were individually drawn or reviewed. The exporter
stores 24,862 region keyframe entries across 22,386 distinct frame positions.
Use a verified adapter or an interpolated export before final evaluation.

### Actions

There are 97 regions with one selected action and three without an action
choice. None has multiple selected actions. Eight use `mixed_or_transition`
and two use `unknown`; eight transition notes and one `swinging?` note are also
present. The notes do not automatically become temporal action labels.

For example, one note says `1-59: sitting, 50-111: walking`; that overlapping
interval needs clarification for action recognition. No clarification of that
action note is needed for chimp-only detection. Three unlabelled regions are
in `Benga4_6807_9175`. See `friend2_notes.csv` for the text.

The delivery does not carry explicit full-scene completeness approvals. Confirm
with the reviewer whether all visible animals were checked throughout every
clip, including intervals between keyframes and small/partly hidden animals.
Record approval at the actual reviewed scope before promoting the candidate
frames to evaluation ground truth.

## Decoded visual inspection

The audit generated a 12-frame initial contact sheet and a 57-frame survey
covering a midpoint from every Friend 2 clip, selected earlier/later positions
in long clips, and three overlapping-box cases. All those frames decoded.
The inspected overlays show that extra non-focal animals are being boxed and
that coordinate conversion is plausible. They are a spot check, not an
exhaustive review of 43,438 frames.

Ten box-pair/frame overlaps with IoU >= 0.6 are listed in
`overlap_candidates.csv`. They are review candidates, not duplicate-box findings:
different animals can overlap. Additional temporal strips demonstrate this in
the Xindra clip, where a swinging chimp crosses the seated focal animal. Do not
automatically remove boxes because their IoU is high.

See `sample_overlays.jpg`, `survey_sheet_01.jpg` through `survey_sheet_05.jpg`,
and the two `motion_*.jpg` strips. There is no basis from this sample alone to
certify every frame as complete or to estimate an overall annotation error rate.

## Scale relative to available ChimpACT and PanAf annotations

These counts are from the current local v3 manifest, before experiment frame
caps, sampling, or split filtering. They are not counts of universally
human-approved frames or the full original external dataset releases.

| Source | Clips | Full-scene candidate detector frames | Valid chimp boxes |
| --- | ---: | ---: | ---: |
| ChimpACT | 163 | 16,052 | 56,324 |
| PanAf chimp subset | 359 | 129,203 | 140,629 |
| Combined | 522 | 145,255 | 196,953 |

Friend 2's 43,438 candidate frames are about 29.9% of that combined frame count
and 22.5% of the local ChimpBehave frame count. Its 28.96 minutes are 15.6% of
the combined ChimpACT/PanAf video duration. The frame and duration ratios differ
because ChimpACT boxes are sparsely annotated. Adjacent video frames are highly
correlated; 43,438 frames are not 43,438 independent scenes.

The 147 explicitly approved Friend 1 frames represent only two clips, so they
are a small starting subset rather than a diverse standalone benchmark.

## Validation versus test

For the proposed question of transfer to an unseen dataset/background, reserve
the fully checked ChimpBehave data as an external test set and retain grouped
ChimpACT/PanAf validation data for model selection and stopping. An external
test measures transfer; it does not itself force the trained model to generalise.
If ChimpBehave scores drive model/threshold/augmentation decisions, that portion
has become validation data and a separate untouched test portion is needed.
This follows the [validation/test distinction](https://scikit-learn.org/stable/modules/cross_validation.html).

Keep related clips from a parent recording together. The current v3 manifest
already assigns Friend 2's clips across train (30), validation (3), and test (7).
The proposed dataset-held-out experiment is a new protocol, not a silent edit to
those existing splits. Ensure any claimed test clips were not used in fitting
or selecting the models being assessed. The audit has not changed the protocol.

## Reproduce

From the repository root, run with the existing `cvdl` Python:

```powershell
& 'C:\Users\tzhik\.conda\envs\cvdl\python.exe' tools/audit_chimpbehave_reviews.py --previews --motion-checks
```

The tool reads source files and SQLite in read-only mode. It writes only its
audit outputs here. `audit.json` contains the four input SHA-256 fingerprints,
the reference build ID, all machine checks, totals, and raw note text.
