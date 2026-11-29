# Dataset preparation and evidence

This audit supports the root README's data section. Counts were regenerated on
29 November 2026 from **1,543 local native annotation files and MP4 sample-table
headers**. This was not a full-video decode, new model evaluation or exhaustive
human label audit. The selected illustration frames were decoded and inspected.

- [Machine-readable statistics](native_statistics.json), including native labels,
  box-label frequencies, durations, frame rates, resolutions and split counts.
- [Per-video inventory](native_video_inventory.csv): repository-relative paths,
  annotation hashes, parent groups, source/project splits and header measurements.
- [Example provenance](example_manifest.json): exact frames, boxes, native action
  lists and figure hashes. Examples contrast outdoor zoo, forest and indoor zoo
  settings without looking at model predictions. ChimpACT and ChimpBehave use
  master-train clips; PanAf reuses a previously inspected validation recording.
  The ChimpACT example was selected
  for physical overlap after screening geometric candidates and inspecting the
  decoded frame. Labels now appear directly beside boxes, without confidence
  scores. The figures illustrate annotation formats and scene difficulty.
  ChimpBehave uses `Benga2_2275_2477`, frame 101: two visible chimps, but only
  one original focal box and its native `sitting` label. Friend 2's review has an
  additional box, which was used to identify the example, not to draw its overlay.
  The review export path/hash is recorded solely as selection evidence. All three
  overlays render native annotations; the ChimpBehave example demonstrates their
  incomplete full-scene coverage. No training inputs were changed.
- [Edit-scope guard](readme_edit_guard.json): hashes of the README content outside
  the replaced section, preserving the user's existing edits.

## Published scope versus the supplied files

**ChimpACT:** the [project](https://shirleymaxx.github.io/ChimpACT/) describes
163 clips; the [paper](https://arxiv.org/html/2310.16447) says these were sampled
from roughly 405 hours of focal recordings. Our local copy also has 163 clips.
That supports describing access to the curated benchmark rather than the full
recording archive; it does not establish a further team-only subset of a larger
released benchmark. The published appendix specifies 127/17/19 clips; the
supplied split CSVs instead contain 120/18/25. Neither set is our merged split.

**PanAf:** the [author project](https://obrookes.github.io/panaf.github.io/) and
[data deposit](https://data.bris.ac.uk/data/en_GB/dataset/1h73erszj3ckn2qjwm4sqmr2wt)
distinguish the larger, coarsely labelled collection from the densely annotated
500-video part. The local filtering manifest records **500 → 359 clips**,
removing 141 gorilla-only clips and retaining 140,629 chimp box observations.
It reports no mixed-species retained clips, no action remapping or coordinate
cleanup at that filtering step, and unchanged original-file fingerprints.

**ChimpBehave:** the [author repository](https://github.com/MitchFuchs/ChimpBehave)
describes the roughly 193k-frame version matching our local seven-class package.
The [2025 journal version](https://link.springer.com/article/10.1007/s11263-025-02484-6)
reports an expanded 1,362-segment, eight-class collection, including swinging,
and additional sparse keypoint annotations. Those totals and extra resources
must not be attributed to our older local package.

The [2024 paper](https://arxiv.org/html/2405.20025v1) reports 1,121 segments,
compared with 1,021 in our local package. The reason for that difference has not
been established. It also describes manually seeded, model-assisted focal
tracking, followed by track correction and interpolation. Dense native boxes
should not be described as independently hand-drawn annotations for every frame.

Published headline frame/duration totals need not equal this local copy's header
totals. In particular our ChimpACT files contain **161,980 encoded frames / 96.32
minutes**, while the project headline is 160,500 frames. We report the local
measurements without claiming to have resolved the release discrepancy.

## Adapter checks and actual fixes

The [canonical adapter](../../data/chimp_merge_v3/merge_core.py) preserves raw
records alongside canonical coordinates and provenance. The new scan found
**zero annotation-hash, frame-count, frame-rate or dimension differences** from the current frozen
`c94a42cc…` manifest. It does not rehash all video bytes; media identity and exact
duplicate checks belong to the original versioned build.

| Source | Native representation | Project conversion / check |
| --- | --- | --- |
| ChimpACT | COCO-style `xywh`; sparse numbered images; 23 action IDs; appearance UUID, numeric identity, 16 keypoints and visibility | Convert to pixel `xyxy`; image filename number × 10 determines decoded frame; raw zero-based action IDs mapped by explicit vocabulary, not display-list numbering. Preserve appearance tracks separately from ambiguous numeric identity. |
| PanAf chimp | One-based frame IDs; pixel `xyxy`; video-local ape IDs; species; one behaviour per instance | Subtract one from frame ID; retain chimp instances and explicit empty frames; retain local track scope and native nine-class vocabulary. |
| ChimpBehave | Zero-based frame IDs; focal track box/confidence; `labels.csv` segment class | Flatten track-box nesting; associate one native class with its segment; preserve confidence as source metadata, not an annotation-quality score. Deduplicate two identical label rows; conflicting labels fail. |

There are **225 PanAf and 1,693 ChimpBehave boxes outside image boundaries**;
canonical boxes are clipped while original coordinates remain available. None
becomes unusable after clipping in the source profile. This fixes geometry for
consumers; it does not prove the box fits the chimp semantically. ChimpACT has
**148 missing expected every-tenth-frame positions across seven clips** and
four boxes without actions. Missing frames are not negatives; empty action lists
remain unknown rather than manufactured negative labels. Native explicit empty
frames are separate: 24 ChimpACT and 25,481 PanAf.

The historical classifier action-ID offset was a **project parsing bug**, not a
reason to rewrite source labels. Use only corrected-run results identified in
[the evidence guide](../PROJECT_EVIDENCE.md).

## Human work, validation and limits

The [submission audit](../chimpbehave_review_audit/submission_audit.md) documents the original
manual annotation delivery and its checks. Its warning that completeness was
unconfirmed was accurate at that time. The later
[external evaluation adapter](../../notebooks/video_pipeline/mobilenet_external_evaluation.py)
explicitly records the owner's 21 November confirmation that every visible chimp
was checked within the intended evaluation scope. The legacy submission approval
fields were not retrospectively rewritten.

- **Friend 1:** 3,950 patches over 70 clips: 3,437 additions, 366 updates and 147
  coverage declarations. The fresh audit replayed all patches through the
  canonical function in memory without conflicts. Only 147 frames carry explicit
  legacy approval flags; 3,172 frame positions have edits. These are different
  scopes, not interchangeable completeness counts.
- **Friend 2:** 40 unique clips, 100 rectangle tracks; the later export repeats
  20 earlier tasks identically. Read submitted annotation results, not embedded
  predictions. Convert percentage coordinates to pixels, subtract one from this
  delivery's frame positions, honour enabled intervals and interpolate keyframes.
  The original audit compared focal-box alignment: mean IoU 0.99734 with the
  corrected indexing versus 0.94744 without it. That is an alignment check,
  not detection AP or proof all labels are correct.
- Structural checks cover source hashes, expected old values, IDs, finite and
  positive geometry, boundaries and temporal order. The earlier 12-frame preview
  plus 57-frame survey provide decoded spot checks, not a population error rate.
  Overlapping boxes can represent different animals and are not auto-deleted.
- The external scope uses Friend 1's edited frames and Friend 2's reviewed clips;
  excluding all repeated parent/frame endpoints gives **46,604 frames / 80,202
  boxes**. Keyframe expansion is not a count of individually hand-drawn boxes.

**No built v4 release exists in the current local folder.** These submissions
remain separate from v3, whose active correction list is empty. The external
adapter applies its own declared review scope. Do not claim the frozen detector
training pool was retrained on these edits.

For future reviews, use the [viewer](../../notebooks/video_viewer.ipynb), inspect
decoded overlays and neighbouring frames, and export corrections with reviewer,
reason, source hash and expected old values. Record frame-specific alignment and
full-scene coverage separately; leave uncertain actions unknown. Apply reviewed
patches through the [versioned input format](../../data/chimp_merge_v3/ANNOTATION_INPUTS.md),
rebuild under a new identity, then repeat structural checks and decoded overlays.
Preserve the split lock; a new relationship crossing partitions requires an
explicit new protocol rather than silently moving test data.

## Split and task-view boundaries

The [v3 policy](../../data/chimp_merge_v3/PROTOCOL.md) allocates 70/15/15 by independent
component count. It keeps 23 ChimpACT parents and 50 ChimpBehave parents intact.
PanAf's 188 reviewed viewpoint IDs form 176 blocks; three approved additional
links reduce these to 173 components. Background screening proposed links using
masked representative frames; humans accepted the links. Similarity alone did
not set a shared recording label. One unresolved PanAf clip stays quarantined.

The deterministic seed-42 search considers action-window support, positive
recordings, volume and measured visual-condition proxies, with weights 4/2/1/0.5.
All 16 ChimpACT output classes must have positive supported windows in each
partition. That is not a guarantee for every external native action. The supplied
ChimpACT split has no detected parent crossing in the local profile, so the
custom split is **not evidence that the official split was leaky**. It provides
a joint task-aware protocol with explicit group constraints and frozen provenance.

The current master release and an experiment's pinned export are distinct.
The detector's frozen view and classifier's earlier `db094f01…` window release
must be read from their run manifests rather than reconstructed from `CURRENT`.
Eligibility also differs from human approval: source-wide v3 review flags remain
false, while native-benchmark consumers state their separate admission policy.

## Reproduce this bounded audit

From the repository root, with the project's existing Python environment and
local native datasets installed:

```powershell
python -B tools/build_dataset_readme_evidence.py
python -B tools/build_dataset_readme_figures.py
```

The first uses Python's standard library and reads annotations/header metadata.
The second additionally needs OpenCV and Pillow, plus the Arial font on Windows.
It decodes twelve candidate frames and writes three selected illustrations.
Both commands were run successfully in the existing local environment; this is
not a fresh-install verification. Original media and labels are never edited.
