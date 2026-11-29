# Fresh design for a combined primate dataset

> **Scope:** Historical design proposal and native-source profile. Its protected-source-split recommendations and proposed auxiliary heads are not the final v3 split or deployed classifier. Use the root README for the implemented system. [Project overview](../../README.md).

Reviewed 2 November 2026; window-alignment decision updated 3 November 2026. Goal confirmed with the user: support detection, tracking and behavior together, preserve native labels, and add a common broad behavior task. This is a design and source profile, not a newly published merged dataset. The old merger and its output are not inputs to the new profiling script. See `BUILD_READINESS.md` for remaining checks and the initial build contract.

**Recommendation: one versioned master index with separate task views.**

Keep the three extracted sources unchanged and reference their media by configurable relative paths. Put their videos, explicitly annotated frames, boxes, original IDs, labels, annotation scope, provenance and split assignments in one master index. Export detection, tracking and behavior views from that index using different eligibility rules. One universal row-level training flag would hide important differences between the sources.

The current files are sufficient to build that index. ChimpBehave's useful reference metadata is already in the retained ZIP, so no additional download is necessary. PanAf recording-event metadata and independent pixel/alignment checks remain outstanding before claiming a fully screened event-independent benchmark.

**Fresh observations from the extracted source files.**

| Source | Videos | Parent recordings identifiable here | Explicit annotation frames | Box records | Explicit empty frames |
|---|---:|---:|---:|---:|---:|
| ChimpACT | 163 | 23 | 16,052 | 56,324 | 24 |
| ChimpBehave | 1,021 segments | 50 | 193,372 | 193,372 | 0 |
| PanAf chimp-only | 359 | 359 video IDs; events unknown | 129,203 | 140,629 | 25,481 |

These counts are source annotation records, not counts of independent training examples. Empty records are distinct from frames for which there is no annotation. Box completeness still needs visual sampling, particularly before adding external detector training data.

All 1,543 extracted videos were fingerprinted: no byte-identical video pairs were found across this collection. The extracted ChimpBehave videos and primary annotation files agree with the fingerprints retained in its archive; PanAf videos agree with the source-integrity manifest. This does not rule out re-encoded duplicates, related capture events or annotation/pixel misalignment. Container sample tables confirm 25/50 FPS ChimpACT media, 25 FPS ChimpBehave, and 24 FPS PanAf. Container checks are not full decoding verification.

**1. Preserve the information each source actually provides.**

ChimpACT has sparse behavior/keypoint annotations, multiple individuals per frame, multilabel behaviors and both numeric identities and original track UUIDs. Preserve `bbox_id` and `bbox_id_ori` separately. The UUID identifies an appearance tracklet; a trusted numeric identity can associate multiple tracklets with the same animal. Numeric ID 23 is demonstrably ambiguous because distinct boxes in the same frame share it. Do not use it alone as a unique appearance track, and do not invent a global biological identity for those ambiguous instances.

For crop tubes, use original UUID tracklets and explicit continuity checks. For identity-based association/re-identification or MOT evaluation, use the protocol's declared identity semantics: trusted identity labels can link multiple tracklets; different UUIDs alone do not prove different animals. Retain unknown identities as unknown. This distinction prevents both mixing separate chimps and incorrectly treating two appearances of one known chimp as different identities.

ChimpBehave supplies one focal target per frame, a local target ID 0, and one behavior label per segment. The filename supplies the parent focal recording and original frame range. Preserve those fields and a separately flagged animal-name identity hint. Do not concatenate discontinuous segments into one continuous tracked video or interpret target 0 as a global chimp ID. Its [source description](https://arxiv.org/html/2405.20025#S3) explicitly notes that other chimps may be present in the footage.

PanAf supplies dense frame-level boxes, species, a behavior category and video-local ape IDs. Scope these IDs to the video; repeated ape ID 0 across videos is not a shared biological identity. Preserve the chimp-only derivative provenance and its native split. Its [official description](https://obrookes.github.io/panaf.github.io/) distinguishes intra-video identity annotations from cross-video identity.

Native vocabularies remain separate, versioned vocabularies. ChimpACT JSON behavior IDs are zero-based while `action_list.txt` IDs are one-based. ChimpBehave's numeric class order is different again, and PanAf uses behavior strings here. Map via named source vocabularies, never by assuming numeric IDs align. Preserve ChimpACT keypoints, visibility source codes and native extra fields even when the present task does not use them. Do not interpret a visibility code using another dataset's convention.

**2. Add a carefully defined common motion task.**

Use a three-class primary motion state for samples where an unambiguous source label supports one:

| Common class | ChimpACT positive labels | ChimpBehave/PanAf positive labels |
|---|---|---|
| horizontal movement | moving | walking, running |
| climbing | climbing | climbing_up, climbing_down |
| stationary | resting, sleeping | sitting, standing |

This is a new coarse task, not a claim that the original behavior categories are identical. In particular, stationary intentionally includes sleeping, while the original sleeping label remains available. The grouping starts from the definitions in the [ChimpACT ethogram](https://arxiv.org/html/2310.16447#A1). Do not infer a particular fine posture, such as sitting, from ChimpACT resting.

Use a categorical loss on an explicit supported motion label. When a sample is labeled stationary under this task, the other two motion alternatives are negative alternatives. This avoids the positive-only supervision problem. A sample without an observed motion label has no target for this head; it is not assigned three negatives or guessed to be stationary.

The fresh profile finds 28,932 unambiguous ChimpACT box/keyframe examples for this task. Another 27,391 ChimpACT boxes have no supporting locomotion label, and one has contradictory moving/resting labels. Many of the unsupported motion examples still have valid social/object behaviors. Retain all of them in the master index; disable only the unsupported/conflicting motion target.

Unknown is a supervision status, not an automatically learned fourth behavior class. The common task is conditional on its defined coverage; a largest softmax score alone is not evidence that an out-of-coverage behavior was recognized correctly. Preserve native/out-of-common cases for evaluation of uncertainty and any later abstention policy.

Hanging, sitting-on-back and camera interaction are retained in native labels. They do not automatically determine one of the three common motion states. Inferring hanging=climbing, or camera interaction=object playing, would add unverified semantics.

**3. Retain richer behavior supervision through auxiliary tasks.**

The behavior model can share a feature backbone while learning:

- The three-class motion task from all supported sources.
- ChimpACT's native multilabel task, supervised only by ChimpACT labels under an explicit native annotation policy. The user confirmed on 3 November 2026 that all 23 labels remain in the master index while the initial model trains 16 classes, excluding aggressing, begging, being begged from, taking object, losing object, erection and displaying as model outputs. Excluding a rare output does not imply a replacement motion label and must not discard unrelated valid annotations.
- Separate native ChimpBehave seven-class and PanAf nine-class heads initially, to make supervision explicit. A later alternative is a shared nine-class fine head with ChimpBehave loss restricted to its seven annotated alternatives and PanAf loss using its nine.

Do not manufacture fine walking/running labels for ChimpACT, or negative social/object labels for the other sources. Do not discard an animal's detector box because it lacks a behavior target. Normalize losses per valid sample/task/source, then combine with explicit weights; the number of known label entries should not silently determine source influence. Tune weights on validation only.

The 23-class task cannot establish social behavior recognition in wild PanAf footage: that supervision is absent. Report that limitation even if the shared backbone makes transfer plausible. Preserve original labels regardless of which classes are currently evaluated.

This dataset design does not require sharing one encoder between RF-DETR and the video behavior classifier. Those modules can retain their own architectures and train from their respective task views.

**4. Detection must use full-image annotation scope.**

Export one full image with every accepted chimp box in that frame, including boxes with missing behaviors, ambiguous identities or motion classes outside the shared task. Use one detector category, chimpanzee. ChimpACT/PanAf are candidate full-scene sources, subject to completeness and alignment QA.

Default ChimpBehave full frames to ineligible for ordinary all-chimp detector training. Focal-only annotations can make correct detections of other visible chimps look like false positives/background. A crop around the focal animal is not automatically complete either. Admit frames only after confirming all relevant visible animals are boxed, adding missing boxes, or explicitly implementing a suitable partial-label detector objective. Keep that approval in a review record rather than relabeling the entire source as complete.

Retain explicit empty frames from comprehensive annotation sources as negative-image candidates. Verify source policy and representative pixels before admitting them. Missing annotations are never sufficient evidence of an empty image. Never silently remove a bad box while retaining the same visible animal as unlabeled background: use a supported ignore-region mechanism or quarantine the frame until reviewed.

**5. Tracking must preserve timelines and distinguish partial/sparse ground truth.**

Keep videos chronological and maintain exact frame/timestamp references, coverage masks, tracklets, identity fields and observation status. Process original footage at inference cadence; do not reorder or shuffle tracking sequences.

ChimpACT's supplied action/pose labels do not provide observed boxes at every video frame. There are 148 absent positions even on the expected every-tenth-frame grid across seven clips. Preserve those gaps as unannotated. A dense tracker may still run over all footage, but scoring must use an explicit observed-frame mask/protocol or suitable separately supplied dense GT. Interpolated boxes can assist cropping, but must be marked estimated and must not silently become human ground truth for detector/tracking evaluation.

PanAf is the more direct dense multi-individual tracking source here. ChimpBehave's focal track can support focal/track-conditioned auxiliary tasks, but full-scene tracking metrics would penalize valid tracks of other unannotated animals. Exclude it from ordinary multi-object HOTA/IDF1 evaluation until full-scene labels are available or use an explicitly different target-conditioned task.

**6. Sample in time and use valid track tubes.**

Use decoded presentation timestamps for timing/alignment, with container FPS as supporting metadata. Do not use a global COCO `image_id` as a local video frame number, or enumerate sparse ChimpACT image entries as if they were contiguous. The local filename index identifies the annotated image position here; native behavior keyframes use a stride of ten video frames. Verify that conversion on decoded overlays, including 50-FPS clips, before freezing the adapter.

Construct a padded union of target-track boxes over a window or aligned per-frame crops, respecting track gaps and truncation. For ChimpACT social/object recognition, retain surrounding-frame and other-animal context as an optional second view; a tight target-only crop can remove an interaction partner. Do not invent partner IDs from simultaneous action labels.

Do not impose a universal 2.5-second minimum: 502 of 1,021 ChimpBehave segments are shorter, including 10/14 running segments and 19/21 climbing-down segments. That would remove much fine-action supervision. A reasonable first shared-motion protocol to validate is approximately 0.8-second windows sampled to the backbone's input frame count; 126 segments are shorter than that and should have an explicit short-context policy. Keep longer windows available for the ChimpACT-rich task. Published native benchmarks use their own defined sample units and must remain separate evaluation protocols.

These durations are starting configurations to validate, not empirically established optima. Keep center-keyframe label support distinct from a constant segment label or a dense per-frame label. Short clips can remain useful for other tasks even when excluded from a temporal behavior view. Repeating two frames to obtain a 16-frame tensor does not create motion evidence.

On 3 November 2026 the user selected centred windows for recorded-video analysis. Keep the original labelled frame at the declared centre target position. For the initial strict behavior view, require supported footage on both sides and skip the window if unavailable; do not silently shift it earlier or pad it. This supersedes the earlier optional boundary-shifting suggestion for this configuration. Preserve original annotations and other task eligibility. With an even input count such as 16, declare one central sample slot for the exact labelled frame and record actual sampled timestamps rather than assuming an exact middle frame exists. Longer rich-behavior views must have their own versioned window configuration and retention report; their exclusions must not change the common-motion view.

Native ChimpBehave filenames identify 218 candidate one-parent-frame overlaps between adjacent segments; 212 have different native behavior labels. These are interval-based candidates, not decoded-pixel proof. Flag transition boundaries, keep all related segments in one split, avoid contradictory boundary-centered behavior samples, and verify before deduplicating across segments. Do not overwrite the original labels.

**7. Use split protocols rather than one mutable global split column.**

For continuation of the current project, protect the provided ChimpACT split files. They contain 120/18/25 videos in 16/3/4 parent recordings, with no parent recording crossing splits. Do not move protected validation/test material into training to improve support. These are the local provided splits, not automatically a claim of equivalence to every published ChimpACT benchmark split.

All three shared motion classes already have positives in every provided ChimpACT partition:

| Partition | Horizontal movement | Climbing | Stationary |
|---|---:|---:|---:|
| train | 2,395 | 881 | 20,829 |
| validation | 201 | 76 | 650 |
| test | 818 | 256 | 2,826 |

Keep PanAf's native 301/25/33 video partitions provisionally, while screening related events/near-duplicates. Video IDs alone are not event-level grouping. Seek camera/site/time metadata. If relationships cross a protected boundary, fail the release gate and resolve the connected group explicitly; do not silently shuffle protected held-out videos. Camera-site holdouts and unseen-animal holdouts are additional named protocols, not interchangeable with session holdouts.

For ChimpBehave, create one reproducible parent-recording assignment, for example 40/5/5 recordings, using predeclared class-coverage constraints and time/source balancing. All seven native classes occur in at least seven recording groups, so the group-count condition for three-way support is met, though actual assignment constraints still need solving/checking. Preserve the original fold files as a separate published-benchmark protocol; do not mix their miniclip-level fold labels into the new recording-level partition.

Before generating windows/features, form exact/perceptual duplicate and verified related-event components, then assign or quarantine whole components. No windows derived from one recording may cross a split. A new protocol incompatible with earlier checkpoints requires fresh clean initialization/provenance checks and separately named results. Test inference stays outside build/tuning.

Keep original/native splits, project splits, native CV folds and any later subject/site protocol as separate assignment records keyed by a protocol version. Every loader and feature cache must specify one protocol/version.

**8. Evaluation should answer separate, clear questions.**

- Detection: per-source AP50:95/AP75 and relevant crowding/occlusion diagnostics on approved full-scene frames, preserving the current ChimpACT validation comparison.
- Tracking: per-source metrics on the declared observed GT timeline and identity convention; no dense-GT claims from synthetic interpolation or focal-only full-scene scoring.
- Common motion: per-source balanced accuracy, macro-F1 and confusion matrices; report recording-level variability and a dataset-membership baseline. Source/class support must accompany aggregates.
- Native behaviors: ChimpACT multilabel AP and external fine-label metrics on their respective valid annotations, with unsupported classes explicit.

Only eleven ChimpACT native classes currently have positive examples in all three provided partitions. Keep the 23-class labels, but define supported core versus exploratory/tail reporting before training. Missing positive classes get unsupported/NA status with a declared averaging policy. Do not claim that merging external locomotion data solves absent social labels.

**9. Canonical schema and source QA.**

`canonical_schema.json` sketches the proposed master tables and their invariants. `proposed_tasks.json` records the proposed motion mapping, native-label policy and source/task roles. These are reviewable specifications, not generated training labels.

Use actual annotation rows and verified media geometry when source summary fields disagree. Fresh ChimpACT checks found 36 stale `box_cnt` values and one empty-frame width encoded as `[720]` rather than `720`. A declared box count of zero must not override an actual annotated animal. Normalize that singleton width only with a logged canonical transform agreeing with media dimensions; preserve the raw field. There is one conflicting moving/resting row and four boxes without behavior labels: retain their geometry/track information while masking only affected behavior targets.

ChimpBehave has two identical repeated CSV label rows, which can be safely deduplicated as label-table entries with provenance. There are 1,693 out-of-bounds ChimpBehave boxes and 225 PanAf boxes. All retain positive clipped area. Store raw plus clipped coordinates, clipping severity and QA flags; visual review decides whether severe cases need exclusion. Preserve source confidence values without automatically treating them as classifier probabilities or loss weights.

Raw videos/annotations stay under the extracted source roots. A new generated directory can contain `manifest.sqlite`, `schema.json`, `tasks.json`, `protocols.json`, input/output hashes, QA reports and task-specific adapters/exports. Media copying/transcoding is unnecessary for the first build. Deterministic scripts/functions must build from explicit config; metadata cannot be based solely on the current notebook's saved text or mutable kernel state.

Design annotation edits as versioned correction inputs rather than notebook-specific hard-coded fixes. Preserve immutable source files, then apply approved overlays to effective annotations before deriving task targets and windows. Each correction needs a stable record reference (or stable new instance ID), base fingerprint, old/new values, reason and review provenance; stale or conflicting patches must fail validation. Ordinary box/label corrections rebuild the affected outputs under the same split manifest. New classes require explicit vocabulary/mapping/model configuration, while changed source formats require adapter changes. New recordings or newly discovered leakage-group relationships require a separately reviewed split-protocol decision, not an automatic shuffle after every annotation edit.

**Reference files and remaining needs.**

Keep ChimpBehave's `official_metadata` (especially source information, README, the native fold lists and reference miniclip script), `acquisition_validation.json`, `source_file_fingerprints.csv`, `bbox_schema_validation.json` and `original_video_verification.csv`. They are already in the ZIP and can be recovered selectively. The supplied miniclips are optional for the fresh raw-video index but needed for direct reproduction of the supplied native miniclip benchmark.

Keep all four PanAf manifests. They document derivative species filtering and fingerprints, but do not supply camera/site/capture-time identifiers. That metadata would be useful if obtainable. Original full focal ChimpBehave recordings would help longer temporal context, but are not required to index the supplied segments safely.

For exact corrected ChimpACT benchmark comparisons, obtain/version the [official corrected test annotations referenced by AlphaChimp](https://github.com/ShirleyMaxx/AlphaChimp#eval-tracking) and check their mapping to local videos before use. Do not silently replace the originals or choose versions based on test performance. Decode representative overlays from every source and annotation regime, including empty/crowded/occluded cases and 50-FPS ChimpACT clips. This visual alignment/completeness gate has not been completed by the present metadata profile.

**Suggested implementation order.**

1. Recover small reference metadata, freeze source fingerprints, and implement independent native adapters into the master schema with explicit frame/ID/coverage semantics.
2. Add deterministic QA transforms and reports, including the known ChimpACT representation issues, label conflicts, annotation gaps and UUID/identity distinction.
3. Freeze the protected source partitions, resolve event/duplicate candidates, then solve/check the new ChimpBehave group assignment and record protocol manifests.
4. Export detector/tracker views under their completeness rules and validate media overlays against existing source/baseline samples.
5. Generate behavior windows with task-specific label masks, timing and crop rules; validate source/task weighting and shortcut baselines.
6. Train controlled baselines and report per-source results before claiming that the combined collection improves the complete pipeline.

Reproduce the native metadata/fingerprint profile with `python tools/profile_primate_sources.py --hash-videos`. The script reads only the extracted sources. Evidence is in `source_profile.json`, `native_video_inventory.csv`, `class_support.csv`, the recording support table and source QA sidecars.
