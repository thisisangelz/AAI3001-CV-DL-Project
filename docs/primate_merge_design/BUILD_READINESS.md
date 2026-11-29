# Readiness for a new merge notebook

> **Scope:** Historical prebuild design checklist. Proposal-stage wording and protected-source-split recommendations below are superseded by the implemented v3 protocol; they are not the current project status.

Reviewed 3 November 2026. This records design decisions and outstanding verification; no new merged dataset or notebook has been built.

We have enough source files and a coherent design to implement the notebook now. We have identified the major defects demonstrated by the old merger and the major differences in the native sources. This does not establish that every annotation error or leakage path has been found. Metadata/fingerprint checks have not yet been followed by independent decoded-video alignment/completeness checks or a full perceptual/event screening pass.

## Initial build contract

- Build a versioned master index from the three native sources, preserving raw annotations, native labels and provenance. The old merged output is not an input. Reference existing media rather than copying or transcoding it.
- Export task-specific views. A behavior exclusion must not automatically remove a usable detector box or a tracking observation.
- Keep ChimpACT appearance UUIDs separate from numeric biological/source identities. Scope every source ID appropriately. UUID tracklets support crop continuity; tracking/ReID evaluation must separately declare trusted identity and unknown-identity handling.
- Preserve native single-label/multilabel tasks. The initial recommended model layout is separate native behavior heads plus a common three-class motion head. Cross-source unannotated behaviors remain unknown; valid single-label alternatives compete within their defined task.
- User-confirmed class policy: retain all 23 ChimpACT classes in the master index; train the initial native model on 16, excluding the seven extreme-tail outputs. Never invent replacement motion labels. Keep other valid labels/boxes on those examples.
- Use approximately 0.8 seconds and 16 timestamp-sampled frames as the first common-motion configuration. Exact duration/frame sampling and target slot must be serialized. This is an unvalidated starting point, not an optimal duration claim.
- Use centred windows for recorded-video analysis, as confirmed by the user. Keep the label attached to its original keyframe and a declared central sample slot. An even frame count requires an explicit slot/timestamp convention.
- Require supported target-track footage on both sides for the initial strict behavior view. Skip an unsupported window rather than shifting its target position or silently padding it. Keep exclusions auditable by source, class, recording and reason. Preserve short segments in the master index.
- Start with a padded union of supported target-track boxes. Interpolate only within short continuous same-track support; do not bridge unexplained missing observations or extrapolate beyond observed support. Estimated geometry is not additional detector/tracking evaluation ground truth or additional behavior labels.
- Keep optional longer ChimpACT-rich windows as a separate view/configuration. One tensor cannot simultaneously supply two different temporal views: training must request the appropriate view or an additional forward pass. The first baseline can use one duration while the longer variant remains disabled.
- Preserve the provided recording-safe ChimpACT partitions. Preserve native PanAf partitions provisionally while checking related events. Solve and validate a parent-recording-level ChimpBehave assignment with class coverage, rather than shuffling individual segments/windows.
- Keep ChimpBehave focal annotations out of ordinary full-scene detector training and MOT evaluation by default. Retain its focal behavior/track-conditioned uses.
- Keep native sparse/partial annotation coverage distinct from explicit empty frames and from derived/interpolated boxes. Apply sparse tracking scoring only under a declared supported evaluator.
- Preserve all native classes but distinguish supported evaluation classes from rare/unsupported classes. Do not change protected holdouts merely to improve class coverage.
- Generate deterministic builds, source/output fingerprints, split manifests, QA reports and independently reloadable exports. Require explicit protocol versions for loaders and caches.

## Annotation corrections and later releases

The proposed notebook should accept versioned correction files so ordinary edits to existing labels or boxes are input-data changes rather than notebook code edits. This mechanism is a design requirement, not an already implemented feature.

Preserve the native release as a read-only reference. Record approved changes in an overlay containing stable target references, a base fingerprint, expected old values, new values, author/reason and review state. Added boxes need stable instance identifiers and either justified track assignments or explicitly unknown identity. Do not generate a new identity merely from a row position. Apply corrections to an effective annotation layer while retaining the original values.

Rebuild effective annotations, QA, affected task targets, crop/window definitions and exports. Invalidate affected cached artifacts by their dependencies and record a new annotation/build version. Reuse the frozen recording/video split assignments: correcting a label or a box does not require a new partition. Recheck class/window support after corrections; do not silently optimize a new split in response to test-set support or scores.

New behavior categories or changed meanings require a new vocabulary/task configuration and model output mapping. New source formats need adapter changes. New recordings, revised recording groups, or newly identified cross-split related clips require explicit protocol review; that is different from routine annotation correction.

Corrections to validation/test annotations can be legitimate but must be versioned and reviewed against the footage under consistent annotation rules. Keep those recordings held out, document changed evaluation ground truth, and do not select corrections to improve a particular model's test score.

## Checks before using exports for training or final evaluation

1. Decode representative media and overlay native boxes/labels. Include every source and annotation regime: both ChimpACT frame rates, sparse frame offsets, crowded scenes, empties, boundaries, ambiguous numeric IDs and clipped boxes. Inspect behavior crop sequences as well as still frames. A passing sample is evidence about the adapter, not proof of perfect annotation completeness everywhere.
2. Verify adequate full-scene annotation scope for admitted detector/MOT frames. Unknown or failed cases can remain in the index but must be quarantined from the affected view. Excluding focal-only ChimpBehave avoids requiring exhaustive manual relabelling.
3. Run decoded-frame/perceptual screening for related or overlapping clips, then review candidates. PanAf camera/site/capture-time/event metadata would improve grouping but is not present in the supplied manifests. Without resolving that gap, do not claim event-independent or unseen-site evaluation. Confirmed cross-boundary related components require an explicit resolution; never silently move protected test material into training.
4. Solve the ChimpBehave group split and check support after window exclusions, not just before them. Centred windows can remove edge examples even from long videos; whole-video duration counts underestimate these exclusions.
5. Check provenance of all reused learned checkpoints, detector-generated preprocessing and feature caches against the selected holdouts before reporting clean downstream results. A fresh merge does not undo previous training exposure.
6. Validate loader behavior: no window crosses a split/unsupported track gap; the labelled frame and crop correspond; unknown targets contribute neither loss nor evaluation negatives; output indexes reload without notebook kernel state.

## What requires external files or manual work?

- No additional download or manual edit of the native annotations is required before writing the notebook or building the master index.
- The useful small ChimpBehave reference files are already in its retained ZIP. They can be selectively read/extracted during implementation; the large supplied miniclips and full focal recordings are not required for this new index.
- Decoded overlays and near-duplicate/event candidates need review. The notebook can generate a focused review queue, rather than asking the user to inspect every frame manually. Review can occur during development before affected views are admitted to training/evaluation.
- If available, obtain PanAf recording-event metadata. Its absence limits certification, but does not prevent a clearly labelled provisional video-level index.
- Corrected official ChimpACT test annotations are needed if the aim is exact comparison with that corrected published protocol. They are not a prerequisite for indexing/versioning the currently supplied annotations. Check version/video mapping and retain both versions separately if added.
- Exhaustive chimp relabelling of ChimpBehave is needed only if ordinary full-scene detector/MOT use is later requested; it is not required under the proposed default roles.

## Compatibility and remaining empirical choices

The rules are compatible because they apply to explicit source fields, tasks and views rather than destructively changing one universal target table. Preserve raw data and apply eligibility/masks at the relevant task boundary.

Compatibility is not proof of better model performance. Domain differences, correlated windows and class imbalance remain. Source/task weighting, temporal sampling density, crop margin, interpolation support limits, native negative-label policy, and exact timestamp/target-slot conventions must be explicit implementation configuration. Loss weights, longer windows and any later padding policy need validation on the existing held-out validation recordings, never selection using test performance. Compare controlled per-source baselines to detect negative transfer.

Ground-truth-assisted behavior crops answer a different evaluation question from detector/tracker-generated crops. Keep both protocols distinct; end-to-end claims require the latter. Do not imply that shared encoders create social-behavior annotations or validate wild-domain social predictions where no such ground truth exists.
