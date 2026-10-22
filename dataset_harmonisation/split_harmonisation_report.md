# Split harmonisation risk review

No splits were created or changed.

## ChimpACT

Recomputed from source clip names and verified membership: 23 recording sessions, **11 shared across official/project splits**. See `chimpact_session_split_review.csv`. This session reuse predates adding PanAf500 and is not repaired by pooling official training partitions.

A shared session means contextual/group dependence, not proof of duplicated frames. The existing read-only audit in `data_audit/split_reports/clip_range_relationships.csv` distinguishes adjacent clips from overlapping source-frame ranges. Do not call a shared enclosure or a near-identical static background an exact duplicate. Track UUIDs are not validated biological grouping labels.

## PanAf500 chimp subset

The original video split is preserved after species filtering: train 301 videos, validation 25, test 33. Raw JSON provides video IDs and video-local ape IDs, but no camera/site/session identifier. Opaque filenames and per-video ape IDs must not be promoted to site or biological identity groups.

Additional bounded cross-split sampling found **14 candidate video pairs**; see `panaf500_cross_split_similarity_candidates.csv`. These require review, not automatic deletion or group assignments. Even zero candidates cannot establish camera/site-disjoint splits when group metadata is missing.

Visual review of all 14 candidate pairs shows apparent shared fixed-camera scenes, including a hillside context connecting seven videos across all three splits. The pairs remain uncertain for footage duplication. This is evidence of contextual dependence, not verified official camera/site IDs or proof of duplicate source frames. See `PANAF500_CROSS_SPLIT_VISUAL_REVIEW.md` and the two contact sheets. No groups or splits were changed.

## Combining official splits

Cross-dataset screening: `{"no evidence of overlap": 58517}` over 58,517 pairs. Exact train/test byte duplicates would be leakage; an uncertain perceptual match is only a candidate. Similar vegetation, chimps, enclosures, or action is domain similarity unless there is evidence for reused source footage.

No obvious new byte-level cross-dataset duplication does not establish independent test sets. ChimpACT has confirmed session reuse across splits, and PanAf500 site/camera separation remains unverified. Official train+train/test+test pooling must therefore not be advertised as source/session/site-disjoint evaluation.

## Future grouping requiring approval

Use dataset-qualified source-video groups at a minimum, ChimpACT parent recording sessions, and PanAf500 camera/site/session groups if metadata can be obtained. Resolve any duplicate/related-source connected components before splitting. Keep all overlapping temporal windows, frames, tracks, and augmentations of a group together. Do not split individual frames at random.

ChimpACT is annotated every 10 video frames (25 FPS videos), whereas PanAf500 uses dense frame labels (24 FPS videos). Counts are correlated observations, not equivalent independent clips. Future temporal windows, loss masking for dataset-specific labels, and sampling policy require separate decisions. No such processing was performed here.

Publisher context and original video-level splitting: [PanAf20K Sections 3 and 4.1](https://arxiv.org/html/2401.13554v2#S3.SS2). ChimpACT acquisition and annotation context: [original paper](https://arxiv.org/html/2310.16447v1#S3). Local data, not paper headline totals, determine this audit's counts.
