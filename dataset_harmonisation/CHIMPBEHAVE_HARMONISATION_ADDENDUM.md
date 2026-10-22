# ChimpBehave incremental harmonisation addendum

Created: 2026-10-22T12:25:23.157653+00:00

## Scope and lineage

This extends, rather than replaces, action_taxonomy_comparison.csv and candidate_common_actions.csv. Their 32 existing taxonomy rows are copied unchanged in their original columns; 7 ChimpBehave rows are appended. All 26 historical candidate IDs remain traceable. Existing canonical tables, overlap CSV and split report were not regenerated. No mappings are applied.

## New canonical evidence

ChimpBehave adds 193,590 source-provenance frame rows representing 193,372 unique focal frame/box instances across 1,021 original sequences. Exact actions are sitting, standing, walking, hanging, climbing_up, climbing_down, running. The 2 duplicate CSV rows and 1,693 unmodified out-of-bounds boxes are retained and flagged. Counts including duplicate provenance and unique-frame counts are both supplied; neither is a count of independent behavioural events.

## Effect on previous proposals

| Candidate ID retained from baseline | ChimpBehave labels | Added canonical rows | New hypothetical total | Recommendation |
|---|---|---:|---:|---|
| horizontal_locomotion | walking, running | 21942 | 72356 | ACCEPT |
| vertical_locomotion | climbing_up, climbing_down | 1942 | 8284 | ACCEPT |
| stationary_posture | sitting, standing | 167491 | 264101 | REVIEW |
| PanAf500::hanging | hanging | 2215 | 10761 | ACCEPT |

ACCEPT means the proposal's design is supported, not permission to apply labels. Horizontal and vertical candidates gain vocabulary support but still lose gait/direction distinctions. Stationary posture remains REVIEW: the additional source does not resolve resting versus posture, lying scope, or concurrent behaviour. The historical `PanAf500::hanging` candidate ID is retained for lineage; its proposed display name is hanging and its new support is PanAf500 + ChimpBehave only. Do not attach hanging to ChimpACT climbing. Other dataset-specific labels are retained without forcing counterparts.

The authors explicitly designed ChimpBehave classes around PanAf. This supports reuse of a common vocabulary, but not identical frame/instance supervision. Local ChimpBehave actions label focal sequences; PanAf actions label ape instances at frames. Full operational boundaries remain unverified. [Primary source](https://arxiv.org/html/2405.20025v1).

Missing taxonomy entries are unknown/not annotated, not negative examples. The new availability CSV is a coverage review, not a negative-target matrix. In particular, grooming remains not annotated for ChimpBehave.

## New overlap checks only

- ChimpBehave / PanAf500: 366,539 original-video pairs; `{"no evidence of overlap": 366539}`.
- ChimpBehave / ChimpACT: 166,423 original-video pairs; `{"no evidence of overlap": 166423}`.

Scope is 1,021 ChimpBehave originals against 359 retained PanAf500 chimp-subset videos and 163 ChimpACT videos; gorilla-only PanAf500 videos are outside this chimp-only comparison. Identifiers and complete-file hashes were checked, then bounded six-frame screening was used because re-encoding/subclips cannot be excluded by names or hashes alone. Sampling fractions, exclusions and pHash/dHash/thumbnail thresholds match the previous screen; only NEW ChimpBehave pairs were compared. Metadata and frame fingerprints are in the new extension sidecars. Prior ChimpACT/PanAf500 pairs were not re-run. Supplied miniclips are linked internal derivatives, not additional independent source footage.

A matching background alone does not establish duplicate footage. No evidence of overlap is not proof of independence: short, cropped, flipped, retimed or altered overlap may evade this bounded check. Manual review is required for uncertain candidates. Camera/source metadata is incomplete. The ChimpBehave bbox model's reported ChimpACT pretraining is model provenance, not proof that the datasets share source footage.

## New split and source ambiguities

12 supplied miniclips never appear in any official held-out fold; they remain in every training list. Exact filenames are recorded without changing membership.

The five CV runs are not interchangeable with fixed train/validation/test partitions. Measured sequence sharing within every train/test run is documented in chimpbehave_split_integration_notes.md, without modifying the official folds. Local focal track IDs are not verified global identities. The paper headline segment count differs from the 1,021 acquired original files; local inventory determines this addendum's counts. Data licence/redistribution remains unresolved from acquisition.

## Decisions before any merge

1. Approve or revise each candidate; ACCEPT/REVIEW are recommendations only.
2. Approve annotation-unit and sequence-to-frame supervision policies, including how to count/mask duplicate provenance.
3. Resolve stationary posture, hanging boundaries, missing-label masks, and operational equivalence.
4. Review new overlap candidates and approve source/session grouping and evaluation design.
5. Audit, but do not yet fix, 1,693 out-of-bounds boxes and 2 duplicate label rows.
6. Confirm dataset usage permissions.

Preservation: 19,103 pre-existing source/evidence files verified unchanged by SHA256, size and modification time. No prior report overwrite, raw edit, clipping, deduplication, common target application, new split, rebalancing, model training or final multi-dataset audit occurred.
