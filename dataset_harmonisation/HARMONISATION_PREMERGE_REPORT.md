# ChimpACT / PanAf500 pre-merge review

Created: 2026-10-21T14:59:59.452550+00:00

## Status

ChimpACT: 56,324 canonical chimp/frame records and 64,289 action positives read directly from raw JSON. PanAf500: existing 140,629-row chimp table verified against original JSON, not regenerated or modified. PanAf-SBR is outside scope.

The new canonical CSV fixes the namespace at the export boundary only. The historical stale parser remains unchanged in this checkout and must not be used to override these labels. See `CHIMPACT_CANONICAL_REPORT.md` for all class/split counts and the known regression sample.

## Evidence and candidate relationships

Primary definitions: [ChimpACT Table A1](https://arxiv.org/html/2310.16447v1). PanAf raw action inventory/granularity: [PanAf20K Section 3.2](https://arxiv.org/html/2401.13554v2#S3.SS2), plus the existing local PanAf schema/filter reports. The reviewed PanAf materials list nine classes and examples, not a complete operational ethogram; `original_definition_if_available` is therefore left blank for PanAf rows rather than inventing definitions.

**No one-to-one exact cross-dataset action equivalent is established.** The defensible proposals are coarse relationships, with remaining labels kept dataset-specific. `mapping_type` describes the original class relative to the other dataset's proposed source labels, not an already-applied transformation. Definition text is a brief paraphrase; use the source ethogram for operational details.

| Candidate coarse class | ChimpACT positives | PanAf500 positives | Combined hypothetical positives | Confidence |
|---|---:|---:|---:|---|
| horizontal_locomotion | 3,415 | 46,999 | 50,414 | high_for_coarse_relationship |
| vertical_locomotion | 1,213 | 5,129 | 6,342 | high_for_coarse_relationship |
| stationary_posture | 19,581 | 77,029 | 96,610 | medium_conditional |

These counts are unique positive instances per candidate class, not independent videos/events or an applied merged target matrix. Multi-label ChimpACT rows can contribute to more than one candidate. The combined totals describe a what-if label coarsening only; no mapping has been applied.

Walking/running fit a horizontal-motion candidate; up/down climbing fit a vertical-motion candidate. Standing/sitting need stationary-posture review and omit the broader source's lying cases. Do not add hanging to climbing automatically. Back-sitting versus being-carried is blocked by role, motion, and duration ambiguity. Camera interaction is not automatically object manipulation or social touching. All other absent-counterpart labels remain dataset-specific, including rare labels; no classes were removed.

## Overlap/leakage evidence

Compared 163 ChimpACT clips with 359 retained PanAf videos: **58,517 cross-dataset pairs**. Evidence covers filenames, IDs, complete-file SHA256, dimensions, frame counts, FPS, duration, and available session/source context. Outcomes: `{"no evidence of overlap": 58517}`.

Identifiers/byte hashes alone cannot exclude re-encoding or subclips, so a bounded six-frame perceptual screen was added. Fractions: 0.05, 0.20, 0.40, 0.60, 0.80, 0.95 of each video. Low-information samples (32x32 gray standard deviation <5) are excluded. Candidates require pHash Hamming <=6, dHash <=8, and normalized gray-thumbnail mean absolute difference <=0.08. Exact full-file hashes establish duplicate files; multiple identical decoded samples suggest related material; perceptual similarity alone remains uncertain.

Frame read/seek failures: 0. All source/camera/site metadata is not available: PanAf lacks per-video site/session keys, and creation times were not extracted. ChimpACT parent sessions come from source clip names. The sampled check does not rule out short, cropped, flipped, re-timed, or visually altered overlaps. `no evidence of overlap` is not a proof of independence.

Domain context differs (captive focal recordings versus wild camera traps), which supports but does not by itself prove separate footage. Shared species/action/background appearance is domain similarity, not confirmed train/test leakage.

## Split risks

ChimpACT has **11 cross-split recording sessions**. PanAf camera/site/session separation cannot be established from the current schema. Preserve the current memberships for this audit and review group-level evaluation separately; see `split_harmonisation_report.md`.

Visual review of all 14 within-PanAf500 cross-split candidates found apparent repeated fixed-camera contexts. These remain uncertain for footage overlap, but indicate a background/camera generalisation risk. See `PANAF500_CROSS_SPLIT_VISUAL_REVIEW.md` and the two candidate contact sheets. No official site/camera IDs or new groups were assigned.

## Decisions requiring approval

1. Whether to adopt any of the three coarse candidates and accept loss of gait/direction/posture detail.
2. Operational boundaries for stationary posture, hanging, camera interaction, and carried-recipient/back-sitting labels. No forced correspondence is proposed for blocked cases.
3. Multi-label targets and dataset-specific missing-label masks. Absence of a PanAf social label is not a negative social annotation.
4. Review uncertain/related footage candidates, obtain PanAf camera/site grouping if available, and approve a future grouped split.
5. Later temporal-window/resampling and class-weighting policies. Counts at 2.5 labelled frames/sec versus 24/sec must not be interpreted as independent equivalent samples.

## Preservation and verification

All **1,764 protected input files** have unchanged SHA256, size, and modification time. Existing PanAf canonical/derivative files, raw datasets, split sources, and the stale parser were preserved. See `premerge_input_integrity.csv`. All action IDs 0..22 survive with the verified offset, including 3,415 moving instances and 4 genuinely empty lists.

Outputs: the requested canonical/taxonomy/candidate/overlap CSVs and three Markdown reports, with machine-readable validation, action mapping, video inventory, session review, and candidate-pair sidecars. No merged annotations, class removal, resampling, balancing, changed split, training, or applied common taxonomy was produced.
