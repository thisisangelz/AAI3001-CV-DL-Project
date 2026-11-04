# Validation of the missing-detection notebook

All 11 code cells were executed top to bottom in a fresh namespace using the
existing cvdl environment and the actual CUDA detector. The full scan switch was
left false. This is a real pilot, not synthetic or all-dataset inference.

The selected checkpoint is the full resolution640_v1 best-total EMA checkpoint,
SHA-256 `82eb11fec275aad5024b93f4523b3f3f10343954436725f75a1666012767eb3a`.
Its recorded best epoch is 11, after a completed 20-epoch run. Loading verified
640 input resolution, one foreground class and the chimpanzee class name.

The source catalog contains 1,021 videos and 193,372 frames. The pilot decoded
and inferred every frame in nine complete clips (245 frames total), including
all seven native focal behavior categories and a two-frame clip. RGB, original
pixel coordinates, decoded PTS alignment and complete cache frame coverage passed.

Current pilot report:
`runs/efeb9330434e34386ade52d62fd548d62c33d060d29dbe985557c214113ca4a5/`

| Result | Count |
|---|---:|
| Pilot videos | 9 |
| Processed frames | 245 |
| Candidate review frames | 135 |
| High-score extra-instance suspicion frames | 116 |
| Lower-score extra-instance suspicion frames | 15 |
| Overlap/duplicate ambiguity frames | 4 |
| Spatially linked review events | 11 |
| Events meeting persistence thresholds | 7 |
| Unscanned source videos | 1,012 |

These are proposal/frame counts, not counts of verified extra chimpanzees. The
pilot did not contain a focal-unmatched case; those branches were exercised in
the geometry tests. All-source frame coverage is false and unscanned video
counts are unknown, not zero supposed additional chimps.

Five exact-frame comparison PNGs were generated. Visual inspection of source
examples checked native focal versus original-coordinate predictions and found
plausible additional-animal proposals as well as overlapping/body-part ambiguity.
No manual decisions, merge approvals or source annotations were automatically
changed. Human review must still verify the proposals against the footage.

All eight report payloads and the checksum manifest were regenerated from the
same caches and compared byte for byte successfully. Nine regression tests pass:
focal-plus-extra geometry, single unmatched identity uncertainty, near-duplicate
suppression, nested-box ambiguity, invalid focal annotations, zero detections,
multiple unmatched detections, temporal linking without deleting single hits,
and synthetic complete-cache/re-analysis/unscanned-coverage integrity.

The installed Torch 2.5 CUDA cumulative-sum kernel rejects strict deterministic
RF-DETR inference. This is documented rather than silently downgraded. Cached
predictions and deterministic review analysis are reproducible; bit-identical
fresh GPU inference is not guaranteed.

To generate the requested dataset-wide exact-frame list, enable RUN_FULL_SCAN
in section 7. Completed pilot caches are reusable under the same settings. Do
not infer full-scene completeness or ground-truth identities/behaviors from a
proposal, an empty detector result or the absence of a geometric focal match.
