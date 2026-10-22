# PanAf500 cross-split candidate visual review

Scope: the best sampled frame pair for each of the 14 automatically flagged, cross-split PanAf500 chimp video pairs. Original files, labels, and splits were not changed. These are within-PanAf500 candidates, not ChimpACT/PanAf500 cross-dataset matches.

Evidence: `panaf500_cross_split_similarity_candidates.csv`, with readable contact sheets `panaf_candidate_review_1.jpg` and `panaf_candidate_review_2.jpg`. Frames are zero-based, as recorded in that CSV. The review uses the displayed scene and foreground positions, not an assumed site/camera ID inferred from opaque filenames.

| Pair | Video A | Video B | Visual observation |
|---:|---|---|---|
| 1 | 1xX9WMMJKg (test) | eASfu8URuT (train) | Overexposed, similar fixed scene; animal positions differ. Low detail limits source matching. |
| 2 | 6kFmPppfM0 (train) | YXflpGCuxe (validation) | Same-looking hillside, tree, and foliage framing; foreground positions differ. |
| 3 | BegPvtgaeZ (test) | s6s1RN1IAG (train) | Very similar close-up scene and chimp grouping/postures. Source-event or sequence review is particularly warranted. |
| 4 | BpmRf39Jin (train) | lZ92AFz6sT (test) | Repeated distinctive branch/path framing; sampled appearance alone cannot establish reused footage. |
| 5 | DGevz8OvXl (test) | JeCs3oIMoc (train) | Same-looking hillside/tree view with differing foreground positions. |
| 6 | DGevz8OvXl (test) | zuWmPnc6gZ (train) | Same-looking hillside/tree view; foreground occupancy differs. |
| 7 | DVyhLQMW2F (validation) | lEcUr7xQ91 (train) | Repeated hillside/foliage framing; little foreground content in the chosen samples. |
| 8 | DVyhLQMW2F (validation) | zuWmPnc6gZ (train) | Repeated hillside/foliage framing; original source session remains unverified. |
| 9 | FcgS9JRzOl (train) | eq6EfKJejN (validation) | Same-looking narrow forest path; animal positions differ and displayed clock values differ. |
| 10 | FgGUib71LH (validation) | qQGCc8iPfB (train) | Repeated distinctive tree/branch framing; foreground positions differ. |
| 11 | JeCs3oIMoc (train) | YXflpGCuxe (validation) | Same-looking hillside/tree view; chimp locations/grouping differ. |
| 12 | SOJss2QGEf (train) | scs7mMM6wN (validation) | Highly similar palm/tree framing and animal region; motion/source-sequence review is needed. |
| 13 | XHpwIpg1nE (train) | pEsCAg6big (test) | Highly similar fixed woodland scene; foreground details differ. Low perceptual distance is not frame identity. |
| 14 | f6UGfPQTnh (train) | xfdsjudgWf (validation) | Repeated distinctive angled trunk/path framing; animal positions differ. |

All **14 automatic classifications remain `uncertain`**. None is promoted to a confirmed byte/frame duplicate or automatically excluded. A single sampled comparison cannot distinguish different visits, adjacent clips, portions of the same source recording, or overlapping sequences reliably. The full-file hashes are different and no exact decoded sampled frame pair was found.

An apparent repeated hillside-camera context connects seven videos: `6kFmPppfM0`, `DGevz8OvXl`, `DVyhLQMW2F`, `JeCs3oIMoc`, `lEcUr7xQ91`, `YXflpGCuxe`, and `zuWmPnc6gZ`. Their current splits include four train videos, two validation videos, and one test video. This is a visual contextual observation, not an official camera/site assignment, a new split, or a claim about animal identity.

## Interpretation for evaluation

Repeated fixed-camera context can support background shortcuts and undermine an intended unseen-camera/site evaluation even when the actual foreground events differ. It is distinct from confirmed reuse of footage across train/test. A shared scene alone does not establish exact duplicated content or source timestamps.

Before any future grouped split, request original source-video/camera/site/session correspondence from the dataset maintainers where possible. Review temporal alignment/motion for the strongest pairs. Do not use this scene review to invent official metadata, remove samples, or announce that the existing partitions are independent.

No source videos were copied or modified. The JPEG contact sheets are newly generated inspection artifacts only.
