# ChimpBehave split integration notes

Incremental scope only: the previous ChimpACT/PanAf500 split analysis is referenced, not recomputed. No split was created or changed.

Official CV has five alternative train/test runs, not five partitions that can be relabelled train/validation/test arbitrarily. The file named test serves the held-out CV role; without a separate nested selection set it is not automatically an untouched final test. Balanced and OOD lists are alternative protocols, not additional independent data.

## Measured grouping of official all-class folds

| Fold | Train clips | Test clips | Shared identical clips | Shared original sequences | Shared candidate recording prefixes |
|---:|---:|---:|---:|---:|---:|
| 1 | 7352 | 1835 | 0 | 4 | 7 |
| 2 | 7352 | 1835 | 0 | 10 | 12 |
| 3 | 7352 | 1835 | 0 | 10 | 15 |
| 4 | 7352 | 1835 | 0 | 11 | 17 |
| 5 | 7352 | 1835 | 0 | 9 | 10 |

The all-class lists cover 9,187 of 9,187 supplied miniclips per train/test run; 0 supplied clips are outside the first official run. Preserve this coverage, do not silently discard unmatched canonical frames or invent memberships. Shared parent sequences prove sequence grouping is imperfect even though identical miniclips do not cross train/test. Adjacent frames from the same focal recording may remain dependent. Prefixes parsed from names are only candidate recording groups, not verified biological IDs.

Across all five official test lists, 9,175 unique miniclips are held out once each; **12 supplied miniclips are never held out** and remain in training in every official run. This is observed source-list coverage, not a new exclusion or correction. See chimpbehave_official_cv_held_out_coverage.json for exact filenames. Do not claim every supplied miniclip has out-of-fold predictions under these files.

Before a merged split: approve the evaluation objective (within-domain, cross-domain, or pooled), decide final held-out/nested selection roles, validate source-recording/session identifiers, keep original sequences and their crops/windows/augmentations together, and group any confirmed shared footage before partitioning. Resolve source provenance and missing-label masks first. Do not pool CV folds as extra examples or infer fixed test membership for each canonical frame.

Publisher rationale and stratification are described in [the ChimpBehave paper](https://arxiv.org/html/2405.20025v1); the grouping counts above come from preserved local official lists. Previous two-dataset risks remain in split_harmonisation_report.md without reanalysis.
