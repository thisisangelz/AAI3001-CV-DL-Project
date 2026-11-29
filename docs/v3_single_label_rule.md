# Single-label rule for the behaviour classifier (chimp_merge_v3, action16)

**Status:** agreed 2026-11-15, used from phase A onwards.
**Code:** `single_label_targets()` in `notebooks/video_pipeline/v3_windows.py`.
**Data:** ChimpACT windows of v3 build `db094f01…` with `training_approved == 1`
(46,978 windows: 33,250 train / 6,661 val / 7,067 test).

## Why

The task changed from multi-label to single-label: one chimp, one window, one behaviour.
85.5% of windows already have exactly one label. The other 14.3% (6,713 windows) fall into
55 label combinations, and 0.2% (93) have no action16 label.

## The rule

Each chimp keeps its own box. When a window has several labels, the highest-ranked one wins:

| Rank | Behaviour |
|---|---|
| 1 | nursing / being nursed |
| 2 | grooming / being groomed |
| 3 | carrying / being carried |
| 4 | eating |
| 5 | embracing |
| 6 | playing |
| 7 | manipulating object |
| 8 | solitary object playing |
| 9 | touching |
| 10 | moving / climbing / sleeping / resting |

Reasoning: a specific social act beats an object activity; an object activity beats general
contact (touching); posture and movement are the background state and come last.
Roles stay separate (grooming and being groomed are different classes).

Eating was placed above embracing after watching the "eating + embracing" clips: in all of them
an adult is eating while an infant clings to it; the infant keeps its own "embracing" label.

## Windows that are dropped (all in train)

| Reason | Windows |
|---|---|
| Mutual grooming: grooming + being groomed on the same chimp (no single correct label) | 422 |
| Only labels that v3 excludes (displaying, begging, aggressing, taking/losing object) | 93 |
| Contradiction: moving + resting | 1 |
| **Total** | **516 (1.6% of train; val and test untouched)** |

Side comparison in phase A: label mutual grooming as "grooming" instead of dropping it
(`mutual_grooming="grooming"`), and check whether it hurts "being groomed" on validation.

## Final class counts

windows / chimp-tracks / recordings. Classes with fewer than 5 chimps or a single recording in
val or test are rare; their scores are reported but treated as anecdotal.

| Class | Train | Val | Test |
|---|---|---|---|
| resting | 10383 / 222 / 14 | 1177 / 36 / 2 | 2723 / 54 / 4 |
| solitary object playing | 4322 / 98 / 15 | 1263 / 31 / 3 | 1417 / 38 / 4 |
| embracing | 2932 / 52 / 9 | 224 / 5 / 2 | 139 / 8 / 2 |
| playing | 2443 / 54 / 7 | 117 / 10 / 2 | 543 / 16 / 2 |
| eating | 2112 / 40 / 6 | 648 / 15 / 2 | 221 / 4 / 3 |
| sleeping | 1999 / 33 / 5 | 294 / 3 / 1 | 449 / 9 / 2 |
| touching | 1956 / 66 / 15 | 429 / 15 / 3 | 311 / 16 / 3 |
| grooming | 1804 / 32 / 6 | 392 / 4 / 1 | 302 / 5 / 2 |
| being groomed | 1501 / 29 / 6 | 588 / 6 / 1 | 293 / 5 / 2 |
| moving | 940 / 97 / 14 | 659 / 41 / 2 | 341 / 24 / 4 |
| nursing | 614 / 7 / 3 | 294 / 3 / 2 | 68 / 2 / 1 |
| being nursed | 528 / 7 / 3 | 196 / 2 / 1 | 68 / 2 / 1 |
| climbing | 445 / 39 / 9 | 124 / 9 / 1 | 123 / 9 / 3 |
| manipulating object | 417 / 14 / 9 | 123 / 4 / 2 | 17 / 2 / 2 |
| carrying | 210 / 12 / 4 | 117 / 5 / 1 | 28 / 3 / 1 |
| being carried | 128 / 8 / 3 | 16 / 3 / 1 | 24 / 3 / 1 |

## Evaluation (agreed with the rule)

- Primary metric: **macro-F1** over the 16 classes; also macro-F1 over the well-supported classes.
- Secondary: balanced accuracy, per-class F1, confusion matrix, macro AP (comparison with older results).
- Uncertainty: bootstrap over chimps (validation has only 3 recordings).
- That was the original protocol intention. Later work used recording-based CV over pooled train/validation and examined test in several reporting stages. See [actual evaluation history](PROJECT_EVIDENCE.md); the project test is not never-inspected. The label rule is unchanged.
