# ChimpBehave label-quality pilot

This pilot used PriVi features, a classifier and Cleanlab to identify clips whose existing action labels might need review. The original dataset ZIP was read without modification.

The broader data-leakage audit was deferred. This work does not establish that the dataset is free of leakage.

## Method

The dataset contains 9,187 miniclips from 50 source recordings, covering seven actions: sitting, standing, walking, hanging, climbing up, climbing down and running.

A frozen PriVi model extracted 1,024 features per clip. A logistic-regression classifier then generated predictions using five source-grouped folds, with random seed 42 and regularization parameter C = 0.1. Feature normalization was fitted separately within each training fold.

Each clip received a prediction from a classifier trained without that clip’s source recording. These were audit predictions across the dataset, not results from an untouched final test set. Possible overlap with PriVi’s pretraining data was not verified.

The classifier achieved 94.5% accuracy and 0.531 macro F1. Performance was substantially weaker for several rare actions, so their flags require particular caution.

Cleanlab 2.9.0 identified potential label issues. Small probability-rounding discrepancies were normalized in memory without changing the saved predictions.

The review score was defined as:

`review score = 1 − model probability assigned to the existing label`

This score is not a calibrated probability that a label is wrong.

## Cleanlab results

Cleanlab flagged 296 clips.

| Minimum review score | Flagged clips | Original segments |
|---|---:|---:|
| 0.75 | 282 | 149 |
| 0.80 | 270 | 143 |
| 0.85 | 257 | 137 |
| 0.90 | 225 | 122 |
| 0.95 | 174 | 99 |
| 0.99 | 107 | 56 |

From the 0.99 group, 20 clips were selected from 20 different segments and 19 source recordings, covering all seven action classes. Selection favored variety across labels and recordings; it was not a random sample.

Separate viewing copies showed the annotated target with bounding boxes. Longer segments provided context for reviewing the selected intervals. These boxed copies are for manual review only, not model training.

## Manual review results

The reviewer recorded the following decisions, and a teammate agreed with the final reviews:

| Decision about the existing label | Clips |
|---|---:|
| Correct | 13 |
| Incorrect | 4 |
| Unclear | 3 |

The four agreed corrections are:

| Review number | Existing label | Reviewed replacement |
|---|---|---|
| 03 | running | walking |
| 04 | walking | sitting |
| 08 | standing | walking |
| 11 | sitting | hanging |

These corrections have been recorded but **not applied**. They apply only to the identified miniclips, not automatically to other clips from the same segments.

The three unclear cases remain unresolved, with no label change.

## Saved evidence

- `clip_manifest.csv`: clip names, labels, source recordings and frame ranges.
- `classifier_report.json`: classifier settings, fold details and performance.
- `cleanlab_all_scores.csv`: scores for all clips.
- `cleanlab_flagged_clips.csv`: all Cleanlab candidates.
- `cleanlab_threshold_counts.csv`: candidate counts at each cutoff.
- `cleanlab_run.json`: Cleanlab settings, input fingerprints and limitations.
- `pilot_selection.json`: how the 20-clip pilot was selected.
- `pilot_review_20.csv`: manual decisions and notes.
- `pilot_review_summary.json` and `.csv`: summarized review results.
- `reviewed_label_corrections.csv`: four reviewed corrections, not applied.
- `unresolved_reviews.csv`: three unresolved cases.

The scripts are stored under `scripts/chimpbehave_audit/`. Features, predictions and viewing copies are stored under the Git-ignored `audit_work/` folder. The original ZIP remains outside the repository.

## Interpretation and remaining work

Cleanlab helped locate four labels judged incorrect by the reviewers, but 13 highly ranked flags were judged to have correct existing labels. Flags should therefore guide review rather than trigger automatic relabelling or deletion.

The pilot results cannot estimate the error rate across the whole dataset or all flagged clips. There are 87 unreviewed clips in the 0.99 group and 276 unreviewed Cleanlab flags overall.

No dataset labels or original videos were changed. No ChimpACT merging was performed. Duplicate checks, split-overlap checks and the other deferred leakage checks remain outstanding.