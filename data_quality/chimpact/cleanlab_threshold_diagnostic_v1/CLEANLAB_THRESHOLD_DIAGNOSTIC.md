# ChimpACT Cleanlab threshold sensitivity diagnostic

**PASS — diagnostic only; no replacement settings selected.**

44,668 official-training samples; 23 native actions; 4 session-held-out heads; Cleanlab 2.9.0. All original analysis/OOF inputs passed hash and row/class alignment checks. The original default issue mask was reproduced bitwise.

## Exact original filter and confidence thresholds

The public multi-label find_multilabel_issues_per_class API reduces each native action j to a binary problem (given absence=0, given presence=1) using [1-p_j, p_j]. Original filter_by='prune_by_noise_rate', frac_noise=1.0, min_examples_per_class=1, confident_joint=None (estimated internally), num_to_remove_per_class=None, n_jobs=1, low_memory=False. No hand-picked p<0.1/p>0.9 rules or desired flag percentage were used.

For each class j, the confident-presence threshold is mean(p_j | given target=1); the confident-absence threshold is mean(1-p_j | given target=0), not a common 0.5 cutoff. Means are lower-clipped to 2e-06; a missing binary label gets sentinel 2.0 (unreachable by a valid probability). Confident counting accepts q >= threshold - 1e-6; if both binary outcomes qualify, argmax resolves them; if neither qualifies the example is not confidently counted. All 23 exact threshold values are in confidence_thresholds.csv. These are counting thresholds, not final issue-score/deletion cutoffs.

The confident joint is rescaled to observed given-label totals (count calibration, **not probability calibration**). Off-diagonal noise counts generate pruning quotas with at least one binary-class example retained. prune_by_noise_rate ranks contradictions by alternative-minus-given probability; frac_noise scales estimated off-diagonal counts before integer rounding/pruning. A final reduction clears flags when the model's binary argmax agrees with the given label, adding 1e-6 to the given-label probability for fuzzy equality. Thus approximately p=0.5 is an internal binary disagreement boundary, **not a newly selected threshold**. Estimated quotas and observed flagged probability ranges are saved; lowering frac_noise does not promise that the sample union is halved/quartered.

## Requested sensitivity grid

Both filters were run at frac_noise 1.0, 0.5 and 0.25 with everything else unchanged. Unsupported pairs remain diagnostic-only. 'both' intersects prune_by_class and prune_by_noise_rate; it does not mean combining two independent models.

| Filter | frac_noise | Raw samples | Eligible samples | Eligible rate | Eligible pairs | Unsupported pairs |
|---|---:|---:|---:|---:|---:|---:|
| prune_by_noise_rate | 1.0 | 35,195 | 35,195 | 78.79% | 67,514 | 16 |
| prune_by_noise_rate | 0.5 | 27,518 | 27,518 | 61.61% | 42,457 | 9 |
| prune_by_noise_rate | 0.25 | 17,866 | 17,866 | 40.00% | 22,999 | 4 |
| both | 1.0 | 35,195 | 35,195 | 78.79% | 67,514 | 16 |
| both | 0.5 | 27,518 | 27,518 | 61.61% | 42,457 | 9 |
| both | 0.25 | 17,866 | 17,866 | 40.00% | 22,999 | 4 |

| Scenario versus original default (eligible samples) | Intersection | Original-only | Scenario-only | Jaccard |
|---|---:|---:|---:|---:|
| prune_by_noise_rate_frac_0p5 | 27,518 | 7,677 | 0 | 0.7819 |
| prune_by_noise_rate_frac_0p25 | 17,866 | 17,329 | 0 | 0.5076 |
| both_frac_1p0 | 35,195 | 0 | 0 | 1.0000 |
| both_frac_0p5 | 27,518 | 7,677 | 0 | 0.7819 |
| both_frac_0p25 | 17,866 | 17,329 | 0 | 0.5076 |

Same-frac full pair masks identical between filters: [True, True, True]. In this one-vs-rest **binary** setting the self-confidence and alternative-margin orderings are monotone equivalents for each given polarity, with the same pruning quotas; absent tie/floating-point effects the masks coincide. The observed full-mask agreement, not an assumption of independent stricter evidence, is reported above. Pairwise sample/pair Jaccard, intersections and exclusive flags for all scenario pairs are in method_overlap_overall.csv; native-class overlaps are in method_overlap_by_class.csv. This is measured sensitivity, not a choice to adopt lower counts.

## OOF discrimination, prevalence and calibration

Across the 16 supported native classes: macro AUROC=0.7850; macro AP=0.2385; median AP/prevalence lift=2.74x; macro equal-width-10-bin ECE=0.0782. 14/16 have worse Brier score than their diagnostic constant-prevalence reference. AUROC/AP describe separation against existing annotations, not verified ground truth. Constant-prevalence baselines use observed held-out labels only as descriptive references, never to fit or change predictions.

| Supported class | Given prevalence | Mean score | AUROC | AP | AP / prevalence | ECE | Brier skill |
|---|---:|---:|---:|---:|---:|---:|---:|
| moving | 5.91% | 0.1345 | 0.9626 | 0.6670 | 11.29 | 0.0754 | -0.041 |
| climbing | 1.73% | 0.0779 | 0.9155 | 0.1851 | 10.72 | 0.0607 | -1.705 |
| resting | 34.56% | 0.3963 | 0.7153 | 0.5531 | 1.60 | 0.1574 | -0.024 |
| sleeping | 10.33% | 0.0870 | 0.8655 | 0.5460 | 5.28 | 0.0468 | 0.271 |
| solitary object playing | 15.97% | 0.3037 | 0.6818 | 0.3022 | 1.89 | 0.1967 | -0.496 |
| eating | 5.63% | 0.1061 | 0.6961 | 0.0985 | 1.75 | 0.0971 | -0.757 |
| manipulating object | 0.86% | 0.0493 | 0.8398 | 0.0291 | 3.37 | 0.0407 | -2.562 |
| grooming | 5.71% | 0.0716 | 0.8277 | 0.3130 | 5.49 | 0.0564 | -0.074 |
| being groomed | 5.01% | 0.0819 | 0.5878 | 0.0572 | 1.14 | 0.1010 | -0.899 |
| embracing | 9.00% | 0.1066 | 0.8459 | 0.5175 | 5.75 | 0.0549 | 0.130 |
| carrying | 0.60% | 0.0323 | 0.9472 | 0.1106 | 18.30 | 0.0262 | -2.007 |
| being carried | 0.33% | 0.0162 | 0.9715 | 0.1649 | 49.78 | 0.0129 | -1.335 |
| nursing | 1.56% | 0.0271 | 0.6204 | 0.0195 | 1.25 | 0.0321 | -0.849 |
| being nursed | 1.36% | 0.0231 | 0.7415 | 0.0275 | 2.02 | 0.0252 | -0.598 |
| playing | 6.80% | 0.0992 | 0.6188 | 0.0930 | 1.37 | 0.1060 | -0.625 |
| touching | 6.28% | 0.2140 | 0.7223 | 0.1322 | 2.11 | 0.1625 | -1.353 |

All 23 classes and every producing fold are included in oof_discrimination_calibration_by_class_and_fold.csv. Undefined AUROC/AP are blank rather than fabricated. Unsupported classes remain marked evidence-ineligible. Calibration diagnostics include Brier/skill, binary log loss, reliability bins/ECE, average-score versus given prevalence, and positive/absent score quantiles. ECE binning is fixed for description only; no calibration model is fitted. Rare classes can have deceptively small ECE from almost-always-negative predictions. Weighted-BCE training weights (saved by fold) can shift sigmoid scores away from prevalence/posteriors; session/domain shift and noisy targets further limit calibration interpretation.

## What drives 78.79%?

- Pair-level eligible issue rate is **9.45%** over 714,688 supported sample/class opportunities, not 78.79%. All 16 supported classes have some flags.
- The largest contributors are resting, solitary object playing, touching: together **50.20% of eligible pairs**, and their sample union covers 26,260/35,195 flagged samples. Removing these three columns diagnostically still leaves 24,275 flagged samples. This counterfactual is attribution only, not a proposal to ignore those classes.
- Existing supported model/given-label binary disagreement occurs in **36,705 samples (82.17%)**. Cleanlab retains 90.15% of those disagreeing pairs; it is not generating flags without underlying model disagreement. Disagreement cannot distinguish model error from annotation error.
- Given-absence flags (45,661) exceed given-positive flags (21,853). These are given-target polarities, not confirmed missing/wrong labels.
- **The multi-label ANY-class (OR) rule expands many moderate class-specific rates into a large example union.** The exponential-moving-average quality score (alpha=0.8) ranks examples but **does not create the issue flags**. Thus the high rate reflects broad model/label disagreement, concentration in a few frequent behaviours, and the OR union—not proof that 78.79% of annotations are wrong. Supported_issue_multiplicity and leave-class-out/cumulative attribution quantify the expansion.

## Preservation / conclusion

**PASS:** 33,879 protected source SHA-256 checks before/after; all original Cleanlab results, review fields, raw data, corrected labels, OOF predictions and features unchanged. Only this separate diagnostic directory was created. No retraining, recalibration, label edits, sample removal, replacement shortlist or filter/threshold selection. Sensitivity settings are not candidates selected to hit a desired flag percentage.

Recommended next step: human-adjudicate a small temporal review sample, explicitly recording MODEL_ERROR versus confirmed label errors. High flags alone cannot justify dataset correction; model discrimination/calibration and session shift must be considered before any later approved methodology change.
