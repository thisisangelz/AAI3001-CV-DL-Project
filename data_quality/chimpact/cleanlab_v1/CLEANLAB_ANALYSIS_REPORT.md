# ChimpACT Cleanlab annotation-review analysis

## Inputs and method

44,668 official-training instances, 127 videos, 19 parent sessions, 23 native actions; Cleanlab 2.9.0. Probability source: ../full_oof_v1/oof_pred_probs_full_v1.npy. All input hashes, ordered IDs, native columns (0=moving; 22=displaying), producing folds and support masks passed validation. No official validation/test, other datasets, old heads or old predictions were used.

Used installed, source-inspected **multi-label** APIs: find_multilabel_issues_per_class and find_label_issues with prune_by_noise_rate defaults (n_jobs=1), plus get_label_quality_scores[_per_class] with self_confidence, no probability adjustment and exponential-moving-average aggregation alpha=0.8. Independent sigmoid scores were not normalized, thresholded or calibrated. API/version evidence and warnings are saved separately. [Filtering documentation](https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/filter.html), [ranking documentation](https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/rank.html).

The full example ranking scores all 23 given annotation states, including empty sets. The conservative support mask is evidence eligibility, **not a ground-truth mask**: all native targets and probability columns remain unchanged. Primary shortlist requires a supported Cleanlab class-pair flag and ranks by the same Cleanlab aggregation over only the 16 supported classes. This prevents unsupported scores influencing priority; the temporary local-to-native score-call mapping is recorded in ranking_policy.json, never written into target artifacts. Seven rare/absent classes are diagnostic-only.

## Results

- Raw any-class Cleanlab flags: **35,195/44,668 (78.79%)**.
- Eligible after support masking: **35,195 (78.79%)**.
- Unsupported-only flagged samples excluded from primary: 0.
- Flagged class/sample pairs: 67,530; eligible 67,514; unsupported 16.
- Eligible given-positive flags: 21,853; given-absence flags: 45,661. These are descriptive target polarities, **not semantic error types provided by Cleanlab**.
- Temporal review pack: **250 unique samples**, 163.67 MiB of assets; whole output directory (before this report/provenance) 226.49 MiB.

Largest eligible pair counts: resting (13,748), solitary object playing (11,749), touching (8,393), playing (5,235), eating (4,868), being groomed (4,636). Compare with positive prevalence and eligible pair denominators in cleanlab_summary_by_class.csv; counts alone do not establish worse annotations.

## Concentration / sanity diagnostics

Eligible sample rates by fold: fold 0: 83.27%, fold 1: 77.57%, fold 2: 70.54%, fold 3: 83.96%. Highest session rates: Azibo_ObsChimp_2016_10_07_b (99.88%; 1.27x population rate), Azibo_ObsChimp_2016_10_27_c (98.31%; 1.25x population rate), Azibo_ObsChimp_2017_06_14_c (94.81%; 1.20x population rate). These concentrations may reflect session/domain shift, class mix or model errors, not annotation errors. All seven unsupported classes have zero eligible pairs. Raw unsupported flags are retained in the secondary class table, with eligible_for_review=false and INSUFFICIENT_OOF_CLASS_SUPPORT. Per-class positive-session support, fold/session rates, and quality-score quantiles are saved in summary CSVs. Samples within a recording are correlated; counts are not independent evidence.

## Human review and preservation

Open manual_review/index.html. Each selected sample has nine chronological context crops with matched raw chimp boxes, exact centre frame/time, given labels, relevant OOF scores and Cleanlab ranks/quality. Frame 0 is valid; boundary repeats and missing raw boxes are explicit. No predicted box is passed off as annotation. Top 250 eligible unique samples were selected by rank only; tiers use eligible-rank quantiles (10%/50%). MANUAL_REVIEW.csv keeps all four adjudication fields blank; manual_review/README.md documents decisions and how to request more temporal context.

Source integrity **PASS**: 33,599 SHA-256 checks before/after, including raw data, OOF artifacts and all extraction files. Only new cleanlab_v1 outputs were created. The approved virtual-environment installation added Cleanlab 2.9.0 and termcolor 3.3.0; no existing dependency version was changed. No source label/split modification, sample removal, clean_v1, model retraining or backbone execution occurred.

## Limitations

1. Cleanlab ranks suspicious labels; it does not determine ground truth. A flag or low score is not proof of an error.
2. OOF predictions are from session-disjoint supervised heads over a fixed pretrained PriVi encoder; upstream pretraining does not establish session exclusion.
3. Rare classes have limited/absent support; masked probabilities cannot support strong automatic conclusions. Complete annotation quality for unsupported actions remains unresolved.
4. Weighted-BCE sigmoid scores are not guaranteed calibrated probabilities. Confident-learning flags may overstate issues under domain shift/model error.
5. Human temporal review is required before any dataset modification; contact strips may need longer original-video context.

## Verdict

READY FOR MANUAL LABEL REVIEW
