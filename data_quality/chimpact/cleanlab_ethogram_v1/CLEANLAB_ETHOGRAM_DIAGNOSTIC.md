# ChimpACT ethogram-aware Cleanlab diagnostic

**PASS. Diagnostic classifications only. No labels, probabilities, splits, masks, previous priorities or human decisions were edited.**

## 1. What is and is not established

The immutable default contains **67,530 sample/class flags** across **35,195 unique training samples**. These are different units. The separate conservative semantic screen identifies **4,346 eligible flags in 4,346 unique samples** as semantic-overlap false-alarm **candidates**, not confirmed causes. **The actual number caused by annotation-policy disagreement is not identifiable without human temporal/partner adjudication.** This count is neither an error estimate nor an annotation-noise rate.

The five review-priority categories form a partition of all original flagged pairs, including unsupported pairs. They are not a replacement Cleanlab mask. No LOW or semantic-candidate row is deleted. Probabilities are never used as ground truth.

## 2. Inputs, indexing and preservation

44,668 official-training chimp/frame observations, 127 clips, 19 parent sessions and 23 native classes. Raw r = model column r (0..22); action_list.txt ID = r+1. Raw moving=0 survives in 2,640 samples; only two raw samples have no annotated action. Every corrected target was rechecked against its raw JSON pointer. Ordered IDs, fold-support masks, saved variant masks and all 115 existing pooled/fold metric rows were independently checked. No feature tensors, backbone, classifier, Cleanlab API, calibrator or videos were executed/loaded. Feature/probability extraction and OOF fitting were not rerun. Human-review files were fingerprinted only; decisions were not interpreted.

Original method is Cleanlab 2.9.0, one-vs-rest multilabel prune_by_noise_rate, frac_noise 1.0, min_examples_per_class 1, internally estimated confident joints, n_jobs=1. It uses class-specific confident thresholds saved in the preceding diagnostic, not a new common probability cutoff. Saved masks at 0.5/0.25 are reused exactly. Saved both-filter masks are bitwise identical at each fraction; this is verified rather than treated as independent evidence. Quality scores/ranks are the existing per-class self-confidence scores/ranks. This layer does not estimate a new confident joint or select a new threshold.

## 3. Rule evidence and exact semantic logic

[Official Appendix A.1 Table A1](https://arxiv.org/html/2310.16447v1#A1.T1) supplies the native meanings. [Section 3.3](https://arxiv.org/html/2310.16447v1#S3.SS3) permits multiple simultaneous labels and explicitly illustrates carrying with moving. The existing [co-occurrence report](../LABEL_COOCCURRENCE_REPORT.md) supplies annotation counts, not additional biological prohibitions. ETHOGRAM_RULE_TABLE.csv contains all 23 definitions, native/raw/action-list namespaces, role/condition constraints, residual status and separately typed observations. Definitions are concise paraphrases.

- **EXPLICIT_ETHOGRAM_RULE:** touching is a residual social-contact code, object manipulation excludes the eating act, embracing must be distinguished from carrying, and carrying/being-carried use a >2-step criterion. Provider/receiver roles remain distinct. These constrain a coded act, not all simultaneous contacts, partners or temporal phases.
- **OBSERVED_DATASET_CONVENTION:** the ten requested joint-coding counts below describe this official-training population. They are never used as a gate, learned constraint or automatic missing-label rule.
- **STATISTICAL_ASSOCIATION_ONLY:** other frequent co-label partners are reported descriptively in the rule table. Neither frequent nor absent co-coding proves annotation correctness.
- **UNRESOLVED:** mandatory sleeping-to-resting inheritance, diagonal horizontal/vertical coding, multiple contacts/partners, and other undocumented co-label inheritance. These are not invented exclusions.

Semantic screen is direction-sensitive. A given-absent touching flag with an already-given specific social action (native 7..19) is LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM: generic contact evidence might be mistaken for a missing residual label. A given-absent manipulating-object flag alongside given eating is the analogous same-act exclusion candidate. Either can still involve a separate valid act; no label is filled/deleted. Existing positive touching+specific-social or eating+manipulation pairs are EXPLICIT_ETHOGRAM_CONFLICT hypotheses **conditional on the same act/partner**. This category name never establishes an actual annotation conflict or tells which label to change. Sleeping/resting is UNRESOLVED; playing/moving, carrying/moving and climbing/moving require temporal review. Existing embracing/carrying combinations require distinguishing the act. All other flags retain ordinary disagreement with class-specific native scope/role guidance. A flag in an unsupported class has primary interpretation INSUFFICIENT_CLASS_SUPPORT even if a semantic question is present.

| First / second | Both | First without second | Second given first | Joint sessions |
| --- | ---: | ---: | ---: | ---: |
| embracing / touching | 100 | 3,922 | 2.4863% | 1 |
| playing / touching | 54 | 2,982 | 1.7787% | 3 |
| grooming / touching | 300 | 2,249 | 11.7693% | 1 |
| being groomed / touching | 17 | 2,223 | 0.7589% | 1 |
| nursing / touching | 200 | 496 | 28.7356% | 1 |
| eating / manipulating object | 0 | 2,515 | 0.0000% | 0 |
| sleeping / resting | 1 | 4,615 | 0.0217% | 1 |
| playing / moving | 11 | 3,025 | 0.3623% | 3 |
| carrying / moving | 112 | 158 | 41.4815% | 5 |
| climbing / moving | 0 | 771 | 0.0000% | 0 |

Zero eating/manipulation and climbing/moving co-occurrence is **not proof of biological incompatibility**. Touching/social pairs can refer to different acts/partners. Sleeping/resting has one co-label despite conceptual overlap; this is not an automatic omission error. Parent-session counts are not counts of independent behavioural episodes.

## 4. Model-reliability layer and transparent sensitivity

CLASS_RELIABILITY.csv retains all 23 pooled rows plus four producing-fold rows per class (115 total): AUROC, AP, prevalence, AP/prevalence lift, 10-equal-width-bin ECE, Brier/skill, positive session support and all nine review-tier sensitivity classifications. Support eligibility is the existing producing-fold >=3 positive-training-session mask with negative examples; it is not a ground-truth label mask.

No OOF probability threshold is introduced. Review-tier boundaries are explicitly exploratory: every cross-product AUROC >= {0.75,0.80,0.85} and AP/prevalence lift >= {2,3,5} is reported. The named **illustrative reference AUC_0.80_LIFT_3** is a transparent reporting convention, not an optimised or final operating choice. Ranking evidence must pass the chosen boundaries both pooled and in the producing fold. Undefined held-out discrimination fails the evidence gate conservatively without rewriting the original class-support mask. Brier skill >0 is the natural improvement-over-constant-prevalence reference, required both pooled and in the producing fold for the stronger tier. Negative Brier skill is a calibration caution, not proof that ranking is useless. ECE is descriptive only (small ECE for rare classes can be misleading). All scores are evaluated against existing annotations, not independently adjudicated truth.

Pooled reference ranking passes for: **moving, climbing, sleeping, manipulating object, grooming, embracing, carrying, being carried**. These justify carefully targeted human review, not automated correction. Pooled Brier skill is positive for only **sleeping, embracing**; a producing-fold failure can still reduce a flag's priority. **Pooled classes to deprioritise under this illustrative rule:** resting, solitary object playing, eating, being groomed, nursing, being nursed, playing, touching. Rare/absent unsupported classes remain UNSUPPORTED regardless of a seemingly good metric. Seven global support-ineligible classes are aggressing, begging, being begged from, taking object, losing object, erection and displaying.

Priority precedence: (1) unsupported -> UNSUPPORTED; (2) supported explicit residual/eating-overlap candidate -> SEMANTIC_FALSE_ALARM_CANDIDATE; (3) weak/undefined pooled or producing-fold ranking -> LOW; (4) unresolved/conflict/temporal semantic question -> MEDIUM; (5) ordinary disagreement with rank and Brier-skill evidence -> HIGH; otherwise ranking-only evidence -> MEDIUM. Within each category use existing class quality ascending, then stable sample ID/class. No extra quality-score cutoff is selected. REVIEW_PRIORITY.csv preserves all pairs and all three mask-membership indicators. It is a diagnostic review proposal, not a replacement for existing/blinded review ordering.

## 5. Sensitivity counts (sample/class pairs)

Stages: A = untouched raw mask. B = existing support-eligible pairs. C = B minus explicit-overlap candidates **as a diagnostic counterfactual only**; those candidates remain in every output. D = C with pooled and producing-fold ranking evidence under each exploratory boundary. Separate semantic categories, per-class counts, sample/session unions and all nine D scenarios are in RULE_AWARE_FLAG_COUNTS.csv. Sets in the funnel are nested, but their sample unions are not additive and do not estimate precision.

| frac_noise | A raw | B eligible | C non-candidate | D reference rank-evidence | HIGH | MEDIUM | LOW | Semantic candidates | Unsupported |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67,530 | 67,514 | 63,168 | 8,448 | 1,011 | 7,437 | 54,720 | 4,346 | 16 |
| 0.5 | 42,466 | 42,457 | 39,541 | 4,741 | 528 | 4,213 | 34,800 | 2,916 | 9 |
| 0.25 | 23,003 | 22,999 | 21,507 | 2,345 | 280 | 2,065 | 19,162 | 1,492 | 4 |

At the reference boundary, HIGH+MEDIUM share changes from 12.51% at frac_noise=1, 11.16% at frac_noise=0.5, 10.19% at frac_noise=0.25. Semantic-candidate share changes from 6.44%, 6.87%, 6.49%. These observable proxies do not show a monotonic improvement from lower fractions. They are not human-confirmed precision estimates. The conservative semantic candidate screen accounts for only a minority of the original pair flags; weak/uncertain model evidence remains a much larger diagnostic category.

| frac_noise | Boundary | HIGH | MEDIUM | LOW | Semantic candidates | Unsupported |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | AUC_0.75_LIFT_2 | 1,011 | 11,063 | 51,094 | 4,346 | 16 |
| 1 | AUC_0.75_LIFT_3 | 1,011 | 8,628 | 53,529 | 4,346 | 16 |
| 1 | AUC_0.75_LIFT_5 | 0 | 7,309 | 55,859 | 4,346 | 16 |
| 1 | AUC_0.80_LIFT_2 | 1,011 | 9,872 | 52,285 | 4,346 | 16 |
| 1 | AUC_0.80_LIFT_3 | 1,011 | 7,437 | 54,720 | 4,346 | 16 |
| 1 | AUC_0.80_LIFT_5 | 0 | 7,309 | 55,859 | 4,346 | 16 |
| 1 | AUC_0.85_LIFT_2 | 0 | 6,119 | 57,049 | 4,346 | 16 |
| 1 | AUC_0.85_LIFT_3 | 0 | 6,119 | 57,049 | 4,346 | 16 |
| 1 | AUC_0.85_LIFT_5 | 0 | 6,119 | 57,049 | 4,346 | 16 |
| 0.5 | AUC_0.75_LIFT_2 | 528 | 6,138 | 32,875 | 2,916 | 9 |
| 0.5 | AUC_0.75_LIFT_3 | 528 | 4,780 | 34,233 | 2,916 | 9 |
| 0.5 | AUC_0.75_LIFT_5 | 0 | 4,108 | 35,433 | 2,916 | 9 |
| 0.5 | AUC_0.80_LIFT_2 | 528 | 5,571 | 33,442 | 2,916 | 9 |
| 0.5 | AUC_0.80_LIFT_3 | 528 | 4,213 | 34,800 | 2,916 | 9 |
| 0.5 | AUC_0.80_LIFT_5 | 0 | 4,108 | 35,433 | 2,916 | 9 |
| 0.5 | AUC_0.85_LIFT_2 | 0 | 3,285 | 36,256 | 2,916 | 9 |
| 0.5 | AUC_0.85_LIFT_3 | 0 | 3,285 | 36,256 | 2,916 | 9 |
| 0.5 | AUC_0.85_LIFT_5 | 0 | 3,285 | 36,256 | 2,916 | 9 |
| 0.25 | AUC_0.75_LIFT_2 | 280 | 3,073 | 18,154 | 1,492 | 4 |
| 0.25 | AUC_0.75_LIFT_3 | 280 | 2,315 | 18,912 | 1,492 | 4 |
| 0.25 | AUC_0.75_LIFT_5 | 0 | 2,034 | 19,473 | 1,492 | 4 |
| 0.25 | AUC_0.80_LIFT_2 | 280 | 2,823 | 18,404 | 1,492 | 4 |
| 0.25 | AUC_0.80_LIFT_3 | 280 | 2,065 | 19,162 | 1,492 | 4 |
| 0.25 | AUC_0.80_LIFT_5 | 0 | 2,034 | 19,473 | 1,492 | 4 |
| 0.25 | AUC_0.85_LIFT_2 | 0 | 1,608 | 19,899 | 1,492 | 4 |
| 0.25 | AUC_0.85_LIFT_3 | 0 | 1,608 | 19,899 | 1,492 | 4 |
| 0.25 | AUC_0.85_LIFT_5 | 0 | 1,608 | 19,899 | 1,492 | 4 |

## 6. Concrete examples (not adjudicated errors)

Examples retain exact original labels and immutable class flags. Up to three different parent sessions per rule are shown, selected by original class-pair rank; a category with fewer sessions is not padded with adjacent frames. No video was rendered and no existing human decision was consulted.

### R_NATIVE_SCOPE_ROLE / NORMAL_CLEANLAB_DISAGREEMENT

- `Azibo_ObsChimp_2017_06_14_c_clip_17000_18000__f000250__chimp7ed2a7e7-0642-4578-b7a3-5add39512229`. Given **["embracing", "grooming"]**; flagged **grooming**, given=1, p=4.25482e-08, original pair rank=1. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.
- `Azibo_ObsChimp_2016_05_29_d_clip_0_1000__f000260__chimpd6fc1ee0-dff8-4b4c-92ce-bb8efff30763`. Given **["nursing"]**; flagged **nursing**, given=1, p=4.64253e-07, original pair rank=4. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.
- `Azibo_ObsChimp_2017_09_13_b_clip_1000_2000__f000040__chimpb81b6759-4a09-4311-9fd3-b54d84ac4d2e`. Given **["grooming"]**; flagged **grooming**, given=1, p=1.19075e-06, original pair rank=14. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.

### EVIDENCE / WEAK_MODEL_EVIDENCE

- `Azibo_ObsChimp_2017_06_14_c_clip_17000_18000__f000250__chimp7ed2a7e7-0642-4578-b7a3-5add39512229`. Given **["embracing", "grooming"]**; flagged **grooming**, given=1, p=4.25482e-08, original pair rank=1. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.
- `Azibo_ObsChimp_2016_05_29_d_clip_0_1000__f000260__chimpd6fc1ee0-dff8-4b4c-92ce-bb8efff30763`. Given **["nursing"]**; flagged **nursing**, given=1, p=4.64253e-07, original pair rank=4. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.
- `Azibo_ObsChimp_2017_09_13_b_clip_1000_2000__f000040__chimpb81b6759-4a09-4311-9fd3-b54d84ac4d2e`. Given **["grooming"]**; flagged **grooming**, given=1, p=1.19075e-06, original pair rank=14. NORMAL_CLEANLAB_DISAGREEMENT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Check native role/intent/act definition during review; no special pair conflict established by existing labels.

### R_SLEEP_REST_CODING / UNRESOLVED

- `Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000900__chimp2eb4ebb5-7d18-450f-adbc-c015f695807b`. Given **["resting"]**; flagged **sleeping**, given=0, p=0.999633, original pair rank=1457. UNRESOLVED; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Conceptual overlap does not document mandatory parent-label inheritance or global exclusion.
- `Azibo_ObsChimp_2017_06_22_c_clip_26000_27000__f000230__chimpdd4b5596-b1af-43e2-b7a7-3f915bb0784a`. Given **["resting"]**; flagged **sleeping**, given=0, p=0.997936, original pair rank=3474. UNRESOLVED; **MEDIUM** (RANK_AND_BRIER_SKILL_SUPPORTED). Conceptual overlap does not document mandatory parent-label inheritance or global exclusion.
- `Azibo_ObsChimp_2015_11_25_d_clip_5000_6000__f000880__chimp986cd309-8e48-41f3-aabb-3ee1a2b3be8f`. Given **["sleeping"]**; flagged **resting**, given=0, p=0.991565, original pair rank=7105. UNRESOLVED; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Conceptual overlap does not document mandatory parent-label inheritance or global exclusion.

### R_NO_PAIR_RULE / NORMAL_CLEANLAB_DISAGREEMENT

- `Azibo_ObsChimp_2017_06_22_c_clip_45000_46000__f000170__chimpa8ce4553-162e-44de-9d36-7b82fd0fc419`. Given **["climbing"]**; flagged **climbing**, given=1, p=5.40816e-05, original pair rank=552. NORMAL_CLEANLAB_DISAGREEMENT; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). No applicable explicit co-coding rule; retain as ordinary model/annotation disagreement.
- `Azibo_ObsChimp_2018_06_26_a_clip_4000_5000__f000510__chimpa0e737e1-07eb-4038-8d6a-7f01ae941ced`. Given **["eating"]**; flagged **moving**, given=0, p=0.999877, original pair rank=852. NORMAL_CLEANLAB_DISAGREEMENT; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). No applicable explicit co-coding rule; retain as ordinary model/annotation disagreement.
- `Azibo_ObsChimp_2016_08_04_a_clip_10000_11000__f000760__chimpa5bfee5d-af16-45a3-a42e-e3b721c0296e`. Given **["solitary object playing"]**; flagged **climbing**, given=0, p=0.999562, original pair rank=1610. NORMAL_CLEANLAB_DISAGREEMENT; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). No applicable explicit co-coding rule; retain as ordinary model/annotation disagreement.

### R_HORIZONTAL_VERTICAL / REQUIRES_TEMPORAL_REVIEW

- `Azibo_ObsChimp_2017_09_04_a_clip_1000_2000__f000670__chimp9738a81a-5d11-40b9-bba7-2b5feaf24595`. Given **["climbing"]**; flagged **moving**, given=0, p=0.99984, original pair rank=974. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Separate horizontal/vertical components and transitions require context; zero observed co-labels is not a prohibition.
- `Azibo_ObsChimp_2016_08_04_a_clip_11000_12000__f000920__chimp617ec852-6f64-428b-81e7-ff7566d111d3`. Given **["moving", "manipulating object"]**; flagged **climbing**, given=0, p=0.999802, original pair rank=1090. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Separate horizontal/vertical components and transitions require context; zero observed co-labels is not a prohibition.
- `Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000990__chimp1a9c5ddf-cede-48f9-848e-df084695aa54`. Given **["moving"]**; flagged **climbing**, given=0, p=0.999068, original pair rank=2354. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Separate horizontal/vertical components and transitions require context; zero observed co-labels is not a prohibition.

### R_TEMPORAL_CRITERION / REQUIRES_TEMPORAL_REVIEW

- `Azibo_ObsNatascha_2018_07_16_c_clip_1000_2000__f000720__chimp6c6afeaa-7749-4675-8bfc-39f2f7012ebf`. Given **["sleeping"]**; flagged **sleeping**, given=1, p=2.96395e-06, original pair rank=54. REQUIRES_TEMPORAL_REVIEW; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Eyes/episode context or >2 steps cannot be established from a binary disagreement.
- `Azibo_ObsChimp_2017_09_04_a_clip_26000_27000__f000720__chimp40c4ab7b-e559-4273-a829-e19c9cc8e869`. Given **["sleeping"]**; flagged **sleeping**, given=1, p=1.44864e-05, original pair rank=227. REQUIRES_TEMPORAL_REVIEW; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Eyes/episode context or >2 steps cannot be established from a binary disagreement.
- `Azibo_ObsChimp_2017_05_27_b_clip_3000_4000__f000850__chimp9b9cc182-84dd-4c19-9188-4ceb73af0603`. Given **["resting", "carrying"]**; flagged **carrying**, given=1, p=0.000123215, original pair rank=853. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Eyes/episode context or >2 steps cannot be established from a binary disagreement.

### R_PLAY_TRAVEL / REQUIRES_TEMPORAL_REVIEW

- `Azibo_ObsChimp_2017_05_27_b_clip_0_1000__f000970__chimp7a262d01-8b15-43a9-a392-c3b130b36a00`. Given **["playing", "moving"]**; flagged **playing**, given=1, p=0.000296876, original pair rank=1316. REQUIRES_TEMPORAL_REVIEW; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Social play need not imply horizontal travel; actual simultaneous travel must be reviewed.
- `Azibo_ObsChimp_2016_05_29_d_clip_1000_2000__f000780__chimpa9a4b7c3-86bf-494e-8f91-27c108d7b2d2`. Given **["moving"]**; flagged **playing**, given=0, p=0.998374, original pair rank=3091. REQUIRES_TEMPORAL_REVIEW; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Social play need not imply horizontal travel; actual simultaneous travel must be reviewed.
- `Azibo_ObsChimp_2017_06_22_c_clip_0_1000__f000100__chimpec860b6b-b94e-4a0e-ba08-1ea40dea1099`. Given **["touching", "moving"]**; flagged **playing**, given=0, p=0.994138, original pair rank=5899. REQUIRES_TEMPORAL_REVIEW; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Social play need not imply horizontal travel; actual simultaneous travel must be reviewed.

### R_TOUCH_RESIDUAL / LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM

- `Azibo_ObsChimp_2016_10_07_b_clip_3000_4000__f000860__chimpde540dfe-7e6c-4ef6-b5c1-fa52d2ba365e`. Given **["being nursed"]**; flagged **touching**, given=0, p=0.9974, original pair rank=3888. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Same-contact residual-category confusion is possible; a separate act/partner remains unresolved.
- `Azibo_ObsChimp_2017_09_07_a_clip_10000_11000__f000810__chimp2fb5c5c7-ffe9-4a39-8069-6d90872fdd55`. Given **["playing"]**; flagged **touching**, given=0, p=0.994929, original pair rank=5478. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Same-contact residual-category confusion is possible; a separate act/partner remains unresolved.
- `Azibo_ObsChimp_2016_08_15_b_clip_0_1000__f000120__chimpc09b380a-5b29-4bf6-8545-bee1529c521c`. Given **["being carried"]**; flagged **touching**, given=0, p=0.994449, original pair rank=5712. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Same-contact residual-category confusion is possible; a separate act/partner remains unresolved.

### R_EATING_EXCLUDED / LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM

- `Azibo_ObsChimp_2016_05_29_d_clip_9000_10000__f000270__chimp99f74a03-2922-4ec8-9703-18432ba1d2cc`. Given **["solitary object playing", "eating"]**; flagged **manipulating object**, given=0, p=0.9847, original pair rank=9749. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (RANKING_ONLY_CALIBRATION_CAUTION). Food-processing act is excluded from object-manipulation coding; separate concurrent non-eating handling is unresolved.
- `Azibo_ObsChimp_2018_06_26_a_clip_5000_6000__f000240__chimpa0624b50-6c2d-4d50-8d7c-d393e562add0`. Given **["eating"]**; flagged **manipulating object**, given=0, p=0.984307, original pair rank=9883. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Food-processing act is excluded from object-manipulation coding; separate concurrent non-eating handling is unresolved.
- `Azibo_ObsChimp_2016_08_04_a_clip_2000_3000__f000910__chimpffb33cdf-e737-4f90-9148-a9576c38795f`. Given **["eating"]**; flagged **manipulating object**, given=0, p=0.930042, original pair rank=22182. LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM; **SEMANTIC_FALSE_ALARM_CANDIDATE** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Food-processing act is excluded from object-manipulation coding; separate concurrent non-eating handling is unresolved.

### R_TOUCH_RESIDUAL / EXPLICIT_ETHOGRAM_CONFLICT

- `Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000750__chimp61300cd8-b8a7-4867-8a0e-da599cc58d77`. Given **["taking object", "touching"]**; flagged **taking object**, given=1, p=1.33063e-05, original pair rank=210. EXPLICIT_ETHOGRAM_CONFLICT; **UNSUPPORTED** (INSUFFICIENT_CLASS_SUPPORT). Potential same-contact residual-category tension, not proof either native label is wrong.
- `Azibo_ObsNatascha_2018_07_16_c_clip_1000_2000__f000940__chimp178ac9d2-2a4f-4511-b832-b3d48fb0122b`. Given **["nursing", "grooming", "touching"]**; flagged **nursing**, given=1, p=0.00105022, original pair rank=2494. EXPLICIT_ETHOGRAM_CONFLICT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Potential same-contact residual-category tension, not proof either native label is wrong.
- `Azibo_ObsChimp_2017_09_13_b_clip_2000_3000__f000960__chimpcfa045eb-9c28-4ca2-97ce-5647ac9d5e64`. Given **["touching", "being groomed"]**; flagged **touching**, given=1, p=0.00144689, original pair rank=2924. EXPLICIT_ETHOGRAM_CONFLICT; **LOW** (WEAK_OR_UNRESOLVED_RANK_EVIDENCE). Potential definition tension only IF the co-labels describe the same contact; distinct contacts/partners may be valid.

### EVIDENCE / INSUFFICIENT_CLASS_SUPPORT

- `Azibo_ObsChimp_2016_08_02_c_clip_26000_27000__f000750__chimp61300cd8-b8a7-4867-8a0e-da599cc58d77`. Given **["taking object", "touching"]**; flagged **taking object**, given=1, p=1.33063e-05, original pair rank=210. EXPLICIT_ETHOGRAM_CONFLICT; **UNSUPPORTED** (INSUFFICIENT_CLASS_SUPPORT). Potential same-contact residual-category tension, not proof either native label is wrong.
- `Azibo_ObsChimp_2017_06_14_c_clip_1000_2000__f000180__chimpf058f402-6d51-47bb-aaee-db6040f08e45`. Given **["moving"]**; flagged **displaying**, given=0, p=0.523551, original pair rank=65328. NORMAL_CLEANLAB_DISAGREEMENT; **UNSUPPORTED** (INSUFFICIENT_CLASS_SUPPORT). Check native role/intent/act definition during review; no special pair conflict established by existing labels.
- `Azibo_ObsChimp_2016_08_04_a_clip_12000_13000__f000740__chimpbb3bdb5b-76d8-4dbd-ac5b-5fc28e22da12`. Given **["solitary object playing"]**; flagged **losing object**, given=0, p=0.507609, original pair rank=66793. NORMAL_CLEANLAB_DISAGREEMENT; **UNSUPPORTED** (INSUFFICIENT_CLASS_SUPPORT). Check native role/intent/act definition during review; no special pair conflict established by existing labels.

### R_CARRY_TRAVEL / REQUIRES_TEMPORAL_REVIEW

- `Azibo_ObsChimp_2016_08_04_a_clip_2000_3000__f000800__chimp3bcceec7-1a81-463a-9256-37fd6c0e4789`. Given **["carrying", "moving"]**; flagged **carrying**, given=1, p=0.00241866, original pair rank=3747. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Paper permits carrying+moving; centre-frame self-travel and the >2-step carrying episode still need context.
- `Azibo_ObsChimp_2016_08_15_b_clip_0_1000__f000140__chimp14601191-7eda-4af1-98d3-e39b246469d4`. Given **["carrying"]**; flagged **moving**, given=0, p=0.997255, original pair rank=4006. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Paper permits carrying+moving; centre-frame self-travel and the >2-step carrying episode still need context.
- `Azibo_ObsChimp_2017_05_27_b_clip_8000_9000__f000210__chimp915f41ad-19db-4eaf-be58-fd3a0318dafe`. Given **["moving"]**; flagged **carrying**, given=0, p=0.994984, original pair rank=5449. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Paper permits carrying+moving; centre-frame self-travel and the >2-step carrying episode still need context.

### R_EMBRACE_CARRY_DISTINCTION / REQUIRES_TEMPORAL_REVIEW

- `Azibo_ObsChimp_2017_09_13_b_clip_0_1000__f000550__chimp81e4c267-2935-47ae-b4fd-9b1e7862dc8b`. Given **["moving", "carrying"]**; flagged **embracing**, given=0, p=0.945173, original pair rank=19427. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANK_AND_BRIER_SKILL_SUPPORTED). Hugging and transport must be distinguished for the same act; no global pair exclusion follows.
- `Azibo_ObsChimp_2017_05_27_b_clip_2000_3000__f000550__chimp3df9ae2f-adf8-417f-8c0e-a727225962e2`. Given **["embracing", "climbing"]**; flagged **carrying**, given=0, p=0.926954, original pair rank=22700. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANKING_ONLY_CALIBRATION_CAUTION). Hugging and transport must be distinguished for the same act; no global pair exclusion follows.
- `Azibo_ObsChimp_2016_08_02_c_clip_27000_28000__f000890__chimpf526e500-f4e0-4227-8b22-b4ab075372fe`. Given **["carrying", "resting"]**; flagged **embracing**, given=0, p=0.911344, original pair rank=25169. REQUIRES_TEMPORAL_REVIEW; **MEDIUM** (RANK_AND_BRIER_SKILL_SUPPORTED). Hugging and transport must be distinguished for the same act; no global pair exclusion follows.

## 7. Explicit answers and next decision

1. **Semantic-policy contribution:** 4,346 eligible raw flags (6.44% of all raw pairs) are conservative semantic-overlap candidates under the explicit same-act rules, with rule breakdown {'R_TOUCH_RESIDUAL': 3953, 'R_EATING_EXCLUDED': 393}. This is a screened hypothesis count, not how many were actually caused by policy. Actual semantic false-alarm frequency requires human adjudication. Other unresolved/temporal categories remain separate, not inflated into that total.
2. **Reliable enough for manual review:** see the pooled ranking-pass classes above and producing-fold tiers in the CSVs. These have useful discrimination against current annotations under the named illustrative boundaries. Sleeping/embracing have the strongest pooled Brier-reference evidence, but context and fold-level checks still apply. No class has model-only evidence sufficient for automatic correction.
3. **Weak classes:** the pooled weak list above and any producing-fold weak/undefined metrics are LOW, not discarded. Unsupported classes are separate. Do not equate lack of model evidence with clean annotations.
4. **Does lower frac_noise improve candidate quality?** Fewer flags and a changed semantic/model-evidence composition are measurable in the tables. **Actual precision/quality improvement is undetermined:** no new blinded human outcomes were analysed. The three settings are nested subsets of one unchanged model/method, not independent validation. Lower counts or more HIGH-tier share alone cannot establish improvement, and no fraction is chosen.
5. **Are custom Cleanlab thresholds necessary?** Not established by these diagnostics. The rule-aware layer separates coding-policy questions and weak evidence without changing thresholds. Persistent negative Brier skill and session/fold heterogeneity remain limitations. First adjudicate a blinded, session/episode-diverse sample and compare genuine confirmed-error rates, model errors and policy uncertainty. Only a later authorised study could justify threshold/calibration changes. This task selected none.

## 8. Reproducibility and limitations

provenance.json records all 819 protected SHA-256/size/mtime fingerprints, current Git revision, source URLs, exact rule/tier logic, mask counts, output hashes and verification gates. All existing protected inputs matched after CSV verification. Saved scripts generate new outputs only and refuse overwrite. CSVs were authored in bounded blocks using the bundled artifact tool, then independently round-tripped against every prepared row. No XLSX/web page was created.

The original weighted-BCE sigmoids are not guaranteed calibrated posteriors. AP/AUROC measure agreement with potentially imperfect existing annotations; no model is an oracle. Parent sessions and adjacent samples are correlated; no i.i.d. significance intervals or independent-episode totals are fabricated. Multiact/multipartner information is absent from simple per-chimp class sets. Interpretation labels containing LIKELY or CONFLICT are review hypotheses, not observed ground-truth findings. Any confirmed-error count remains unavailable until actual independent review. Existing human-review outcomes and original annotation-policy guides remain unchanged. STOP: no corrections, threshold selection, removal or training.
