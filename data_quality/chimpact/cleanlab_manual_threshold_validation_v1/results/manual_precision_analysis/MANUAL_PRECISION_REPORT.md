# ChimpACT Cleanlab manual precision / retention-band validation

**EXPLORATORY. Integrity PASS; result NON_MONOTONIC.** One reviewer (`yc`), 30 completed blinded sample × native-class reviews. A=10.00% (1/10), B=11.11% (1/9), C=0.00% (0/10). This batch does **not** establish that stricter Cleanlab selection reliably orders human-confirmed issues.

## 1. Inputs and integrity

The preferred completed `../HUMAN_REVIEW_COMPLETED.csv` is the sole human-outcome source. Its 30 unique IDs, exact candidate/sample matches, allowed decisions, nonblank reviewer names and non-placeholder reasons pass validation. The blank original `../review.csv`, original public cases, hidden metadata, selection audit, source annotations and all earlier artifacts remain unchanged. Downloads holds a byte-identical export, not additional independent evidence. No earlier manual-review/dashboard decision was used. See [ANALYSIS_INTEGRITY.md](ANALYSIS_INTEGRITY.md) and the source hashes/provenance for exact coverage.

The decision field is authoritative. Notes/comments are not converted into decisions or corrected labels. Literal name/reason/notes/timestamps, including trailing whitespace, remain in coordinator-only [CASE_OUTCOMES.csv](CASE_OUTCOMES.csv) and [REVIEW_JOINED_HIDDEN.csv](REVIEW_JOINED_HIDDEN.csv). All optional notes are blank; zero required reasons are placeholder `n`/missing. Most explanations are brief label-validity statements, not independent demonstrations of every ethogram/temporal condition. No comments are silently strengthened.

The export has no tier/score/probability fields. Their absence is consistent with the blinded workflow, but historical access to hidden files cannot be independently proven from an export. The initial setup's final verification artifact is absent; current frozen-metadata/array consistency and preservation checks pass, not a fabricated historical setup verification. Media was neither regenerated nor independently re-adjudicated in this analysis.

## 2. Frozen cohort and tier definitions

Thirty different stable sample/class pairs, 30 source videos, 30 target UUIDs, **19 parent sessions**, and 16 candidate classes. Each band contains six QUESTION_EXISTING_POSITIVE and four MISSING_POSITIVE cases. The original nonrandom, diversity-constrained cohort is retained; only presentation order was seeded/randomised at setup. Ten distinct candidate classes appear per band, and class composition differs across bands. Parent sessions/UUIDs are not verified independent biological episodes.

The original saved `prune_by_noise_rate` masks define **disjoint sample-class issue-set retention bands**, NOT probability thresholds:

- **A / STRONG**: flagged at frac_noise=0.25.
- **B / MEDIUM**: flagged at 0.50 but not 0.25.
- **C / WEAK**: flagged at 1.00 but not 0.50.

Full saved masks are nested; each selected membership agrees with the original arrays. All three pairwise cohort intersections are zero. A/B/C each retain exactly ten selected cases. Supported candidate indices use corrected raw ID = model index 0..22; moving remains class 0. Existing multilabel per-class Cleanlab 2.9.0 self_confidence scores are reused without adjustment. Lower scores mean more suspicious **to that model/method**, not greater human-confirmed error probability. No Cleanlab API, model, feature extraction or OOF fit is rerun, and no retention fraction is chosen operationally.

## 3. Main tier results

| Tier | Reviewed | FLAG_CORRECT | FLAG_INCORRECT | AMBIGUOUS | Insufficient | Binary denominator | Manual precision |
|---|---|---|---|---|---|---|---|
| A | 10 | 1 | 9 | 0 | 0 | 10 | 10.00% |
| B | 10 | 1 | 8 | 1 | 0 | 9 | 11.11% |
| C | 10 | 0 | 10 | 0 | 0 | 10 | 0.00% |

`manual_precision = FLAG_CORRECT / (FLAG_CORRECT + FLAG_INCORRECT)`. AMBIGUOUS/INSUFFICIENT_VISUAL_EVIDENCE are excluded from that denominator and reported separately. No zero-denominator precision is replaced by zero; it would be undefined/blank. A, B and C ambiguous rates are 0%, 10% and 0%; all insufficient-evidence rates are 0%.

Across the whole selected batch there are **2 FLAG_CORRECT, 27 FLAG_INCORRECT, 1 AMBIGUOUS, 0 INSUFFICIENT_VISUAL_EVIDENCE**: overall manual precision **2/29 = 6.90%**. This is a selected-review yield, not an annotation-error prevalence.

**Observed order is B (11.11%) > A (10.00%) > C (0%).** Therefore the literal monotonic A>B>C pattern is absent. A and B each have one FLAG_CORRECT out of ten presented cases; their 1.11-percentage-point precision difference arises solely because B has one excluded ambiguity. Do not present that tiny denominator-induced reversal as proof B is superior. C has no confirmed issues in ten adjudicated cases, not evidence its population precision is exactly zero.

## 4. Direction results

| Direction | Reviewed | FLAG_CORRECT | FLAG_INCORRECT | AMBIGUOUS | Insufficient | Binary denominator | Manual precision |
|---|---|---|---|---|---|---|---|
| MISSING_POSITIVE | 12 | 2 | 9 | 1 | 0 | 11 | 18.18% |
| QUESTION_EXISTING_POSITIVE | 18 | 0 | 18 | 0 | 0 | 18 | 0.00% |

For MISSING_POSITIVE, FLAG_CORRECT means the reviewer agrees the assessed candidate is genuinely missing. For QUESTION_EXISTING_POSITIVE it means the reviewer agrees the given positive is invalid. FLAG_INCORRECT preserves the original assessed label state in each respective direction. These meanings are not inverted.

| Tier | Direction | Reviewed | FLAG_CORRECT | FLAG_INCORRECT | AMBIGUOUS | Insufficient | Binary denominator | Manual precision |
|---|---|---|---|---|---|---|---|---|
| A | MISSING_POSITIVE | 4 | 1 | 3 | 0 | 0 | 4 | 25.00% |
| A | QUESTION_EXISTING_POSITIVE | 6 | 0 | 6 | 0 | 0 | 6 | 0.00% |
| B | MISSING_POSITIVE | 4 | 1 | 2 | 1 | 0 | 3 | 33.33% |
| B | QUESTION_EXISTING_POSITIVE | 6 | 0 | 6 | 0 | 0 | 6 | 0.00% |
| C | MISSING_POSITIVE | 4 | 0 | 4 | 0 | 0 | 4 | 0.00% |
| C | QUESTION_EXISTING_POSITIVE | 6 | 0 | 6 | 0 | 0 | 6 | 0.00% |

Both human-confirmed issues are **missing moving**: case_016 (B, given solitary object playing) and case_030 (A, given eating). The reviewer writes that both the given act and moving are present. All 18 questioned-existing-positive flags are rejected by this reviewer. That is evidence about these exact reviewed flags, not proof all existing positives are correct or all absent labels are exhaustive.

## 5. Candidate-class results

| Candidate class | Reviewed | FLAG_CORRECT | FLAG_INCORRECT | AMBIGUOUS | Insufficient | Binary denominator | Manual precision | Tiers |
|---|---|---|---|---|---|---|---|---|
| being carried | 1 | 0 | 1 | 0 | 0 | 1 | 0.00% | C |
| being groomed | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;C |
| being nursed | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;B |
| carrying | 1 | 0 | 1 | 0 | 0 | 1 | 0.00% | C |
| climbing | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;B |
| eating | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;B |
| embracing | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | B;C |
| grooming | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;B |
| manipulating object | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;C |
| moving | 2 | 2 | 0 | 0 | 0 | 2 | 100.00% | A;B |
| nursing | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | B;C |
| playing | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;B |
| resting | 2 | 0 | 1 | 1 | 0 | 1 | 0.00% | B;C |
| sleeping | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | B;C |
| solitary object playing | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;C |
| touching | 2 | 0 | 2 | 0 | 0 | 2 | 0.00% | A;C |

Every class has only one or two reviewed cases. **TINY class counts; no class-specific performance claim is supported.** CLASS_RESULTS.csv additionally records directions represented and uncertainty rates. The two moving cases account for all FLAG_CORRECT outcomes, and **Tier C contains no moving candidate**. Thus observed cross-tier yield is confounded by candidate-class mix; this batch cannot isolate a causal effect of stricter retention. Many class pairs share the same decision in their two represented bands, rather than demonstrating a strength gradient within class.

## 6. Semantic observations grounded in the actual comments

These descriptions do not replace decisions, prove model-error mechanisms or create relabelling/co-occurrence rules.

| Pattern | Actual cases and comments | Bounded interpretation |
|---|---|---|
| Sleeping / resting | case_003 (B, missing resting given sleeping) is AMBIGUOUS: reviewer explicitly mentions inconsistent co-labelling. case_010 (C, missing resting given sleeping/being groomed) is FLAG_INCORRECT, with closed eyes/sleeping cited. case_002/006 reject questioning given sleeping. | One explicit policy ambiguity and one explicit absence judgement. Do not turn either into a universal sleeping/resting inheritance or exclusion rule. |
| Social playing / solitary object playing | case_013 (A) and case_023 (C) reject missing solitary-object play when playing is given. Comments refer to playing with another chimp, and playing/touching remaining valid. | These comments support social-vs-object-play distinction in those two cases, not a blanket exclusivity policy. |
| Social contact / touching | case_011 retains given touching; case_018 rejects adding touching, reason `not touching`; case_023 says playing/touching are valid for its separate object-play question. | Different assessed states, not evidence that touching must always be added to or removed from social acts. The comments do not establish a recurring residual-contact cause. |
| Manipulation / eating | case_015 retains given manipulation; case_025 rejects absent manipulation; case_004/012 retain eating. | No reviewed reason explicitly attributes these to the same-act eating/manipulation exclusion. That specific false-alarm mechanism is **not established** by this batch. |
| Carrying / being carried and travel roles | case_001 retains being carried; case_005 retains carrying; case_026 rejects missing climbing and says being carried is correct; case_027 rejects climbing and describes moving/manipulation of a net. | Role/act distinctions are explicitly mentioned in the climbing rejections. This does not prove a target-attribution defect or a general carrier/passenger confusion rate. |
| Missing horizontal travel alongside another act | case_016 and case_030 are the only FLAG_CORRECT outcomes; comments support moving alongside object play/eating respectively. | Human-supported omissions for these two reviewed pairs only; no new labels are written or automatically added to similar samples. |
| Temporal criteria / visibility | No decision is INSUFFICIENT_VISUAL_EVIDENCE and no comment explicitly attributes an outcome to inadequate localisation/context. Transport comments affirm validity but do not enumerate >2 steps. | Do not invent recurring visibility or temporal-evidence failure. No independently established episode count, step count or visual ground truth is inferred from terse comments. |

case_017's reason `playing, not embracing` does not specify which playing subtype is meant; the original decision remains FLAG_INCORRECT for missing embracing. It is not silently converted into a playing-label correction.

## 7. Hidden quality-score relationship

[CASE_OUTCOMES.csv](CASE_OUTCOMES.csv) is the complete case_id/tier/class/direction/score/decision table, sorted by per-class quality ascending (then case ID). All additional provenance is retained there or in REVIEW_JOINED_HIDDEN.csv. These are coordinator-only, not replacements for reviewer-visible files.

| Decision | N | Minimum | Median | Mean | Maximum |
|---|---|---|---|---|---|
| FLAG_CORRECT | 2 | 0.0001226663589477539 | 0.0178183913230896 | 0.0178183913230896 | 0.035514116287231445 |
| FLAG_INCORRECT | 27 | 4.254822272287129e-08 | 0.0037363641895353794 | 0.05522798576578699 | 0.3073263168334961 |
| AMBIGUOUS | 1 | 0.12542831897735596 | 0.12542831897735596 | 0.12542831897735596 | 0.12542831897735596 |
| INSUFFICIENT_VISUAL_EVIDENCE | 0 | undefined | undefined | undefined | undefined |

Both FLAG_CORRECT scores are case_016=0.03551411629 and case_030=0.0001226663589. The single lowest score is case_021 (grooming, approximately 4.25e-8), yet its flag is FLAG_INCORRECT. Rejections occur at very low scores as well as higher scores. The mean and median comparisons do not tell the same simple story: the two positives' mean is below the rejection mean, while their median is above the rejection median. With only two positives and mixed classes/directions, there is no convincing consistent cross-case lower-score/higher-confirmation gradient demonstrated here. No correlation, significance claim, optimized cutoff, new threshold or calibration fit is reported. Score differences can reflect class/polarity/model reliability, not only annotation quality.

## 8. Interpretation and limitations

**NON_MONOTONIC / EXPLORATORY.** The stricter bands are not reliably ordering human-confirmed issues in this small sample. A/B yield is low and almost equal; C yielded none. That leaves open whether larger, class-balanced independent validation could establish review-ranking value. It does not validate a particular frac_noise setting for automatic correction.

This experiment does **not** estimate ChimpACT's dataset-wide annotation error rate, biological truth for every behaviour, Cleanlab's global accuracy, classifier accuracy, probability calibration, or a validated automatic label-correction threshold. It evaluates only whether stronger flagged sample-class pairs appear more useful for prioritising human review than weaker flagged pairs in this selected cohort.

Limitations: ten cases/band, 29 binary decisions total, only two confirmed flags (both moving), one reviewer, single-/two-case class cells, differing class mix, dependence within 19 recording sessions, nonrandom purposive sampling, incomplete retrospective verification of blinding, sparse native-box temporal coverage, and brief comments. Repeated parent recordings do not establish independent biological episodes. No hypothesis tests or precision confidence claims are needed for this tiny comparison. Uncertainty is not counted as a Cleanlab failure; only one policy-ambiguous case occurred, so there is no evidence that **many** ambiguous/insufficient decisions dominate this particular batch.

## 9. Conclusion and recommended next stage

Do **not** use this result to automatically correct annotations, operationalise a score/retention cutoff, or claim Cleanlab is a reliable cleaner. Preserve the current artifacts. Treat the two moving nominations and all other outcomes as bounded human evidence; investigate class/semantic/model-reliability composition before relying on score strength operationally. Any later methodological validation should be class/direction-aware, independently adjudicated and session-aware, with a protocol approved before inspecting outcomes. That is a recommendation only, not a new review/training request performed now.

After the project owner reviews this report, the separately authorised development stage may consume **FINAL_MAPPING_V1 -> harmonised positive targets -> known-label/availability masks -> combined training index -> integrity validation**. It must preserve source annotations, distinguish UNKNOWN from NEGATIVE, keep conditional/excluded mappings separate, and must not silently incorporate these Cleanlab suggestions as corrected labels. **No harmonisation, target generation, masks, combined index or training is started here.**
