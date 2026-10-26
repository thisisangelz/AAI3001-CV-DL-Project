# ChimpACT label co-occurrence report

## Scope and verification

PASS: 44,668 existing official-training samples, 127 videos, 19 parent recording sessions. One sample is one annotated chimp at one annotated centre frame, not an entire clip or every decoded video frame. All labels were independently reconstructed from raw JSON and exactly matched to the existing corrected population/targets. Official train membership was checked against train_action.ava.csv; validation/test videos were excluded.

Raw ID = model class index (0..22). action_list.txt ID = raw ID + 1 (1..23). Moving (raw 0) survives in 2,640 samples; only 2 raw samples are empty. No model probabilities, Cleanlab flags, ranking or human decisions were used as label evidence. SHA-256 checks confirmed 720 protected files unchanged during this run. Protected Cleanlab/review artifacts were hashed only, not interpreted. Source videos were never opened or written.

## Counting conventions

For ordered pair (A, B): both = number containing A and B on the same chimp/centre frame. Only first = A without B; other labels may still be present. Conditional percentage = 100 × both / all A. Session counts strip the anchored _clip_<start>_<end> suffix and deduplicate parent recordings, not video clips. Both/first session counts below give co-occurrence support and denominator support separately. Parent recordings are the grouping units requested; they are not proof of independent animals or behavioural episodes. Repeated adjacent annotations are correlated, and sample-weighted percentages are not population probabilities. No confidence intervals assuming independent frames are reported.

## Requested pairs

| First action | Second action | Both | First without second | Second given first | Sessions: both / first |
|---|---|---:|---:|---:|---:|
| embracing | touching | 100 | 3,922 | 2.4863% | 1 / 12 |
| playing | touching | 54 | 2,982 | 1.7787% | 3 / 9 |
| grooming | touching | 300 | 2,249 | 11.7693% | 1 / 8 |
| being groomed | touching | 17 | 2,223 | 0.7589% | 1 / 8 |
| nursing | touching | 200 | 496 | 28.7356% | 1 / 5 |
| eating | manipulating object | 0 | 2,515 | 0.0000% | 0 / 10 |
| sleeping | resting | 1 | 4,615 | 0.0217% | 1 / 8 |
| playing | moving | 11 | 3,025 | 0.3623% | 3 / 9 |
| carrying | moving | 112 | 158 | 41.4815% | 5 / 5 |
| climbing | moving | 0 | 771 | 0.0000% | 0 / 10 |

CSV tables also include the reverse conditional percentage, second-only/neither counts, first/second totals, first-only session counts and either-action session counts. pair_by_parent_session.csv retains all 19 sessions for every requested pair, including zero-support cells.

## Official ethogram: relevant definitions

Source: [ChimpACT, Appendix A.1, Table A1](https://arxiv.org/html/2310.16447v1#A1.T1); concise paraphrases below, not new label rules.

| Action | Definition summary |
|---|---|
| moving | Horizontal travel. |
| climbing | Vertical travel. |
| resting | Staying stationary. |
| sleeping | Resting with closed eyes. |
| embracing | Arm-based hugging, distinct from carrying. |
| playing | Friendly physical social play. |
| grooming | Cleaning another chimp's body surface. |
| being groomed | Receiving that cleaning. |
| nursing | Female breastfeeding an infant or juvenile. |
| touching | Residual social body contact outside the other listed social categories. |
| eating | Consuming or processing food. |
| manipulating object | Handling inanimate objects, excluding eating. |
| carrying | Transporting another chimp for over two steps. |

### Explicit definitions versus statistical associations

The ethogram explicitly excludes eating from manipulating object and makes touching a residual social category. Embracing is distinguished from carrying. These are definitions of a coded interaction, not proof that separate concurrent interactions/partners are impossible. It specifies neither automatic sleeping→resting label inheritance nor climbing→moving inheritance. Section 3.3 explicitly supports multi-label annotation and illustrates carrying with moving. ([Official paper](https://arxiv.org/html/2310.16447v1#S3.SS3))

## Observed conventions and limits

Touching occurs with all five requested social labels, but embracing/touching, grooming/touching, being-groomed/touching and nursing/touching are each confined to one parent session. Their sample totals can therefore be dominated by correlated runs, not repeated evidence across sessions. The observed co-labels do not justify either globally forbidding these pairs or routinely adding touching. Sleeping/resting is almost never jointly coded (1 of 4,616 sleeping samples), despite conceptual overlap. Carrying/moving has broader joint support (112 samples across all five carrying-positive sessions).

- embracing + touching: 2.4863% of first-action samples also contain the second label, supported by 1 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- playing + touching: 1.7787% of first-action samples also contain the second label, supported by 3 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- grooming + touching: 11.7693% of first-action samples also contain the second label, supported by 1 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- being groomed + touching: 0.7589% of first-action samples also contain the second label, supported by 1 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- nursing + touching: 28.7356% of first-action samples also contain the second label, supported by 1 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- eating + manipulating object: no co-annotation observed across 2,515 first-action samples from 10 sessions. This does not establish biological impossibility, universal exclusion, or a missing annotation.
- sleeping + resting: 0.0217% of first-action samples also contain the second label, supported by 1 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- playing + moving: 0.3623% of first-action samples also contain the second label, supported by 3 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- carrying + moving: 41.4815% of first-action samples also contain the second label, supported by 5 parent recording(s). This establishes observed joint coding, not a mandatory annotation rule.
- climbing + moving: no co-annotation observed across 771 first-action samples from 10 sessions. This does not establish biological impossibility, universal exclusion, or a missing annotation.

Conceptual overlap or physical contact alone does not require an additional label. In particular, a residual touching definition should not be replaced by a generic contact detector, and social playing must not be conflated with solitary object playing. Non-co-annotation can reflect coding granularity, source coverage, visibility, ambiguity or actual behaviour. This analysis cannot distinguish these causes by counts alone. Even a definition-level tension is a review question, not an automatic correction. Do not infer absent labels, train constraints or revise Cleanlab/human-review outcomes from these associations.

## Complete matrices and reproducibility

Supporting files are in label_cooccurrence_v1/:

- cooccurrence_counts_23x23.csv: complete symmetric count matrix, diagonal = class prevalence.
- conditional_percent_23x23.csv: row A, column B = P(B annotated | A annotated) × 100. Zero-denominator rows are blank, never fabricated zero percentages.
- cooccurrence_sessions_23x23.csv: distinct parent recordings supporting each matrix cell.
- all_pairs_long.csv: all 529 ordered cells with counts, conditionals and session support.
- pair_summary.csv and pair_by_parent_session.csv: the 10 requested ordered pairs and session breakdowns.
- class_prevalence.csv and label_cardinality.csv: denominators and empty/multi-label counts.
- provenance.json: source hashes, mapping contract, source URL and analysis script hash.

Classes with no training positives have zero count rows/columns and undefined conditional rows. These zeros do not demonstrate exclusion with any other behaviour. The script uses only Python's standard library, exclusive-create outputs and a no-overwrite guard. For an independent re-analysis, direct copies of this script to a separate output location must preserve its project path assumptions; do not overwrite these results or original artifacts.
