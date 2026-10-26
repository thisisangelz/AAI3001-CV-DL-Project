# ChimpACT target-attribution / context-leakage diagnostic

## Result and decision

Pipeline checks **PASS**. This is a 40-case targeted perturbation diagnostic, not annotation adjudication or proof of a noise rate. Identity mismatches: 0; baseline reproduction failures: 0. Recommended next action: **INCONCLUSIVE**.

38/40 candidate predictions changed beyond their measured numerical reference in at least one intervention. 3 are directional non-target-leakage **hypotheses**, not confirmed errors. 2 have an INCONCLUSIVE/INSUFFICIENT_BBOX_COVERAGE primary interpretation. Every case has sparse native boxes, so no experiment establishes complete removal of all non-target chimps across the temporal window.

**Magnitude matters:** only two candidate scores dropped by at least 0.10 under tight cropping, and none dropped by 0.10 under safe non-target blur. “38 context-sensitive” counts changes beyond a small numerical reference, NOT 38 large effects or annotation errors. The three leakage nominations are weak directional screens, not substantive confirmation. The overall attribution question remains inconclusive across this pilot.

## 1. Identity and producing-head audit

All 40 selected cases (including case_0013, the known example) passed raw chimp UUID → raw actions/bbox → canonical instance/sample ID → original feature source/index/matrix row → OOF row/fold → review/dashboard target UUID. Checks include the source feature vector itself, not only matching sample-ID strings. Producing head membership excludes each held-out sample AND its entire parent session from supervised fitting. No global or in-sample head was substituted. All per-case checks are in IDENTITY_ALIGNMENT_AUDIT.csv.

Namespaces were checked against action_list.txt: raw ID r = model column r (0..22); action-list ID = r+1. Moving remains raw/model zero. Raw image filename k is an annotation ordinal; source frame = k×10. Raw JSON image_id is a different global image identifier. Multi-label list permutations are compared semantically as sets, while native column order is checked exactly. These distinctions prevented false mismatch reports from treating ordinal frames or label display ordering as identity changes. No pipeline labels or geometry were repaired.

The corrected official-training population/target/index/fold/prediction CSV orders and tensor sample IDs agree over all 44,668 rows. Detailed raw/canonical/source-vector checks were limited to these 40 selected cases, not claimed as a new whole-population visual audit.

## 2. Baseline reproduction

Each of the four existing saved OOF heads is LayerNorm(1024) → Linear(1024,23), loaded frozen/eval. Running its cached feature reproduced the saved OOF row with max absolute error 4.17232513e-07. Freshly decoded baseline features reproduced all 23 OOF columns per case with max absolute probability difference 0.00061377883; minimum feature cosine 0.999999166. No material failures occurred under the predeclared max-probability tolerance 0.005 and cosine ≥ 0.9999. These numerical tolerances are NOT behaviour or Cleanlab thresholds.

Feature-source precision was matched per row: historical/effective FP32 rows were recomputed in FP32; recorded FP16 rows used explicit wrapper FP16 autocast with FP32 feature storage. This is necessary because the full matrix intentionally combines historical FP32 and newer FP16 vectors. Encoder checkpoint/preprocessing/vendor fingerprints were checked against extraction provenance. The historical wrapper's eight-frame positional-encoding construction is retained with actual 16-frame inputs, exactly as before. All state hashes before/after agree; no weights changed. Details: baseline_reproduction.json, runtime.json.

## 3. Cohort and interventions

Exactly 40 unique training samples/classes from the EXISTING eligible HIGH/MEDIUM 75-case package: 18 parent sessions, 38 videos, 40 video/target-UUID pairs. Quotas: {"moving": 12, "climbing": 6, "carrying": 5, "being carried": 5, "grooming": 4, "manipulating object": 4, "embracing": 4}. Known case_0013 forced in before inference. No LOW/unsupported sample was added. Each video contributes at most two cases; same-target nearby frames are excluded. Parent sessions/UUIDs are diversity units, not proof of biological independence. The cohort is deliberately enriched for suspected attribution problems and is not a random dataset error-rate sample. No human review outcomes were read to choose it.

Being-groomed candidate cases were not forced in because that class lacked the required reliable HIGH/MEDIUM candidates in the existing package. Given-positive being-groomed probabilities, where present, are still included. Carrying/moving, climbing/moving, carrier/passenger and grooming/embracing cases are represented through the candidate/given class combinations; inspect their exact rows instead of assuming mutually exclusive labels.

All variants use the same 16 source-frame indices across a 64-source-frame centred/clamped window, fixed anchor target bbox, RGB/INTER_AREA direct resize to 224×224, ImageNet normalisation, frozen PriVi/V-JEPA ViT-L block-23 token mean, and producing FP32 sigmoid head. A = 1.4× crop; B = 1.0× crop; C = baseline 1.4× crop with only same-frame verified OTHER native chimp rectangles strongly Gaussian blurred. No detector, tracker, interpolation or guessed non-target box is used. Baseline is recomputed first for all cases; B/C inference starts only after the complete identity/baseline gates pass.

Before blurring a verified non-target ROI, its mask subtracts the SAME-FRAME verified target rectangle. If the target box is unavailable, that frame is left unchanged rather than risking blurring the target. All target-rectangle pixels and all pixels outside the allowed non-target mask were checked bitwise unchanged. This protects the target but can leave overlapping partners unremoved. Background within a non-target rectangle cannot be separated from the animal using bbox-only annotations; it may blur too. Thus this is a rectangle perturbation, not perfect chimp segmentation/removal. Blur can still cause distribution-shift/edge effects.

Temporal coverage: native annotation slots range 2–2 out of 16 (median 2.0); actual changed slots range 0–2. 29/40 inputs received actual non-target blur; 11 were unchanged controls/failed-exposure opportunities, NOT evidence that all other chimps were removed. Slot totals include boundary repeats; unique source-frame counts are separate. Minimum target-box inclusion under each fixed crop is recorded where a target bbox is verified. Tight-crop effects can reflect loss of moving target body/limbs, partner/environment context or resize/scale changes, not just non-target removal.

## 4. Continuous changes and descriptive sensitivity bands

Signed delta = p_baseline − p_variant. Positive means a drop; negative means an increase. Bands 0.10/0.25/0.50 are descriptive absolute probability-point drops, not relative percentages, learned cutoffs, proof of leakage or proposed cleaning thresholds. All-class per-case values are in PERTURBATION_RESULTS.csv (40×23 = 920 rows), with candidate/given-positive/support flags. Unsupported other-class probabilities are retained but not treated as reliable evidence.

| Intervention | Mean Δ | Median Δ | Q10 | Q90 | Min | Max | Drop ≥.10 | ≥.25 | ≥.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delta_tight | 0.013965 | 0.000890 | -0.042438 | 0.071920 | -0.176009 | 0.410674 | 2 | 2 | 0 |
| delta_other_blur | 0.001700 | 0.000000 | -0.003469 | 0.011277 | -0.044273 | 0.047031 | 0 | 0 | 0 |

Candidate breakdown:

| Candidate | N | Sessions | Median Δtight | Median Δblur | Tight drops .10/.25/.50 | Blur drops .10/.25/.50 |
| --- | --- | --- | --- | --- | --- | --- |
| moving | 12 | 12 | 0.00058 | 0.00003 | 0 / 0 / 0 | 0 / 0 / 0 |
| climbing | 6 | 6 | 0.00059 | 0.00000 | 0 / 0 / 0 | 0 / 0 / 0 |
| carrying | 5 | 5 | 0.03320 | 0.00292 | 1 / 1 / 0 | 0 / 0 / 0 |
| being carried | 5 | 5 | -0.12468 | -0.00008 | 0 / 0 / 0 | 0 / 0 / 0 |
| grooming | 4 | 4 | 0.00780 | 0.00004 | 0 / 0 / 0 | 0 / 0 / 0 |
| manipulating object | 4 | 4 | 0.00239 | -0.00025 | 1 / 1 / 0 | 0 / 0 / 0 |
| embracing | 4 | 4 | 0.00075 | -0.00220 | 0 / 0 / 0 | 0 / 0 / 0 |

ATTRIBUTION_SUMMARY.csv also separates given-positive classes, social/non-social families and moving given-absence/presence. These have different units: a multi-label sample can contribute more than one given-positive pair. Do not sum them as independent samples. Full quantiles, increases and exposure denominators are supplied.

## 5. Are moving candidates disproportionately sensitive?

Within this selected cohort, moving blur drops ≥.10/.25/.50 are **0 / 0 / 0 / 12 cases**, versus **0 / 0 / 0 / 28** for other candidate classes. Moving mean/median signed blur delta = 0.003458/0.000025; other-class mean/median = 0.000946/0.000000. These descriptive, exposure-dependent counts do not establish population-level disproportion or statistical independence. Sparse removal, class mix, selection enrichment, unequal actual blur area and correlated sessions confound that inference. No inference about ground-truth annotation correctness follows from a probability change.

## 6. Social roles and crop context

There are 18 social-role candidate cases. Tight crop changes can legitimately remove a partner or carrier/passenger relationship. 1 receive the narrow diagnostic category TARGET_CROP_LOSES_REQUIRED_CONTEXT: social-role score drops under tight cropping beyond numerical replay noise, without a specific measurable other-blur change. Other social blur sensitivity remains CONTEXT_SENSITIVE, not automatically leakage. Native role labels and >2-step temporal criteria still require actual human context review. A universally tight crop is not justified by this experiment alone.

## 7. Known-example case study

Source: `Azibo_ObsChimp_2016_05_29_d_clip_3000_4000.mp4`; exact existing dashboard **case_0013**, native source frame 350 / 14.000 seconds; target UUID `507d8aef-60e0-4699-a223-a92ea7a4139b`. Stable sample ID: `Azibo_ObsChimp_2016_05_29_d_clip_3000_4000__f000350__chimp507d8aef-60e0-4699-a223-a92ea7a4139b`. Given labels: ["solitary object playing"]. Candidate: moving. Producing OOF fold: 2. Identity audit: PASS.

| Measure | Probability / delta |
|---|---:|
| Saved moving OOF | 0.994551718 |
| Fresh baseline 1.4× | 0.994562685 |
| Tight target 1.0× | 0.997361004 |
| Other-chimps-blurred 1.4× | 0.994562685 |
| Δtight | -0.002798319 |
| Δother blur | 0.000000000 |

At the exact anchor, other native chimp annotations are:

| Other UUID | Raw actions | Native action names (NOT new adjudication) | 1.4× crop intersection pixels |
| --- | --- | --- | --- |
| 4549f942-dac8-449a-ba5a-a9ae9ee717ae | [4] | solitary object playing | 14440.7 |
| b5703002-7b6b-4093-ba97-5937915ac9c2 | [4] | solitary object playing | 0.0 |
| 521ac992-29ce-4998-b977-8aca1bd5ce8c | [5] | eating | 0.0 |

Actual model source-frame slots: [318, 323, 327, 331, 335, 340, 344, 348, 352, 356, 360, 365, 369, 373, 377, 382]. Verified native slots: 2/16; native target slots: 1/16; slots with other verified chimps in crop: 2/16; actually changed slots: 0/16. Altered source-crop pixel fraction: 0.000000%. Other UUIDs seen in the sampled window: ["4549f942-dac8-449a-ba5a-a9ae9ee717ae"]. Interpretation: **INSUFFICIENT_BBOX_COVERAGE**. This must be interpreted together with sparse exposure and overlap protection; do not call the target's given object-play label correct or the non-target's action verified merely from model output or the source label.

Three exact-window comparison videos plus an anchor locator and native-frame contact image are under `review_examples/known_case/`. TARGET boxes are displayed only on actually verified frames. No source video is changed. Inspect these before accepting/rejecting the proposed attribution mechanism.

**Does this example support the hypothesis? Not established.** Its C input is bitwise identical to A, so equal probabilities are a failed-exposure/no-op result, not a negative leakage test. At frame 340 the target has no native bbox, so blurring was skipped to avoid altering it. At frame 360 the part of the other chimp rectangle that intersects the model crop lies entirely inside the protected target rectangle, so no cropped pixels can safely be blurred. Overlapping chimp rectangles cannot be separated with native bboxes alone. Fourteen other model slots have no native annotation. The tight score slightly increases instead of decreasing, but target clipping, scale changes and temporal effects prevent treating that as disproof.

The exact selected TARGET is the **partial foreground chimp at the bottom-left image boundary**, not automatically the more central chimp in the scene. Its 1.4× crop is `[0, 427, 229, 576]`, and tight crop is `[0, 451, 191, 576]` (exclusive upper coordinates). The full anchor locator and frame-360 comparison were inspected to verify this placement. Matching raw UUIDs through the pipeline proves bookkeeping consistency, not that the source identity/behaviour annotation is biologically correct. If the intended example was a different individual, use its exact UUID/frame; the filename alone does not identify one target.

The 16-slot window does **not include anchor frame 350**; its nearest slots are 348 and 352. Labels describe the centre annotation, while token pooling combines the whole temporal window. Temporal/visibility mismatch and fixed-centre cropping are alternative upstream failure modes needing review; no target behaviour was newly adjudicated from these images.

## 8. Can current Cleanlab outputs be used for annotation cleaning?

Identity and producing-head integrity pass for this cohort, but probability agreement with a model is not ground truth. Keep existing Cleanlab artifacts immutable as hypothesis/ranking evidence only. Do NOT apply automatic additions/removals, lower thresholds to reduce the flagged rate, or treat these 40 interventions as validated corrections. Large-scale correction should wait for the blank targeted visual-review fields to be adjudicated and for a target-preserving, adequately covered attribution test where necessary. Existing completed reviews remain untouched.

The 10 cases with largest signed Δother-blur were selected reproducibly for score-blinded comparison media, then presentation order shuffled. VISUAL_REVIEW_SUBSET.csv keeps target_behaviour_candidate_present, another_chimp_performs_candidate and reviewer_notes **blank**. Videos show no probabilities. Coordinator tables/report do contain probabilities and must not be given to blinded initial reviewers.

## 9. Interpretation policy and next action

Primary categories: {"INSUFFICIENT_BBOX_COVERAGE": 2, "CONTEXT_SENSITIVE": 34, "TARGET_CROP_LOSES_REQUIRED_CONTEXT": 1, "NON_TARGET_CONTEXT_LEAKAGE_CANDIDATE": 3}. Context-sensitive means change greater than max(1e-5, 10× that case's measured maximum baseline replay deviation); this is a numerical-reference nomination, NOT an optimal semantic decision threshold. NON_TARGET_CONTEXT_LEAKAGE_CANDIDATE further requires a non-social assessed class, actual safe non-target blur, and downward change under BOTH tight and blur variants beyond that numerical reference. This directional consistency nominates visual review only, including small effects; magnitude must be read from all three separate fixed bands. No category establishes causal leakage or an annotation error. Stable changes with incomplete/no blur coverage are marked INSUFFICIENT_BBOX_COVERAGE rather than falsely exonerating context. INCONCLUSIVE also covers a failed baseline gate (none here).

Recommended next action: **INCONCLUSIVE**. The recommendation is about attribution validity and human follow-up, not Cleanlab threshold selection. See the concluding evidence assessment added after media inspection. No new site/dashboard or classifier is created.

### Concluding evidence assessment

1. **Keep current artifacts, but pause large-scale label correction.** No identity mismatch or material baseline replay failure was found. That rules out these specific bookkeeping/replay defects for the audited cohort, not all possible model errors.
2. The three directional nominations are case_0034 (climbing, Δblur≈0.007017), case_0066 (moving, ≈0.005918), and case_0029 (moving, ≈0.000051). None reaches even the lowest requested 0.10 descriptive band. They are not confirmed or large leakage effects. The largest candidate blur drop is instead grooming case_0001 (≈0.047031), where partner context can legitimately matter; it is not automatically leakage.
3. The known example cannot answer the non-target-removal question because its permitted perturbation changes zero input pixels. More aggressive masking would violate target preservation where rectangles overlap. Do not invent missing target/non-target boxes or silently relax that safeguard.
4. Blindly using 1.0× everywhere is unsupported: carrying case_0024 drops ≈0.329, manipulating-object case_0007 drops ≈0.411, while three passenger/being-carried scores increase by more than 0.10. These are model responses, not judgements that either action is correct.
5. Next, obtain actual answers in VISUAL_REVIEW_SUBSET.csv and identify the intended chimp/time in the known scene. If attribution testing continues, it needs a target-preserving way to cover the unannotated temporal slots and overlapping animals, or an explicitly separate native-frame-only experiment with a matched baseline. That would change the experiment and requires a new protocol. No such boxes, tracking, features or labels were fabricated here. Only after attribution validity is established should a target-input redesign or class-specific context strategy be chosen. Threshold tuning is not supported by these results.

## Runtime, reproducibility and preservation

GPU NVIDIA GeForce RTX 4060; PyTorch 2.5.1+cu118, bundled CUDA runtime 11.8; batch 1. Model loading 3.79 seconds separately; decoding/preprocessing/inference 61.69 seconds for 120 selected variant forwards. Peak allocated/reserved VRAM 1.253/1.297 GiB. No OOM/error, training, Cleanlab run or full feature regeneration occurred. Frozen encoder state was hashed before/after inference. All experimental features/probabilities/media live only in this new directory.

Reproduction stages: `python -B diagnose_attribution.py prepare`; Artifact Tool `author_tables.mjs tables_prepare.json`; `python -B diagnose_attribution.py infer`; `python -B summarize_attribution.py compute`; `python -B summarize_attribution.py media`; Artifact Tool `author_tables.mjs tables_results.json`; `python -B summarize_attribution.py report --recommended <decision>`. Existing commits are not overwritten on infer/CSV rerun. Run using the project venv; CSV authoring uses the documented bundled Node/Artifact Tool dependency. Do not rerun expensive stages merely to read the report. Native context clips and CSV decisions are separate from existing review assets.

Final integrity checks, output hashes, script/environment/selection provenance and validation results are in provenance.json. Protected raw annotations/videos, canonical tables, old feature caches/matrix, OOF heads/probabilities/masks, Cleanlab artifacts, completed human-review files and existing dashboard must remain unchanged. No label correction is generated.
