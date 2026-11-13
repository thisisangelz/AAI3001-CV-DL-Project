# Ranked detector experiments and parallel team plan

11 November 2026. This is a proposed research plan, not a set of launched jobs or newly implemented training adapters. Global ranks order **expected decision value for this project**, combining the saved evidence, plausibility, isolation, effort and cost. They are judgments, not predictions of AP gain. Numerical candidate settings are deliberately modest starting points, not known optimal hyperparameters.

All **134 register decisions** are reconciled at the end. They form **41 experiment families**, **10 supporting workstreams**, and common protocol/correctness rules. Closely related settings belong to a family; this avoids pretending that every constant is an independent model-improvement experiment. Within a family, change one factor per run. A higher-ranked item that needs an adapter can be prepared while another machine runs a lower-ranked ready option.

## Why this order fits the saved evidence

The baseline matched fit diagnostic reports ChimpACT AP50–95 **89.28% on sampled training images versus 68.10% on matched validation images** (21.17 points), and PanAf **75.35% versus 68.82%** (6.54 points). This motivates generalization work, especially on ChimpACT. Matching is coarse and ChimpACT has only three validation components; domain shift, supervision and residual composition also contribute. These gaps do not by themselves establish the cause or guarantee that stronger regularization will help. Evidence: [fixed-cohort metrics](../../notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/fit_gap/0bc45b1a73015ece/metrics.csv) and [gap table](../../notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/fit_gap/0bc45b1a73015ece/gaps.csv).

The current crop treatment improves whole-validation equal-source AP by **0.28 percentage points**, with PanAf improvement and ChimpACT regression. At confidence/IoU 0.5, baseline ChimpACT small-and-overlap recall is only **33.48%**, and the crop result falls to **30.04%**. PanAf gains are more favorable, but one recording component supplies about **89% of its net additional IoU-0.5 matches**. The crop-eligible frame cohort also has essentially flat/slightly lower source-mean AP. This supports testing more specific targeting and broader recording robustness before simply increasing crop frequency. Evidence: [final validation analysis](../../notebooks/work/augmentation_comparison/full_validation_analysis/analysis.md) and [crop-eligible analysis](../../notebooks/work/augmentation_comparison/crop_eligible_analysis/analysis.md).

Ranks 1,2,4,6,9,10,12,16,19,22,33 **target generalization/overfitting**. Ranks 3,5,7,14,15,23,24,27,31,41 chiefly target **small-animal/detail limitations**. Ranks 8,13,18,28,36,37,40 chiefly target **overlap/localization or video continuity**. These sets have secondary effects on each other; the word “target” is intentional. Decreasing the fit gap by making training fit worse without improving validation is not a successful overfitting intervention.

## First parallel batch: four runner slots

Assume four independent training machines; substitute actual people for Runner A–D. With fewer machines, schedule the available candidates in global priority order. With more, prepare the crop controls or repeat a baseline/seed rather than immediately launching speculative architecture sweeps.

| Runner | Assigned candidate | Global rank | Exact first change | Dependency |
|---|---|---|---|---|
| A | `prio01_recording_balance_s42` | 1 | `balance='source_recording'` instead of `'source'` | Existing option; verify consumed-ID ledger |
| B | `prio04_wd5e4_s42` | 4 | `weight_decay=0.0005` instead of `0.0001` | Recipe override; preserve exclusions |
| C | `prio03_res640_s42` | 3 | Resolution 640 instead of 512 | Probe memory with the same effective batch; use the generic starting weights |
| D | `prio02_photometric_s42` | 2 | Mild brightness/contrast, p=0.3, about +/-15%; all native geometry/flip retained | Requires a shared pixel-path-preserving augmentation adapter and smoke check |

If D's adapter is not ready, the useful ready-option substitute is **rank 5**, `scale_jitter=False`, with its decoding-policy consequence recorded. Do not pretend a custom `aug_config` dictionary automatically changes only colour: in pinned RF-DETR it can route augmentation through another backend. A wrapper around the existing native pipeline, or a matched same-backend control, is needed for that narrower claim. Official [augmentation documentation](https://rfdetr.roboflow.com/latest/learn/train/augmentations/) describes the default/custom distinction; verify against the pinned local implementation.

These four jobs each start from the **original generic RF-DETR Small initialization**. They do not continue the trained epoch-12 baseline or combine each other's changes. The existing crop run is supporting evidence, not their starting checkpoint. The notebook is not yet a portable multi-machine experiment runner; freeze/photometric/crop-control and structural variants still need implementation, and hardcoded paths/version guards need a supported per-machine setup.

Alongside GPU jobs, one person can do Q2 annotation review, Q3 preprocessing parity on a small fixed image set, Q4 crop-control preparation, and results aggregation. Those tasks do not require another full training run. Review can identify later data experiments while the current frozen-data comparisons continue.

## Shared experiment contract

1. **One common control.** Name the original recipe B0. Every candidate is one declared change relative to B0, except crop-family comparisons that explicitly use their own matched control Bcrop. Use the same released initialization hash and retain all source/frame/split identities. Record the complete resolved config, helper hashes and environment.
2. **A common maximum budget and selection rule.** For the initial B0 comparisons, retain 15,264 draws/epoch, effective batch 16, at most 30 epochs (28,620 optimizer updates), the existing early-stopping rules and source-macro EMA checkpoint selection. Actual stopping lengths can differ and must be reported. Rank 11 changes only the LR drop. For stronger causal claims about convergence, a subsequent comparison at a fixed update budget can distinguish the effect of early stopping. Do not call equal epochs comparable if draw counts change.
3. **Separate learning from memory accommodations.** Keep physical batch 4/accumulation 4 if feasible. If a runner must use 2/8, document the difference; effective batch remains 16 but execution/randomness is not guaranteed identical. If precision must change, reproduce its control under the same precision rather than silently comparing against the old automatic-precision run.
4. **No cross-machine false precision.** Different GPUs, precision modes and framework builds can introduce numerical and timing differences. A fixed seed is not a guarantee of identical training. Ideally run baseline and candidate on the same runner/hardware; at minimum establish a baseline reproduction on any materially different setup. Record that additional control cost. Bring selected checkpoints to a common evaluation machine/adapter when possible; central scoring reduces inference variability but cannot remove training-hardware differences.
5. **Keep changes isolated.** Use separate code copies/branches and run directories; never have friends write into the same checkpoint/cache directory. Share a verified portable dataset/export and setup instructions rather than editing the old frozen manifest's absolute paths. A supported path relocation must retain pixel/annotation identity. New code gets a new experiment identity; do not disable provenance guards to make it resume.
6. **Treat test as reserved.** Train and select on the same v3 training/validation split. Score all candidates on the common full validation protocol, report every completed assigned candidate, and choose the final method before assessing reserved test footage.

The [RF-DETR parameter reference](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/) documents the optimizer, encoder LR and effective-batch controls, but local 1.11.2 configs govern this project's defaults. Current website defaults should not silently replace them.

## One results sheet for all friends

| Evidence to return | Purpose |
|---|---|
| Run ID, baseline/control ID, seed, exact one-factor change, code/config/data/initial-weight hashes | Make the comparison attributable and reproducible |
| GPU, precision, batch/accumulation, dependencies, completed epochs/updates, selected epoch | Expose hardware/budget differences |
| Selected EMA checkpoint and full recovery checkpoint, history and sampling/crop ledgers | Permit verification and consistent later scoring |
| Full-validation source-mean AP50–95; each source AP50–95/AP75 | Primary model-selection evidence and source protection |
| Per-source small, overlap and small+overlap recall at confidence 0.5 / IoU 0.5 and 0.75, with GT counts | Test the claimed hard-case benefit |
| Precision/recall, FP/FN and reviewed-empty false alarms; per-component changes | Distinguish recall, calibration, localization and concentrated gains |
| The same fixed-cohort augmentation-free train/validation metrics | Assess generalization without comparing differently augmented losses |
| Active train/validation time, peak VRAM and paired inference timing when claimed | Report cost and avoid conflating laptop sessions with intrinsic model speed |

**Freeze hard-case cohort membership before comparing resolutions.** Define the policy-small subset using box short side at a fixed reference 512 resolution for every candidate (or a separately declared original-pixel rule). Otherwise the 640 model could be evaluated on a different set of animals. Keep COCO-small separately defined by original-pixel area. Match predictions against all GT before slicing; overlap remains a geometric proxy until visibility is reviewed.

Keep the primary checkpoint rule unchanged. Before launching, agree on a practical source/difficult-case regression tolerance; no tolerance was specified by the user, so this plan does not invent one as an acceptance rule. A candidate with a higher overall AP but a material protected-source regression is a trade-off to review, not an automatic winner. An overlap method should improve overlap recall/localization; a threshold change alone cannot repair box geometry.

## Second batch and deciding what to keep

- Repeat the best one or two baseline/candidate pairs with seeds **43 and 44**, in addition to the seed-42 screen. Include all seed results. With only three ChimpACT validation components, recording bootstrap intervals require cautious interpretation.
- Once Bcrop is implemented, run **rank 7 small-only**, **rank 8 overlap-only**, and their **matched native/no-targeted-crop control** concurrently, each from the generic initialization. Keep cropping probability, RNG, decoding convention and other settings controlled. Treat full-detail decode as part of the declared treatment unless adding its own control.
- Choose the next regularization or schedule experiment from ranks 6,9–12,16 using the first batch's per-source fit/error evidence. If both train and validation performance worsen, investigate underfitting rather than automatically adding more regularization.
- Combine independently useful changes only after single-change comparisons. A later 2x2 baseline/A/B/A+B study can test whether benefits combine; naming a combined run a single-factor experiment would hide interactions.
- If the contribution claim is specifically “merging PanAf helps,” schedule Q6 matched source-only training controls before the report. Improving a training recipe and proving the benefit of the data merge are separate questions.

Reproduce the tables and the full decision-ID map with `build_experiment_plan.py`. This script reads the register and writes documentation/JSON only; it never trains or starts remote resources.
