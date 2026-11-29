# MobileNet quality-aware loss experiment

> **Scope:** Historical objective protocol and follow-up audits. AP50:95 is the project primary detector metric; the section-18 AP50:75 report is a distinct historical secondary metric. Actual results and the decision are summarised in the root README.

Run `notebooks/mobilenet_boxquality.ipynb` in the existing **cvdl** environment.
Reusable code: `video_pipeline/mobilenet_boxquality.py` and
`video_pipeline/mobilenet_boxquality_eval.py`. Original datasets, comparison
helpers and the saved control remain read-only.

## Experimental design

The modified model starts at **chimp-training epoch 0** from the control's original
COCO-pretrained weights. It does not load the trained epoch-20 model for training
and does not resume either previous pilot/continuation.

The pretrained SHA256 must match the original control's recorded weight hash.
The original factory and seed reconstruct its initial two-class prediction head.
A complete immutable initial model snapshot and tensor fingerprint are saved.
This reconstructs initialisation from provenance; the original control did not
save an epoch-0 snapshot.

`reference` is the saved comparison MobileNet, selected at epoch 20, and is never
retrained. `quality_ce` trains with soft target `[1-q, q]`: positive proposals use
detached IoU of their clipped refined box with their assigned individual GT;
background proposals use zero. RPN/box losses, architecture and native inference
remain unchanged. Shared features/proposals can adapt indirectly. This is an
objective experiment, not the earlier extra-head experiment or the full GFL model.

## Match the original training and selection recipe

`settings_from_control(SOURCE_DIR)` reads the original recorded recipe:

- 30-epoch maximum; **all 22,044 frozen validation frames after every epoch**.
- SGD LR 0.005, momentum 0.9, weight decay 0.0001, gradient clip 1.
- StepLR factor 0.1 after epoch 15; epochs 16 onward use 0.0005.
- FP32, square 512 preprocessing, physical batch 2, effective batch 16.
- 15,264 source-balanced draws/epoch, original epoch numbering and flips.
- Select strict best full-validation equal-source mean mAP.
- Early stopping: five initial epochs, patience 5, min_delta 0.001 in AP units
  0–1 (0.1 percentage point). Strict best selection and patience resetting are
  separate rules, exactly as in the original implementation.

The control stopped at epoch 25 and selected epoch 20. The new model may finish
or select its best checkpoint at another epoch. `EVALUATION_EPOCH="best"` resolves
that checkpoint after training completes. Numeric epochs allow explicitly
exploratory inspection. Recipe mismatches are rejected. Recovery interval,
monitor size and validation shard size are reporting/recovery controls.

The original loader's CPU RNG consumption is emulated once per fresh epoch.
A private loader generator prevents recovery from shifting the RoI sampling RNG.
Full-val caches are reused for final evaluation. The 256-frame monitor is optional
and does not select checkpoints. The audit retains the same 408 12F frames,
weights and separate stress panels. Test data is excluded.

## Running

1. Reopen the updated notebook and restart its kernel. Run sections 1–4.
   Confirm **TRAINING START EPOCH: 0**, weight checks, data and output location.
2. Enable `RUN_SMOKE_TEST`, then section 5. It compares temporary epoch-0 native
   and objective variants, not the trained epoch-20 control.
3. Enable `RUN_TRAINING`; keep `TRAIN_TO_EPOCH=30`; run section 6. Only
   `quality_ce` trains. Full validation and early stopping run automatically.
4. Inspect section 7. Keep `EVALUATION_EPOCH="best"`; enable
   `RUN_FULL_VALIDATION` after training finishes for the saved-control comparison.
5. Run optional monitor, stage audit, viewer, video report, latency and export.

A session limit or smaller runtime target resumes the same run. A smaller target
is a partial session, not completion of the original stopping policy; return it
to 30. Changing recipe, initialisation, code, data or device creates a different
fingerprint. Use one kernel per output folder.

## Outputs and recovery

New outputs:
`notebooks/work/mobilenet_boxquality_artifacts/quality_loss_epoch0_seed42_v1/runs/<id>/`.
Earlier `matched_loss_seed42_v1` and `quality_loss_full_seed42_v1` artifacts stay
separate. The executed pilot and original helpers are in `pilot_archive/`;
the notebook/helpers before this conversion are in `protocol_archives/`.

- `run_config.json`, `provenance.json`, `inputs/`: frozen protocol and data.
- `initialisation/epoch_0000.pt`: reconstructed pretrained model and seeded head.
- `models/quality_ce/last.pt`: recovery every 100 complete optimizer updates,
  including model/BN, SGD, StepLR, RNG, draw cursor, partial losses, history and
  early-stop state. Partial gradients are never committed.
- `models/quality_ce/epochs/epoch_XXXX.pt`: immutable complete epochs.
- `models/quality_ce/best.pt`, `selected_checkpoint.json`: chosen checkpoint and
  full-val metric. Selection sidecars are repaired from committed history on resume.
- `history.csv`, `status.json`: full-val AP (percent), learning rate, timing,
  progress and stop reason; session/failure JSON records interruptions.
- `predictions/`, `reports/`, `pipeline_audit/`, `latency/`, `exports/`:
  resumable caches, comparisons, diagnostic traces and portable native weights.

A hard interruption replays uncommitted work. Full validation resumes 64-frame
shards. A `STOP` file in the model folder requests an update-boundary stop;
remove it to resume. Early stopping completes the policy rather than acting as a
session stop. Timings exclude powered-off downtime and may omit replayed work.

## Interpretation

Checkpoint selection matches the control's **full-val equal-source mean mAP**.
ChimpACT AP75 remains our targeted diagnostic, alongside source-specific/macro
mAP/AP50, recall at comparable FP/frame, score reversals and suppression pairs.

`delta_vs_control_*` refers to `reference`. `selected_epoch` records each chosen
checkpoint; `epochs_in_this_run` counts training performed here. Reports identify
`matched_pretrained_training`. This remains a single-seed historical-control
comparison: GPU numerical differences and small gains require cautious interpretation.

Soft CE has a target-entropy floor: raw classifier/total loss cannot be compared
directly with hard CE. Inspect AP, hard-CE reference, excess CE and quality bins.
Recalibrate confidence thresholds. FP budgets derive from reference@0.90 rather
than an assumed project requirement; source-specific and shared thresholds are
separate, grid-based validation choices.

The viewer uses frozen GT, marks unsampled frames unavailable, excludes test,
and reuses pause/next-labelled/FP/FN controls without inference. Pre-NMS candidates
contain duplicates. Exports use ordinary Faster R-CNN with `load_export()` and
`predict_rgb()`.

## Cached investigation (section 16)

`video_pipeline/boxquality_investigation.py` reads the existing training history
and saved representative validation traces. It runs no models and no training,
and does not modify either fingerprinted training helper. New results are under
`loss_investigation/epoch_0020/<analysis-id>/`, with a `LATEST.json` pointer.
Section 16 defaults to reopening those small result tables; enable
`RUN_CACHED_LOSS_INVESTIGATION` only to recompute them from saved traces.

The diagnostic aligns refined candidates with their original proposals and
reapplies the training target rule counterfactually. The actual sampled training
RoIs/gradients were not saved. Inference differs in RPN settings and lacks appended
GT proposals; these outputs identify possible assignment conflicts and output-logit
directions, not the historical cause of optimization or parameter-gradient balance.
Candidate-weighted percentages must not be interpreted as percentages of missed
animals. The original background-assignment rule affects both objective variants.

The optional section-16 viewer compares saved pre-NMS overlays for concrete
tight-versus-loose examples. A separate short no-update gradient probe would be
needed to assess classifier/regressor weighting and training-sample contributions.

## Genuine training sampler audit (section 17)

`video_pipeline/training_sampler_audit.py` observes fresh training-mode forwards
at the saved checkpoints using a small, fixed, illustrative TRAIN subset. It
does no backward pass and creates no optimizer. Temporary BatchNorm updates,
module modes and RNG changes are restored even if a forward raises an exception.
It is not a reconstruction of which proposals were sampled during past training.

The observer retains native top-K/NMS and RoI sampler indices. It partitions all
decoded RPN proposals by their earliest rejection gate, then records GT-appended
RoIs, matcher labels, actual selected foreground/background and unsampled quotas.
Optional unobserved-forward parity checks verify identical native losses. Origin
anchor participation in RPN losses is recorded separately from RoI classification.
Only sampled RoIs have actual classifier scores, targets and RoI refinements.

Outputs live in `training_sampler_audit/<audit-id>/` inside this experiment's run:
identity/selected frames, resumable batch markers, complete per-frame JSON traces,
summary/count tables, and square/flipped model-input PNGs. The browser filters
all rejection stages and provides stable box IDs. Documentation exports include
200-dpi PNG, SVG, per-figure metadata and all per-box CSV rows for a chosen trace.
The displayed overlay cap does not remove any rows from saved data.

Defaults probe eight unique frames, two repetitions and two detector checkpoints
(32 frame traces; 16 physical batches). Native-parity checks double the forwards,
but none changes the trained model. `RUN_SAMPLER_AUDIT=False` reopens saved tables;
set it true to create/resume missing batches. `MAX_NEW_SAMPLER_BATCHES` bounds a
session. Run while other training in the same kernel is idle. A multi-GT flag
means rectangle coverage only, not a confirmed bad/merged box.

## Paired ranking investigation and AP50:75 (section 18)

`video_pipeline/boxquality_ranking_audit.py` connects saved training-mode probes,
the historical sampled-quality bins and saved validation-stage traces. It leaves
the training/evaluation helpers and checkpoint selection unchanged. Core report
generation reads saved files only. New full-validation COCO scoring uses saved
predictions, with per-source resume files and no inference.

The requested primary reporting metric is AP averaged over IoU 0.50, 0.55, 0.60,
0.65, 0.70 and 0.75 (COCO 101 recall points, all sizes, maxDets 100). It is not
the average of AP50 and AP75. Both sources and their equal-source macro average
are reported. Standard AP50, AP75 and AP50:95 must reproduce the old report to
within 1e-6 percentage points before the new results are accepted.

For the saved epoch-20 checkpoints, full-validation AP50:75 is:

| Source | Control | Modified quality CE | Delta (pp) |
|---|---:|---:|---:|
| ChimpACT | 55.297 | 55.185 | -0.112 |
| PanAf500 | 75.005 | 75.030 | +0.025 |
| Equal-source macro | 65.151 | 65.108 | -0.043 |

This is essentially unchanged in a single-seed experiment, rather than evidence
that the replacement classification loss improved the requested metric.

A new seeded, equal-source uniform frame sample (32 training frames/source)
produces 128 fresh checkpoint/frame traces. It uses the existing section-17
observer, native parity checks and state restoration. All RoI-pool proposals in
these probes were selected. A hard same-assigned-GT foreground pair, with refined
qualities on opposite sides of 0.75 and both at least 0.50, was available for
35/160 annotated animals in the control and 28/160 in the modified model. These
are sample counts at the selected checkpoints, not historical training totals.

The broad geometry flag requires >=80% coverage of two GT rectangles and best IoU
below 0.75. Among RPN-origin sampled *refined* boxes, 38/39 such control candidates
and 48/50 modified candidates were originally labelled background. Thus large
multi-GT rectangles are not systematically rewarded as foreground in this probe.
Original-proposal overlap, refined-box geometry and GT-appended proposals remain
separate in the tables. Even the stricter flag needs visual review.

Section 18 records one comparison per comparable GT animal: best refined IoU
versus highest classification score, with best-matched-GT IoU >=0.50. Validation
summary rates use only representative frames and their saved component weights;
stress frames remain browsable. Targets on validation are explicitly hypothetical.
Actual training targets, original labels, proposal/refined coordinates, IDs,
score, local `p-q` direction and native NMS ancestry remain traceable. Local logit
directions are not parameter-gradient norms or proof of the historical cause.

The six-panel export follows original proposal, refinement, score, native NMS
survival and a separate display cutoff. It marks the actual suppressor, even
when it is a third candidate. Outputs include PNG/SVG, CSV breadcrumbs, source
function locations/snippets, and full pair JSON under this run's
`ranking_investigation/<id>/`. Source checksums prevent silently rendering changed
traces or images. Training/inference modes differ, so their reversal rates alone
cannot establish overfitting or a population generalisation gap.

Run sections 1–4 and then 18 after reopening. Leave `RUN_BROAD_TRAIN_PROBE`,
`REBUILD_RANKING_ANALYSIS` and `RECOMPUTE_AP50_75` false to read the generated results.
Enable the first to create/resume a uniform-frame forward probe, the second to
rebuild tables from saved traces, and the third to score saved full-val outputs.
`ranking_investigation/TRAIN_PROBE.json` pins section 18's broader sample separately
from section 17's illustrative default. Changing `PAIR_ID`, `PAIR_KIND`,
`PAIR_METHOD` or `PAIR_DISPLAY_CONFIDENCE` selects static exports without inference.

The supported next hypothesis is original hard classification CE plus a balanced,
same-chimp auxiliary quality-ranking term, evaluated in a matched short pilot
before full training. Keep RPN, regression, backbone, resolution, data, inference
and checkpoint-selection policy fixed. This is an experiment to test, not a
guaranteed AP gain or a claim that the general ranking principle is novel.
