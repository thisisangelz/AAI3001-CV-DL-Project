# MobileNet recording-balanced training

> **Scope:** Historical experiment/recovery guide. The fixed-epoch-12 comparison and postmortem were completed; the resume instructions describe that workflow, not a requirement to start new training.

Open `notebooks/mobilenet_experiment_sampling.ipynb` in **cvdl**. It tests whether
redistributing exposure to existing recording components improves held-out
ChimpACT/PanAf detection. Setup never starts experiment training automatically.

## Matched intervention

- `source_frame`: original 50/50 source-balanced uniform frame draws.
- `source_component`: same source probabilities, then equal component probability,
  then uniform frames. Per-frame weights are `1/(components_in_source * component_frames)`.
- Both draw with replacement from the exact frozen 20,326-image training pool,
  using 15,264 draws/epoch and deterministic seed+epoch generators. No extra
  thinning, data, augmentation or foreground/background balancing is introduced.
- The COCO-pretrained factory and seeded two-class head reconstruct epoch 0 once;
  both arms load the same immutable state. Original native loss, architecture,
  FP32, 512 inputs, flip, batch 2/effective batch 16, SGD/weight decay, clipping
  and StepLR remain unchanged. Empty sampled RoIs use the control's documented
  zero-RoI-loss correction; native RPN background losses remain.

The original selected epoch-20 control is read-only historical context. Its
weights do not initialise this experiment. All model/optimizer updates belong to
this notebook's own artifact directory.

## Pilot and confirmation

`pilot` is the default. Each epoch evaluates a fixed recording-balanced monitor
of 1,024 frames per source; full 22,044-frame validation runs at epochs 3,6,…,30.
Only scheduled full-validation equal-source mAP50:95 selects weights. The monitor
never selects checkpoints or drives early stopping. Start with `TRAIN_TO_EPOCH=6`;
targets are multiples of three and can be extended in the same run. Six early
epochs screen behaviour, not final convergence or proof that an idea cannot work.

`confirmation` creates a separate fresh epoch-0 run. Full validation, strict-best
selection and the original stopping rules run every epoch: 30-epoch maximum,
first five epochs reset patience, patience five, min_delta .001 in AP units 0–1.
Both arms are enabled by default for the strongest matched comparison. Historical
control results are labelled separately, particularly in pilot mode.

The corrected primary metric is **AP50:95**, matching the original checkpoint
selection criterion. AP50:75 remains a secondary report averaging COCO AP over
.50/.55/.60/.65/.70/.75. This reporting correction changes no trained weights or
saved training identity. AP75, per-source results and baseline deltas are also
included; displayed AP is percent and deltas are percentage points.

## Speed and recovery

The trainer uses the native objective without quality/entropy/proposal observers.
Logging transfers one scalar periodically rather than every microbatch. File
hash verification is cached within a process and rechecked after file-stamp
changes. The training loader persists across epochs; each validation call keeps
one loader across shards. Runtime workers/validation batch can be benchmarked on
disposable models without changing FP32 or physical training batch size.

The optional benchmark defaults to workers 0/2 and validation batch 4/8. It does
not silently select a profile. Short timing includes validation loader startup;
apply a reliable profile to both arms via setup before training. Runtime changes
create a distinct fingerprint. The portable default remains workers 0/batch 4.

Every 100 complete optimizer updates, `last.pt` commits weights/BN, optimizer,
scheduler, RNG, exact draw cursor and partial loss/timing state. No partial
gradients are committed. Hard interruption replays uncommitted work. End-of-epoch
training is committed before validation; incomplete validation resumes its shards
without repeating training. Epoch snapshots and strict-best weights are retained.
History/status sidecars are repaired from committed state when resuming.

`SESSION_MINUTES`, a per-arm `STOP` file and optional validation-shard limits bound
sessions without changing the scientific identity. Remove STOP to resume. Use one
active kernel per output folder. An unfinished first arm is completed before the
next arm starts. Phase/runtime/code/data changes create new runs.

## Run and interpret

### Completed postmortem

Notebook section 12 contains the completed analysis, saved annotated images and
a read-only case browser. It reuses all full-val predictions, 467 native pipeline
traces from a declared component-stratified sample plus separate illustrations,
and diagnostic score-ordering/normalization probes. Outputs and verification are
under the existing run's `sampling_postmortem/LATEST.json` directory. The tracer
is `mobilenet_sampling_postmortem.py`; reproducible entry points are
`tools/analyse_mobilenet_sampling_failure.py`,
`tools/probe_mobilenet_sampling_mechanisms.py`, and
`tools/render_mobilenet_sampling_postmortem.py`. Nothing in section 12 retrains
or reruns inference. Training helpers and historical checkpoints remain unchanged.

The main measured ChimpACT regression occurs after final score-based NMS:
geometric recall at IoU .75 is similar before NMS (69.96% original, 70.46%
balanced), but lower afterward (44.33%, 39.55%) on the weighted diagnostic sample.
This is box availability, not AP. GT-IoU ordering largely removes the selection
difference; its use of annotations makes it a nondeployable diagnostic. Some
individual animals also lose localisation before NMS. Exposure redistribution is
measured, but its particular causal contribution is not uniquely established.

### Follow-up using the saved original epoch-12 control

The current notebook resumes only `source_component` to epoch 12. Set
`RUN_TRAINING = True` in section 2, then run sections 1-9 in order. Keep the
experiment name, pilot phase and runtime unchanged. Section 3 should find run
`9aff61c73fec5e73` and its existing six completed epochs. The new `source_frame`
arm remains at six; it is not used as the epoch-12 baseline.

`USE_ORIGINAL_EPOCH12_REFERENCE = True` audits the retained original checkpoint
at `seven_models_512_v1/models/fasterrcnn_mobile/best.pt` (epoch 12; SHA256
`19699015ac84d37ccf57ab61523b44582249b52a3c88633dfd701fa178c72672`). Its history
must equal the prefix of the completed original continuation. Sections 8-9
evaluate **fixed epoch 12 for both models**, rather than selecting their best
checkpoints. The original control needs inference but no optimiser updates.
Full validation and train-gap predictions are cached and checked against the
same data/GT and model hashes. Section 8 also exports a comparison of reevaluated
original mAP50:95 with its historical log (source macro 45.242079%).

The extension lives in `mobilenet_sampling_reference.py`, leaving every trainer
file in the existing run fingerprint unchanged. Reference reports live beneath
`original_epoch12_reference/<identity>/` inside that run; six-epoch reports and
original artifacts are preserved. Historical and current training use the same
seed and recipe, but differ in execution path and GPU (original RTX 3060 versus
current RTX 4060 Laptop). This is a practical historical comparison rather than
an exact current-code control rerun. The existing best-checkpoint viewer stays
off in this fixed-epoch mode.

Negative `delta_gap_vs_original_pp` indicates a smaller gap; positive validation
AP deltas indicate improvement. Interpret both together. The gap intervals are
not confidence intervals for the difference between models. A fixed epoch-12
result does not establish final convergence. To return to the original matched
workflow below, disable the reference flag and explicitly select both arms.

### Original matched-arm workflow

1. Run sections 1–4 and inspect exposure counts, empty/crowded proportions and paths.
2. Enable `RUN_SMOKE_TEST`; optionally run the disposable runtime benchmark.
3. Enable `RUN_TRAINING`; train both pilot arms to epoch 6, resuming as needed.
4. Read learning curves and enable the full-validation comparison report.
5. Extend a matched pilot if justified; confirm a promising result using the
   full-validation policy. Optional gap checks and the cached validation viewer
   are separate post-training phases, not per-epoch overhead.

Generalisation diagnostics use the same 512 frames/source/split for both selected
models. Validation predictions are reused and only training samples need new
inference. Component bootstrap intervals describe mean component mAP50:95, not
pooled AP. ChimpACT validation has only three components. Components with no
annotated chimps stay in pooled/FP statistics but have no component AP.

Success means improved held-out AP with acceptable per-source/recording trade-offs.
A smaller gap caused only by lower training AP is insufficient. Recording weighting
also changes empty/crowded exposure; logs make this explicit. A gain does not
uniquely demonstrate background memorisation or solve all sources of error.

No ChimpBehave, true test/holdout frames, validation-loss probes, expensive pipeline
audits or latency runs enter training. Existing annotation/split/image stores and
historical artifacts remain unchanged.

Artifacts: `notebooks/work/mobilenet_experiment_sampling_artifacts/<experiment>/<phase>/runs/<id>/`.
Implementation: `notebooks/video_pipeline/mobilenet_sampling_experiment.py`.
Builder: `tools/build_mobilenet_sampling_notebook.py`; it refuses to overwrite
saved notebook outputs. Tests:
`python -m unittest discover -s tests -p test_mobilenet_sampling_experiment.py -v`.
