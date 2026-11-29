# MobileNet promotion-only ranking experiment

> **Scope:** Historical ranking protocol. The friend-reviewed external set later informed development, so its old final-assessment recommendation below must not be read as a claim that it remains an untouched test set.

Use `notebooks/mobilenet_experiment_rankingloss.ipynb` with the existing **cvdl**
kernel. Training and expensive optional phases are off by default. The notebook
is standalone and uses separate helpers/artifacts; earlier runs remain intact.

## Fixed scientific protocol

- Start at chimp epoch 0 from the original COCO weight file and seeded two-class
  head. Reconstructed tensor hash:
  `360172b6a884344624a7aae6f60c0c715cdd7af19962c759944b335d0d606790`.
  The trained epoch-20 control never initialises this model.
- Same frozen 20,326 training / 22,044 validation frames, original 50/50-source
  frame sampler with replacement, 15,264 draws/epoch, seed 42, and original temporal
  admission. No ChimpBehave, external/test frames, new boxes or proposal sampling.
- Native hard classification CE, RoI Smooth L1 regression and both native RPN
  losses remain. Same square RGB 512 resize, flip .5, physical batch 2, effective
  batch 16, FP32, SGD LR .005/momentum .9/weight decay .0001, clip 1, StepLR after
  epoch 15 with factor .1. No EMA, AMP or inference-head change.
- Full original validation **after every epoch**. Strict best equal-source
  AP50:95 chooses weights. Original first-five-epoch patience reset, patience 5,
  min_delta .001 in AP units 0-1, and maximum 30 epochs. No sampled monitor selects
  weights or shortens validation. Native strict best and patience are distinct.

## Additional loss

Only native foreground samples originating in RPN proposals can enter ranking.
The exact sampled indices identify GT-appended proposals; matching coordinates
is not used. GT-appended examples still receive every native loss.

Detached, clipped refined boxes supply IoU with the original assigned GT. Exclude
refined boxes whose best matching animal differs from that assignment. For each
GT select its highest-quality eligible candidate, then the highest-score looser
candidate for that same GT with:

- both refined qualities >= .50;
- better quality >= .75 and quality gap >= .10;
- mutual refined-box IoU greater than the native RoI NMS threshold.

There is at most one pair per GT. The pair penalty is
`relu(.2 + detach(s_loose) - s_tight)`, where `s` is the chimp-minus-background
logit. Quality, geometry and selection are detached. Only the better score receives
the extra direct gradient. This avoids directly demoting a useful looser true
chimp box; native CE still updates both. Shared representations can still change
other outputs, so the objective cannot guarantee unchanged precision/localisation.

Average pairs over eligible GTs in each image, then over all batch images,
including pair-free images as zero. This prevents many candidates/crowded images
from multiplying the auxiliary weight. No GT crossing, synthetic jittering,
resampling, extra RoI feature pass or IoU histogram is introduced.

Default maximum weight .02 is zero for epochs 1-2, .01 at epoch 3 and .02 from
epoch 4. This loss warmup/ramp leaves the optimiser/LR schedule unchanged.
Disposable 32-training-frame checks found 27 eligible/violating pairs at original
pretrained initialisation; a temporary trained-control diagnostic found 36
eligible and 18 violating pairs. With .02, median auxiliary/native shared-RoI
gradient ratios were about .052 and .096, respectively. Individual ratios vary
(maximum about .32 in the trained diagnostic), so this is a starting heuristic,
not a per-update gradient bound or evidence of a performance gain. The trained
probe is not used for the experiment's initial state.

The method is an adaptation of established localisation-quality ranking ideas,
such as [Rank & Sort](https://openaccess.thecvf.com/content/ICCV2021/html/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.html),
not that paper's complete algorithm or a claim of research novelty.

## Lean execution and recovery

The loop accumulates scalar losses and essential pair counts on GPU. It logs
periodically, checks finite gradients at effective updates and saves recovery
every 100 updates by default. Cached JPEG hashes are rechecked after file-stamp
changes. Training loaders persist across epochs; each validation loader serves
all resumable prediction shards in its call.

Workers and validation batch are selected from a disposable, environment/code-
pinned benchmark. Physical train batch and FP32 stay fixed. Validation warmup and
startup are recorded separately from steady throughput. A short benchmark is a
local estimate, not a guaranteed full-epoch duration. Only parity-verified
profiles are eligible. Use portable settings and rerun the benchmark after moving
to a new environment; never change the runtime of an existing run silently.

The measured local profile selected workers **2**, validation batch **4**.
True batch-8 validation did not pass prediction parity on the 64-frame check,
so it was not adopted. The earlier two-frame smoke comparison could not establish
parity for actual batches of eight. Batch 4 preserves the original validation
batch; the two-worker profile passed ordered-data/output checks. Raw timings,
hardware, warmup, parity results and failures are retained in `runtime_benchmarks`.

`last.pt` stores model/BN, SGD, scheduler, RNG, exact draw cursor, GPU loss sums
converted at commits, history and pending-validation state. No partial accumulated
gradient is committed. If interrupted, uncommitted microbatches replay. A completed
training epoch is saved before validation; cached shards resume without repeating
its updates. `STOP`, session limits and shard limits are recovery controls.

## Run sequence

1. Sections 1-4: check initial-state hash, counts, runtime and loss schedule.
2. Set `RUN_PREFLIGHT=True`, rerun settings and section 5. This checks positive/
   empty forwards, zero-weight native loss/gradient equivalence, sampler parity,
   natural pair coverage and promotion-only routing. It performs no optimizer
   update. Native-vs-native CUDA repeats show small gradient roundoff; tolerances
   and relative L2 difference are explicitly recorded.
3. Set `RUN_PREFLIGHT=False`, `RUN_TRAINING=True`, retain target 30; run section 6.
   A shorter session remains unfinished until the original policy stops it.
4. Section 7: inspect AP50:95, separate native/total loss, pair activity and time.
   Persistently zero eligible pairs mean the term was inactive, not a negative
   result for an active ranking objective.
5. After completion enable section 8's comparison. Both models use native hard
   NMS. Historical epoch-20 full-val predictions are reused; no control retrains.
   This is a single-seed historical-control comparison, not exact current-code
   paired training or a significance test.
6. Gap check, cached viewer and native-weight export are optional post-training
   phases. Detailed pipeline/per-video/latency work is deferred. Keep the friend-
   labelled external set for the final frozen-model assessment.

Success means higher validation AP50:95 with acceptable per-source/AP50/recall
and false-positive trade-offs. A smaller gap due only to worse training accuracy,
or a smaller total loss with a changed definition, is insufficient.

Outputs: `notebooks/work/mobilenet_experiment_rankingloss_artifacts/<experiment>/`.
Initialization/preflight/runtime checks are not experiment performance results.
Real tiny recovery checks live under `_verification` and are explicitly marked.

Implementation: `notebooks/video_pipeline/mobilenet_ranking_experiment.py`.
Builder: `tools/build_mobilenet_rankingloss_notebook.py` (refuses to overwrite saved
notebook results). Tests:

```powershell
python -m unittest discover -s tests -p 'test_mobilenet_ranking_experiment.py' -v
```
