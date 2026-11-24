# Frozen-MobileNet box-quality experiment

Open `notebooks/detector_box_quality_head.ipynb`, also linked from section 12E of
the original detector comparison. Use the existing `cvdl` environment. Original
datasets, v3 manifests and detector checkpoints remain read-only. The new work is
under `notebooks/work/detector_box_quality_head_artifacts/`.

## Run sequence

1. Run sections 1–3 with all switches False. Section 2 prints the exact source
   checkpoint, dataset, selected pools and new run directory. The default source
   is the completed MobileNet continuation, selected epoch 20.
2. Set `RUN_FEATURE_CACHE=True`, rerun the settings cell, then section 4. This
   extracts train and monitor features once. Defaults use 2,048 train frames per
   source, 128 monitor frames per source, at most 128 training candidates per
   image, and 32-frame shards. Completed shards survive interruptions.
3. Set `RUN_FEATURE_CACHE=False`, `RUN_QUALITY_TRAIN=True`, rerun settings, then
   section 5. Only the 266,241-parameter quality branch trains. The default maximum
   is 20 epochs with patience 4. For a pilot, set `STOP_AFTER_QUALITY_EPOCH=2`;
   change it to None later to continue after those two committed epochs.
4. Set `RUN_QUALITY_TRAIN=False`, `RUN_REVIEW_EVALUATION=True`, rerun settings,
   then section 6. It revisits the same 104 diagnostic frames, with a small new
   feature cache. Compare native NMS, linear Soft-NMS and both quality variants.
5. Set the review switch False and `RUN_FULL_VALIDATION=True` for section 7 when
   ready to evaluate all 22,044 frozen validation frames. Prediction shards are
   resumable. Partial runs never publish complete-validation metrics.
6. Leave earlier phases off and optionally enable `RUN_QUALITY_LATENCY` for
   section 8, then `RUN_EXPORT_BUNDLE` for section 9.

Flip switches by editing/rerunning the settings cell. If cache/head settings,
paths or device change, rerun planning too. Guards reject stale plans. A changed
head recipe gets a separate head run while compatible frozen features are reused.

## What is trained and what is measured

The base is Faster R-CNN MobileNetV3-Large FPN at the original 512-square resize.
It stays in eval mode with every base parameter frozen. RoIAlign pools its FPN
at **refined candidate boxes**; the existing frozen box-head maps those to 1,024
features. Six normalized box coordinates/sizes are appended. A new LayerNorm and
MLP (hidden 256, sigmoid output) predict max IoU with an annotated chimp.

Native eligible candidates supply training examples; training-only stratification
spreads available examples across four IoU ranges. No jittered boxes or new
detector labels are introduced. The cache summary shows the actual IoU histogram,
so scarce quality ranges can be identified rather than assumed balanced.
IoU labels/validation GT never enter the inference feature vector or suppression.

The main method is IoU-guided suppression with confidence clustering: geometry is
chosen by predicted quality, while the selected box receives the largest original
class score among itself and candidates it suppresses. The keep-score variant
uses the selected box's own score, isolating the confidence-clustering effect.
The native IoU threshold, candidate floor and final detection cap are retained.

This is an adaptation of [IoU-Net](https://arxiv.org/abs/1807.11590), not an invention
of IoU prediction or the paper's complete implementation. There is no Precise RoI
Pooling or coordinate optimization. Missing proposals, bad annotations and difficult
background recognition can remain problems. Nearby animals can complicate the
confidence clusters; gains must be demonstrated, not assumed.

Checkpoint selection uses equal-source monitor mAP50:95 of the predeclared main
method. Monitor AP75, IoU MAE and positive-candidate quality/class correlations
are logged. `initial_monitor.json` records an untrained-head control to check
whether learning improves on arbitrary initial reranking. The full validation set remains a development evaluation; test and
unseen external footage are excluded from training and selection.

## Outputs and recovery

- `features/<id>/<pool_id>/`: pinned frame schedule, tensor shards and checksums.
  The worst-case train feature matrix is about 2.2 GB at the default frame/ROI caps;
  monitor/review and metadata add storage. No additional videos are copied.
- `runs/<id>/checkpoints/epoch_XXXX.pt`: immutable, completed head/optimizer/history
  commits. The latest commit records the selected best epoch. A partial epoch
  replays from its preceding commit.
- `history.csv`, `training_curves.png`, `status.json`, provenance and cache
  inventories retain training settings and actual head-only timing.
- `evaluation/`: per-source/case AP tables, confidence sweeps, grid-based matched
  FP operating points and viewer-compatible prediction caches. The budget is the
  native model's actual macro FP/frame at 0.90 on that evaluation pool; it is not
  an externally mandated project budget.
- `latency/`: interleaved same-machine measurements and protocol. This prototype
  keeps the native forward/postprocessing for hooks; measured latency includes
  that overhead, plus the new branch. JPEG decode, tracking and behaviour are excluded.
- `exports/`: immutable combined detector/head weights and metadata. Load with
  `box_quality_evaluation.load_bundle(path, device=...)`; its `predict_rgb` accepts
  an H×W×3 uint8 RGB array and needs neither annotations nor feature caches.

Leave switches False when reopening. Reuse feature caches and completed results.
Seeds, frame schedules and epoch shuffles are fixed. CUDA bitwise equivalence
across different devices/libraries is not promised. Report head training and
frozen-feature extraction costs separately from a fresh detector training run.

Implementation verification uses a deliberately tiny CPU-only run under
`_verification_cpu`; those weights and scores are not the actual experiment or
evidence of generalisation. Full default extraction/training is user-controlled
through the notebook switches.
