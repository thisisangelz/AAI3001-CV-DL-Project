# Detector model comparison

Open `notebooks/detector_model_comparison.ipynb` in the existing **cvdl** kernel.
The notebook compares YOLO26 n/s/m, Faster R-CNN MobileNetV3-Large FPN and
ResNet-50 FPN v2, and RF-DETR Nano/Small. Implementation is isolated in
`notebooks/video_pipeline/detector_benchmark.py`; older trainers remain untouched.

## First use

1. Choose a fresh experiment name and initially select one model (`yolo26s`).
2. Verify the frozen v3 data/JPEGs and inspect original ground-truth previews.
3. Enable the explicit weight download switch for missing released checkpoints.
   Existing released weights are read-only. No cell installs packages.
4. Run the selected model's smoke check before a full run.
5. Enable training. A session budget and total-epoch cap allow short sessions.
6. Enable common evaluation and latency measurements after checkpoints exist.

The current default reuses the `merged640_v3_v1` image store without copying it.
It retains 20,326 train and 22,044 validation images. No true test/holdout frame
enters development. `native_benchmark` retains original ChimpACT/PanAf full-scene
boxes without inventing manual approval. ChimpBehave requires actual reviewed
full-scene coverage. An image-root override can reference an identical moved
JPEG store; checksums still come from the original frozen export ledger.

## What this experiment establishes

This is a controlled PyTorch baseline with library-native models/losses. It is
not an implementation of seven full author training recipes. Shared square
resize, horizontal flip, source-balanced seeded draws, effective batch and
pycocotools evaluation control key variables. No mosaic, multiscale, mixup, crop
augmentation or EMA is applied. Family-specific optimizers and LR choices are
explicit starting recipes. YOLO's progressive dual-head loss schedule is kept.
Family tuning still needs comparable validation budgets before an architectural
superiority claim. Loss magnitudes cannot be compared across families.

RF-DETR uses grouped matching and native image normalization. YOLO26 evaluation
uses one-to-one end-to-end predictions. Faster R-CNN keeps native proposal/NMS
behavior and foreground label 1; output mapping uses chimp class 0 everywhere.
All predictions are returned to original pixel coordinates. Source-macro AP is
the mean of the two independently computed source APs, not pooled AP.

The old v3 RF-DETR results are displayed separately because EMA, augmentations
and optimization differ. They are not silently imported as a matched row. No
old ChimpACT-trained model initializes a new experiment.

## Recovery and persistent outputs

Everything generated belongs below
`notebooks/work/detector_model_comparison_artifacts/<experiment>/`:

- `suite_config.json`, `dataset_pin.json`, `frame_manifest.csv`, `data_counts.csv`:
  frozen settings, source/build identity and selection.
- `models/<key>/run_config.json`: model, initialization, runtime and code hashes.
- `models/<key>/last.pt`: full live model/optimizer/scheduler/scaler/RNG/history.
- `models/<key>/best.pt`: selected live weights and checkpoint identity.
- `history.csv`, `status.json`: completed epochs, source AP, losses, actual LR,
  draw hashes/unique counts, wall time, peak allocated/reserved GPU memory.
- `validation_predictions.json`: complete fingerprinted prediction cache,
  including empty frames and zero detections.
- `validation_metrics.csv`, `confidence_sweep.csv`: common AP and operating points.
- `recall_diagnostics_at_050.csv`: recall for small boxes below 1% original image
  area and frames with at least three annotated chimps, after matching all GT.
- `training_curves.png`: within-model loss, source AP and learning-rate plots.
- `benchmark.json`, `latency_frames.csv`: hardware, precise timing scope,
  warmup, frame list, latency samples, p50/p95, parameters and memory.
- `prediction_preview.png`: GT/prediction overlay examples.
- `comparison.csv`, `comparison.png`, `comparison.svg`: presentation summaries.
- `queue_log.json`: errors or status for models attempted in a queue invocation.

Closing the kernel does not erase these files. Run setup with costly switches
disabled to read saved results; enable training to resume. Interruptions restart
the uncommitted epoch. The checkpoint is committed before sidecars, with recovery
for interruption between writes. A `models/<key>/STOP` file stops before the next
epoch; remove it to resume. Session budgets are checked at epoch boundaries.
OOM or nonfinite loss preserves the previous completed checkpoint. There is no
automatic change to batch, resolution or precision. Use a new experiment for
changed settings/code/packages. Fresh CUDA bit identity is not guaranteed.

Checkpoints/optimizer state across seven models can occupy several GB; image
duplication is avoided. Artifacts are ignored by Git and need a separate backup.
Use only trusted local Torch checkpoints: recovery loads optimizer/RNG objects.
`best.pt` uses this suite's state-dictionary format: reload through
`detector_benchmark.selected_adapter(...)`, as evaluation/benchmarking already do.
It is not a native Ultralytics or RF-DETR `.from_checkpoint()` export.

## Interpreting results

Latency is batch-one eager CPU preprocessing + H2D + forward/postprocessing +
D2H, with CUDA synchronization and warmup. JPEG decode is separate. It excludes
video decoding, tracking and action recognition. Rebenchmark finalists on the
same machine/precision; old timing measurements are not automatically mixed.
The dashboard refuses mixed hardware/precision scatter plots. Wall-time records
include validation, which can be a substantial part of experiment cost.

The FP/frame budget is a validation operating-point requirement; each model's
threshold is selected independently. Missing/unsupported COCO small AP is -1,
not a genuine negative AP. Source-specific and rare/crowded errors matter for
tracking. A final detector/tracker/classifier pipeline check and held-out test
evaluation remain separate, after validation-based selection is frozen.

## Checks

In cvdl, run `python -m unittest discover -s tests -p test_detector_benchmark.py -v`.
CPU tests cover coordinate/empty handling, deterministic sampling, shared metrics,
relocation, identity guards, epoch recovery and checkpoint/sidecar repair. Native
CUDA forward/backward/prediction checks are a separate interface validation;
neither kind measures convergence or new-model accuracy.

Dependencies are the pinned project environment: Torch 2.5.1+cu118, Torchvision
0.20.1+cu118, Ultralytics 8.4.63, RF-DETR 1.11.2, plus existing PyAV/Pillow,
NumPy/Pandas, Matplotlib, tqdm and pycocotools. Changing libraries requires an
explicitly tested adapter/protocol revision, rather than silent compatibility.
