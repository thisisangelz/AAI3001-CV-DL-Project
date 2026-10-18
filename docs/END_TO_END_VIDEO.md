# End-to-end raw-video chimp inference

The end-to-end baseline turns a raw video into anonymous chimp tracks, action
predictions, object/social interaction tables, and an annotated MP4.

```text
raw video
  -> Keypoint R-CNN (chimp boxes + 16 ChimpACT joints)
  -> IoU tracking (anonymous chimp IDs)
  -> GroundingDINO (sacks, ropes, feeders, toys, nets)
  -> pose + object fusion classifier (23 actions)
  -> CSV/JSON statistics + annotated video
```

## Requirements

Use standard CPython 3.12. The full video stack uses the repository's pinned
PyTorch 2.5.1/TorchVision 0.20.1 pair and is separate from the lightweight
Python 3.13 fusion-only environment.

Create and activate an environment on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-e2e.txt
```

Use the PyTorch CPU index instead of `cu118` if the machine has no compatible
NVIDIA GPU. Pose training is technically possible on CPU but impractically
slow; use a CUDA GPU or Colab.

Before training, both dataset folders should normally contain 163 files:

```powershell
(Get-ChildItem data/ChimpACT_release_v1/labels -Filter *.json).Count
(Get-ChildItem data/ChimpACT_release_v1/videos_full -Filter *.mp4).Count
```

The trainer reports and skips missing videos instead of failing silently.

## 1. Train the chimp pose detector

Run a one-epoch smoke test first:

```powershell
python -m notebooks.exploration.train_chimpact_pose --labels-dir data/ChimpACT_release_v1/labels --videos-dir data/ChimpACT_release_v1/videos_full --output data/chimpact_pose_smoke.pth --epochs 1 --batch-size 2 --freeze-backbone --max-samples 200
```

Then run the baseline training job:

```powershell
python -m notebooks.exploration.train_chimpact_pose --labels-dir data/ChimpACT_release_v1/labels --videos-dir data/ChimpACT_release_v1/videos_full --output data/chimpact_pose_keypointrcnn.pth --epochs 10 --batch-size 2 --device cuda
```

The trainer has three selectable augmentation profiles:

- `--augmentation-profile none` disables augmentation;
- `--augmentation-profile flip` reproduces the original 50% horizontal-flip baseline;
- `--augmentation-profile robust` adds mild scale/translation jitter,
  brightness/contrast and colour variation, occasional blur/noise, and the
  left/right-aware horizontal flip.

All geometric transforms update the chimp boxes and 16 keypoints together.
For a controlled augmentation experiment, keep the sample count, seed, epochs,
backbone setting and learning rate the same, and change only this profile.

The first run downloads TorchVision's pretrained Keypoint R-CNN weights. The
checkpoint is updated after every epoch, so an interrupted run retains the most
recent completed epoch. `data/chimpact_pose_keypointrcnn.training.json` records
the loss history and missing videos.

To continue a stopped run, pass its checkpoint with `--resume`. The model and
epoch history continue; the optimizer intentionally restarts at the newly
specified learning rate. This also supports staged training, for example a
frozen-backbone head stage followed by a lower-learning-rate unfrozen stage.

### Compare pose checkpoints on validation data

Use labelled ChimpACT validation frames to measure whether augmentation helped.
For a quick comparison, evaluate the same fixed-seed sample of 300 frames:

```powershell
python -m notebooks.exploration.evaluate_pose_detector --labels-dir data/ChimpACT_release_v1/labels --videos-dir data/ChimpACT_release_v1/videos_full --checkpoint baseline=data/chimpact_pose_stage1.pth --checkpoint augmented=data/chimpact_pose_stage1_augmented.pth --output-dir data/pose_evaluation/stage1 --split val --max-samples 300 --device cuda
```

Remove `--max-samples 300` for the full validation split. The command writes:

- `pose_model_comparison.csv`: one aggregate row per model and confidence threshold;
- `pose_frame_errors.csv`: frame-level false positives, false negatives, IoU and PCK;
- `pose_model_comparison.json`: configuration, checkpoint metadata and aggregate results.

Detection matches use box IoU 0.5 by default. Keypoint accuracy is PCK@0.2,
normalised by the longest side of the matched ground-truth chimp box. Model
inference time excludes video decoding. Use the validation results to select a
confidence threshold; keep the test split untouched until the final comparison.

## 2. Run one raw video

The fusion checkpoint from
`python -m notebooks.exploration.fusion_baseline train ...` is also
required. Then run:

```powershell
python -m notebooks.exploration.predict_raw_video --video path/to/new_video.mp4 --pose-checkpoint data/chimpact_pose_keypointrcnn.pth --fusion-model data/fusion_baseline.joblib --output-dir data/raw_video_results/example
```

On first use, GroundingDINO Tiny is downloaded from Hugging Face. For a fast
pose/tracking-only wiring test, add `--skip-objects`. Useful controls include:

- `--frame-stride 10`: analyse every tenth frame;
- `--object-stride 30`: run the slower object detector every thirtieth frame;
- `--pose-threshold 0.65`: minimum chimp detection score;
- `--device cpu` or `--device cuda`;
- `--no-annotated-video`: skip the second pass that renders the MP4.
- `--max-frames 250`: limit a wiring test to the first 250 video frames.

The output folder contains `annotated.mp4`, `observations.csv`,
`action_statistics.csv`, `object_interaction_statistics.csv`,
`social_interaction_statistics.csv`, and `summary.json`.

## What the output means

- Chimp IDs are track numbers, not animal names. The simple baseline tracker
  may assign a new ID after a chimp leaves and re-enters.
- Durations are estimates based on the inference sampling interval.
- A social partner is the nearest visible chimp; ChimpACT does not annotate
  interaction edges.
- “Interacting” with an object requires both spatial contact and an
  object-interaction action prediction. Proximity alone is reported as “near”.
- Nets are now detected and reported, but the existing fusion checkpoint was
  trained before net features existed. To make nets influence action scores,
  regenerate the training object JSON with the net prompt and retrain the
  fusion model.
- Predicted poses are noisier than the ground-truth poses used to train the
  fusion classifier. Report raw-video results as a baseline and evaluate the
  pose model before treating durations as scientific measurements.
