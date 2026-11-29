# ChimpACT pose + object fusion baseline

> **Archive/reference boundary (29 November 2026):** Historical joint pose/object/count/proximity exploration, not the current RGB classifier. Commands below assume the former root `privi` package and are not current application setup. Relocated scripts retain imports needing consolidation; their existence does not prove completed evaluation. [Current project](../README.md) · [Reproduction](REPRODUCIBILITY.md) · [Exploration index](EXPLORATION_INDEX.md).

This baseline joins three signals at each annotated ChimpACT keyframe:

1. **Chimp pose and track:** the 16 keypoints, bounding box, identity and
   short-term displacement from ChimpACT JSON.
2. **Scene objects:** the closest GroundingDINO bedding, rope/hose, feeder and
   toy detection, joined to the keyframe by nearest frame number.
3. **Social context:** the number, distance and overlap of other chimpanzees in
   the same frame.

The resulting feature vector feeds 23 one-vs-rest logistic classifiers, one for
each ChimpACT behaviour. This is intentionally a transparent baseline: it is
fast, exposes which modality helps, and gives the video model a meaningful
comparison point.

## Install

The fusion baseline does not import PyTorch or decode video. For this pipeline
alone, use the lightweight dependencies (Python 3.12 or 3.13):

```powershell
python -m pip install -r requirements-fusion.txt
```

Use `requirements.txt` only when you also need the PriVi video model. That full
environment requires Python 3.12 and its pinned PyTorch/TorchVision pair.

## 1. Validate the statistics layer

Run oracle mode on one video. This uses its annotated behaviours while still
joining the pose, objects, and inferred interaction partners:

```powershell
python -m privi.fusion_baseline stats `
  --labels-dir data/ChimpACT_release_v1/labels `
  --objects notebooks/grounding_dino/video_item_detections.json `
  --video Azibo_ObsChimp_2015_11_25_d_clip_1000_2000 `
  --output-dir data/fusion_stats/oracle_example
```

## 2. Train

```powershell
python -m privi.fusion_baseline train `
  --labels-dir data/ChimpACT_release_v1/labels `
  --objects notebooks/grounding_dino/video_item_detections.json `
  --model-out data/fusion_baseline.joblib
```

Training uses the official ChimpACT train/validation split. The saved
`fusion_baseline.metrics.json` contains macro average precision, micro/macro F1,
and per-action AP on validation. Thresholds are tuned independently per action
on the validation set because the label frequencies differ sharply.

## 3. Produce held-out statistics

```powershell
python -m privi.fusion_baseline stats `
  --labels-dir data/ChimpACT_release_v1/labels `
  --objects notebooks/grounding_dino/video_item_detections.json `
  --model data/fusion_baseline.joblib `
  --split test `
  --output-dir data/fusion_stats/test
```

The output folder contains:

- `observations.csv`: one row per chimp/keyframe, including predicted actions,
  objects, inferred partner and top-three scores;
- `action_statistics.csv`: estimated seconds and visible-time percentage for
  every chimp/action;
- `object_interaction_statistics.csv`: time near or interacting with each
  detected object class;
- `social_interaction_statistics.csv`: directed action/partner time;
- `summary.json`: data provenance, totals and interpretation caveats.

## Interpretation limits

- ChimpACT is multi-label. Percentages for one chimp can sum above 100%.
- Durations are estimates: each labelled keyframe represents 10 frames
  (`0.4 s` at the dataset's default 25 FPS).
- GroundingDINO was sampled every 15 frames, so detections are joined within an
  8-frame nearest-neighbour tolerance.
- The current detector JSON covers 155 of 163 labelled videos. Each
  `summary.json` names uncovered videos; their empty object features mean
  “missing detector log”, not a confirmed absence of objects.
- “Interacting” is deliberately conservative: an object-interaction action and
  pose/bounding-box contact must both be present. Proximity alone is “near”.
- Social partners are inferred as the nearest visible chimp, using geometry
  only so ground-truth behaviour labels cannot leak into model predictions.
  ChimpACT does not directly annotate the interaction edge.
- The JSON pose labels exist only for annotated ChimpACT data. Deployment on
  new videos still requires a chimp detector/tracker and a trained chimp pose
  estimator to create the same input fields.
