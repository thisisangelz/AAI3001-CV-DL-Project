# Canopy application operations

The [project README](../README.md) is the main overview, model-development story,
results and usage guide. This file is only for running and maintaining the app.

## Start and verify

Use Python 3.12, the [local setup](../README.md#6-local-setup-and-usage) and its
required-asset list. From the repository root, in the prepared environment:

```sh
python -B UI/app.py
```

Open **http://127.0.0.1:8000**; use `--port 8001` if necessary. No Node build is
needed. Opening `static/index.html` directly does not start the backend.

**Current verification limit:** the referenced helper
`notebooks/predict_privi_raw_video.py` and required model assets are absent from
this checkout. A fresh install/current full inference has not been verified.
The [reproduction guide](../docs/REPRODUCIBILITY.md) distinguishes contract checks,
historical integration and live cloud access. Do not treat a ready registry entry
as proof of checkpoint compatibility.

## Workflow and saved runs

- Upload a short MP4, select detector/classifier independently, run analysis,
  inspect boxes/timeline and export CSV or JSON. The built-in annotation demo is
  ground truth; uploaded videos use inference.
- Inference receives the original upload. A browser-incompatible codec can trigger
  a cached silent H.264 playback copy; source media are not overwritten.
- Default analysis covers every frame without a cap. `max_samples=30` covers about
  1.2 seconds at 25 fps; use `null` for a full run. Start a new analysis after a
  settings change; existing results retain their original settings.
- Boxes come from detections on each frame, with no invented box during a miss.
  Anonymous track IDs are not verified biological identities. Centred smoothing
  uses future observations; its accuracy/stability trade-off is in the README.
- `UI/runtime/` holds uploads, previews and results. Completed results survive a
  local server restart. Interrupted inference jobs can be rerun, but their partial
  inference is not checkpoint-resumed. This differs from resumable training.

## Configuration and extensions

- `UI/models.json` declares independent detector/classifier entries. Relative
  local asset paths resolve from `UI/`; `CANOPY_MODELS` selects another registry.
  The live lineup in the README is team-confirmed; checked-in registry defaults
  and exact checkpoint identity still need consolidation.
- New model families need an appropriate adapter and compatible weights, class
  order and metadata. The current classifier predicts one of 16 behaviours from
  an individual RGB clip; do not reuse historical 23-class or fusion assumptions.
- Relevant entry points are [model_adapter.py](model_adapter.py),
  [detector_runtime.py](detector_runtime.py) and [v3_classifier.py](v3_classifier.py).
  The original-video coordinate system and detector/classifier IDs must remain
  consistent through overlays and exports.
- Environment overrides include `CANOPY_DATA_ROOT`, `CANOPY_RUNTIME`,
  `CANOPY_MODELS`, `CANOPY_MAX_UPLOAD_MB` (local default 500) and `PORT`. Keep one
  worker: the queue is in-process. The [cloud guide](../deployment/space/README.md)
  covers staging, pinned assets and hosting differences.

## Contract checks

```sh
python -B -m unittest discover -s UI -p test_dashboard.py
```

These checks do not replace a real upload-to-export model run. Record asset hashes,
settings, device and output coverage when validating a new deployment.
