# Canopy · Chimpanzee behaviour dashboard

A local-first video workspace with independent detector and classifier selection, video upload,
frame-aligned boxes/IDs/actions, a clickable
behaviour timeline, per-track statistics, CSV export and saved model runs.
Everything for this UI, including local uploads and generated results, stays here.

## Run locally

From the **project root**, using your project's Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r UI\requirements.txt
.\.venv\Scripts\python.exe -B UI\app.py
```

Open **http://127.0.0.1:8000**. Stop the server with Ctrl+C.
If the port is occupied, add `--port 8001`.
This application uses a Python server; opening index.html directly will not connect
uploads or analysis. No Node/npm build or internet connection is needed at runtime.

## What works now

- Upload or drop a video; preview, seek, adjust speed and enter fullscreen.
- Videos with unsupported browser codecs (including the source demo's FMP4)
  receive a cached, silent H.264 playback copy inside `runtime/preview/`.
  Original resolution/content and frame timing are retained (an odd dimension
  receives at most one padding pixel); decoding verifies the frame count/FPS.
  Inference always receives the original file. No source video is overwritten.
  Creating the first preview can take a moment; repeated playback reuses it.
- Explore the built-in **annotation demo** if the original local ChimpACT sample
  is available. The demo is loaded from the dataset without copying/modifying it.
- Inspect an exact evidence frame, filter by chimp, toggle overlays, inspect
  sample-based statistics, and export the demo's statistics.
- Select a detector and a classifier independently from two separate dropdowns.
  Each offers Baseline, Candidate A and Candidate B placeholders. Identification
  and track-ID display retain the existing behaviour. No skeleton output is required.
- Real inference, progress, saved runs, resuming the UI after page refresh, and
  exports are wired through an adapter. All model placeholders initially show
  **Awaiting model integration** and cannot run until connected.

The annotation demo is **ground truth, not model output**. It only works with its
known source video; uploaded videos never receive fabricated boxes/actions.
The demo uses file-name frame indices × 10, XYWH-to-XYXY conversion, original
`bbox_id_ori` identities, and native action IDs 0..22. Raw ID 0 remains moving.
Sparse boxes are visible only on their exact observed source frames. Use the
previous/next evidence buttons to inspect them. Missing boxes are not evidence
that a chimp is absent. The original dataset is optional for the upload workspace.

## Connect the final models

Only **two files** need model-specific edits:

1. **models.json**: rename/add entries under `detectors` and `classifiers`, supply
   checkpoint paths for each component, set the
   device/tracker settings, and set `enabled` to `true` when ready. Relative paths
   are resolved from `UI`; `../data/example.pth` points into the existing project.
   At least one checkpoint must be configured. Every non-null checkpoint path is
   validated before a model becomes selectable for inference.
   For classifiers, `class_names: null` selects the corrected native ChimpACT order. If your final
   model uses a different merged taxonomy, supply its ordered class-name list
   explicitly; its class indices must then be zero-based within that list.
2. **model_adapter.py**: implement `run_inference(...)`,
   and set `CUSTOM_ADAPTER_IMPLEMENTED = True`. Dispatch detection with
   `profile['detector']['id']` and classification with `profile['classifier']['id']`.
   Each component has its own `weights` and `settings`. Load ML dependencies inside this
   function (or lazily cached loaders), not when starting the interface. Preserve
   the calibrated IoU tracker when integrating the existing baseline.

The adapter receives the original video path, a per-run output directory, a
combined profile containing both selected components and their absolute checkpoint
paths, and a progress callback. Each job and result records the detector and
classifier IDs/names separately; CSV exports also include both names. Connect the
existing detector/tracker/action pipeline here, rather than retraining it.
The older PriVi CLI in `notebooks/predict_privi_raw_video.py` can supply baseline
predictions; convert its output fields into this contract. It is not invoked
automatically, since the selected checkpoints, taxonomy and pipeline are pending.

Minimal adapter result (example structure only):

```python
return {
    "sample_step_seconds": 0.4,  # actual inference sampling period
    "frames": [{
        "frame_index": 0,      # zero-based frame in the ORIGINAL input
        "end_frame": 1,        # exclusive; default is frame_index + 1
        "objects": [{
            "track_id": "anonymous-track-1",  # stable tracker ID, string
            "bbox": [100, 80, 240, 300],      # original-image XYXY pixels
            "score": 0.96,
            "actions": [{"id": 0, "name": "moving", "score": 0.83}]
        }]
    }]
}
```

Return all sampled frames, including an empty `objects` list for a frame with no
detections. IDs and names must match the classifier's explicit `class_names`, or the
default native 23-class ChimpACT taxonomy in `analysis.py`: model index 0 = moving,
22 = displaying. Never silently shift indices. Do not label empty actions as background.
Return full-frame coordinates, reversing any resizing/letterboxing done by the
detector. Never claim supported overlay intervals for frames where the tracked
position is unknown. The optional end_frame permits dense tracked predictions
with explicitly supported validity; the UI does not interpolate boxes.

The server validates observations and computes statistics. Estimated action time
is sample count × sampling interval (clipped at video end); it is not a verified
continuous interaction duration. Actions overlap. Anonymous track counts are not
the number of unique animals. Chimp–object interaction statistics require an
explicit relation model/output; proximity is not automatically treated as contact.

## Files and local data

- `app.py`: FastAPI routes, streaming upload, queued inference and run persistence.
- `analysis.py`: observation validation, class mapping and statistics.
- `static/`: the complete responsive dashboard, with no external fonts/assets.
- `runtime/`: generated automatically; local uploads and per-run results. Ignored
  by `UI/.gitignore`; completed results persist across server restarts. Interrupted
  model jobs are marked interrupted and can be rerun; partial inference itself
  is not checkpoint-resumed. Uploads are retained until you remove them locally.
- `test_dashboard.py`: small, meaningful contract/statistics tests.

Tests: `.\.venv\Scripts\python.exe -B -m unittest discover -s UI -p test_dashboard.py`

## Later cloud deployment

The frontend uses relative `/api/...` URLs and the backend is an ASGI application.
Run `uvicorn app:app --app-dir UI --host 0.0.0.0 --port 8000 --workers 1` in a
GPU-capable service with your model environment. Configurable environment variables:
`CANOPY_DATA_ROOT`, `CANOPY_RUNTIME`, `CANOPY_MAX_UPLOAD_MB` (default 500), `PORT`.
Run one worker because the local inference queue is process-local and serializes
GPU jobs. Before a shared public deployment, add user authentication/authorization,
upload retention, persistent/object storage and a durable worker queue. This
version is configured for trusted local use, not a multi-user public service.
