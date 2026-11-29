# Canopy · Chimpanzee behaviour dashboard

> **Verification boundary, 29 November 2026:** local/cloud registries differ. The local adapter imports `notebooks/predict_privi_raw_video.py`, absent here; detector/final-head assets must be supplied. The setup below is not a newly verified clean install/full inference. [Verification guide](../docs/REPRODUCIBILITY.md). The historical 24 November smoke run used an earlier baseline/cadence.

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

For a fresh RTX 4060 environment, install the CUDA build before the other
requirements (the existing project environment already has these versions):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

Open **http://127.0.0.1:8000**. Stop the server with Ctrl+C.
If the port is occupied, add `--port 8001`.
This application uses a Python server; opening index.html directly will not connect
uploads or analysis. No Node/npm build is needed. First use may download pretrained configs/weights; offline use requires cached assets.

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
  Local configuration enables the pose baseline and four v3 classifiers; detector candidates remain disabled. Cloud configuration additionally enables three comparison detectors.
  Identification and track-ID display retain the existing behaviour. No skeleton
  output is required by the UI.
- Real baseline inference, progress, saved runs, refresh recovery and CSV exports
  work through the existing calibrated IoU/PriVi pipeline. Weight loading is lazy;
  opening the dashboard alone does not allocate GPU model memory.

## Test the connected baseline

The registry references existing files; it does not copy or modify them:

- `data/chimpact_pose_stage1_augmented.pth`: augmented ChimpACT detector.
- `notebooks/work/shared_privi/privi_original_with_epoch.pth`: prepared PriVi backbone.
- `notebooks/work/v3_final_models/`: the classifier v3 files, copied from the team Drive
  (`ChimpACT_release_v1/classifier_v3_phase_a/full/`):

  | File here | From the Drive | Used by |
  |---|---|---|
  | `privi_logreg.pt` (80 KB) | `final_models/privi_logreg.pt` | PriVi + logistic regression, the combination |
  | `mobilenet_v3_large_logreg.pt` (76 KB) | `final_models/mobilenet_v3_large_logreg.pt` | MobileNetV3 + logistic regression |
  | `videomae_b_finetuned_all.pt` (345 MB) | `finetune/videomae_b/all/final_weights.pt` (renamed) | fine-tuned VideoMAE-B, the combination |

  The fine-tuned VideoMAE-B also needs `transformers` (in `requirements.txt`) and downloads its
  small configuration file from the Hugging Face Hub once; MobileNetV3 downloads its ImageNet
  weights from torchvision once.

Upload a short chimp video, select **Baseline · augmented ChimpACT detector** and
**Classifier v3 · PriVi + logistic regression**, then click **Run analysis**. Device `auto` uses CUDA
when available, otherwise CPU. During playback, boxes use frame-specific
detections. Behaviour labels are refreshed at the classifier sample rate; use
the evidence controls to inspect those exact classifier samples. The detector is a pose-trained model, but only its boxes/scores are used;
skeletons are not exported to the UI.

### Classifier v3

`v3_classifier.py` holds the behaviour classifiers trained on chimp_merge_v3: one behaviour per
chimp out of 16 classes, all trained on the 19 train + validation recordings.

| Dropdown entry | Adapter | Cross-validated macro-F1 | Speed per chimp clip (T4 GPU) |
|---|---|---|---|
| PriVi + logistic regression (default) | `v3_privi` | 0.249 | about 90 ms |
| fine-tuned VideoMAE-B | `v3_videomae` | 0.240 | about 35 ms |
| PriVi + fine-tuned VideoMAE-B (average) | `v3_privi_videomae` | 0.267 (not reliably above PriVi) | about 125 ms |
| MobileNetV3 + logistic regression (fast) | `v3_mobilenet` | 0.148 | about 6 ms |

On a CPU each is much slower (PriVi about 7 s per clip on a laptop). Each tracked chimp
on each classified frame gets a clip cut exactly like the v3 training windows: 16 frames over 0.8 s
around the frame, one square crop (the union of the chimp's tracked boxes over those frames,
longest side x 1.3), resized to 224 x 224. This is why the classifier needs tracking on the frames
around each classified frame (the default `tracking_stride: 1` provides it). The result shows the
most probable behaviour, and each observation also carries all 16 probabilities. No thresholds are
used. The old PriVi + MLP classifier (23 classes, several labels at once) was trained before v3
and is no longer listed; its `privi_mean` adapter is kept for older registries.

The v3 runtime then smooths the 16 probabilities within each track before choosing a label: nominal `smoothing_seconds=8.4` means approximately ±4 seconds, including future observations. It may average across missing-detection gaps under a continuing ID. The CV table above describes component selection, not a smoothed application score. The saved smoothed test shows less flicker but lower macro-F1 for PriVi, VideoMAE and their combination; [results](../docs/PROJECT_EVIDENCE.md#latest-smoothing-evidence).

The default local and deployment configurations analyse the **full video on every frame**:
detection/tracking uses tracking_stride: 1, behaviour classification uses frame_stride: 1,
and max_samples: null removes the sample cap. Omitting the cap also means unlimited analysis.
At 25 fps, each detected chimp receives a fresh behaviour prediction every 0.04 seconds.
Each prediction still uses the classifier's normal temporal clip; only the anchor cadence changes.

Boxes always come from actual detections on that frame. There is no position holding,
interpolation, extrapolation or gap filling. With the default stride of 1, behaviour labels
are not carried from another frame either. A missed detection produces no box or fabricated action.
For a 40-second/1,000-frame video, the pipeline records 1,000 detection/tracking frames
and 1,000 behaviour frame slots, including empty slots wherever no chimp was detected.

The IoU tracker keeps its original calibrated missed-detection allowance independently of
the classifier stride: tracker_max_missed: 5 means five original stride-10 updates,
or 50 source frames (about two seconds at 25 fps). This retains association memory only;
it never draws an estimated box during a detector miss.

An explicit positive max_samples still enables an optional smoke-test cap. At the default
stride of 1, a value of 30 covers frames 0-29 (about 1.2 seconds at 25 fps), not 12 seconds.
Set it back to null for a full run. Existing saved runs retain their old settings and
are not automatically extended; start a new analysis after updating the settings.
Full-video, every-frame behaviour classification takes longer than the old stride-10 setup.
Regenerate and rebuild/redeploy any existing staged hosting bundle to use these defaults;
also check any alternate registry selected through environment variables.

The older Mac handover's temporary-config command explicitly sets
`baseline["settings"]["max_samples"] = 30`. That older bundle's adapter also uses
`int(settings.get("max_samples", 120))`, which cannot accept `None`. Both its
adapter and temporary override must be updated; changing only the override to
`None` would fail. The updated adapter resolves the optional value first and
passes `None` through to `build_sampling_plan` for unlimited sampling. Use this
checkout's integration for the current two-dropdown UI. Updating this checkout
does not change an existing ZIP or a separate temporary configuration.

Verified locally on 24 November 2026 using the original
`Azibo_ObsChimp_2015_11_25_d_clip_1000_2000.mp4`: upload → real CUDA inference →
overlays → CSV export passed. Thirty samples produced 73 target observations and
5 track segments in 27.6 seconds, with 1,266 MB peak PyTorch CUDA allocation.
These are integration results, not behaviour accuracy or unique-animal counts.
The adapter is adapted from the team's ChimpWatch handover and reuses the existing
baseline's detection, cropping, classification and calibration functions.

The annotation demo is **ground truth, not model output**. It only works with its
known source video; uploaded videos never receive fabricated boxes/actions.
The demo uses file-name frame indices × 10, XYWH-to-XYXY conversion, original
`bbox_id_ori` identities, and native action IDs 0..22. Raw ID 0 remains moving.
Sparse boxes are visible only on their exact observed source frames. Use the
previous/next evidence buttons to inspect them. Missing boxes are not evidence
that a chimp is absent. The original dataset is optional for the upload workspace.

## Extend the model configuration

Registry and adapter edits are required; a new architecture may need its own inference helper as well:

1. **models.json**: rename/add entries under `detectors` and `classifiers`, supply
   checkpoint paths for each component, set the
   device/tracker settings, and set `enabled` to `true` when ready. Relative paths
   are resolved from `UI`; `../data/example.pth` points into the existing project.
   Every file required by the selected adapter must be present, including classifier
   thresholds. Every non-null path is checked before a model becomes ready.
   For classifiers, `class_names: null` selects the corrected native ChimpACT order. If your final
   model uses a different merged taxonomy, supply its ordered class-name list
   explicitly; its class indices must then be zero-based within that list.
2. **model_adapter.py**: add the new adapter to `REQUIRED_WEIGHTS` and its dispatch
   in `run_inference(...)`. The connected baseline uses detector adapter
   `chimpact_pose` and classifier adapter `privi_mean`. Each is selected through
   its own `profile['detector']` or `profile['classifier']` component.
   Each component has its own `weights` and `settings`. Load ML dependencies inside this
   function (or lazily cached loaders), not when starting the interface. Preserve
   the calibrated IoU tracker when integrating the existing baseline.

The adapter receives the original video path, a per-run output directory, a
combined profile containing both selected components and their absolute checkpoint
paths, and a progress callback. Each job and result records the detector and
classifier IDs/names separately; CSV exports also include both names. Connect the
existing detector/tracker/action pipeline here, rather than retraining it.
The adapter calls the baseline functions in `notebooks/predict_privi_raw_video.py`
and converts their output to this contract. No features or classifiers are retrained.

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
with explicitly supported validity. The player does not interpolate/extrapolate
box positions or hide short-lived tracks.

The baseline now additionally returns `overlay_frames`, containing frame-specific
boxes/IDs and `action_source_frame` / `action_carried_forward` metadata. The
player uses those dense overlays while the timeline and action statistics continue
to use `frames` (the classifier samples). Detected time sums the dense per-frame
box support. Carried action labels never add extra action observations or inflate
action durations. Tracks appearing only between classifier samples still receive
display IDs and detected-time totals, with no invented behaviour labels. The
annotation demo and old saved results remain sparse; rerun model analysis to obtain
the new continuous overlays.

### Raw detection display

The player displays the recorded model boxes on each supported frame, including
short-lived detections. There is no position estimation, gap filling, or track
suppression in the frontend. A missed detection therefore produces no box.
With the default every-frame classifier, labels come from that same frame's classification.
Explicit sparse-classifier overrides may retain labels within their documented interval;
box positions always come from the detector on that frame.
Saved model outputs, statistics and exports are unchanged by this display policy.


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
`CANOPY_DATA_ROOT`, `CANOPY_RUNTIME`, `CANOPY_MODELS` (alternate registry path),
`CANOPY_MAX_UPLOAD_MB` (default 500), `PORT`.
Run one worker because the local inference queue is process-local and serializes
GPU jobs. Before a shared public deployment, add user authentication/authorization,
upload retention, persistent/object storage and a durable worker queue. This
version is configured for trusted local use, not a multi-user public service.

The team's older deployment ZIP expects a single `models` list and a `model_id`
request. This UI uses independent `detectors`/`classifiers` registries and
`POST /api/runs` takes `video_id`, `detector_id`, `classifier_id`. Update the cloud
registry/adapter/staging source to this version instead of replacing UI with the
old bundled copy. Share weights privately, not in Git or the Docker build context.
