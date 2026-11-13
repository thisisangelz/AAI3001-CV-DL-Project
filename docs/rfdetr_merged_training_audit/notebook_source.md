# Static notebook source for the decision audit

This is a navigation snapshot, not an executable notebook. Outputs are omitted.
Cell numbers are one-based; cell IDs are the notebook's stable identifiers.
Source notebook: `notebooks/chimp_rfdetr_merged_training.ipynb`.

## Cell 01 — markdown — `2f8b6070a750`

````markdown
# RF-DETR Small 512 — Chimp Merge v3
Train one **chimpanzee** detector on complete ChimpACT and wild PanAf frames from the frozen v3 recording split. ChimpBehave remains excluded from native full-scene detector training because its boxes are focal-only.

The existing ChimpACT-only 640 model is retained as a **historical reference**. Its prior training overlaps v3 validation: it is not a matched held-out control, and differences cannot be attributed solely to adding PanAf. No new ChimpACT-only model is trained in this workflow.

Restart the **cvdl** kernel and run from the top with a fresh v3 experiment. Run configuration and decoded preflight first. Enable export, optional smoke training, full training and validation in that order. Training/export/inference switches default off; interrupted matching v3 runs can resume.
````

## Cell 02 — markdown — `d4249414f78a`

````markdown
## 1. Configuration and environment
All generated files go to `work/chimp_rfdetr_merged_training_artifacts/<EXPERIMENT_NAME>/`. The v3 experiment has a new name, separate from the saved v2 runs. Source datasets, merge releases and historical model folders are read-only.

The 512 run reuses the exact frozen 640-run frame pool and verified JPEGs read-only; keep that image store available. New recipe, coverage ledgers, checkpoints and predictions have their own experiment directory.

Fresh v3 training uses the released RF-DETR Small initialization. The old ChimpACT-trained checkpoint is used only for historical evaluation; its configuration also supplies the recorded starting recipe.
````

## Cell 03 — code — `71aaa63a`

````python
from pathlib import Path
import json
import sys
import pandas as pd
from IPython.display import Image, display
````

## Cell 04 — code — `567365dd398f`

````python
HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in [HERE, *HERE.parents]
    if (p / "notebooks/video_pipeline/rfdetr_merged.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open the notebook within this project.")
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import rfdetr_baseline as rf
from video_pipeline import rfdetr_merged_data as merged_data
from video_pipeline import rfdetr_merged as merged_rf
import importlib
# Refresh migrated helpers if an older version was imported in this kernel.
merged_data = importlib.reload(merged_data)
merged_rf = importlib.reload(merged_rf)
````

## Cell 05 — code — `84967e7e`

````python
EXPERIMENT_NAME = "merged512_v3_draw75_v1"
DATA_REFERENCE_EXPERIMENT = "merged640_v3_v1"  # Preserve its full frozen frame pool and v3 split.
RESOLUTION = 512
TRAIN_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4                       # Effective batch remains 16.
VALIDATION_BATCH_SIZE = 8
TRAIN_DRAW_FRACTION = 0.75                  # Fraction of the reference's draw budget, not its pool.
SAMPLER_BALANCE = "source"                  # Equal expected source probability; replacement sampling.
MAX_EPOCHS = 30
EARLY_STOP_AFTER_EPOCH = 5                   # Patience starts with the epoch-6 validation check.
EARLY_STOP_PATIENCE = 5                      # Earliest plateau stop: epoch 10; no epoch-20 floor.
SEED = 42
DEVICE = "cuda"
````

## Cell 06 — code — `fa02de864046`

````python
RUN_PREFLIGHT = False
PREPARE_DATA = False
RUN_SMOKE = False
RUN_TRAIN = False
RUN_VALIDATION = False
RUN_REFERENCE_VALIDATION = False
REFRESH_PREDICTIONS = False
RUN_ANALYSIS_FIGURES = True
````

## Cell 07 — code — `97f85b10`

````python
# Historical evaluation reference and recipe; its trained weights never initialize the new model.
REFERENCE_DIR = PROJECT_ROOT / "notebooks/work/chimp_rfdetr_tuning_artifacts/resolution640_v1"
REFERENCE_CHECKPOINT = REFERENCE_DIR / "models/rfdetr_small/checkpoint_best_total.pth"
PRETRAINED = PROJECT_ROOT / "notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/library_cache/rfdetr/rf-detr-small.pth"
RUN_DIR = merged_rf.artifact_dir(PROJECT_ROOT, EXPERIMENT_NAME)
DATA_REFERENCE_DIR = merged_rf.artifact_dir(PROJECT_ROOT, DATA_REFERENCE_EXPERIMENT)
if RUN_DIR == DATA_REFERENCE_DIR:
    raise ValueError("Use a fresh experiment name for the changed training recipe.")
merged_rf.configure_environment(RUN_DIR, SEED)
print("Artifacts:", RUN_DIR)
````

## Cell 08 — markdown — `16f6ba8ddefa`

````markdown
## 2. Reuse the frozen v3 detector dataset
Load the exact frame manifest from `DATA_REFERENCE_EXPERIMENT` after checking its checksum, frame/box identity and immutable v3 release. Keep the full **20,326 training frames** and **22,044 validation frames** from the current run; fewer epoch draws do not delete frames from either pool. A smaller training pool is not being selected again.

The frozen split includes the approved PanAf recording relationships and conservative `component_uid` split blocks. True test and unresolved holdout footage remain excluded. Native ChimpACT/PanAf full-scene boxes, empty frames and approval flags are preserved; focal-only ChimpBehave remains excluded. Missing action labels do not remove valid detector boxes.

The old exported JPEGs are a shared read-only image store. Keep the reference run's `data/images` directory available. The new run has its own frozen manifest, COCO indices and training artifacts; it never initializes from the historical ChimpACT-trained checkpoint.
````

## Cell 09 — code — `7e44d8162270`

````python
BUILD_DIR, frames, DATA_IDENTITY, DATA_REFERENCE_CONFIG = merged_data.load_frozen_dataset(
    PROJECT_ROOT, DATA_REFERENCE_DIR)
BASELINE_EPOCH_DRAWS = int(DATA_REFERENCE_CONFIG["sampler"]["epoch_draws"])
SAMPLING_REFERENCE = {
    "experiment": DATA_REFERENCE_EXPERIMENT,
    "run_config_sha256": rf.file_hash(DATA_REFERENCE_DIR / "run_config.json"),
    "frame_manifest_sha256": rf.file_hash(DATA_REFERENCE_DIR / "frame_manifest.csv"),
    "dataset": DATA_REFERENCE_CONFIG["dataset"],
}
RUN_DIR, CONFIG = merged_rf.configure(
    PROJECT_ROOT, EXPERIMENT_NAME, BUILD_DIR, frames, DATA_IDENTITY,
    PRETRAINED, REFERENCE_DIR, seed=SEED, balance=SAMPLER_BALANCE,
    resolution=RESOLUTION, draw_fraction=TRAIN_DRAW_FRACTION,
    baseline_epoch_draws=BASELINE_EPOCH_DRAWS, sampling_reference=SAMPLING_REFERENCE,
    recipe_overrides={"epochs": MAX_EPOCHS, "batch_size": TRAIN_BATCH_SIZE,
                      "grad_accum_steps": GRAD_ACCUM_STEPS, "eval_batch_size": VALIDATION_BATCH_SIZE},
    stopping_overrides={"max_epochs": MAX_EPOCHS,
                        "first_eligible_epoch": EARLY_STOP_AFTER_EPOCH + 1,
                        "patience": EARLY_STOP_PATIENCE})
VAL_FRAMES = frames.loc[frames.split.eq("val")].reset_index(drop=True)
print("Pinned v3 build:", BUILD_DIR.name)
print("Split protocol:", DATA_IDENTITY["protocol_name"])
print("Dataset signature:", CONFIG["dataset"])
display(merged_data.frame_counts(frames))
print("Test/holdout frames selected:", int(frames.split.isin(["test", "holdout"]).sum()))
print(CONFIG["historical_reference"]["interpretation"])
display(pd.DataFrame(CONFIG["historical_reference"]["validation_exposure"]))
````

## Cell 10 — markdown — `859d14d78cbd`

````markdown
## 3. Sampling, coverage and the training budget
Preserve the full frozen training pool and equal expected probability for each source. Uniform frame sampling within a source remains **with replacement**, seeded by `SEED + zero-based epoch`. It gives reproducible ordered selections, including after epoch-boundary recovery; it does not guarantee every frame is selected within an epoch or before early stopping.

Use **75% of the current 20,336-draw budget**, rounded up to a complete effective batch of 16: **15,264 draws / 954 optimizer steps per epoch**. Both sources remain available throughout. Validation still covers every eligible validation frame each epoch.

The trainer audits actual training image IDs against the seeded sequence. `sampling/coverage_by_epoch.csv` tracks per-source unique frames, newly seen frames, cumulative frame/video/component coverage and unseen counts. `coverage_by_sample.csv` records cumulative exposures, and `epoch_0001.json` etc. save exact draw indices against `training_pool.csv`. Full recovery checkpoints are authoritative: interrupted epochs do not count toward committed coverage.

Train at **512**, physical batch **4**, accumulation **4**, validation batch **8**. Lower resolution can reduce recall for small or distant chimps, so inspect per-source validation and failure cases. Fewer draws mean fewer training updates; preserve that distinction when reporting epochs.

Early-stopping patience starts **after epoch 5**, with the epoch-6 validation check. Retain patience 5 and minimum AP improvement 0.001; earliest plateau stopping is epoch 10. There is no epoch-20 minimum. Best-checkpoint selection still considers every epoch. The existing epoch-based learning-rate drop at epoch 15 is retained, so stopping may happen before that drop. Maximum training remains 30 epochs.

The ChimpACT-only 640 checkpoint remains a historical reference with different exposure, resolution, sampling and selection protocol. This is not a matched comparison that isolates adding PanAf.
````

## Cell 11 — code — `72feceb08fd4`

````python
train_frames = frames.loc[frames.split.eq("train")].reset_index(drop=True)
weights = merged_rf.sampler_weights(frames, SAMPLER_BALANCE)
display(train_frames[["source_id"]].assign(draw_probability=weights)
    .groupby("source_id").agg(frames=("draw_probability", "size"),
                             expected_probability=("draw_probability", "sum")))
recipe = CONFIG["recipe"]
display(pd.DataFrame([{
    "resolution": CONFIG["resolution"], "max_epochs": recipe["epochs"],
    "batch_size": recipe["batch_size"], "validation_batch_size": recipe["eval_batch_size"], "accumulation": recipe["grad_accum_steps"],
    "baseline_draws": BASELINE_EPOCH_DRAWS, "requested_draw_fraction": TRAIN_DRAW_FRACTION,
    "draws_per_epoch": CONFIG["sampler"]["epoch_draws"],
    "optimizer_steps_per_epoch": CONFIG["sampler"]["epoch_draws"] // (recipe["batch_size"] * recipe["grad_accum_steps"]),
    "first_eligible_stopping_epoch": CONFIG["stopping"]["first_eligible_epoch"],
    "patience": CONFIG["stopping"]["patience"],
    "learning_rate": recipe["lr"], "encoder_learning_rate": recipe["lr_encoder"],
}]))
````

## Cell 12 — markdown — `56b74c558966`

````markdown
## 4. Decoded ground-truth preflight
Inspect both sources before a long run: alignment, box extent, empty frames and crowded scenes. The helper seeks an exact presentation timestamp and checks image dimensions. These contact sheets do not establish exhaustive annotation correctness or certify recording independence.

This also checks PanAf videos whose container edit lists create nonzero presentation origins; frame 0 means the first decoded source image.
````

## Cell 13 — code — `e8bfac7405e2`

````python
if RUN_PREFLIGHT:
    PREFLIGHT_PATHS = merged_data.preflight(frames, RUN_DIR / "figures/preflight")
    for path in PREFLIGHT_PATHS:
        display(Image(filename=str(path)))
else:
    print("Ground-truth preflight disabled.")
````

## Cell 14 — markdown — `3f58a9110e5c`

````markdown
## 5. Prepare the COCO indices using the existing export
Set `PREPARE_DATA=True` once. Verify the existing JPEGs and build this experiment's COCO indices referencing those images read-only. There is no video decoding or duplicate image export. Images remain at their original resolution; RF-DETR resizes internally to **512**. Keep the reference image store available for training and evaluation.

All boxes are category **0: chimpanzee**. The library-required `test/` directory is a validation alias; true held-out test footage is not exported, and `run_test=False`.
````

## Cell 15 — code — `09d6fe3db386`

````python
if PREPARE_DATA:
    merged_data.reuse_frozen_export(frames, RUN_DIR, CONFIG["dataset"], DATA_REFERENCE_DIR)
    print("Export complete and verified.")
else:
    print("Export disabled. Enable PREPARE_DATA before smoke/full training.")
print("Frozen frame manifest:", RUN_DIR / "frame_manifest.csv")
````

## Cell 16 — markdown — `417eac1fcda0`

````markdown
## 6. Optional CUDA smoke test
Set `RUN_SMOKE=True` to train one short epoch on a few frames from **each source and split**, including empty examples where available. This isolated run checks native training, the source-macro metric, full recovery checkpoints and a 512 inference reload. It uses the new physical batch, accumulation and resolution, with a deliberately tiny separate draw budget. It does not estimate final accuracy or total training time.

Smoke artifacts live in the sibling `<EXPERIMENT_NAME>_smoke` folder inside this notebook's artifact root.
````

## Cell 17 — code — `571add5f9cd5`

````python
if RUN_SMOKE:
    SMOKE_DIR = merged_rf.smoke_check(
        PROJECT_ROOT, CONFIG, frames, RUN_DIR, PRETRAINED, REFERENCE_DIR)
    print("Smoke artifacts:", SMOKE_DIR)
else:
    print("CUDA smoke training disabled.")
````

## Cell 18 — markdown — `743a452879da`

````markdown
## 7. Train, resume or reuse the 512 model
Set `RUN_TRAIN=True` after inspecting the preflight/export. The native progress bars show training and validation. Best weights are **EMA** weights selected by the equal-source mean of validation **AP50–95**, computed from the same validation predictions without an additional model forward pass. Each source therefore contributes equally to checkpoint selection despite different validation sizes.

The latest checkpoint preserves optimizer, scheduler, EMA, precision, RNG and completed-epoch history. Interrupted epochs restart from the last committed epoch. Changed data/settings/code are rejected instead of silently resuming a different experiment. A completed matching run is reused.

Fixed inputs and cached predictions are reproducible. Fresh CUDA training is seeded but not promised bit-identical; the installed RF-DETR/CUDA cumulative-sum path does not support strict deterministic mode.
````

## Cell 19 — code — `14e582cb8bdd`

````python
merged_run = merged_rf.make_run(RUN_DIR / "models/rfdetr_small", CONFIG)
if RUN_TRAIN:
    merged_rf.train(merged_run, frames, RUN_DIR, PRETRAINED, DEVICE)
else:
    print("Full training disabled. Enable RUN_TRAIN when ready.")
display(pd.DataFrame([
    {"purpose": "best source-macro EMA inference", "ready": merged_run.best.is_file(), "path": str(merged_run.best)},
    {"purpose": "latest complete recovery", "ready": merged_run.latest.is_file(), "path": str(merged_run.latest)},
]))
````

## Cell 20 — markdown — `afc025be1caa`

````markdown
## 8. Training history and time estimates
The AP50–95 curve is the **source-macro selection metric**; the native pooled validation metrics remain available in the trainer logs. Per-source AP and cumulative training-frame coverage are saved in the epoch history. The tables below also show the per-source coverage ledger after committed epochs. Watch both sources for negative transfer rather than relying on the average alone.

After three completed epochs, timing estimates use actual train + validation time and update as the run progresses. Startup, interrupted work and checkpoint I/O are excluded.
````

## Cell 21 — code — `f69543f0d0b5`

````python
history = merged_rf.show_training(merged_run, RUN_DIR / "figures/training_history.png")
if not history.empty:
    columns = [c for c in ["epoch", "global_step", "val_AP50_95", "chimpact_AP50_95",
        "panaf500_chimp_AP50_95", "chimpact_train_coverage", "panaf500_chimp_train_coverage",
        "train_loss", "val_loss", "best_epoch"] if c in history]
    display(history[columns].tail(10))
coverage_path = RUN_DIR / "sampling/coverage_by_epoch.csv"
if coverage_path.is_file():
    coverage = pd.read_csv(coverage_path)
    display(coverage.tail(10))
else:
    print("Coverage is recorded after training starts; only completed, checkpointed epochs count.")
````

## Cell 22 — markdown — `aca2560ffba5`

````markdown
## 9. Full validation and the historical ChimpACT-only reference
Enable `RUN_VALIDATION=True` for the new v3 best checkpoint. Optionally enable `RUN_REFERENCE_VALIDATION=True` to run the existing ChimpACT-only 640 checkpoint on the same v3 validation frames, **strictly as a historical reference**.

The reference's training manifest overlaps 900 of the 1,900 current ChimpACT validation frames. Its old validation data may also overlap a revised split. It therefore does not measure clean held-out ChimpACT performance on v3 and is not a matched control. The exposure audit is recomputed from the actual selected frames and saved in `historical_reference_exposure.csv`, the frozen run configuration and prediction-cache provenance. Historical scores never select the new model's checkpoint.

Report per-source, source-macro and pooled results with their `comparison_role` and exposure columns. PanAf rows describe historical wild-domain transfer; aggregate comparisons still differ in exposure and training protocol. Pooled AP is not the average of source AP. Do not describe score differences as a controlled improvement caused solely by adding PanAf.

Predictions retain confidence >=0.01 and at most 100 detections per image; the operating point is 0.50. AP sweeps confidence independently of the viewer display threshold. Disabled inference switches reload only matching v3 caches. Historical folders remain read-only; true test is reserved for a later final assessment.
````

## Cell 23 — code — `ca0db277777f`

````python
MERGED_MODEL_KEY = f"merged_{CONFIG['resolution']}"
predictions, validation_metrics, evaluation_status = merged_rf.evaluate(
    CONFIG, frames, RUN_DIR, merged_run.best, REFERENCE_CHECKPOINT,
    device=DEVICE, run=RUN_VALIDATION, run_reference=RUN_REFERENCE_VALIDATION,
    refresh=REFRESH_PREDICTIONS)
display(evaluation_status)
if not validation_metrics.empty:
    columns = ["model", "comparison_role", "scope", "reference_train_seen_frames", "frames", "AP50_95", "AP50", "AP75", "precision50", "recall50", "F1_50", "FP", "FN", "detector_call_fps"]
    display(validation_metrics.reindex(columns=columns).style.format(
        {k: "{:.1%}" for k in ["AP50_95", "AP50", "AP75", "precision50", "recall50", "F1_50"]}, na_rep="—"))
````

## Cell 24 — markdown — `215317428b20`

````markdown
## 10. Confidence curves and review priorities
Optional plots show precision/recall/F1 by source and a small failure gallery. `metrics/frame_errors.csv` lists exact video IDs, source frames and timestamps for navigation; `per_video.csv` distinguishes empty videos, where AP is undefined, from false-positive-free success.

Use validation to choose future experiments or operating thresholds. Keep the held-out test set for a later final assessment. Detector-call FPS excludes video decoding and viewer work.
````

## Cell 25 — code — `b46f36843a9b`

````python
if RUN_ANALYSIS_FIGURES and predictions:
    for source in sorted(VAL_FRAMES.source_id.unique()):
        selected = VAL_FRAMES.loc[VAL_FRAMES.source_id.eq(source)].reset_index(drop=True)
        ids = set(selected.sample_id)
        source_predictions = {name: [r for r in records if r["sample_id"] in ids]
                              for name, records in predictions.items()}
        labels = {"chimpact_640": "ChimpACT-only 640 (historical)", MERGED_MODEL_KEY: f"Merged {CONFIG['resolution']} (v3)"}
        curves = rf.confidence_report({labels.get(k, k): v for k, v in source_predictions.items()},
                                      RUN_DIR / f"figures/{source}_confidence.png")
        curves.to_csv(RUN_DIR / f"metrics/{source}_confidence.csv", index=False)
        if MERGED_MODEL_KEY in source_predictions:
            rf.failure_gallery(source_predictions[MERGED_MODEL_KEY], selected, PROJECT_ROOT,
                               RUN_DIR / f"figures/{source}_failures.png")
else:
    print("Analysis figures disabled or validation predictions pending.")
errors_path = RUN_DIR / "metrics/frame_errors.csv"
if errors_path.is_file() and MERGED_MODEL_KEY in predictions:
    review_queue = pd.read_csv(errors_path)
    display(review_queue.loc[review_queue.model.eq(MERGED_MODEL_KEY)].head(12))
````

## Cell 26 — markdown — `420f66e0b7e9`

````markdown
## 11. Interactive video review — ground truth versus predictions
This section restores the saved **v3** experiment after a fresh kernel, without export, training or inference. Keep `VIEW_EXPERIMENT` synchronized with the configuration name when making another run.

Choose a source and video, then compare ground truth, the new v3 model and **ChimpACT-only 640 (historical)**. The historical panel remains a diagnostic reference with prior v3-frame exposure, not a clean held-out control. Its exposure table is displayed below.

Only saved validation frames have predictions; `hold_max=0` prevents old boxes being carried into unprocessed frames. Frozen manifest, cache dataset/frame identities, model roles and checkpoint hashes are checked. Viewer exports stay in this experiment's `viewer_exports/`.
````

## Cell 27 — code — `44e9e472c89e`

````python
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
from IPython.display import display

viewer_root = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    if (p / "notebooks/video_pipeline/viewer.py").is_file()), None)
if viewer_root is None:
    raise FileNotFoundError("Open this notebook inside the project.")
if str(viewer_root / "notebooks") not in sys.path:
    sys.path.insert(0, str(viewer_root / "notebooks"))
from video_pipeline.viewer import dataset_from_manifest, load_detector_cache, compare_video

VIEW_EXPERIMENT = "merged512_v3_draw75_v1"  # Match EXPERIMENT_NAME; standalone fresh-kernel entry.
viewer_run_dir = viewer_root / "notebooks/work/chimp_rfdetr_merged_training_artifacts" / VIEW_EXPERIMENT
def saved_file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

viewer_config = json.loads((viewer_run_dir / "run_config.json").read_text())
if viewer_config["dataset_identity"].get("schema_version") != 3:
    raise ValueError("Choose the new v3 experiment; this viewer does not migrate legacy v2 runs.")
print(viewer_config["historical_reference"]["interpretation"])
display(pd.read_csv(viewer_run_dir / "historical_reference_exposure.csv"))
manifest_path = viewer_run_dir / "frame_manifest.csv"
manifest_integrity = json.loads((viewer_run_dir / "manifest_integrity.json").read_text())
if saved_file_hash(manifest_path) != manifest_integrity["frames"]:
    raise ValueError("The frozen frame manifest changed; restore it before reviewing predictions.")
viewer_frames = pd.read_csv(manifest_path, keep_default_na=False)
viewer_frames = viewer_frames.loc[viewer_frames.split.eq("val")].reset_index(drop=True)
viewer_dataset = dataset_from_manifest(viewer_frames, project_root=viewer_root,
                                       class_names={0: "chimpanzee"})
viewer_sources = {}
current_model_label = f"Merged {viewer_config['resolution']} (v3)"
current_cache_filename = f"merged_{viewer_config['resolution']}_val.json"
for label, filename, role in [(current_model_label, current_cache_filename, "current_v3_experiment"),
                              ("ChimpACT-only 640 (historical)", "chimpact_640_val.json", "historical_reference")]:
    cache_path = viewer_run_dir / "predictions" / filename
    if cache_path.is_file():
        metadata = json.loads(cache_path.read_text())["metadata"]
        if (metadata["provenance"]["dataset"] != viewer_config["dataset"]
                or metadata["frames"] != viewer_frames.sample_id.tolist()
                or metadata["provenance"].get("comparison_role") != role):
            raise ValueError(f"{label}: predictions belong to different validation frames.")
        weights_path = (viewer_run_dir / "models/rfdetr_small/checkpoint_best_total.pth"
            if role == "current_v3_experiment" else Path(viewer_config["historical_reference"]["checkpoint_path"]))
        if weights_path.is_file() and saved_file_hash(weights_path) != metadata["checkpoint_sha256"]:
            print(f"{label}: saved predictions are from older weights; rerun section 9 to refresh them.")
            continue
        print(f"{label}: cached checkpoint {metadata['checkpoint_sha256'][:12]}")
        viewer_sources[label] = load_detector_cache(cache_path, name=label,
            frame_manifest=viewer_frames, class_names=viewer_dataset.class_names)
print("Saved prediction sources:", list(viewer_sources) or "none yet; GT/raw viewing is available")
video_choices = viewer_frames.groupby(["source_id", "video_id"]).agg(
    labelled_frames=("sample_id", "size"), first_frame=("centre_frame", "min")).reset_index()
display(video_choices.head(15))
````

## Cell 28 — code — `a81fd0f6ef33`

````python
# VIEW_SOURCE = "panaf500_chimp"   # or "chimpact"
# VIEW_VIDEO = None                # Paste an exact canonical video_id from video_choices/frame_errors.csv.
# VIEW_FRAME = None                # Native zero-based source frame, e.g. one from frame_errors.csv.

VIEW_SOURCE = "panaf500_chimp"
VIEW_VIDEO = "panaf500_chimp/pbMMPocj0m"
VIEW_FRAME = 0

pool = viewer_frames.loc[viewer_frames.source_id.eq(VIEW_SOURCE)]
if pool.empty:
    raise ValueError("Choose a source present in this experiment's validation manifest.")
video = VIEW_VIDEO or pool.iloc[0].video_id
selected = pool.loc[pool.video_id.eq(video)]
if selected.empty:
    raise ValueError("Choose a video belonging to VIEW_SOURCE in the saved validation manifest.")
frame = int(selected.iloc[0].centre_frame if VIEW_FRAME is None else VIEW_FRAME)
if frame not in set(selected.centre_frame):
    raise ValueError("Choose an actually labelled validation frame.")
if "merged_viewer" in globals():
    merged_viewer.close()
merged_viewer = compare_video(
    dataset=viewer_dataset, sources=viewer_sources, video_id=video,
    left="ground_truth", right=current_model_label if current_model_label in viewer_sources else next(iter(viewer_sources), "raw"),
    confidence=0.50, iou=0.50, output_dir=viewer_run_dir / "viewer_exports",
    display_width=1120, display_height=420, hold_max=0, text="Concise",
    colour_by="Identity / source", play_step=1, navigation="Shared")
merged_viewer.seek(frame)
display(merged_viewer.ui)
````

## Cell 29 — code — `c233bbf5`

````python
# Local three-panel prototype: cached detections only; shared helpers are unchanged.
from dataclasses import replace as _replace_source
import html as _viewer_html
from video_pipeline.viewer import VideoComparisonViewer as _BaseReviewViewer

VIEW_SOURCE = "panaf500_chimp"   # or "chimpact"
VIEW_VIDEO = None                # Exact canonical video_id; None selects the first source video.
VIEW_FRAME = None                # Native zero-based source frame; None selects its first labelled frame.
REVIEW_THRESHOLDS = (0.30, 0.50)

if current_model_label not in viewer_sources:
    raise ValueError("Run the preceding section 11 setup cell to load the saved merged-model predictions.")
pool = viewer_frames.loc[viewer_frames.source_id.eq(VIEW_SOURCE)]
if pool.empty:
    raise ValueError("Choose a source present in this experiment's validation manifest.")
video = VIEW_VIDEO or pool.iloc[0].video_id
selected = pool.loc[pool.video_id.eq(video)]
if selected.empty:
    raise ValueError("Choose a video belonging to VIEW_SOURCE in the saved validation manifest.")
frame = int(selected.iloc[0].centre_frame if VIEW_FRAME is None else VIEW_FRAME)
if frame not in set(selected.centre_frame):
    raise ValueError("Choose an actually labelled validation frame.")

# Preserve every processed-frame key, including frames whose boxes all fall below a cutoff.
# This creates display sources from cached boxes; it never calls a detector.
_cached = viewer_sources[current_model_label]
_threshold_sources = {}
for _threshold in REVIEW_THRESHOLDS:
    _name = f"Detections >= {_threshold:.2f}"
    _threshold_sources[_name] = _replace_source(
        _cached, name=_name,
        frames={key: tuple(box for box in boxes if box.score is None or box.score >= _threshold)
                for key, boxes in _cached.frames.items()},
        metadata={**_cached.metadata, "review_confidence_cutoff": _threshold,
                  "review_original_model": current_model_label})
_panel_thresholds = dict(zip(_threshold_sources, REVIEW_THRESHOLDS))

class _ThreePanelReviewViewer(_BaseReviewViewer):
    panel_names = ("ground_truth", *_threshold_sources)
    panel_thresholds = _panel_thresholds

    def _settings(self):
        settings = super()._settings()
        settings.update(confidence=0.0, left="ground_truth",
                        right=self.panel_names[-1], single_panel=False)
        return settings

    def _render(self, image, frame, settings, colours=None, *, video_id=None, outside=False):
        video_id = video_id or self.video_id
        diagnostic = ({"available": False} if outside else self.diagnostics(
            settings["diagnostic_source"], frame=frame, video_id=video_id, settings=settings))
        # The existing panel renderer divides the width by two; adapt it to three equal panels.
        panel_settings = {**settings, "single_panel": False,
                          "display_width": settings["display_width"] * 2 / 3}
        parts = [self._render_panel(image, name, frame, panel_settings,
                 self._colours if colours is None else colours, diagnostic,
                 outside=outside, video_id=video_id) for name in self.panel_names]
        return self.np.hstack([part[0] for part in parts]), [part[1] for part in parts], diagnostic

    def refresh(self):
        super().refresh()
        if self._busy or self._closed or self.video_id is None or self._cap is None:
            return
        summaries = []
        for name in self.panel_names[1:]:
            result = self.diagnostics(name)
            counts = (f"TP {result['TP']} | FP {result['FP']} | FN {result['FN']}"
                      if result["available"] else result.get("reason", "Unavailable"))
            summaries.append(f"<b>{_viewer_html.escape(name)}</b>: {_viewer_html.escape(counts)}")
        self.counts.value = " &nbsp; / &nbsp; ".join(summaries) + (
            f"<br>Exact cached frames | Match IoU {self.controls['iou'].value:.2f} | "
            "Counts use full-frame boxes; display filters do not change matching.")

    def _export_metadata(self, video, start, end, settings, *, approximate, outside=False):
        metadata = super()._export_metadata(video, start, end, settings,
                                          approximate=approximate, outside=outside)
        metadata.update(panels=list(self.panel_names), panel_confidence_cutoffs=self.panel_thresholds,
                        original_model=current_model_label,
                        confidence_filter="Cached sources are prefiltered at their panel cutoffs; global filter is zero.")
        return metadata

if "merged_viewer" in globals():
    merged_viewer.close()
merged_viewer = _ThreePanelReviewViewer(
    dataset=viewer_dataset, sources=_threshold_sources, video_id=video,
    left="ground_truth", right=list(_threshold_sources)[-1],
    confidence=0.0, iou=0.50, output_dir=viewer_run_dir / "viewer_exports",
    display_width=1440, display_height=420, hold_max=0, text="Concise",
    colour_by="Identity / source", play_step=1, navigation="Shared", diagnostic_overlay=False)
# Panels and their thresholds are fixed. The diagnostic-source selector still chooses
# which threshold controls optional FP/FN highlighting and error-jump navigation.
for _control in ("left", "right", "single_panel", "confidence"):
    merged_viewer.controls[_control].disabled = True
    merged_viewer.controls[_control].layout.display = "none"
merged_viewer.ui.layout.max_width = "1440px"
merged_viewer.seek(frame)
display(merged_viewer.W.HTML(
    "<b>Ground truth | confidence 0.30 | confidence 0.50</b><br>"
    "One synchronized video/frame. Both prediction panels use the same saved model. "
    "Match IoU changes diagnostics, not box geometry. In Diagnostics & matching, "
    "choose which threshold drives highlighting and error jumps."))
display(merged_viewer.ui)
````

## Cell 30 — markdown — `e369d7aed0ec`

````markdown
## 12. Record the next experiment
Record the measured weakness and a single proposed change. Keep the **frozen v3 split** and current dataset snapshot. Do not overwrite the v2 run or move recordings between splits after inspecting scores.

The ChimpACT-only model remains a historical reference by choice. Its training/selection exposure, sampling and selection protocol differ from this v3 experiment. Label historical comparisons explicitly and inspect per-source rows; no new ChimpACT-only retraining is part of this workflow.

Known PanAf viewpoint/block relationships are incorporated, including the three approved boundary links. Unknown events, unseen identities/sites and exhaustive annotation completeness are not certified. Source approvals remain independent of grouping review.

Saved manifests, configs, prediction caches, metrics and viewer exports survive kernel shutdown. Keep source media and the pinned v3 release. Artifacts are ignored by Git and need a separate backup. Close the viewer with `merged_viewer.close()` when done.
````

## Cell 31 — code — `596c91e63af1`

````python
ledger_path = RUN_DIR / "experiment_ledger.csv"
if not ledger_path.is_file():
    pd.DataFrame(columns=["hypothesis", "change", "primary_metric", "protected_metric", "result", "decision"]).to_csv(ledger_path, index=False)
display(pd.read_csv(ledger_path))
print("All experiment outputs:", RUN_DIR)
print("Review-only entry point: section 11.")
````

## Cell 32 — markdown — `fit-gap-intro`

````markdown
## 13. Fixed-checkpoint train versus validation diagnostic

Run **only these new cells, in order**, in the **cvdl** kernel; earlier cells do not need to run again. This restores the saved `merged512_v3_draw75_v1` **epoch-12 EMA** checkpoint independently. It never trains, changes labels/splits, or overwrites the original validation predictions.

The default selects up to **1,000 frames per source per split**, without replacement, covering every recording block. It balances blocks and spreads selection across GT difficulty strata/videos, with at most one frame per one-second video bin. This is a diagnostic sample, not an unbiased estimate of full-dataset performance. Sampling uses GT only and is frozen before inference. The full pool remains unchanged.

Two comparisons are reported: **broad** recording-covering samples, and **matched** samples with identical train/validation frame counts in joint bins of minimum chimp box size, crowding and box overlap. The matched sample can be smaller and can omit blocks; the coverage table shows what it actually retains. Matching does not control background, lighting, true visibility, or every object's size.

On the current data, defaults select **2,000 training + 1,600 cached validation frames**. Matched samples contain **620 ChimpACT + 817 PanAf frames in each split**, covering all blocks. Preparation and scoring are CPU work. Only the missing training predictions need GPU inference, one image at a time, without backpropagation.
````

## Cell 33 — code — `ac4941a8`

````python
from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import Image, display
````

## Cell 34 — code — `fit-gap-prepare`

````python
FIT_PROJECT_ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    if (p / "notebooks/video_pipeline/rfdetr_fit_diagnostic.py").is_file()), None)
if FIT_PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project, using the cvdl kernel.")
if str(FIT_PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(FIT_PROJECT_ROOT / "notebooks"))
from video_pipeline import rfdetr_fit_diagnostic as fit_diag
fit_diag = importlib.reload(fit_diag)

FIT_EXPERIMENT = "merged512_v3_draw75_v1"
FIT_EXPECTED_BEST_EPOCH = 12
FIT_FRAMES_PER_SOURCE = 1000       # Upper bound per source per split; every block must fit.
FIT_SEED = 42
FIT_TEMPORAL_BIN_SECONDS = 1.0     # One frame per time bin, not a guarantee of independence.
FIT_DEVICE = "cuda"
FIT_RUN_DIR = FIT_PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts" / FIT_EXPERIMENT
FIT_PLAN = fit_diag.prepare(
    FIT_RUN_DIR, per_source=FIT_FRAMES_PER_SOURCE, seed=FIT_SEED,
    temporal_bin_seconds=FIT_TEMPORAL_BIN_SECONDS, expected_best_epoch=FIT_EXPECTED_BEST_EPOCH)
display(FIT_PLAN.coverage)
print("New training predictions:", FIT_PLAN.runtime["new_training_frames"])
print("Validation predictions reused:", FIT_PLAN.runtime["validation_frames_reused"])
print(f"Past inference+JPEG-load timings imply ~{FIT_PLAN.runtime['estimated_inference_minutes']:.1f} minutes on "
      f"{FIT_PLAN.runtime['original_gpu']}; allow extra time for loading, verification and CPU scoring.")
print("This estimate is for the recorded GPU, not CPU inference. The progress bar supplies a live ETA.")
print("Separate diagnostic outputs:", FIT_PLAN.output_dir)
````

## Cell 35 — markdown — `fit-gap-run-help`

````markdown
### Run or resume the inference-only probe

Set `RUN_FIT_INFERENCE=True` below once, then run this cell. Default runtime is approximately **3-6 minutes** on the laptop under comparable conditions, based on saved timings; startup, disk activity and GPU availability can change it. There is no training or full-validation rerun.

Progress is saved in small atomic chunks, including completed images when interrupted normally. Rerun with the same settings to resume. Completed matching caches work even when the switch is `False`. Keep the exported JPEG image store available. Use the cvdl GPU kernel; CUDA failures do not silently start a long CPU run. A smaller `FIT_FRAMES_PER_SOURCE` (e.g. 500) is faster but weakens per-block/slice evidence and creates a separate sample/cache.
````

## Cell 36 — code — `fit-gap-infer`

````python
RUN_FIT_INFERENCE = True  # Change to True to generate only the missing training predictions.
FIT_RECORDS = fit_diag.infer(
    FIT_PLAN, run=RUN_FIT_INFERENCE, device=FIT_DEVICE, checkpoint_every=25)
````

## Cell 37 — markdown — `fit-gap-read-help`

````markdown
### Read the evidence before choosing a change

The next cell generates **matched and broad AP50:95/AP75, precision/recall, misses and empty-frame false alarms**, plus train-minus-validation gaps. AP uses all saved scores down to 0.01; operating counts use confidence 0.5 / IoU 0.5, as in section 9. A positive AP gap means better performance on seen training images, not proof of its cause or a severity classification. Missing rates mean insufficient data, not zero errors.

The following cells show object-size/crowding/overlap recall with GT counts, recording-level results, and high-error examples from both splits. Object recall is matched against all GT before slicing; other real chimps are never relabelled as background just because they fall outside a size bin. Counts below 30 GT are flagged for cautious interpretation. The gallery is deliberately selected for errors and does not show their prevalence.
````

## Cell 38 — code — `fit-gap-metrics`

````python
FIT_REPORT = None
if FIT_RECORDS is None:
    print("Finish the new inference cell first; previous training/validation cells do not need to run.")
else:
    FIT_REPORT = fit_diag.report(FIT_PLAN, FIT_RECORDS)
    FIT_METRICS = FIT_REPORT["tables"]["metrics"]
    FIT_RATE_COLUMNS = ["AP50_95", "AP50", "AP75", "precision50", "recall50", "empty_false_alarm_rate"]
    FIT_METRIC_COLUMNS = ["source_id", "split", "frames", "blocks", "GT", "AP50_95", "AP75",
        "precision50", "recall50", "FP", "FN", "empty_frames", "empty_false_alarm_frames", "empty_false_alarm_rate"]
    for fit_cohort in ["matched", "broad"]:
        print(f"{fit_cohort.upper()} cohort: diagnostic scores, not full-validation benchmark scores")
        display(FIT_METRICS.loc[FIT_METRICS.cohort.eq(fit_cohort), FIT_METRIC_COLUMNS].style.format(
            {k: "{:.1%}" for k in FIT_RATE_COLUMNS}, na_rep="undefined"))
    print("Matched train-minus-validation gaps, in percentage points; inspect counts and slices too.")
    display(FIT_REPORT["tables"]["gaps"].loc[lambda x: x.cohort.eq("matched")].style.format(
        {"train": "{:.1%}", "val": "{:.1%}", "train_minus_val_pp": "{:+.2f}"}, na_rep="undefined"))
    print("CSV tables, PNG figures, selection manifest and interpretation guide:", FIT_REPORT["directory"])
````

## Cell 39 — code — `fit-gap-slices`

````python
if FIT_REPORT is not None:
    FIT_SLICES = FIT_REPORT["tables"]["object_recall"]
    for fit_source in sorted(FIT_PLAN.selected.source_id.unique()):
        print(fit_source, "- matched object recall; compare GT counts before interpreting differences")
        fit_slice = FIT_SLICES.loc[FIT_SLICES.cohort.eq("matched") & FIT_SLICES.source_id.eq(fit_source)]
        display(fit_slice.pivot(index=["dimension", "bin"], columns="split", values=["GT", "recall50", "recall75"]).round(3))
    print("Residual object-size distributions after frame matching (not guaranteed identical):")
    display(FIT_REPORT["tables"]["object_size_distribution"].loc[lambda x: x.cohort.eq("matched")].round(3))
    print("Lowest sampled validation recording AP; low_support marks fewer than 30 GT instances:")
    display(FIT_REPORT["tables"]["recording_metrics"].loc[lambda x: x.split.eq("val")]
        .sort_values("AP50_95").head(12)[["source_id", "component_uid", "frames", "GT", "AP50_95", "recall50", "FP", "FN", "low_support"]])
    print("High-error frames from BOTH splits; use video_id, frame and timestamp to review original labels:")
    display(FIT_REPORT["tables"]["frame_errors"].groupby(["source_id", "split"], sort=True).head(3)[
        ["source_id", "split", "video_id", "frame", "timestamp_seconds", "GT", "TP", "FP", "FN"]])
````

## Cell 40 — code — `fit-gap-figures`

````python
if FIT_REPORT is not None:
    for fit_figure in FIT_REPORT["figures"]:
        display(Image(filename=str(fit_figure)))
````

## Cell 41 — markdown — `fit-gap-next-decision`

````markdown
### What would justify the next experiment?

- **Training performs well on small/overlapping chimps, comparable validation cases perform poorly:** investigate recording diversity, sampling and regularisation. A gap alone cannot distinguish background memorisation from recording-domain differences.
- **Both splits struggle on those cases:** inspect visible detail and annotation consistency, then consider targeted crop/detail or example-quality changes. Stronger regularisation alone may make this worse.
- **Recall50 is reasonable but AP75/recall75 is weak:** inspect box extent and separation; threshold changes cannot repair localisation.
- **Supposedly empty frames generate many detections:** inspect the original annotations before adding hard negatives. P3's opening frames remain an annotation-review priority.
- **Broad and matched comparisons disagree:** inspect the composition/count tables; do not claim the broad gap is all overfitting. Matched frame bins are still coarse, and per-recording samples can be small.

Use these diagnostic results to propose one change. Keep the frozen recording split, existing baseline and test/holdout data untouched. Training AP describes fit to seen examples and must not select a replacement checkpoint. This section measures detection performance, not a freshly comparable training/validation criterion loss; postprocessed caches lack the full outputs needed to reconstruct that loss.
````

## Cell 42 — markdown — `freeze-speed-intro`

````markdown
## 14. Brief native-training speed test: mild encoder freezing

Run **only this new section**, in order, in the **cvdl** kernel. Earlier training/validation cells do not need to run again. This is a **timing-only** comparison of the existing 512 recipe against freezing the input embeddings and first **two of twelve** image-encoder blocks. The later blocks, projector and detector stay trainable. It does not implement the proposed new targeted crop policy or measure whether freezing improves accuracy/overfitting.

Each trial starts from a fresh disposable copy of the same saved **epoch-12 EMA weights**, with new optimizer/EMA state. It performs real native forward/backward, AdamW updates, gradient accumulation and EMA at **batch 4 / accumulation 4 / effective batch 16**, with current native augmentation. Both policies replay identical ordered training draws; CPU augmentation randomness is locked per draw. No updated weights are saved. Production weights, histories, datasets and predictions are read-only.

Defaults: **4 warm-up + 16 measured optimizer updates per trial**, one paired **unfrozen / frozen** comparison. This is 320 draws per trial and 640 draws overall. Expect roughly **4-7 minutes for the benchmark**, plus CPU preparation, depending on startup/cooling and laptop workload. The benchmark driver has a **10-minute wall-time bound**; it stops its own worker on interruption/timeout and retains completed trial results. The earlier laptop probe's AC-power, temperature and memory headroom limits are reused; GPU clocks/power settings are not changed.

This default is a quick speed screen, not a robust repeated benchmark. For an opposite-order confirmation, set `FREEZE_REPEATS=2` and `FREEZE_MAX_TOTAL_SECONDS=1200`; that runs **unfrozen / frozen / frozen / unfrozen** and can take approximately twice as long. Startup is excluded from the epoch throughput estimate but included in the benchmark's own wall-time bound.

CPU imports/integrity checks took about **two minutes** in the authoring check. Allow roughly **6-9 minutes including preparation** for the default comparison; this varies with disk/cache and laptop conditions.
````

## Cell 43 — code — `freeze-speed-prepare`

````python
from pathlib import Path
import importlib
import sys
import pandas as pd
from IPython.display import Image, display

FREEZE_PROJECT_ROOT = next((p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
    if (p / "notebooks/video_pipeline/rfdetr_freeze_benchmark.py").is_file()), None)
if FREEZE_PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project, using the cvdl kernel.")
if str(FREEZE_PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(FREEZE_PROJECT_ROOT / "notebooks"))
print("Preparing pinned benchmark inputs on CPU. First imports/integrity checks can take about two minutes; no training runs in this cell.", flush=True)
from video_pipeline import rfdetr_freeze_benchmark as freeze_bench
freeze_bench = importlib.reload(freeze_bench)

FREEZE_EXPERIMENT = "merged512_v3_draw75_v1"
FREEZE_EARLY_BLOCKS = 2
FREEZE_WARMUP_UPDATES = 4
FREEZE_MEASURED_UPDATES = 16
FREEZE_REPEATS = 1
FREEZE_MAX_TOTAL_SECONDS = 600
FREEZE_RUN_DIR = FREEZE_PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts" / FREEZE_EXPERIMENT
FREEZE_PLAN = freeze_bench.prepare(
    FREEZE_RUN_DIR, freeze_blocks=FREEZE_EARLY_BLOCKS,
    warmup_updates=FREEZE_WARMUP_UPDATES, measured_updates=FREEZE_MEASURED_UPDATES,
    repeats=FREEZE_REPEATS, max_total_seconds=FREEZE_MAX_TOTAL_SECONDS)
display(pd.DataFrame(FREEZE_PLAN.trials))
display(FREEZE_PLAN.workload)
print("Saved stable training minutes/epoch:", round(FREEZE_PLAN.history["stable_train_seconds"] / 60, 2))
print("Saved stable validation minutes/epoch:", round(FREEZE_PLAN.history["stable_validation_seconds"] / 60, 2))
print("Saved optimizer updates/epoch:", FREEZE_PLAN.history["optimizer_steps_per_epoch"])
print("Separate benchmark outputs:", FREEZE_PLAN.directory)
````

## Cell 44 — markdown — `freeze-speed-run-help`

````markdown
### Run or reuse the bounded comparison

Set `RUN_FREEZE_BENCHMARK=True`, then run the next cell. A progress bar covers warm-up and measured optimizer updates; startup/cooling is shown as a stage. Each trial has its own log and progress JSON. Other GPU workloads can distort timings, so use comparable laptop conditions.

Completed trials/results are cached. After interruption, run the same settings again: completed trials are reused and the interrupted trial starts fresh. `FORCE_FREEZE_BENCHMARK=True` reruns the timing trials. The brief test cannot establish long-duration thermal performance or validation quality. Validation time is taken from the completed run, so there is no full-validation rerun here.
````

## Cell 45 — code — `freeze-speed-run`

````python
RUN_FREEZE_BENCHMARK = False  # Change to True to run the disposable GPU training trials.
FORCE_FREEZE_BENCHMARK = False
FREEZE_RESULT = freeze_bench.run(
    FREEZE_PLAN, enabled=RUN_FREEZE_BENCHMARK, force=FORCE_FREEZE_BENCHMARK)
````

## Cell 46 — code — `freeze-speed-results`

````python
FREEZE_ESTIMATE_EPOCHS = 17  # Change this and rerun only this cell for another epoch budget.
FREEZE_SPEED_REPORT = None
if FREEZE_RESULT is None:
    print("Enable the new benchmark cell first; earlier training cells do not need to run.")
else:
    FREEZE_SPEED_REPORT = freeze_bench.summarise(
        FREEZE_PLAN, FREEZE_RESULT, estimate_epochs=FREEZE_ESTIMATE_EPOCHS)
    print("Benchmark completion:", FREEZE_RESULT["status"])
    print("Calibration uses your saved steady training and validation times; it assumes comparable laptop conditions.")
    if not FREEZE_SPEED_REPORT["summary"].empty:
        display(FREEZE_SPEED_REPORT["summary"][[
            "variant", "completed_repeats", "seconds_per_optimizer_update", "measured_images_per_second",
            "direct_train_minutes_per_epoch", "calibrated_train_minutes_per_epoch",
            "unchanged_validation_minutes_per_epoch", "calibrated_total_minutes_per_epoch",
            "estimated_epochs", "estimated_steady_hours", "training_time_reduction_percent",
            "whole_epoch_time_reduction_percent", "max_peak_allocated_mib", "trainable_parameters", "frozen_parameters"
        ]].round(3))
        print("Paired repeat results; agreement in direction matters. These are not confidence intervals:")
        display(FREEZE_SPEED_REPORT["paired"].round(3))
        print("Individual trial checks and precision:")
        display(FREEZE_SPEED_REPORT["trials"].reindex(columns=[
            "label", "status", "precision", "optimizer_updates_completed", "mean_update_seconds",
            "peak_allocated_mib", "max_temperature_c", "frozen_weights_unchanged",
            "frozen_prefix_output_requires_grad", "reason"]).round(3))
        import matplotlib.pyplot as plt
        fit_times = FREEZE_SPEED_REPORT["summary"]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(fit_times.variant, fit_times.calibrated_train_minutes_per_epoch, label="Training")
        ax.bar(fit_times.variant, fit_times.unchanged_validation_minutes_per_epoch,
            bottom=fit_times.calibrated_train_minutes_per_epoch, label="Validation (historical, unchanged)")
        ax.set(ylabel="Estimated minutes per epoch", title="Historically calibrated steady-epoch estimate")
        ax.legend(); fig.tight_layout()
        freeze_figure = FREEZE_PLAN.directory / "epoch_time_estimate.png"
        fig.savefig(freeze_figure, dpi=130); plt.close(fig)
        display(Image(filename=str(freeze_figure)))
    for freeze_note in FREEZE_SPEED_REPORT["notes"]:
        print("-", freeze_note)
    print("Detailed results:", FREEZE_PLAN.directory)
````

## Cell 47 — markdown — `freeze-speed-interpret`

````markdown
### How to use the estimate

- `seconds_per_optimizer_update` includes all four mini-batches, backward passes, the optimizer and EMA. Warm-up updates are excluded. Higher images/second is better.
- `direct_train_minutes_per_epoch` scales the short trial to the saved **954 updates / 15,264 draws**. It can differ from the full run because a brief subset, cache state and synchronization differ.
- `calibrated_train_minutes_per_epoch` applies the measured frozen/unfrozen time ratio to your saved stable training time. Adding the unchanged historical validation time gives `calibrated_total_minutes_per_epoch`.
- `estimated_steady_hours` multiplies that total by `FREEZE_ESTIMATE_EPOCHS`. It excludes startup/checkpoint overhead and does not predict early stopping or the stalls seen in some original epochs. Changing the epoch budget only needs the results cell rerun.
- A single pair is a quick screen. If the saving appears worthwhile, use two opposite-order repeats to check it. Opposite directions or a very small saving mean the timing evidence is weak. A repeat range is not a statistical confidence interval.
- Freezing does not avoid the encoder's forward pass, and validation remains unchanged. A sizeable training-stage gain can therefore give a smaller whole-epoch gain.
- This tests **speed only**. Keep mild freezing only if a later validation comparison protects per-source AP/AP75, ChimpACT overlap recall and PanAf small-animal recall. The current targeted-crop proposal is not enabled by this section.

These cells leave the original notebook cells, saved training checkpoint, split and labels unchanged. Only isolated benchmark metadata, timings, logs and figures are written.
````

## Cell 48 — markdown — `context-crop-intro`

````markdown
## 15. Next training experiment: targeted crop and context augmentation

**Run only this new section, in order, using the `cvdl` kernel.** Earlier training and evaluation cells do not need to run again. The experiment has its own folder: `merged512_v3_contextcrop20_v1`.

The question is whether a modest number of closer, varied-context training views improves small-chimp and overlapping-chimp detection on unseen recording groups. It may reduce dependence on familiar backgrounds. This is a hypothesis to test; augmentation does not guarantee less overfitting or recover visual evidence hidden by severe occlusion.

We will **keep the model trainable**. The longer, repeated freezing benchmark showed only a small saving, so freezing is not part of this experiment. Start afresh from the **same generic RF-DETR Small weights** as the baseline, rather than continuing the baseline's epoch-12 checkpoint. Recovery from this experiment's own saved checkpoint is automatic.

| Setting | This experiment |
|---|---|
| Data | Exact frozen v3 training pool and validation frames; recording groups preserved |
| Input / batches | 512; training batch 4 × accumulation 4 = effective 16; validation batch 8 |
| Sampling | Same seed 42, source-balanced replacement sampler; 15,264 draws per epoch; coverage tracked |
| Maximum epochs | **30 total, including resumed epochs** |
| Early stopping | Eligible from epoch **6**; patience 5; meaningful improvement 0.001 AP |
| Selection | Best EMA checkpoint by the existing equal-source mean validation AP50–95 |
| Optimization | Same learning rates, scheduler, weight decay and EMA as the 512 baseline |
| Change | Attempt a safe targeted crop on **20% of training draws**; other draws use native augmentation |

**Review notes:** P3 chimps are visible at **frame 17**. You consider **G2 fine**. These findings are recorded in the experiment notes; no frozen labels are edited. Earlier P3 frames have not been newly adjudicated here. Validation remains the source's native annotation benchmark, so visually real but unlabelled animals can still count as false positives.
````

## Cell 49 — markdown — `context-crop-setup-help`

````markdown
### 15.1. Configure the isolated experiment

This cell loads and verifies the saved 512 baseline's frozen manifest, initialization and environment. It creates new metadata, without exporting videos again or starting GPU training. Keep the experiment name/settings fixed when resuming; a changed recipe needs a new experiment name.

All expensive actions below have their own switch, initially `False`. A saved baseline prediction cache will be reused for the later comparison.
````

## Cell 50 — code — `context-crop-setup`

````python
from pathlib import Path
import importlib
import json
import sys
import pandas as pd
from IPython.display import display, Image

CROP_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "notebooks/video_pipeline").is_dir())
if str(CROP_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(CROP_ROOT / "notebooks"))
from video_pipeline import rfdetr_context_crop as context_crop
from video_pipeline import rfdetr_merged as crop_merged
from video_pipeline import rfdetr_merged_data as crop_data
from video_pipeline.pilot import plot_pilot
context_crop = importlib.reload(context_crop)

CROP_EXPERIMENT = "merged512_v3_contextcrop20_v1"
CROP_BASELINE = "merged512_v3_draw75_v1"
CROP_DIR, CROP_CONFIG, CROP_ROWS, CROP_PRETRAINED = context_crop.configure(
    CROP_ROOT, baseline_name=CROP_BASELINE, name=CROP_EXPERIMENT)
CROP_BASELINE_DIR = crop_merged.artifact_dir(CROP_ROOT, CROP_BASELINE)
CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)

display(crop_data.frame_counts(CROP_ROWS))
display(pd.DataFrame([
    {"setting": "Resolution", "value": CROP_CONFIG["resolution"]},
    {"setting": "Training draws / epoch", "value": CROP_CONFIG["sampler"]["epoch_draws"]},
    {"setting": "Maximum epochs", "value": CROP_CONFIG["stopping"]["max_epochs"]},
    {"setting": "First early-stopping check", "value": CROP_CONFIG["stopping"]["first_eligible_epoch"]},
    {"setting": "Crop attempt probability", "value": CROP_CONFIG["crop_policy"]["probability"]},
]))
print("Experiment:", CROP_DIR)
print("Generic initialization:", CROP_PRETRAINED)
print("P3:", CROP_CONFIG["review_notes"]["P3"])
print("G2:", CROP_CONFIG["review_notes"]["G2"])
````

## Cell 51 — markdown — `context-crop-preview-help`

````markdown
### 15.2. Inspect the crop policy before training

The sampler still draws from the **entire** training pool with the same source balance. On 20% of draws, the policy attempts a closer view around either a small box (shorter side below 64 pixels at the normal 512 input size) or a connected group of substantially overlapping boxes. Geometry is only a proxy for difficult examples; it is not an age or occlusion label.

The crop retains the whole selected overlap group, uses variable context margins, approximately preserves the original aspect ratio and excludes very tight/near-full-frame windows. It rejects crops that newly truncate **any annotated box**. Other chimps may be fully outside the crop. If no safe candidate exists, the draw falls back to the original pipeline. Therefore **20% attempted is not 20% actually applied**; the table below estimates the applied fraction from the first 512 sampled draws.

For an applied crop, the native random resize/crop branch is replaced by the targeted crop and resize to 512. The usual horizontal flip and normalization remain; it does not crop a second time. Original-resolution JPEG decoding retains detail before zooming. All other draws use the native pipeline. Validation preprocessing is unchanged.

The examples deliberately force successful crops to make them inspectable; they do not represent the expected frequency. Green boxes are ground truth, orange is the crop window. Check that the crops keep useful context and whole overlapping animals. This CPU preview loads only a few cached JPEGs.
````

## Cell 52 — code — `context-crop-preview`

````python
CROP_PREVIEW_RATES, CROP_PREVIEW_PATH = context_crop.policy_preview(
    CROP_ROWS, CROP_CONFIG["crop_policy"], CROP_CONFIG["seed"], CROP_DIR / "figures/preflight")
display(CROP_PREVIEW_RATES.round(3))
display(Image(filename=str(CROP_PREVIEW_PATH)))
print("Preview saved:", CROP_PREVIEW_PATH)
````

## Cell 53 — markdown — `context-crop-smoke-help`

````markdown
### 15.3. Prepare the shared export and run a brief interface check

Set `CROP_PREPARE_DATA=True` once. This verifies the existing exported JPEGs and writes this experiment's COCO indexes pointing to them. It does **not** decode all videos or duplicate the image store. Reading/hash verification can still take a few minutes on this laptop; rerunning is safe.

Then set `CROP_RUN_SMOKE=True`. The optional smoke check uses **16 training frames, 8 validation frames, 32 draws × 2 epochs** in a separate `_smoke` folder. It stops after epoch 1, rebuilds the trainer, resumes epoch 2, checks recovery state and reloads the selected EMA checkpoint. It tests interfaces/recovery, not model quality. Expect startup overhead plus a brief GPU run, rather than full epochs. A passed result is reused if this cell is rerun.
````

## Cell 54 — code — `context-crop-smoke`

````python
CROP_PREPARE_DATA = False  # Set True to verify/reuse the existing exported images.
CROP_RUN_SMOKE = True     # Set True to run/reuse the isolated stop/resume test.

if CROP_PREPARE_DATA:
    context_crop.prepare_export(CROP_DIR, CROP_CONFIG, CROP_ROWS)
    print("Shared export ready.")
else:
    print("Export preparation disabled. Enable it before the first full training session.")

if CROP_RUN_SMOKE:
    CROP_SMOKE_DIR = context_crop.smoke_check(CROP_ROOT, CROP_CONFIG, CROP_ROWS, CROP_PRETRAINED)
    print("Smoke artifacts:", CROP_SMOKE_DIR)
else:
    print("Smoke test disabled.")
````

## Cell 55 — markdown — `context-crop-train-help`

````markdown
### 15.4. Train, stop cleanly and resume

Set `CROP_RUN_TRAIN=True` after inspecting the preview and preparing the export. Training starts from the same generic initialization; later invocations automatically resume **this experiment's** `last.ckpt`. A finished/early-stopped run is reused. Progress bars show training and validation.

**Saving:** after every completed training **and validation** epoch, the existing atomic checkpoint mechanism saves model/EMA, optimizer, scheduler, RNG, early-stopping state, sampling coverage and crop audit state. The selected best EMA is saved separately. Histories, estimated remaining time and crop application summaries are updated alongside it.

**Planned breaks:** optionally set `CROP_SESSION_HOURS` to a positive number, or `CROP_STOP_AFTER_EPOCH` to an absolute future epoch. These limits finish the current epoch and validation, save, then stop. They are session controls; they do not reduce the 30-epoch experiment budget or change its recipe. The time limit can be exceeded by the remaining epoch and validation time.

**Unplanned stop:** a kernel interruption, crash or shutdown resumes from the **last completed epoch** and repeats the unfinished epoch. Work before the first completed checkpoint is not recoverable. This does not claim exact mid-epoch recovery. Leave time for the checkpoint write before closing the kernel.

For an on-demand clean stop while the kernel is busy, create the empty `STOP_AFTER_EPOCH` file at the path printed below using a terminal/file manager. The trainer checks it after the next epoch checkpoint. An ordinary queued notebook cell cannot signal a busy kernel immediately. Clear the marker with the control cell before resuming.
````

## Cell 56 — code — `context-crop-stop-control`

````python
# This control cell can also be rerun after restarting the kernel and section 15.1.
CROP_STOP_REQUEST = None  # None: inspect; "request": create marker; "clear": remove marker.
CROP_STOP_MARKER = CROP_DIR / "STOP_AFTER_EPOCH"
if CROP_STOP_REQUEST == "request":
    context_crop.request_stop(CROP_DIR)
elif CROP_STOP_REQUEST == "clear":
    CROP_STOP_MARKER.unlink(missing_ok=True)
elif CROP_STOP_REQUEST is not None:
    raise ValueError('Use None, "request", or "clear".')
print("Stop marker:", CROP_STOP_MARKER)
print("Pending stop request:", CROP_STOP_MARKER.exists())
# This command can be pasted into a separate PowerShell terminal DURING training.
print("PowerShell clean-stop command:")
print("New-Item -ItemType File -Force -Path '" + str(CROP_STOP_MARKER).replace("'", "''") + "'")
````

## Cell 57 — code — `context-crop-train`

````python
CROP_RUN_TRAIN = True          # Set True to start/resume this new experiment.
CROP_SESSION_HOURS = None       # Example: 2.0; checked after each completed epoch.
CROP_STOP_AFTER_EPOCH = None    # Example: 3; total completed epochs, not 3 additional epochs.

CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if CROP_RUN_TRAIN:
    context_crop.train(CROP_RUN, CROP_ROWS, CROP_DIR, CROP_PRETRAINED,
                       session_hours=CROP_SESSION_HOURS, stop_after_epoch=CROP_STOP_AFTER_EPOCH)
    CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
else:
    print("Training disabled. Enable CROP_RUN_TRAIN when ready.")
print("Recovery checkpoint:", CROP_RUN.latest)
print("Selected best EMA:", CROP_RUN.best)
````

## Cell 58 — markdown — `context-crop-progress-help`

````markdown
### 15.5. Inspect training progress and actual augmentation use

This cell reads saved history; it does not run inference or training. Rerun after a clean session stop or after training finishes. AP uses a 0–1 scale, so a 0.01 change is one percentage point. Compare source-specific validation AP as well as the equal-source mean; pooled scores alone are dominated by the larger PanAf validation set.

The loss plot is useful for trends, but training now sees altered crops and validation does not. A smaller train–validation loss gap alone cannot establish improvement. Compare the **best selected validation checkpoint**, localization/AP75, source-specific recall and difficult cases. The actual crop-rate table checks whether enough safe crops were applied to test the idea. `retained` in the detailed crop CSV refers to the targeted-crop decision, before any ordinary fallback augmentation.
````

## Cell 59 — code — `context-crop-progress`

````python
import matplotlib.pyplot as plt

CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if CROP_RUN.history:
    plot_pilot(CROP_RUN, CROP_DIR / "figures")
    CROP_HISTORY = pd.DataFrame(CROP_RUN.history)
    CROP_BASELINE_HISTORY = pd.read_csv(CROP_BASELINE_DIR / "models/rfdetr_small/pilot_history.csv")
    display(CROP_HISTORY.tail(8).round(4))
    crop_metric = "val_AP50_95"
    crop_available = [c for c in [crop_metric, "chimpact_AP50_95", "panaf500_chimp_AP50_95"]
                      if c in CROP_HISTORY and c in CROP_BASELINE_HISTORY]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for crop_label, crop_history in [("Baseline 512", CROP_BASELINE_HISTORY), ("Targeted crop", CROP_HISTORY)]:
        for crop_column in crop_available:
            axes[0].plot(crop_history.epoch, crop_history[crop_column],
                         label=f"{crop_label}: {crop_column}")
        axes[1].plot(crop_history.epoch, crop_history.train_loss, label=crop_label + " train")
        axes[1].plot(crop_history.epoch, crop_history.val_loss, "--", label=crop_label + " val")
        axes[2].plot(crop_history.epoch, (crop_history.train_seconds + crop_history.val_seconds) / 60,
                     label=crop_label)
    for crop_ax, crop_title, crop_ylabel in zip(axes, ["Validation AP by epoch", "Native loss trends", "Training + validation time"],
                                               ["AP (0–1)", "Loss", "Minutes"]):
        crop_ax.set(title=crop_title, xlabel="Completed epoch", ylabel=crop_ylabel)
        crop_ax.grid(alpha=.2); crop_ax.legend(fontsize=7)
    CROP_CURVE_PATH = CROP_DIR / "figures/baseline_crop_history.png"
    fig.savefig(CROP_CURVE_PATH, dpi=130); plt.show(); plt.close(fig)
else:
    print("No completed training epochs yet.")

CROP_AUDIT_PATH = CROP_DIR / "crop_audit/application_by_epoch.csv"
if CROP_AUDIT_PATH.exists() and CROP_RUN.history:
    display(pd.read_csv(CROP_AUDIT_PATH).tail(12).round(3))
    print("Per-draw crop rectangles and fallback reasons:", CROP_DIR / "crop_audit")
print("Coverage ledgers:", CROP_DIR / "sampling")
print("Time estimates:", CROP_RUN.directory / "time_estimate.json")
````

## Cell 60 — markdown — `context-crop-evaluation-help`

````markdown
### 15.6. Compare the selected EMA against the 512 baseline

Run this after the experiment finishes. Set `CROP_RUN_VALIDATION=True` once to evaluate the **new selected EMA** on all frozen validation frames. This is an additional full validation pass and can take substantial time; it is not necessary after every epoch/session. Keep it `False` to reuse compatible saved predictions. The baseline uses its existing cache and is never retrained here. Neither training nor this comparison uses held-out test data.

The checkpoints are selected independently under the same validation rule, so they can come from different epochs. Look for higher source-mean AP50–95 and AP75 without a substantial regression on either source. At the fixed 0.5 operating threshold, inspect FP/FN and recall; a few qualitative improvements do not outweigh broad regressions. The new metrics folder includes `frame_errors.csv` and `per_video.csv` for follow-up inspection using the existing viewer.

Afterward, rerun the section-13 fit diagnostic **pointing to the new experiment/checkpoint**, using the same fixed training subset, validation preprocessing and scoring settings as before. Do not mutate the old baseline's saved plan. That provides a comparable augmentation-free train-versus-validation check. The same P3/G2 notes apply when reviewing native-label mismatches. Keep the test set untouched while choosing the next iteration.

A single-seed ablation can support a practical next decision; small metric differences may be run variability. Training may take slightly longer per draw because targeted views decode original JPEG detail. Use actual epoch times above before projecting a full 30-epoch budget. Do not add freezing, label changes or extra reweighting to this run: that would change the question being tested.
````

## Cell 61 — code — `context-crop-evaluation`

````python
CROP_RUN_VALIDATION = True  # Full validation inference for the new selected EMA.
CROP_REFRESH_VALIDATION = False
CROP_PREDICTIONS, CROP_COMPARISON = {}, pd.DataFrame()
CROP_RUN = context_crop.status(CROP_DIR, CROP_CONFIG)
if not CROP_RUN.best.exists():
    print("No selected checkpoint yet; evaluation is pending.")
elif not CROP_RUN.progress.finished:
    print("Training has not finished. Use the epoch history for now; compare selected checkpoints after completion.")
else:
    CROP_PREDICTIONS, CROP_COMPARISON = context_crop.evaluate(
        CROP_CONFIG, CROP_ROWS, CROP_DIR, run=CROP_RUN_VALIDATION, refresh=CROP_REFRESH_VALIDATION)
    if not CROP_COMPARISON.empty:
        display(CROP_COMPARISON.reindex(columns=["model", "scope", "frames", "AP50_95", "AP50", "AP75",
                                                "precision50", "recall50", "TP", "FP", "FN"]).round(4))
        if set(CROP_PREDICTIONS) == {"baseline_512", "contextcrop_512"}:
            crop_pivot = CROP_COMPARISON.pivot(index="scope", columns="model", values=["AP50_95", "AP50", "AP75"])
            crop_delta = pd.DataFrame({m + "_delta_pp": 100 * (crop_pivot[m]["contextcrop_512"] - crop_pivot[m]["baseline_512"])
                                       for m in ["AP50_95", "AP50", "AP75"]})
            print("Candidate minus baseline, percentage points:")
            display(crop_delta.round(3))
            crop_delta.to_csv(CROP_DIR / "metrics/baseline_delta_percentage_points.csv")
    print("Comparison and error-navigation CSVs:", CROP_DIR / "metrics")
````

## Cell 62 — code — `080340a5`

````python
````

