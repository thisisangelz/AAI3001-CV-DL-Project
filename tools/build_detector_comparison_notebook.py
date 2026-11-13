"""Author the readable notebook; never launches training."""
import hashlib
import json
from pathlib import Path
import textwrap

cells=[]
def cell(kind,text):
    text=textwrap.dedent(text).strip()+'\n'
    c=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True),
           id=hashlib.sha256((str(len(cells))+text).encode()).hexdigest()[:12])
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
def md(s):cell('markdown',s)
def code(s):cell('code',s)

md('''
# Detector comparison — seven configurations on Chimp Merge v3
Compare **YOLO26 n/s/m**, **Faster R-CNN MobileNetV3-Large FPN / ResNet-50 FPN v2**,
and **RF-DETR Nano / Small** on the same frozen ChimpACT + PanAf development images.

The question is which detector provides useful chimp localization and recall within our
training-time, processing-time and memory budget. This notebook trains detection only.
All boxes represent **chimpanzee**, regardless of behavior. Focal-only ChimpBehave is excluded.

**First run:** select one model, run decoded preflight and verify images, obtain its released
weights, then run its small smoke test before enabling training. Full training, downloads,
smoke training, inference and latency measurements are explicit switches. Running all cells
with defaults does not start a long GPU job. Generated files stay in this notebook's
`work/detector_model_comparison_artifacts/<EXPERIMENT_NAME>/` directory.
''')
md('''
## 1. What is controlled, and what can differ?
This is a **controlled baseline using native detector losses**, implemented in a shared
PyTorch loop. All seven configurations use square RGB resize, deterministic horizontal
flip, the same epoch draw sequence, effective batch size, validation set and COCO evaluator.
There is no mosaic, mixup, multiscale, crop augmentation, EMA or architecture-specific warmup.
This makes the experiment explicit; it is not a reproduction of each author's best recipe.
Library/model versions, released initialization hashes and the actual family recipes are saved.

YOLO26 uses both native training heads and its progressive loss schedule, then evaluates the
one-to-one head without NMS. Faster R-CNN retains its native proposals, normalization and NMS.
RF-DETR retains its native grouped matching/loss and normalization. Their raw loss magnitudes
are not comparable. Model selection uses the **equal-source mean of ChimpACT/PanAf COCO AP50–95**.

Faster R-CNN's backbone change is a configuration comparison, not pure width/depth scaling.
An existing RF-DETR run used a different recipe/EMA and is a separately labelled reference;
it must not silently replace a matched run in this size ablation.
''')
code('''
from pathlib import Path
import copy
import importlib
import json
import sys
import pandas as pd
from IPython.display import display, Image

HERE = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in [HERE, *HERE.parents]
    if (p / "notebooks/video_pipeline/detector_benchmark.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open this notebook inside the project.")
sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
bench = importlib.reload(bench)
''')
md('''
## 2. Experiment identity and switches
Use a fresh experiment name when changing data, resolution, recipe, model batch/LR, precision,
library versions or helper code. Resumes refuse incompatible settings. Dataset edits require
a new merged release and experiment; an ongoing run stays pinned to its original data.

The existing `merged640_v3_v1` export supplies **20,326 training / 22,044 validation images**.
Images are shared read-only; do not delete that image store. `IMAGE_ROOT_OVERRIDE` can point
at an identical relocated JPEG directory, verified against the original ledger. Other v3
detector exports can be selected through `DATA_REFERENCE_DIR`; the exact manifest is pinned.
''')
code('''
EXPERIMENT_NAME = "seven_models_512_v1"
OUTPUT_ROOT = PROJECT_ROOT / "notebooks/work/detector_model_comparison_artifacts" / EXPERIMENT_NAME
DATA_REFERENCE_DIR = PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1"
IMAGE_ROOT_OVERRIDE = None   # Optional relocated shared data/images directory.
DEVICE = "cuda"
SELECTED_MODELS = ["yolo26s"]   # Run sequentially; expand after inspecting the pilot.

CONFIG = copy.deepcopy(bench.DEFAULTS)
CONFIG.update(resolution=512, max_epochs=30, draws_per_epoch=15264,
              effective_batch=16, val_batch=4, workers=0, precision="fp32")
# Optional physical-batch overrides, e.g. {"yolo26m": {"batch": 2}}.
# Each physical batch must divide effective_batch. Changes require a new experiment name.
MODEL_OVERRIDES = {}

VERIFY_IMAGE_HASHES = True
RUN_PREFLIGHT = True
DOWNLOAD_WEIGHTS = False
RUN_SMOKE = False
RUN_TRAIN = False
RUN_EVALUATION = False
RUN_LATENCY_BENCHMARK = False
RUN_PREVIEWS = False
SESSION_HOURS = 2.0          # Whole notebook queue; checked after each complete epoch.
STOP_AFTER_EPOCH = None      # Total committed epochs; useful for a short pilot.
FP_PER_FRAME_BUDGET = 0.20   # Example validation operating-point requirement; choose deliberately.

assert EXPERIMENT_NAME and all(c.isalnum() or c in "_-" for c in EXPERIMENT_NAME)
assert set(SELECTED_MODELS) <= set(bench.MODELS) and SELECTED_MODELS
for key, overrides in MODEL_OVERRIDES.items():
    assert key in bench.MODELS and set(overrides) <= {"batch", "lr"}
    bench.MODELS[key].update(overrides)
bench.validate_config(CONFIG)
RUNTIME = bench.environment(OUTPUT_ROOT, CONFIG["seed"])
bench.configure_suite(OUTPUT_ROOT, CONFIG)
print(json.dumps(RUNTIME, indent=2))
display(pd.DataFrame(bench.MODELS).T)
print("Outputs:", OUTPUT_ROOT)
''')
md('''
## 3. Frozen data, source permissions and image integrity
The saved reference manifest and immutable v3 master are checked before selection. True test
and unresolved holdout footage are excluded. Native benchmark permission accepts original
ChimpACT/PanAf full-scene annotations while preserving manual approval flags; zero approval
does not become a claimed human review. ChimpBehave requires reviewed full-scene coverage.

This notebook never uses the action16 crop view. It trains on complete individual images.
The full JPEG hash verification can take time; it checks the reusable image store without
copying it. Skipping it is an explicit reduction of this run's integrity checks.
''')
code('''
FRAMES, DATA_PIN = bench.load_pool(PROJECT_ROOT, OUTPUT_ROOT, DATA_REFERENCE_DIR)
FRAMES = bench.relocate_images(FRAMES, IMAGE_ROOT_OVERRIDE)
TRAIN = FRAMES.loc[FRAMES.split.eq("train")].reset_index(drop=True)
VAL = FRAMES.loc[FRAMES.split.eq("val")].reset_index(drop=True)
assert set(TRAIN.component_uid).isdisjoint(VAL.component_uid)
assert not FRAMES.split.isin(["test", "holdout"]).any()
display(bench.data.frame_counts(FRAMES))
print("Build:", DATA_PIN["build"])
print("Annotation policy:", DATA_PIN["dataset"]["annotation_policy"])
if VERIFY_IMAGE_HASHES:
    verification = bench.verify_images(FRAMES, DATA_REFERENCE_DIR)
    bench.atomic_json(verification, OUTPUT_ROOT / "image_verification.json")
    print("Verified shared image payloads:", verification["images"])
else:
    print("Shared image checksum verification explicitly skipped.")
''')
md('''
## 4. Decoded ground truth before training
Check representative original frames, including empty and crowded images from both sources.
The preview helper retrieves exact source presentation timestamps. If videos have moved,
review the verified shared JPEGs directly instead. A few correct examples do not certify all
annotations. Resolve suspicious geometry before investing in a full run.
''')
code('''
if RUN_PREFLIGHT:
    PREFLIGHT_PATHS = bench.data.preflight(FRAMES, OUTPUT_ROOT / "preflight")
    for path in PREFLIGHT_PATHS:
        display(Image(filename=str(path)))
else:
    print("Decoded preflight disabled.")
''')
md('''
## 5. Released initialization weights
Use the released COCO-pretrained weights for each configuration, then replace its detection
head for one foreground class. This is fine-tuning; do not initialize from a chimp-trained
checkpoint that may have seen current validation/test recordings.

Existing released weights are reused read-only where found. Missing weights are downloaded
only when `DOWNLOAD_WEIGHTS=True`; no package is installed. Download once, then disable the
switch. The training identity fingerprints the actual initialization file.
''')
code('''
WEIGHTS = bench.weight_paths(PROJECT_ROOT, OUTPUT_ROOT)
display(pd.DataFrame([{"model": key, "available": path.is_file(), "path": str(path)}
                      for key, path in WEIGHTS.items()]))
if DOWNLOAD_WEIGHTS:
    bench.download_weights(WEIGHTS, SELECTED_MODELS)
else:
    print("Downloads disabled. Missing selected weights must be obtained before training.")
''')
md('''
## 6. Small interface smoke test
Opt in to one optimizer step and prediction on real frames. This checks RGB/tensor shape,
one-class labels (Faster R-CNN uses foreground 1 internally), empty-target handling and finite
loss. It uses the selected model's released initialization, not a long training budget.
Smoke results do not indicate convergence or accuracy. Full runs always reload initialization.
''')
code('''
if RUN_SMOKE:
    import gc
    import torch
    smoke_results = []
    chosen = pd.concat([TRAIN.head(1), TRAIN.loc[TRAIN.num_chimps.eq(0)].head(1)]).drop_duplicates("sample_id")
    if len(chosen) < 2:
        chosen = TRAIN.head(2)
    for key in SELECTED_MODELS:
        bench.seed_all(CONFIG["seed"])
        adapter = bench.Adapter(key, CONFIG, WEIGHTS[key], device=DEVICE)
        optimizer = adapter.optimizer()
        images, boxes, _ = bench.collate([bench.Frames(chosen, CONFIG["resolution"])[i] for i in range(len(chosen))])
        adapter.model.train()
        loss = adapter.loss(images, boxes)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        predictions = adapter.predict(images)
        smoke_results.append({"model": key, "finite_loss": float(loss.detach()),
                              "images": len(predictions), "parameters": sum(p.numel() for p in adapter.model.parameters())})
        del adapter, optimizer, loss, predictions
        gc.collect()
        if DEVICE.startswith("cuda"):
            torch.cuda.empty_cache()
    display(pd.DataFrame(smoke_results))
    bench.atomic_json(smoke_results, OUTPUT_ROOT / "smoke_results.json")
else:
    print("Smoke training disabled.")
''')
md('''
## 7. Sampling, optimization and stopping
Every model receives the same **15,264 source-balanced replacement draws per epoch** using
seed + epoch, with an effective batch of 16. The complete pool is retained; sampling does
not guarantee every image is seen in one epoch. The ordered draw hash and unique-frame count
are recorded. Equal epochs therefore mean equal sampled exposure within this suite, rather
than equal hardware cost. All validation images are evaluated each epoch.

Starting family recipes: YOLO AdamW LR 0.001; Faster R-CNN SGD LR 0.005/momentum 0.9;
RF-DETR AdamW LR 0.0001 and backbone LR 0.00001. All use weight decay 0.0001, gradient
clipping and a recorded epoch-15 LR drop. These are starting recipes, not equally tuned optima.
Tune with comparable validation/tuning budgets before declaring an architectural winner.

Select the raw highest source-macro AP checkpoint. Meaningful-improvement patience starts
after epoch 5, patience 5, delta 0.001, maximum 30 epochs. Live weights are evaluated; there
is no hidden EMA advantage. The notebook saves native within-model loss, source AP, learning
rates, draw exposure, training/validation wall time and peak allocated/reserved CUDA memory.
''')
code('''
display(pd.DataFrame([{"model": key, **bench.MODELS[key],
                      "effective_batch": CONFIG["effective_batch"],
                      "accumulation": CONFIG["effective_batch"] // bench.MODELS[key]["batch"]}
                     for key in SELECTED_MODELS]))
display(pd.DataFrame([bench.state(OUTPUT_ROOT, key) for key in bench.MODELS]))
''')
md('''
## 8. Train, resume or reuse — sequential queue
Set `RUN_TRAIN=True`. Select one model first; later select all seven if desired. A matching
finished run is reused. Each model owns `last.pt` (model/optimizer/scheduler/scaler/RNG/history)
and `best.pt`. Interrupting a partial epoch preserves the last committed epoch; rerun the same
cells to restart that incomplete epoch. Sidecars are repaired from the committed checkpoint.

`SESSION_HOURS` is a queue budget checked after complete epochs, so an epoch may exceed it.
`STOP_AFTER_EPOCH` is a total epoch count, not extra epochs. You can also create an empty
`models/<model>/STOP` file during training; it is checked before the next epoch. Delete the
file before resuming. Errors are saved in `queue_log.json`; other models can continue.

For CUDA out-of-memory, use a new experiment with a smaller physical batch that divides the
effective batch. Nothing silently changes batch size/resolution or mixes incompatible runs.
''')
code('''
if RUN_TRAIN:
    import time
    import traceback
    queue_started = time.perf_counter()
    queue_log = []
    for key in SELECTED_MODELS:
        remaining = None if SESSION_HOURS is None else SESSION_HOURS - (time.perf_counter() - queue_started) / 3600
        if remaining is not None and remaining <= 0:
            print("Queue session budget reached; rerun later to continue.")
            break
        try:
            result = bench.fit(OUTPUT_ROOT, key, FRAMES, DATA_PIN, CONFIG, WEIGHTS[key],
                               device=DEVICE, session_hours=remaining, stop_after=STOP_AFTER_EPOCH)
            queue_log.append({"model": key, "result": result})
        except Exception as exc:
            traceback.print_exc()
            queue_log.append({"model": key, "error": str(exc), "traceback": traceback.format_exc()})
        bench.atomic_json(queue_log, OUTPUT_ROOT / "queue_log.json")
        display(bench.dashboard(OUTPUT_ROOT, fp_budget=FP_PER_FRAME_BUDGET))
else:
    print("Full training disabled.")
''')
md('''
## 9. Common COCO evaluation and validation operating points
Set `RUN_EVALUATION=True` after selected checkpoints exist. Predictions are mapped back to
original image coordinates, cached with checkpoint/config/sample fingerprints, and scored
with the same pycocotools evaluator. Every processed frame, including empty images and zero
predictions, is retained. AP uses a low score floor and max 100 detections for all models.
`AP_small=-1` means no valid small-object support, not a negative score.

The confidence sweep chooses the highest equal-source recall that meets the declared mean
FP/frame budget. Thresholds are chosen independently on validation; the same numeric score
does not mean the same operating point across architectures. Record the requirement before
selecting a winner. Test remains untouched by this notebook.
''')
code('''
PREDICTIONS = {}
for key in SELECTED_MODELS:
    records = bench.evaluate(OUTPUT_ROOT, key, FRAMES, CONFIG, device=DEVICE, run=RUN_EVALUATION)
    if records is not None:
        PREDICTIONS[key] = records
    else:
        print(key, "— no selected checkpoint/cached evaluation yet.")
COMPARISON = bench.dashboard(OUTPUT_ROOT, fp_budget=FP_PER_FRAME_BUDGET)
display(COMPARISON)
''')
md('''
## 10. Latency measured on the same machine
Opt in after training. The benchmark uses batch one, eager execution, explicit precision,
10 warmup calls and a deterministic sample from each source. CUDA is synchronized. Median,
95th percentile, model parameters, checkpoint size and peak allocated memory are saved.

Timing includes CPU resize/tensor conversion, transfer, model forward, native postprocessing
and return to CPU. JPEG decode is measured separately. These are **not end-to-end video,
tracking or classifier FPS**, and no TensorRT/ONNX claim is made. Rebenchmark every finalist
in the same session/backend/device. Dashboard scatter plots refuse mixed hardware/precision.
''')
code('''
LATENCY_FRAMES_PER_SOURCE = 100
LATENCY_WARMUP = 10
if RUN_LATENCY_BENCHMARK:
    for key in SELECTED_MODELS:
        if (OUTPUT_ROOT / "models" / key / "best.pt").is_file():
            display(pd.DataFrame([bench.benchmark(OUTPUT_ROOT, key, FRAMES, CONFIG, device=DEVICE,
                count=LATENCY_FRAMES_PER_SOURCE, warmup=LATENCY_WARMUP)]))
else:
    print("Latency measurement disabled.")
''')
md('''
## 11. Qualitative review and saved presentation plots
Inspect original-pixel overlays before choosing a winner: small/distant animals, interacting
groups, duplicates, missing chimps and false positives in empty frames. Green is native GT;
orange is detector output. The same threshold below is only for visual inspection.

`comparison.csv`, PNG/SVG plots and per-model histories/metrics remain available without a
kernel. Curves plot AP versus recorded training + validation hours. A stopped pilot must be
labelled as a pilot; a lower score after fewer hours does not establish inferior convergence.
''')
code('''
if RUN_PREVIEWS:
    for key, records in PREDICTIONS.items():
        path = bench.preview(OUTPUT_ROOT, key, VAL, records, threshold=0.5)
        display(Image(filename=str(path)))
COMPARISON = bench.dashboard(OUTPUT_ROOT, fp_budget=FP_PER_FRAME_BUDGET)
display(COMPARISON)
display(Image(filename=str(OUTPUT_ROOT / "comparison.png")))
for key in SELECTED_MODELS:
    curve = bench.training_plots(OUTPUT_ROOT, key)
    if curve is not None:
        display(Image(filename=str(curve)))
    diagnostic_path = OUTPUT_ROOT / "models" / key / "recall_diagnostics_at_050.csv"
    if diagnostic_path.is_file():
        display(pd.read_csv(diagnostic_path))
print("Saved table:", OUTPUT_ROOT / "comparison.csv")
''')
md('''
## 12. Existing RF-DETR results — explicitly different recipe
The old v3 RF-DETR Small run used native training augmentation, EMA and a different recipe.
It can be shown as an existing-system reference. Its old latency is not placed in the common
benchmark table: hardware/load/protocol may differ. A matched RF-DETR Small run in this suite
is needed to isolate architecture/size under the controlled recipe. Do not initialize from
the older ChimpACT-only checkpoint: v3 changed recording splits.
''')
code('''
EXISTING_RF_REFERENCE = PROJECT_ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1"
reference_metrics = EXISTING_RF_REFERENCE / "metrics/validation_detectors.csv"
if reference_metrics.is_file():
    reference_config = json.loads((EXISTING_RF_REFERENCE / "run_config.json").read_text())
    assert reference_config["dataset_identity"]["build_id"] == DATA_PIN["dataset"]["build_id"]
    assert reference_config["dataset"] == DATA_PIN["dataset"]["dataset_signature"]
    table = pd.read_csv(reference_metrics)
    table = table[[c for c in ["model", "scope", "AP50_95", "AP50", "AP75", "recall50"] if c in table]]
    display(table)
    print("Existing native-recipe/EMA reference; not a matched size-ablation row.")
else:
    print("Existing reference report not available; optional section skipped.")
''')
md('''
## 13. Reopening, requirements and final decision
Closing the kernel does not erase checkpoints, manifests, prediction caches, metrics, queue
errors, timing samples or plots. On reopening, run setup/data cells and leave costly switches
off to read existing results. Enable training to resume an interrupted matching run. Keep
released initialization weights and shared JPEGs available. Changing code/settings requires
a new experiment name; fresh CUDA bit identity is not guaranteed despite frozen inputs/seeds.

For the presentation, show source AP and source-macro AP, recall at the chosen FP budget,
latency median/p95, training/validation hours and VRAM. Select based on recorded-video
processing requirements. A detector benchmark alone does not establish full-pipeline speed
or tracking quality; test finalists through the same tracker/classifier on suitable footage.
Tune on validation, then freeze the choice and perform final held-out testing separately.

Downloads and artifacts are excluded from Git. Back up the benchmark folder separately;
keep notebook/helper/tests/docs in Git. No source annotations or merge approvals are edited.

Primary implementation references:
[YOLO26](https://docs.ultralytics.com/models/yolo26/),
[Ultralytics native model/loss](https://docs.ultralytics.com/reference/nn/tasks/),
[Torchvision fine-tuning](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html),
[RF-DETR custom training](https://rfdetr.roboflow.com/latest/learn/train/customization/).
''')
code('''
display(pd.DataFrame([bench.state(OUTPUT_ROOT, key) for key in bench.MODELS]))
print("Resume one model:", "SELECTED_MODELS=['yolo26s']; RUN_TRAIN=True")
print("Stop file example:", OUTPUT_ROOT / "models/yolo26s/STOP")
print("Outputs persist under:", OUTPUT_ROOT)
''')

p=Path(__file__).resolve().parents[1]/'notebooks/detector_model_comparison.ipynb'
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='cvdl',language='python',name='cvdl'),
    language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)
p.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print('Wrote',p,'cells',len(cells))
