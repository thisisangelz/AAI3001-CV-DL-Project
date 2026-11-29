# Running and reproducing Canopy

[README](../README.md) · [UI guide](../UI/README.md) · [Cloud guide](../deployment/space/README.md) · [Evidence guide](PROJECT_EVIDENCE.md)

Use the application to review video; use the focused notebooks to reproduce evaluations or training. Large weights, media, features and prediction caches are not a complete part of the Git checkout.

## What has been verified

As of 29 November 2026, the documentation audit inspected code, registries, retained detector reports and saved classifier outputs. No new training or detector/classifier inference generated the accuracy tables.

| Check | Status |
| --- | --- |
| Source/results, links, images and credentials | The [verification record](readme_support/verification.json) records the bounded checks and their scope. |
| Fresh install | **Not verified.** Commands below are intended instructions. |
| UI tests | **25/25 passed** after loading the existing real `imageio_ffmpeg` package from a local verification dependency folder (no installation). The initial environment lacked it. Configuration-handler calls passed; a TestClient attempt did not complete and was interrupted. No successful local HTTP/full-inference claim. [Record](readme_support/verification.json). |
| Current local model inference | **Not verified.** Referenced helper `notebooks/predict_privi_raw_video.py`, detector and final-head weights are absent. |
| Historical 24 November integration | The previous UI guide records 30 samples, 73 observations, five track segments and 27.6 seconds. That earlier baseline/cadence does not verify current v3 smoothing/every-frame inference or count biological animals. |
| Live cloud access | **Verified read-only:** homepage, `/healthz`, `/api/config` returned 200 on 29 November; [record](readme_support/cloud_status.json). **Inference not tested:** record commit/hashes and one real upload-to-export run. |

## Intended local setup

Use Python 3.12 and a fresh virtual environment; do not assume the checked-out machine's `.venv` is portable. From the repository root:

```sh
python --version
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r UI/requirements.txt
python -B UI/app.py
```

The CUDA line targets compatible NVIDIA systems. Use the CPU wheel index for CPU-only systems, including this CPU-oriented macOS path. Fresh-install compatibility is not verified here. Optional YOLO/RF-DETR profiles need additional [comparison dependencies](../requirements-detector-model-comparison.txt). Do not install every research requirement merely to inspect the dashboard.

The local adapter imports an absent helper. [Cloud staging](../deployment/space/stage.sh) retrieves it/supporting code from commit `e7083e68dc5aa9f5a80f2673e561964349e0839c`. `TODO_VERIFY_LOCAL_INFERENCE_HELPER`: restore the appropriate local dependency/imports during consolidation, then test it. This guide does not substitute fake predictions.

## Assets and configuration

Local weight paths resolve from `UI/`. Obtain authorised copies from **`TODO_VERIFY_ASSET_DOWNLOAD_LOCATION`**:

| Model | Path from repository root |
| --- | --- |
| Pose detector | `data/chimpact_pose_stage1_augmented.pth` |
| PriVi/logreg and ensemble | `notebooks/work/shared_privi/privi_original_with_epoch.pth`; `notebooks/work/v3_final_models/privi_logreg.pt` |
| VideoMAE and ensemble | `notebooks/work/v3_final_models/videomae_b_finetuned_all.pt` |
| MobileNet behaviour classifier | `notebooks/work/v3_final_models/mobilenet_v3_large_logreg.pt` |

Use the all-recordings VideoMAE weights, not a fold checkpoint. Match class order, head format and backbone metadata to the adapters. Some pretrained configs/weights download on first use. The optional native ChimpACT annotation demo additionally needs its known source video/label under `data/ChimpACT_release_v1/`.

Cloud [model entries](../deployment/space/models.json) use Hub filenames such as `detectors/fasterrcnn_mobile_best.pt`, `detectors/yolo26n_best.pt`, `detectors/rfdetr_small_merged512_best.pth` and `classifiers/…`. Hosting variables supply repository/revision. Record hashes and experimental lineage; generic names are insufficient.

`CANOPY_MODELS` selects an alternate local registry. Use filesystem paths there: standard local code does not resolve cloud Hub objects. Confirm overrides before claiming defaults. Tokens belong in environment/hosting secrets, never committed URLs or cells.

## Verification workflow

1. Start the app, open `http://127.0.0.1:8000` and `/api/config`. Local `/healthz` is absent; the cloud patch adds it. Configuration success is not model success.
2. Check enabled/ready profiles. Missing assets should remain unavailable.
3. Upload a short H.264 MP4 and confirm playback/frame timing.
4. Once dependencies/assets are restored, run a real profile through progress, completion, overlays, timeline and CSV export. Record commit, IDs, hashes, settings, device, time and memory.
5. Current cadence is one frame. `max_samples=30` therefore covers about 1.2 seconds at 25 fps, not the older 12-second smoke window. Use `null` for the full video; rerun after changing settings.
6. Distinguish the GT annotation demo, real predictions, track segments and biological identities. Exported durations are not accuracy metrics.

Run existing contracts with:

```sh
python -B -m unittest discover -s UI -p test_dashboard.py
```

Contract tests do not replace a real model smoke run. UI inference jobs are not checkpoint-resumed; completed run persistence is separate from resumable model training.

## Evaluation entry points

| Question | Notebook/prerequisites |
| --- | --- |
| Original detector/tracker baseline and choice | [E04](../notebooks/chimp_detector_tracker_baseline.ipynb), [comparison](../notebooks/chimp_detector_tracker_comparison.ipynb). Historical splits differ from v3. |
| Seven detectors | [Notebook](../notebooks/detector_model_comparison.ipynb), [guide](detector_model_comparison.md). Requires pinned v3 export/JPEG ledger and checkpoints. |
| External/gap check | [Notebook](../notebooks/mobilenet_external_evaluation.ipynb). Needs collaborator exports and verified complete-scene labels; inspected external data is development evidence. |
| Augmentation | [Comparison](../notebooks/mobilenet_augmentation_comparison.ipynb). Requires run bundles/control and pinned caches; received friend roots were under `notebooks/work2/chimp_aug/`. Update configuration after moving. Small reports are retained in `docs/detector_metrics_review/evidence/`. |
| Classifier backbones on the validation split | Heads [set 1](../notebooks/classifier_v3_phase_a_heads_set1.ipynb), [set 2](../notebooks/classifier_v3_phase_a_heads_set2.ipynb). CPU; reads the saved features. Superseded for decisions by recording CV. |
| Classifier selection | [Recording CV](../notebooks/classifier_v3_phase_a_cv_recordings.ipynb) (T4 about 1 h, CPU 1–3 h); [temporal heads](../notebooks/classifier_v3_temporal_heads.ipynb) (CPU). Requires aligned v3 manifests/feature caches. |
| Fine-tuning and combination | VideoMAE-B folds [1](../notebooks/classifier_v3_phase_a2_finetune_videomae_fold1.ipynb)–[4](../notebooks/classifier_v3_phase_a2_finetune_videomae_fold4.ipynb), [MViT-v2-S fold 1](../notebooks/classifier_v3_phase_a2_finetune_mvit_v2_s_fold1.ipynb) (T4, 2–4 h per fold, resumable), then the [pooled results and fold-model test](../notebooks/classifier_v3_phase_a2_finetune_test.ipynb). |
| Smoothing window | [Smoothing study](../notebooks/classifier_v3_temporal_smoothing.ipynb) (CPU, minutes) on the CV out-of-fold predictions; writes `notebooks/work/v3_temporal_smoothing/`. |
| Final classifier | [Unsmoothed test](../notebooks/classifier_v3_final_test.ipynb), [smoothed test](../notebooks/classifier_v3_final_test_smoothed.ipynb). Smoothing reuses saved probabilities, not new training; those large assets are not committed. |
| Classifier README tables and figures | `python tools/collect_classifier_evidence.py` copies the small result tables from the team Drive into `docs/classifier_review/evidence/` (with SHA-256 manifest); `python tools/build_classifier_figures.py` draws the charts from those tables (draw.io desktop for the diagrams); `python tools/build_classifier_examples.py` rebuilds the example frames and per-clip check from saved predictions and local ChimpACT videos. `python -m unittest tests.test_v3_classifier_app` checks the app's clip frames against all 46,978 training windows and its smoothing against the study. |

Read retained reports/saved outputs to check README values without expensive inference. Configured cache/Drive paths must be set on the target machine. They are descriptive pending final organisation, not guaranteed available.

## Training and recovery

- [Build/validate data](../data/chimp_merge_v3/build_merged_dataset.ipynb), [protocol](../data/chimp_merge_v3/PROTOCOL.md), [release validation](../data/chimp_merge_v3/VALIDATION.md). Preserve source terms, build identity, splits and task eligibility; do not interchange historical detector exports and later classifier views.
- [Detector benchmark](../notebooks/detector_model_comparison.ipynb), [RF-DETR merged training](../notebooks/chimp_rfdetr_merged_training.ipynb). Fresh generic initialization is required where an older checkpoint saw the new validation data.
- [Sampling](../notebooks/mobilenet_experiment_sampling.ipynb), [ranking](../notebooks/mobilenet_experiment_rankingloss.ipynb), [budget](../notebooks/mobilenet_experiment_budget.ipynb), [augmentation](../notebooks/mobilenet_augmentation.ipynb): read run constants/identity/recovery cells first. Restore setup after kernel restart. Full-state recovery/validation shards are experiment-specific; partial epochs may repeat.
- Classifier, in order: [features 1](../notebooks/classifier_v3_phase_a_extract_features_set1.ipynb) and [features 2](../notebooks/classifier_v3_phase_a_extract_features_set2.ipynb) (T4), [head CV](../notebooks/classifier_v3_phase_a_cv_recordings.ipynb), fine-tuning folds (above), [all-recording VideoMAE](../notebooks/classifier_v3_phase_a2_finetune_videomae_all.ipynb) (T4, 2–3 h), [final heads](../notebooks/classifier_v3_final_models.ipynb) (CPU, minutes; writes `final_models/index.csv`), then the final tests. Each notebook's first cells give its runtime, inputs and outputs. These use configured team Drive data/results under `ChimpACT_release_v1/classifier_v3_phase_a/full/`; record class order and feature alignment.

There is no universal command reproducing every experiment. Preserve initialization, data, sampler, updates, optimizer, checkpoint selection and evaluator before claiming a matched comparison. Use new run directories; do not overwrite historical checkpoints or silently optimize test performance.

## Optional cloud training

This is an optional maintainer workflow, not evidence of a completed full cloud
training run. The root README summarises its role; exact operational instructions
are retained here for recovery and reproducibility.

<details>
<summary>Runpod bundle, setup, benchmark and recovery commands</summary>

### RF-DETR v3 on a Runpod RTX 4090

This deployment keeps the original data and final results on the local computer.
The GPU Pod has **temporary container disk only**, with no persistent/network/global
volume. Stop/restart/termination can erase everything on the Pod. Copy results back
before stopping it. A running GPU and its temporary disk still incur charges.

The existing reviewed split, source-balanced sampler, 640 resolution, batch size 2,
gradient accumulation 8, seed 42 and 30-epoch budget are preserved. Only selected
ChimpACT and PanAf train/validation video files are uploaded. The complete immutable
v3 release metadata is included; held-out test videos are excluded. ChimpBehave
remains excluded from this detector experiment. The old ChimpACT model remains an
evaluation-only historical reference. Training starts from released RF-DETR weights.

Use the official Runpod PyTorch image as the host, then run `setup_linux.sh` to
create a separate Python 3.12 environment with the reviewed PyTorch 2.5.1 CUDA 11.8
and RF-DETR 1.11.2 versions. Do not use the image's default PyTorch 2.8 kernel.
The generated `constraints-linux.txt` freezes portable installed package versions;
the unrelated OpenTelemetry API/SDK mismatch in the local environment is resolved
by aligning the remote API to the SDK's version. Local packages are not changed.

From the project root on the local computer, using the existing `cvdl` environment:

```powershell
python tools/runpod/prepare_bundle.py --output <local-upload-folder>
```

`freeze_constraints.py` generates the dependency constraints using Python's first
resolved distributions, matching the active `cvdl` environment even if another
installation is also visible on `sys.path`. Run it with that environment when
intentionally refreshing package pins.

Transfer the archives listed in `archives.json`, verify their SHA-256 hashes, then
extract into `/workspace/chimp-project`. The archive shards allow completed uploads
to be reused if a transfer is interrupted. Do not copy a frozen Windows run_config
into the Linux experiment directory; a fresh `merged640_v3_runpod_v1` configuration
is generated and checked against the local dataset signature and recipe.

On the Pod, after extraction:

```bash
cd /workspace/chimp-project
bash tools/runpod/setup_linux.sh
```

Setup verifies every uploaded file, GPU access, exact training versions, v3 frame
selection and recipe, and decodes the two ground-truth preflight images. It saves
`cloud_setup.json`. **It does not export the full JPEG dataset or start training.**

The remaining stages are separate explicit commands for a later training request:

```bash
/opt/chimp-training-venv/bin/python tools/runpod/training.py --stage smoke
/opt/chimp-training-venv/bin/python tools/runpod/training.py --stage export
/opt/chimp-training-venv/bin/python tools/runpod/training.py --stage train
```

Keep long jobs detached from SSH and save their logs on the Pod. During training,
copy completed recovery checkpoints and metrics back to the local computer, and
verify the final download before stopping/removing the Pod. Keep the private SSH
key outside the repository. Connection details are generated locally, outside Git.

Use the local `transfer.py` helper with `--connection <local-connection-json>`:
`check` verifies SSH/GPU access, `upload --bundle <local-upload-folder>` transfers
and verifies the archives, `setup` configures the Linux experiment without training,
and `download --destination <local-results-folder>` retrieves a checksum-verified
results archive. Uploads resume partial files and use three parallel video shards.
Download while training is stopped/completed for a consistent checkpoint snapshot.

For a bounded speed estimate, `benchmark.py` selects 1,024 train and 1,024 validation
frames across multiple videos, preserving the validation source mix and each
source's empty-frame proportion. It runs two subset epochs with the current
batch/accumulation settings, saves after epoch one, and actually resumes to epoch
two. It writes `speed_report.json` and raw batch timings in the separate
`merged640_v3_runpod_v1_speed_v1` experiment. The production experiment's config
and empty model directory are checked before and after. This benchmark never
starts the full 30-epoch run. Its planning range is an allowance, not a statistical
confidence interval; full JPEG preparation and final standalone evaluation are
excluded from the training projection.

</details>
