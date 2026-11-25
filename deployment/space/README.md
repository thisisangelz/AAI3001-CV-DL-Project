---
title: ChimpWatch
emoji: 🐵
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# ChimpWatch on Hugging Face Spaces

This Docker Space serves the Canopy dashboard and FastAPI on the same URL. It uses Canopy's existing single-run queue, upload and playback routes, progress updates, and result viewer. The two dropdowns select a detector and classifier independently. The supported baseline combines the ChimpACT pose detector, calibrated IoU tracker, and the mean-pooled PriVi MLP classifier.

## 1. Prepare the Space folder

From the ChimpWatch Git checkout, on macOS or Linux:

```sh
bash deployment/space/stage.sh /tmp/chimpwatch-space
```

Choose a path that does not already exist. The bundle takes the dashboard and model adapter from the current checkout's `UI/` folder. It gets the matching Python inference helpers and calibration from the pinned `yc` commit `e7083e68dc5aa9f5a80f2673e561964349e0839c`. If the checkout lacks that commit, fetch `yc` first with `git fetch origin yc`. Staging applies the hosting patch only to the copied dashboard. It requires neither a branch merge nor a model download. Run the staging command again into a fresh directory after changing the overlay.

## 2. Test locally on macOS

With Docker running, build a Linux CPU image for the web smoke test. On Apple Silicon the command uses x86-64 emulation, which can make the build and inference slower.

```sh
cd /tmp/chimpwatch-space
docker build --platform linux/amd64 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t chimpwatch:cpu .
docker run --rm --platform linux/amd64 -p 127.0.0.1:7860:7860 chimpwatch:cpu
```

Open `http://localhost:7860`. Check `/healthz` and `/api/config`. Upload a short H.264 MP4 and verify playback. Confirm that both the Detector and Classifier dropdowns appear. Each baseline component reports a configuration requirement until its checkpoint sources are set. The health check indicates that the web service is running.

For a checkpoint-free API test using an existing Python environment with the serving dependencies, PyTorch, and `httpx`, run these commands from the ChimpWatch checkout:

```sh
PYTHONPATH=/tmp/chimpwatch-space/UI:/tmp/chimpwatch-space python -P deployment/space/test_space.py
python -m unittest discover -s /tmp/chimpwatch-space/UI -p test_dashboard.py
```

## 3. Prepare the baseline checkpoints

Use an organization-owned private Hugging Face **model repository** and files from the team or an authorized upstream source. The existing loaders deserialize trusted PyTorch checkpoints. Give repository write access only to trusted team members.

| File in the model repository | Expected content |
| --- | --- |
| `chimpact_pose_stage1_augmented.pth` | Trained ChimpACT Keypoint R-CNN checkpoint, containing `model_state` and `num_keypoints: 16` |
| `privi_original_with_epoch.pth` | PriVi ViT-L checkpoint with the `epoch` field expected by the vendored loader |
| `mlp_head.pt` | Trained mean-pooled PriVi MLP head matching the bundled 23-action threshold CSV |

If you already have the original encoder and need to add the `epoch` field, run the existing helper once from the staged bundle in your project Python environment. Keep the source and output outside the bundle.

```sh
cd /tmp/chimpwatch-space
python -c 'import sys; from notebooks.video_pipeline import prepare_privi_checkpoint; prepare_privi_checkpoint(*sys.argv[1:])' \
  /path/to/privi_original.pth /path/to/privi_original_with_epoch.pth
```

Confirm you have permission to store a copy of the backbone. Upload the files using the model repository's upload interface or Hub CLI, then copy its full 40-character commit SHA. The bundled threshold CSV comes from the calibrated MLP baseline on `yc`. Include a separate threshold CSV for any head using different calibration. [Hub file downloads and revisions](https://huggingface.co/docs/huggingface_hub/guides/download)

## 4. Configure a private Docker Space

1. Create a **private** Space with the Docker SDK and keep it on CPU Basic for the web smoke check. Access is shared among users authorized for the Space. This version shows a shared run list and stores uploads and results on the instance.
2. Copy the staged files, including `.dockerignore` and this README, to the **root of the Space repository**. The Space builds the image for Linux. The default Docker build installs the CUDA 11.8 PyTorch wheels. They can also start on a CPU instance.
3. In Space Settings, add Variables `CHIMPWATCH_MODEL_REPO=your-org/chimpwatch-weights` and `CHIMPWATCH_MODEL_REVISION=<full commit SHA>`. Add `HF_TOKEN` as a **Secret** with read access to that model repository. For the CPU web smoke check, these settings can be left unset.
4. Check `/healthz` and `/api/config`, then test dashboard upload and playback. When approved to use paid hardware, select a GPU, set `CHIMPWATCH_DEVICE=cuda`, select the baseline in both dropdowns, and run one short clip. Check the resulting tracks and labels against the existing baseline output. Pause the Space or set its sleep timer after testing. GPU billing is for time the Space runs, including idle time. [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker) · [GPU Spaces and billing](https://huggingface.co/docs/hub/spaces-gpus)

The selected detector, encoder, and head download when a run starts. Subsequent jobs reuse the Hub disk cache and the process retains one CPU-resident PriVi backbone. The detector and backbone use the GPU in sequence. The first run can take longer. On ephemeral Space storage, caches, uploads, and results can disappear when the instance is replaced. The default upload limit is 100 MB. All four detector entries now analyse the full video with max_samples: null, tracking_stride: 1 and frame_stride: 1: detection/tracking and behaviour classification run on every frame. Each classifier still uses its normal temporal input clip. Boxes use actual frame-specific detections, with no position holding or interpolation; missing detections produce no box. The IoU missed-detection allowance remains tied to its original stride-10 calibration rather than the classifier cadence. Full-video, every-frame classification takes longer than the previous 30-sample smoke test. An explicit positive max_samples remains available for optional short tests. Regenerate the staged bundle and rebuild/redeploy after changing these files, then start a new analysis; previously saved runs are unchanged. Alternate registries must use the same settings if they are selected through CANOPY_MODELS or CHIMPWATCH_MODELS.

## Model registry and API

Edit `deployment/space/models.json` before staging to persist changes. The registry has separate `detectors` and `classifiers` lists. Each component has an ID, adapter, settings, and artifact sources. The detector supplies the detector checkpoint. The classifier supplies the encoder, head, ordered class taxonomy, and matching calibration CSV.

An artifact can be a local path (absolute or relative to `UI/`) or a Hub object with `filename` and optional `repo_id` and `revision`. Omitted Hub settings use the Space variables. Set `CANOPY_MODELS` to an alternate registry file, such as a locally mounted copy with local checkpoint paths. The staged app also accepts `CHIMPWATCH_MODELS` as a fallback. The alternate file must use the split detector/classifier format. Use a server-side `CHIMPWATCH_DEVICE` override to set the same device on both selected components.

- `GET /healthz` checks startup. `GET /api/config` exposes separate detector and classifier lists and their readiness. Checkpoint access and compatibility are verified during the run.
- `POST /api/videos` accepts a raw video body and an `X-Filename` header.
- `POST /api/runs` accepts `{"video_id":"…","detector_id":"baseline","classifier_id":"baseline"}` and returns a job ID. Poll `GET /api/runs/{id}`, then get `GET /api/runs/{id}/result` when complete.
- The classifier uses the `privi_mean` adapter. The existing mean-pooled PriVi adapter accepts the baseline-compatible linear or MLP head format. A different head needs its matching class order and threshold CSV. Other architectures need an inference adapter. Unfinished entries stay disabled.

## Trained detector options

The baseline ChimpACT detector and the PriVi classifier are still available. To enable the three additional detectors, include the following files in the same private model repository, then set the Space's `CHIMPWATCH_MODEL_REVISION` to the commit containing them.

| Dropdown option | Path in the model repository |
| --- | --- |
| Faster R-CNN MobileNet | `detectors/fasterrcnn_mobile_best.pt` |
| YOLO26n | `detectors/yolo26n_best.pt` |
| RF-DETR Small | `detectors/rfdetr_small_merged512_best.pth` |

The two benchmark checkpoints restore their saved model state and use the benchmark's 512-pixel preprocessing. The native RF-DETR loader restores the saved one-class configuration. All three send original-image boxes and scores to the existing IoU tracker and can be paired with **Baseline · PriVi + MLP**. Their confidence threshold starts at 0.50. Set a detector's `score_threshold` to the operating point chosen by the team after reviewing results. Use the same short clip to check each detector and the original baseline after deployment.
