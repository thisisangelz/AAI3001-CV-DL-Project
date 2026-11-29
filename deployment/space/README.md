---
title: ChimpWatch
emoji: 🐵
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Canopy on Hugging Face Docker Spaces

**[Live demo](https://yanggss-cvdl.hf.space/).** Homepage/health/config returned HTTP 200 on 29 November 2026. Live detector IDs/names differ from this source registry: Fast, MobileNet 2, YOLO26n and RF-DETR Small. The team confirms MobileNet 2 is appearance-plus-overlap. This check did not run inference or establish binary identity. This directory packages hosting; it is not an exact manifest of the current live deployment. See the [project README](../../README.md) and [verification boundaries](../../docs/REPRODUCIBILITY.md).

## Current source configuration

[models.json](models.json) enables four detectors: Faster R-CNN ResNet-50 FPN (initial baseline), Faster R-CNN MobileNetV3-Large FPN (the overlap/appearance augmentation model), YOLO26n and RF-DETR Small. They use the shared IoU tracker. It enables PriVi/logreg, fine-tuned VideoMAE-B, their equal-weight probability average, and MobileNet/logreg classifiers. Local `UI/models.json` enables fewer detectors.

Classifier v3 takes one tracked chimp's 16-frame/0.8-second crop, predicts 16 behaviours, then smooths probabilities within each ID before choosing a label. Default smoothing is approximately ±4 seconds. It reduces flicker but worsened main-model test macro-F1; see [evidence](../../README.md#5-classifier-development). It is not the old 23-class PriVi/MLP or pose/object fusion classifier. The current v3 entries do not use the old per-action threshold CSV.

Grounding DINO is not deployed, as confirmed by the team. The team identifies live MobileNet 2 as the overlap/appearance experiment; the generic source filename alone would not establish that. Record the deployed commit/registry and hashes, including which Fast baseline and RF-DETR recipe is loaded.

## Prepare a fresh bundle

From the repository root on a compatible macOS/Linux shell:

```sh
bash deployment/space/stage.sh /tmp/canopy-space
```

Choose a destination that does not exist. The script copies current UI/adapters/static assets and this deployment registry, retrieves supporting pipeline/PriVi code and legacy calibration from pinned `yc` commit `e7083e68dc5aa9f5a80f2673e561964349e0839c`, then applies `ui.patch` to the copy. The selected commit must be available locally. Staging is a mixed-provenance bundle, not a branch merge or a weight download. The old calibration is retained by staging for compatibility; v3 does not require it.

Regenerate into a new destination after source changes. Do not assume an old ZIP or already deployed Space acquired the current cadence/smoothing automatically. Staging/Docker commands are prepared instructions; they were not exercised end to end in the 29 November README audit.

## Test the web container locally

With Docker available:

```sh
cd /tmp/canopy-space
docker build --platform linux/amd64 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t canopy:cpu .
docker run --rm --platform linux/amd64 -p 127.0.0.1:7860:7860 canopy:cpu
```

Open `http://localhost:7860`, `/healthz` and `/api/config`. The cloud patch adds `/healthz`; the ordinary local app does not have it. Health/config responses establish web/configuration behavior, not model compatibility or inference. CPU/Apple Silicon emulation may be slow. No checkpoint is required to open the UI; models remain unavailable until configured.

## Model assets

Use an authorised model repository. The [registry resolver](registry.py) requires a repository ID and a full 40-character commit revision, inherited from variables or specified per asset. Tokens are read from hosting secrets.

| Registry filename | Required content |
| --- | --- |
| `chimpact_pose_stage1_augmented.pth` | Pose-trained detector format accepted by the historical pipeline |
| `detectors/fasterrcnn_mobile_best.pt` | Two-class 512-pixel benchmark-format MobileNet detector; verify control/augmentation provenance |
| `detectors/yolo26n_best.pt` | One-class 512-pixel benchmark-format YOLO26n |
| `detectors/rfdetr_small_merged512_best.pth` | One-class 512-pixel RF-DETR checkpoint; verify training recipe |
| `privi_original_with_epoch.pth` | Prepared PriVi backbone with metadata expected by its loader |
| `classifiers/privi_logreg.pt` | Final 16-class PriVi logistic-regression head, refitted on the 19 development recordings |
| `classifiers/videomae_b_finetuned_all.pt` | Final all-recordings VideoMAE weights, not a held-out-fold checkpoint |
| `classifiers/mobilenet_v3_large_logreg.pt` | Final 16-class MobileNet behaviour head |

`TODO_VERIFY_ASSET_DOWNLOAD_LOCATION`: supply approved access information. Do not publish tokens, copy weights into Git or infer lineage from names. First use can download additional pretrained configuration/weights.

## Configure and verify the Space

1. Create/configure the intended Docker Space and copy the staged bundle to its root.
2. Set `CHIMPWATCH_MODEL_REPO` and `CHIMPWATCH_MODEL_REVISION`. Put read access credentials in the `HF_TOKEN` **secret**, not repository content. `CHIMPWATCH_DEVICE` can override both selected components' devices.
3. Verify startup/config and a real short upload-to-export run. Record model IDs/hashes, settings, device, time, frame count, overlays and CSV; compare with a trusted local result if available.
4. Keep the live URL and access requirements in the project README current. A configured-ready entry can still fail checkpoint compatibility/download at runtime.

Defaults are full video, `tracking_stride: 1`, `frame_stride: 1`, `max_samples: null`. At 25 fps a fresh classifier anchor occurs every 0.04 seconds for each detected chimp; each still uses the temporal clip. `max_samples=30` now covers roughly 1.2 seconds, not the older stride-10 smoke test. Boxes are detected per frame; misses do not create interpolated boxes. Inference can be expensive and the centred smoothing uses future observations.

The Docker upload limit defaults to 100 MB; local app default is 500 MB. The queue is a single in-process worker. Runtime/cache storage may be ephemeral; do not promise persistence across instance replacement or multi-user isolation. Document any live hardware/storage overrides. Updating settings does not retroactively extend old saved runs.

## API and extension points

- `GET /healthz`: hosting startup only.
- `GET /api/config`: independent detector/classifier entries and configured readiness.
- `POST /api/videos`: video body with `X-Filename` header.
- `POST /api/runs`: `video_id`, `detector_id`, `classifier_id`.
- Poll `GET /api/runs/{id}`; retrieve `GET /api/runs/{id}/result` and the export route.

The staged app accepts `CANOPY_MODELS` or `CHIMPWATCH_MODELS` for another registry. Local-path assets resolve relative to staged `UI/`; Hub dictionaries use `repo_id`, `revision` and `filename`. New architectures need matching inference adapters and taxonomy. Staging copies the canonical root `requirements.txt` into the bundle, and Docker installs it after the selected PyTorch wheels. This includes training/notebook packages as well as serving dependencies. The consolidated Docker build has not been verified.
