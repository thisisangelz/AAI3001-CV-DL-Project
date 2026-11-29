# Detector comparison validation — 13 November 2026

> **Scope:** Dated initial preflight only. The not-started dashboard below describes 13 November setup, not the later completed seven-detector evaluation. Interface checks are not comparative accuracy evidence.

- Notebook: 27 cells, including 13 executable cells. All 13 executed in a fresh
  cvdl namespace against the real frozen v3 pool; no saved error outputs.
- Data: 20,326 training images and 22,044 validation images. All **42,370 JPEGs**
  were freshly hashed and matched the existing image ledger. The final headless
  notebook render reused that completed verification rather than hashing the
  unchanged store a second time; notebook metadata records this override.
- Reference build: `c94a42ccc5d176c515e19327656287bc67e18b180f907108293194b1188efa6d`.
  Existing v3 source groups/component assignments and true-test exclusion are retained.
- **11 CPU regression tests passed**. They cover square-resize/flip geometry,
  empty targets, deterministic training-only sampling, perfect/empty common COCO
  evaluation, small-box recall without dropping other GT, path relocation,
  explicit download registry behavior without network, stale cache rejection,
  changed resume settings, cross-split rejection, checkpoint/sidecar repair,
  and resumed-versus-uninterrupted weight/draw equality in a tiny CPU fixture.
- Native CUDA interface checks passed for **all seven configurations** at 128
  resolution with one positive and one empty target image. Checks included a
  finite native loss, backward pass, optimizer step, prediction schema/coordinates
  and state-dictionary reload into a fresh model.
- Four locally available released initializations received an additional native
  check: YOLO26n, YOLO26m, Faster R-CNN ResNet-50 FPN v2 and RF-DETR Small.
  YOLO26s, Faster R-CNN MobileNet and RF-DETR Nano need their released weight
  downloads before pretrained training; their network/loss interfaces were checked
  without downloading. Network download transport itself was not exercised.
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB. Torch 2.5.1+cu118,
  Torchvision 0.20.1+cu118, Ultralytics 8.4.63, RF-DETR 1.11.2.
- Saved preflight ground-truth images and the empty initial dashboard were rendered.
  Dashboard status is `not_started` for every model; no new accuracy values were invented.
- **No full model training, full prediction evaluation or comparative latency
  measurement was started.** Native smoke checks establish interfaces, not 512px
  convergence, memory capacity for every batch setting, or detector quality.

Machine-readable native check evidence and full image-verification evidence are
under the ignored `notebooks/work/detector_model_comparison_artifacts/` folder.
The notebook, helper, documentation and tests should be retained in Git; generated
results/checkpoints need their own backup.
