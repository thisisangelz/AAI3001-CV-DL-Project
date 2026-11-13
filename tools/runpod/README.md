# RF-DETR v3 on a Runpod RTX 4090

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
