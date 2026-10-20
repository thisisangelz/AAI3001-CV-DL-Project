# AAI3001-CV-DL-Project

AAI3001 Computer Vision and Deep Learning: primate behaviour recognition with **PriVi** on the **ChimpACT** dataset.

We use [PriVi](https://github.com/ecker-lab/privi) (CVPR 2026), a video model pretrained on primate footage, as a frozen feature extractor. We then evaluate it on [ChimpACT](https://shirleymaxx.github.io/ChimpACT/) (NeurIPS 2023), a dataset of zoo chimpanzees where every chimp in each labelled frame has a bounding box and behaviour labels.

```
video clip ──► PriVi backbone (ViT-L, frozen) ──► features ──► classifier head ──► "eating", "grooming", ...
               ✅ runs (CPU ok)                               ✅ trains on a Colab GPU
```

**Current status**
- ✅ PriVi backbone runs on CPU and extracts features from any video ([`demo_backbone.py`](demo_backbone.py))
- ✅ ChimpACT converted to the format PriVi reads ([`privi/preprocessing/chimpact.py`](privi/preprocessing/chimpact.py))
- ✅ PriVi's data loader reads all three splits
- ✅ Colab notebook that trains the behaviour classifier and evaluates it on the test set ([`notebooks/train_chimpact_colab.ipynb`](notebooks/train_chimpact_colab.ipynb))
- ✅ Pose + object late-fusion baseline and per-chimp statistics exporter ([`docs/FUSION_BASELINE.md`](docs/FUSION_BASELINE.md))
- ✅ Raw-video pose training and end-to-end inference entry points ([`docs/END_TO_END_VIDEO.md`](docs/END_TO_END_VIDEO.md))
- ⏳ First full training run and test mAP

---

## What's in this repo

```
.
├── README.md                  ← you are here
├── requirements.txt           ← pip dependencies (Python 3.12)
├── environment.yml            ← conda alternative
├── demo_backbone.py           ← extract PriVi features from a video (start here)
├── notebooks/
│   └── train_chimpact_colab.ipynb  ← train + evaluate the classifier on Google Colab
├── configs/
│   ├── frozen_head/chimpact.yaml        ← classifier training config for ChimpACT
│   ├── frozen_head/chimpact_colab.yaml  ← same, tuned for a single Colab GPU (used by the notebook)
│   ├── frozen_head/panaf500.yaml
│   └── pretrain.yaml               ← PriVi pretraining (not used by us)
├── docs/
│   ├── PRIVI_README.md        ← original PriVi README
│   └── EVAL_DATASETS.md       ← PriVi's notes on ChimpACT / PanAf500 evaluation
├── privi/                     ← PriVi source code (from ecker-lab/privi)
│   ├── backbones/             ← the video model (V-JEPA ViT-L)
│   ├── crop_action_head/      ← classifier head training (train.py)
│   ├── datasets/              ← data loaders; eval/chimpact.py = ChimpACT + mAP evaluator
│   ├── eval/                  ← mAP metrics
│   ├── preprocessing/
│   │   └── chimpact.py        ← OUR converter: raw ChimpACT → PriVi CSVs
│   └── jepa/                  ← vendored V-JEPA code
└── data/
    ├── ChimpACT_processed/annotations/action/   ← converted labels (committed)
    ├── ChimpACT_release/      ← raw dataset goes here (NOT committed, 4.7 GB)
    ├── privi_original.pth     ← model checkpoint (NOT committed, 2.5 GB)
    └── samples/               ← test videos (NOT committed)
```

Large files (checkpoint, videos, `.venv`, extracted features) are in `.gitignore`. Download them yourself using the steps below and **don't commit them**: GitHub rejects files over 100 MB.

### Our changes to the PriVi code
- `privi/preprocessing/chimpact.py`: new. Converts ChimpACT without ChimpACT's own `mmtrack`-based scripts, which are hard to install on Windows.
- `privi/jepa/src/utils/model_loader.py`: fixed a crash (`KeyError: 'epoch'`) when loading `privi_original.pth`.
- `demo_backbone.py`: new. Runs PriVi on a video and saves features.
- `configs/frozen_head/chimpact.yaml`: paths point to our data layout, and the test set uses the original labels (see [Known differences](#known-differences-from-the-paper)).
- `environment.yml`: removed `-e .`, which failed because the repo has no `setup.py`.
- `notebooks/train_chimpact_colab.ipynb` and `configs/frozen_head/chimpact_colab.yaml`: new. Colab training setup.
- `privi/utils/wandb.py`: respects `WANDB_MODE`, so training runs without a Weights & Biases account (`WANDB_MODE=disabled`).

---

## Setup

You need **Python 3.12** and about **10 GB** of free disk space (dataset + checkpoint + packages). A GPU is optional for the demo but needed for training.

### 1. Clone and create the environment

```bash
git clone https://github.com/thisisangelz/AAI3001-CV-DL-Project.git
cd AAI3001-CV-DL-Project
git checkout chimpact-testout
python -m venv .venv
```

Before creating the environment, verify `python --version` prints Python 3.12.
On Windows, do not use a bare `pip` command: Microsoft Store aliases can make
`pip` target a different Python installation. Use `python -m pip` after
activating `.venv`.

Activate it:

| OS | Command |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| macOS / Linux | `source .venv/bin/activate` |

On Windows, if PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 2. Install PyTorch, then everything else

Pick **one** PyTorch line:

```bash
# No NVIDIA GPU (most laptops, including Macs):
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU:
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

Then:

```bash
python -m pip install -r requirements.txt
```

If you only need the pose + object fusion baseline, Python 3.13 is also fine
and the large video-model dependencies are unnecessary:

```bash
python -m pip install -r requirements-fusion.txt
```

> **Conda instead?** `conda env create -f environment.yml && conda activate privi` also works (it installs the CUDA build of torch).

### 3. Make `privi` importable

The code imports `privi.*`, so Python must run from the repo root with the root on `PYTHONPATH`. Set it once per terminal:

| OS | Command |
|---|---|
| Windows (PowerShell) | `$env:PYTHONPATH = "."` |
| macOS / Linux | `export PYTHONPATH=.` |

If you see `ModuleNotFoundError: No module named 'privi'`, you skipped this step or you're not in the repo root.

### 4. Download the PriVi checkpoint (2.5 GB)

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('felixbmuller/privi', 'privi_original.pth', local_dir='data')"
```

Or download [privi_original.pth](https://huggingface.co/felixbmuller/privi/resolve/main/privi_original.pth) in a browser and put it at `data/privi_original.pth`.

---

## Run the demo: extract features from a video

Download a sample chimp video (CC BY 4.0, from Wikimedia Commons):

```bash
mkdir -p data/samples     # PowerShell: mkdir data\samples
curl -L -o data/samples/chimp_ant_dipping.ogv "https://upload.wikimedia.org/wikipedia/commons/3/30/Cultural-differences-in-ant-dipping-tool-length-between-neighbouring-chimpanzee-communities-at-srep12456-s3.ogv"
```

On Windows, use `curl.exe` instead of `curl`: in PowerShell, `curl` is an alias for a different command.

Run it:

```bash
python demo_backbone.py data/samples/chimp_ant_dipping.ogv
```

**What happens:**
1. The video is cut into 3-second clips. PriVi was trained on 3 s snippets.
2. Each clip is sampled to 16 frames, resized to 224×224 and passed through PriVi (about 6 s per clip on CPU).
3. Features are saved to `features/chimp_ant_dipping.pt`, and the script prints a clip-to-clip similarity table.

It also prints a long listing of the model's layers. That's normal and comes from the PriVi loader.

**What you get:** numbers, not labels. The output file contains:

| Key | Shape | Meaning |
|---|---|---|
| `tokens` | (clips, 1568, 1024) | 1568 space-time patches per clip (8 time steps × 14×14 grid), 1024 numbers each |
| `pooled` | (clips, 1024) | one averaged vector per clip, the easiest to use |
| `start_times` | list | start time (s) of each clip |

```python
import torch
d = torch.load("features/chimp_ant_dipping.pt")
d["pooled"].shape   # torch.Size([7, 1024])
```

PriVi describes *what's happening* as numbers. Turning that into behaviour names needs a classifier trained on labelled data, which is what ChimpACT is for.

---

## ChimpACT dataset

### Get the data

1. **Team members:** the dataset is already in wei yang's shared Google Drive folder (`ChimpACT_release_v1`); download it from there. Otherwise, request access through the [ChimpACT download form](https://forms.gle/HDvxQonR676mog3d6) (licence: CC BY-NC 4.0, non-commercial).
2. Download `videos_full/`, `labels/` and `action_list.txt`. Google Drive may split `videos_full` into several zips (`videos_full-…-001`, `-002`, …). Unzip them all and **merge the `.mp4` files into one `videos_full/` folder**.
3. Put everything in `data/ChimpACT_release/`:

```
data/ChimpACT_release/
├── action_list.txt      ← 23 behaviour classes
├── labels/              ← 163 .json files (COCO format: boxes, poses, behaviours)
└── videos_full/         ← 163 .mp4 files (4.7 GB)
```

Check you have everything: both folders should contain **163** files.

### What's in it

- **163 videos** of about 20 chimpanzees at Leipzig Zoo (2015–2018), mostly 1000 frames each, 720×576.
- **Every 10th frame is labelled**: a bounding box for each visible chimp, its identity, a 16-point pose and one or more behaviours.
- Raw JSON `behaviors` values are **zero-based class indices (`0..22`)**. The
  `action_list.txt` and processed AVA files use **one-based action IDs
  (`1..23`)**. Convert at the raw-annotation import boundary; downstream
  manifests use the one-based IDs.
- **23 behaviours** in 4 groups:

| Group | Behaviours |
|---|---|
| Locomotion | moving, climbing, resting, sleeping |
| Object interaction | solitary object playing, eating, manipulating object |
| Social interaction | grooming, being groomed, aggressing, embracing, begging, being begged from, taking object, losing object, carrying, being carried, nursing, being nursed, playing, touching |
| Others | erection, displaying |

The classes are very imbalanced: `resting` is extremely common, while `begging` or `losing object` barely appear.

### Convert to PriVi format

The converted files are **already committed** in `data/ChimpACT_processed/`, so you only need to rerun this if you change the converter:

```bash
python privi/preprocessing/chimpact.py --release_dir data/ChimpACT_release
```

Expected output:

```
train: 127 videos,  49896 label rows,   15 empty keyframes
val  :  17 videos,   6761 label rows,    0 empty keyframes
test :  19 videos,   7632 label rows,    9 empty keyframes
```

Files written to `data/ChimpACT_processed/annotations/action/`:

| File | Contents |
|---|---|
| `{split}_action.ava.csv` | one row per chimp × labelled frame × behaviour: `video.mp4,frame,x1,y1,x2,y2,label_id,chimp_id` (box coordinates are 0–1, relative to image size) |
| `{split}_action.ava_excluded_timestamps.csv` | labelled frames with no chimp in view (skipped during scoring) |
| `action_list.json` | the 23 classes, ids 1–23 |

The train/val/test split is ChimpACT's official one, copied from their code, so it matches the paper. After merging multi-label rows, the splits contain **44,644 / 5,620 / 5,997** chimp crops respectively.

### Check that PriVi can load it

```python
from privi.crop_action_head.latents.backbone import make_dataloader
dataset, loader = make_dataloader(
    root_path=["data/ChimpACT_processed/annotations/action/val_action.ava.csv"],
    video_base_path="data/ChimpACT_release/videos_full/",
    batch_size=4, world_size=1, rank=0, num_segments=1, num_workers=0,
    dataset_type="chimpact", pin_mem=False)
data, labels, indices, metadata = next(iter(loader))
print(data[0].shape)   # torch.Size([4, 3, 16, 224, 224]) = 4 chimp crops × 16 frames
```

Each sample is **one chimp**: a 16-frame clip centred on a labelled frame and cropped to that chimp's bounding box.

### Known differences from the paper

- **Only labelled frames are used.** ChimpACT's own scripts copy each label onto the 9 unlabelled frames around it. We skip those near-duplicate rows, and PriVi's docs recommend every 10th frame for evaluation anyway.
- **The test set uses the original labels.** The PriVi paper evaluates on corrected test labels ("test_fix") from the [AlphaChimp repo](https://github.com/ShirleyMaxx/AlphaChimp#eval-tracking). Our test mAP will be close to, but not directly comparable with, the paper's numbers.

---

## Training the classifier (GPU needed)

This trains a small attention-based classifier on top of frozen PriVi features and reports **mAP** (mean average precision over the 23 behaviours). With about 45k training crops and a ViT-L forward pass per crop, it takes **days on a CPU** and about 3–5 hours on a Colab T4 GPU.

### On Google Colab (recommended)

Open [`notebooks/train_chimpact_colab.ipynb`](notebooks/train_chimpact_colab.ipynb) in Colab and run the cells in order. Before you start:

1. **Runtime → Change runtime type → T4 GPU.**
2. **Put the dataset in your Google Drive.** If it's a shortcut to a shared folder (for example wei yang's `ChimpACT_release_v1`), set `DRIVE_DATASET` in step 1 to its path, e.g. `/content/drive/MyDrive/ChimpACT_release_v1`. That's the only place `_v1` goes: the copy on the Colab machine must stay at `data/ChimpACT_release`, because that's where the training config looks for the videos.
3. **Add a GitHub token as a Colab secret**, because the repo is private. On GitHub, go to *Settings → Developer settings → Fine-grained tokens* and create a token with access to only this repo and **Contents: Read-only**. In Colab, click the 🔑 (Secrets) icon, add it as `GITHUB_TOKEN` and switch on **Notebook access**.

> ⚠️ **Never paste the token into the notebook or any file in the repo.** Anything committed is visible to everyone with repo access. If a token is ever committed, delete it on GitHub straight away and create a new one.

Checkpoints, logs and results are saved to `DRIVE_OUTPUT` in your Drive. Weights & Biases logging is off by default (`USE_WANDB = False`).

### Locally or on a GPU server

```bash
python privi/crop_action_head/train.py --config configs/frozen_head/chimpact.yaml
```

This logs to [Weights & Biases](https://wandb.ai), so run `wandb login` first, or set `WANDB_MODE=disabled` to train without an account. See [`docs/PRIVI_README.md`](docs/PRIVI_README.md#attentive-classifier-training) for the full procedure.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'privi'` | Set `PYTHONPATH` (Setup step 3) and run from the repo root |
| `FileNotFoundError: data/privi_original.pth` | Download the checkpoint (Setup step 4) |
| `torch.cuda.is_available()` is `False` on a GPU machine | You installed the CPU build of torch; reinstall with the `cu118` line |
| `pip install decord` fails | decord only has wheels for x86-64. On Apple Silicon Macs, use Colab or run under Rosetta |
| Very slow | Expected on CPU (about 6 s per clip). Use a GPU for anything beyond the demo |
| Colab: `SecretNotFoundError: Secret GITHUB_TOKEN does not exist` | Add the secret with exactly that name in Colab's 🔑 Secrets panel, under the Google account running the notebook |
| Colab: `git clone failed` | The token has expired or has no access to this repo. Create a new one (see [On Google Colab](#on-google-colab-recommended)) |
| Colab: `Expected 163 videos, found N` | Copying from a shared Drive folder can fail partway. Check `DRIVE_DATASET` points at the folder containing `videos_full/`, delete `data/ChimpACT_release` on the Colab machine and rerun step 4 |
| Colab: `video path not found fname='data/ChimpACT_release/videos_full/...'` during training | The videos were copied to a different local folder (e.g. `data/ChimpACT_release_v1`). Stop the cell, rename that folder to `data/ChimpACT_release` and rerun steps 5 and 6 |

---

## Credits

- **PriVi**: Mueller et al., *PriVi: Towards a General-Purpose Video Model for Primate Behavior in the Wild*, CVPR 2026. [Code](https://github.com/ecker-lab/privi) · [Paper](https://arxiv.org/abs/2511.09675)
- **ChimpACT**: Ma et al., *ChimpACT: A Longitudinal Dataset for Understanding Chimpanzee Behaviors*, NeurIPS 2023. [Project page](https://shirleymaxx.github.io/ChimpACT/) · [Paper](https://arxiv.org/abs/2310.16447) · CC BY-NC 4.0
- **Sample video**: "Cultural differences in ant-dipping tool length between neighbouring chimpanzee communities", Scientific Reports (2015), via Wikimedia Commons, CC BY 4.0
