#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
python3 -c 'import sys; assert sys.version_info[:2] == (3,12), sys.version'
python3 -m venv /opt/chimp-training-venv
PY=/opt/chimp-training-venv/bin/python
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.5.1+cu118 torchvision==0.20.1+cu118 torchaudio==2.5.1+cu118
"$PY" -m pip install -c tools/runpod/constraints-linux.txt -r tools/runpod/requirements-linux.txt
"$PY" -m pip check
"$PY" -m pip freeze > tools/runpod/resolved-linux.txt
"$PY" -m ipykernel install --name chimp-v3 --display-name 'Chimp v3 (pinned training)'
"$PY" tools/runpod/training.py --stage prepare
