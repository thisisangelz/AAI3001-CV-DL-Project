#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/canopy-local.XXXXXX")"
trap 'rm -rf -- "$stage_dir"' EXIT

bash "$root/deployment/space/stage.sh" "$stage_dir/space"
export CANOPY_WEIGHTS_DIR="${CANOPY_WEIGHTS_DIR:-$HOME/chimpwatch-weights}"
export CANOPY_RUNTIME="${CANOPY_RUNTIME:-$root/UI/runtime}"
export CANOPY_DATA_ROOT="${CANOPY_DATA_ROOT:-$root/data}"

"${CANOPY_PYTHON:-python3}" -B "$stage_dir/space/UI/app.py" "$@"
