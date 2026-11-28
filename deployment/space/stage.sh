#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
revision=e7083e68dc5aa9f5a80f2673e561964349e0839c
if [[ $# -ne 1 || -e "$1" ]]; then
    echo "Usage: bash stage.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
    echo "Missing the Canopy inference revision. Fetch the yc branch and try again." >&2
    exit 1
fi

ui="$repo/UI"
for file in app.py analysis.py model_adapter.py detector_runtime.py v3_classifier.py requirements.txt README.md test_dashboard.py; do
    if [[ ! -f "$ui/$file" ]]; then
        echo "Missing UI/$file in the current checkout." >&2
        exit 1
    fi
done

mkdir -p -- "$1"
out="$(cd -- "$1" && pwd)"
mkdir "$out/UI"
cp "$ui"/{app.py,analysis.py,model_adapter.py,detector_runtime.py,v3_classifier.py,requirements.txt,README.md,test_dashboard.py} "$out/UI/"
tar -C "$ui" --exclude='.DS_Store' -cf - static | tar -xf - -C "$out/UI"

calibration=notebooks/work/privi_per_chimp_classifier_artifacts/selected_action_thresholds.csv
git -C "$repo" archive "$revision" notebooks/predict_privi_raw_video.py \
    notebooks/video_pipeline notebooks/privi-main/privi \
    notebooks/exploration/train_chimpact_pose.py notebooks/exploration/fusion_baseline.py \
    "$calibration" | tar -xf - -C "$out"

mkdir "$out/calibration"
mv "$out/$calibration" "$out/calibration/"
cp "$here"/{Dockerfile,requirements-serving.txt,.dockerignore,README.md} "$out/"
cp "$here"/{registry.py,models.json} "$out/UI/"
patch --forward --fuzz=0 -d "$out" -p1 < "$here/ui.patch"
