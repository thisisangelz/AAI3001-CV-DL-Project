"""MODEL INTEGRATION POINT: connect your final pipelines here.

The dashboard never creates synthetic detections for uploaded videos. See README
for the shared result contract. Import torch/model packages inside the adapter so
the interface can start without model dependencies or GPU memory allocation.
"""

from pathlib import Path
from typing import Callable


# Change to True AFTER implementing and testing run_inference below.
CUSTOM_ADAPTER_IMPLEMENTED = False


def run_inference(
    video_path: Path,
    output_dir: Path,
    profile: dict,
    report_progress: Callable[[int, str], None],
) -> dict:
    """Return normalized observations for the original input video.

    profile['detector'] and profile['classifier'] contain the INDEPENDENT choices:
    each has its own id, weights (validated absolute paths) and settings.
    Dispatch detection by profile['detector']['id'], classification by
    profile['classifier']['id']. The combined profile['id'] identifies the pair.
    profile['settings'] retains the detector's tracking/sampling configuration;
    classifier-specific settings remain in profile['classifier']['settings'].
    report_progress(0..99, 'message') updates the dashboard while inference runs.
    Write any model-specific intermediate files only inside output_dir.

    Preserve the current calibrated IoU tracker when connecting the baseline.
    Native ChimpACT/model class indices are 0..22: 0 is moving. Convert the
    action_list.txt namespace 1..23 only at the dataset-import boundary.
    """
    raise NotImplementedError(
        "Connect your detector, tracker and action classifier in "
        "UI/model_adapter.py, then enable this profile in UI/models.json."
    )
