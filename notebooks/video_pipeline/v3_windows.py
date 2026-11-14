"""chimp_merge_v3 behaviour windows as PriVi-ready clips.

A window is v3's unit of behaviour data: one chimp, 16 native frame indices spanning
0.8 s around a labelled frame, and one fixed crop box for all 16 frames. The manifest
comes from ``tools/v3_privi_manifest.py``.

Decoding rule (same as v3's review tools): every decoded frame's presentation time must
equal the time v3 recorded for that native frame index, otherwise ``V3DecodeError`` is
raised. There is no nearest-frame fallback, so a wrong video file or a decoder that drops
or reorders frames fails loudly instead of silently shifting clips.

Each video is decoded once, front to back; all windows of that video are cut from the
frames as they arrive, so a 1,000-frame video costs one decode however many windows it has.
Preprocessing is ``preprocess_frames_for_privi`` (resize to 224 x 224 with INTER_AREA,
ImageNet normalisation), identical to the earlier ChimpACT notebooks.
"""
from __future__ import annotations

import gzip
import json
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .video import preprocess_frames_for_privi


class V3DecodeError(RuntimeError):
    """A decoded frame does not match v3's recorded frame (wrong file or decoder behaviour)."""


def load_v3_manifest(manifest_dir: str | Path) -> tuple[pd.DataFrame, dict, dict]:
    """Return (windows, videos, meta) written by tools/v3_privi_manifest.py."""

    manifest_dir = Path(manifest_dir)
    windows = pd.read_csv(manifest_dir / "windows.csv.gz")
    for column in ("sample_indices", "crop_xyxy", "target"):
        windows[column] = windows[column].map(json.loads)
    with gzip.open(manifest_dir / "videos.json.gz", "rt", encoding="utf-8") as handle:
        videos = json.load(handle)
    meta = json.loads((manifest_dir / "meta.json").read_text(encoding="utf-8"))
    if not windows["window_uid"].is_unique:
        raise ValueError("window_uid values in the manifest are not unique")
    missing = sorted(set(windows["video_file"]) - set(videos))
    if missing:
        raise ValueError(f"windows refer to videos missing from videos.json.gz: {missing[:3]}")
    return windows, videos, meta


def targets_array(windows: pd.DataFrame) -> np.ndarray:
    """Multi-hot targets (n_windows, n_classes) in v3's class order."""

    return np.asarray(windows["target"].tolist(), dtype=np.float32)


def iter_video_windows(
    video_path: str | Path,
    video: Mapping,
    windows: pd.DataFrame,
    *,
    image_size: int = 224,
    as_tensor: bool = True,
) -> Iterator[tuple[torch.Tensor | np.ndarray, str]]:
    """Yield (clip, window_uid) for every window of one video, decoding it once.

    ``clip`` is a PriVi tensor (3, 16, image_size, image_size), or with
    ``as_tensor=False`` the raw cropped RGB uint8 frames (16, h, w, 3) for previews.
    """

    import av   # imported here so the module loads without PyAV for non-decoding uses

    order = sorted(range(len(windows)), key=lambda i: max(windows["sample_indices"].iloc[i]))
    plan = [(windows["window_uid"].iloc[i], windows["sample_indices"].iloc[i], windows["crop_xyxy"].iloc[i])
            for i in order]
    if not plan:
        return
    needed = {index for _, indices, _ in plan for index in indices}
    # Frames below the smallest first index of all remaining windows can be released.
    release_below = np.minimum.accumulate([min(indices) for _, indices, _ in plan][::-1])[::-1]
    pts, timescale = video["pts"], video["timescale"]
    buffer: dict[int, np.ndarray] = {}
    position = 0

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        origin = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise V3DecodeError(f"{Path(video_path).name}: frame {index} has no presentation timestamp")
            if index >= len(pts):
                raise V3DecodeError(f"{Path(video_path).name}: more frames decoded than v3 recorded ({len(pts)})")
            time = frame.pts * stream.time_base
            origin = time if origin is None else origin
            if time - origin != Fraction(pts[index], timescale):
                raise V3DecodeError(f"{Path(video_path).name}: frame {index} decoded at {float(time - origin):.4f}s, "
                                    f"v3 recorded {pts[index] / timescale:.4f}s")
            if index == 0 and (frame.width, frame.height) != (video["width"], video["height"]):
                raise V3DecodeError(f"{Path(video_path).name}: decoded size {frame.width}x{frame.height}, "
                                    f"v3 recorded {video['width']}x{video['height']}")
            if index in needed:
                buffer[index] = frame.to_ndarray(format="rgb24")
            while position < len(plan) and max(plan[position][1]) <= index:
                uid, indices, (x1, y1, x2, y2) = plan[position]
                clip = np.stack([buffer[i][y1:y2, x1:x2] for i in indices])
                yield (preprocess_frames_for_privi(clip, image_size=image_size) if as_tensor else clip), uid
                position += 1
                if position < len(plan):
                    for stale in [k for k in buffer if k < release_below[position]]:
                        del buffer[stale]
            if position == len(plan):
                return
    raise V3DecodeError(f"{Path(video_path).name}: video ended with {len(plan) - position} windows not built")


class V3WindowClips(IterableDataset):
    """Stream (clip, window_uid, video_file) for the given videos; DataLoader workers split by video."""

    def __init__(self, windows: pd.DataFrame, videos: Mapping, video_dir: str | Path,
                 video_files: Iterable[str], *, image_size: int = 224) -> None:
        super().__init__()
        self.windows = windows
        self.videos = videos
        self.video_dir = Path(video_dir)
        self.video_files = sorted(video_files)
        self.image_size = image_size
        self.by_video = {name: group for name, group in windows.groupby("video_file", sort=False)}

    def __iter__(self):
        info = get_worker_info()
        files = self.video_files if info is None else self.video_files[info.id::info.num_workers]
        for name in files:
            for clip, uid in iter_video_windows(self.video_dir / name, self.videos[name], self.by_video[name],
                                                image_size=self.image_size):
                yield clip, uid, name
