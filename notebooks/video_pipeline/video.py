"""Dataset-independent video decoding and PriVi-compatible preprocessing.

All returned arrays and tensors live on CPU. Device placement is deliberately
left to the notebook or training code that calls these helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch


class VideoPreprocessingError(ValueError):
    """Raised when frame data or preprocessing arguments are invalid."""


class VideoDecodeError(RuntimeError):
    """Raised when a video cannot be opened or has no decodable frames."""


_IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1, 1)
_IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1, 1)


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise VideoPreprocessingError(f"{name} must be a positive integer; got {value!r}.")
    return int(value)


def sample_frame_indices(frame_count: int, num_frames: int) -> list[int]:
    """Return uniformly spaced zero-based indices.

    Repeated indices are intentional when a valid video is shorter than the
    requested sample count. This matches the notebook's linspace/int policy
    when OpenCV reports a reliable positive frame count.

    Raises VideoPreprocessingError for invalid arguments.
    """

    frame_count = _positive_int(frame_count, "frame_count")
    num_frames = _positive_int(num_frames, "num_frames")
    return np.linspace(0, frame_count - 1, num_frames).astype(np.int64).tolist()


def _open_video(path: str | Path) -> tuple[Path, cv2.VideoCapture]:
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoDecodeError(f"OpenCV could not open video: {video_path}")
    return video_path, capture


def _decode_all_frames(capture: cv2.VideoCapture) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    while True:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            continue
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return frames


def read_video_uniform(path: str | Path, num_frames: int = 16) -> np.ndarray:
    """Decode uniformly sampled RGB frames to CPU uint8 shape (T,H,W,3).

    A reliable positive OpenCV frame count takes the exact sampling path used by
    the notebook. If the count is missing/unreliable or a requested seek cannot
    be decoded, this sequentially decodes available frames and samples them.
    It raises rather than fabricating a black first frame. Short videos repeat
    real frames deliberately.

    Raises FileNotFoundError, VideoDecodeError, or VideoPreprocessingError.
    """

    num_frames = _positive_int(num_frames, "num_frames")
    video_path, capture = _open_video(path)
    try:
        reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        sampled_frames: list[np.ndarray] = []
        if reported_count > 0:
            for index in sample_frame_indices(reported_count, num_frames):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame_bgr = capture.read()
                if not ok or frame_bgr is None:
                    sampled_frames = []
                    break
                if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
                    sampled_frames = []
                    break
                sampled_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        if len(sampled_frames) != num_frames:
            decoded_frames = _decode_all_frames(capture)
            if not decoded_frames:
                raise VideoDecodeError(f"Video has no decodable frames: {video_path}")
            sampled_frames = [
                decoded_frames[i] for i in sample_frame_indices(len(decoded_frames), num_frames)
            ]
        try:
            return np.stack(sampled_frames, axis=0).astype(np.uint8, copy=False)
        except ValueError as exc:
            raise VideoDecodeError(
                f"Decoded frames from {video_path} do not share a common image shape."
            ) from exc
    finally:
        capture.release()


def preprocess_frames_for_privi(
    frames: np.ndarray | Sequence[np.ndarray], image_size: int = 224
) -> torch.Tensor:
    """Return CPU float32 PriVi tensor shape (3,T,H,W) from RGB uint8 frames.

    Applies the notebook's valid-video path: INTER_AREA resize, scaling to
    [0,1], and ImageNet channel normalisation. Frames must be (T,H,W,3) uint8.
    Raises VideoPreprocessingError on an invalid image size, shape, or dtype.
    """

    image_size = _positive_int(image_size, "image_size")
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[0] == 0 or array.shape[-1] != 3:
        raise VideoPreprocessingError(
            "frames must be a non-empty RGB array with shape (T, H, W, 3); "
            f"got {array.shape}."
        )
    if array.dtype != np.uint8:
        raise VideoPreprocessingError(
            f"frames must have dtype uint8 before [0,1] scaling; got {array.dtype}."
        )
    if array.shape[1] <= 0 or array.shape[2] <= 0:
        raise VideoPreprocessingError(f"frames has invalid spatial shape: {array.shape}.")

    resized = np.stack(
        [cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA) for frame in array],
        axis=0,
    )
    tensor = torch.from_numpy(resized.copy()).permute(3, 0, 1, 2).to(dtype=torch.float32)
    tensor = tensor.div(255.0)
    return (tensor - _IMAGENET_MEAN) / _IMAGENET_STD


def prepare_video_for_privi(
    path: str | Path, num_frames: int = 16, image_size: int = 224
) -> torch.Tensor:
    """Decode and preprocess one video into CPU float32 PriVi shape (3,T,H,W)."""

    return preprocess_frames_for_privi(
        read_video_uniform(path, num_frames=num_frames),
        image_size=image_size,
    )
