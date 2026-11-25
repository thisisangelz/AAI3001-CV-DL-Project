"""Behaviour classifier v3 for the dashboard: tracked chimp -> v3 clip -> frozen PriVi -> saved head.

The clips are cut exactly as the v3 training windows were (``data/chimp_merge_v3/merge_core.py``),
so the cross-validation scores apply:

- 16 frames over 0.8 s around the classified frame: offsets -0.40, -0.35, ..., +0.35 s, each the
  nearest source frame (an exact tie takes the earlier frame); the classified frame is slot 8.
- One crop for all 16 frames: the union of the chimp's tracked boxes from the first to the last of
  those frames, made square (longest side x 1.3, i.e. a 15% margin each side), centred, clipped to
  the image. The crop is resized to 224 x 224 with INTER_AREA.
- PriVi (ViT-L) at 16 frames, layer 23 tokens averaged over space and time (1,024 features),
  ImageNet normalisation; then the saved head (standardisation + logistic regression or MLP) gives
  the 16 class probabilities. Single-label: the reported behaviour is the most probable class.

Differences from training that cannot be avoided: boxes come from the detector and tracker, not from
annotations, and near the start and end of a video the missing frames repeat the first or last frame
(v3 had no windows there).

Self-contained (NumPy, OpenCV, PyTorch and the vendored PriVi code), so it runs both in this checkout
and in the staged Hugging Face bundle.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys

import cv2
import numpy as np


CLIP_FRAMES = 16
CLIP_SECONDS = Fraction(4, 5)
CROP_MARGIN = 0.15
IMAGE_SIZE = 224
PRIVI_LAYER = 23
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HEAD_FORMAT_VERSION = 1


def window_indices(anchor: int, fps: float, frame_count: int) -> list[int]:
    """The 16 source frames of the v3 window around ``anchor`` (constant frame rate)."""
    rate = Fraction(fps).limit_denominator(1001)
    indices = []
    for slot in range(CLIP_FRAMES):
        wanted = anchor + Fraction(slot - CLIP_FRAMES // 2, CLIP_FRAMES) * CLIP_SECONDS * rate
        lower = math.floor(wanted)
        index = lower if wanted - lower <= Fraction(1, 2) else lower + 1    # ties: earlier frame
        indices.append(min(max(index, 0), frame_count - 1))
    return indices


def window_crop(boxes, width: int, height: int) -> list[int]:
    """Square crop around the union of ``boxes`` (x1, y1, x2, y2), as in v3's ``supported_crop``."""
    boxes = np.array(boxes, dtype=np.float64).reshape(-1, 4)       # a copy: the input may be read-only
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    x1, y1 = boxes[:, 0].min(), boxes[:, 1].min()
    x2, y2 = boxes[:, 2].max(), boxes[:, 3].max()
    side = max(x2 - x1, y2 - y1) * (1 + 2 * CROP_MARGIN)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = [max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2)),
            min(width, math.ceil(cx + side / 2)), min(height, math.ceil(cy + side / 2))]
    if not (crop[2] > crop[0] and crop[3] > crop[1]):
        raise ValueError("Empty crop: the tracked box has no area inside the video.")
    return crop


def cut_clip(frames, crop) -> np.ndarray:
    """(16, H, W, 3) RGB uint8 frames -> (16, 224, 224, 3) uint8 crop, INTER_AREA as in training."""
    x1, y1, x2, y2 = crop
    return np.stack([cv2.resize(frame[y1:y2, x1:x2], (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
                     for frame in frames])


def iter_clips(video_path, plan):
    """Yield (key, clip) for each (key, indices, crop) in ``plan``, decoding the video once, in order."""
    order = sorted(plan, key=lambda item: max(item[1]))
    if not order:
        return
    needed = {index for _, indices, _ in order for index in indices}
    keep_from = np.minimum.accumulate([min(indices) for _, indices, _ in order][::-1])[::-1]
    capture = cv2.VideoCapture(str(video_path))
    buffer, position, index = {}, 0, 0
    try:
        while position < len(order):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended at frame {index} before all behaviour clips were cut.")
            if index in needed:
                buffer[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            while position < len(order) and max(order[position][1]) <= index:
                key, indices, crop = order[position]
                yield key, cut_clip([buffer[i] for i in indices], crop)
                position += 1
                if position < len(order):
                    for stale in [k for k in buffer if k < keep_from[position]]:
                        del buffer[stale]
            index += 1
    finally:
        capture.release()


class FrozenPriVi:
    """PriVi with the v3 extraction settings: 16 frames, layer 23, float16 on CUDA, float32 on CPU."""

    def __init__(self, checkpoint, device):
        import torch

        vendor = str(Path(__file__).resolve().parent.parent / "notebooks/privi-main")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        from privi.backbones.vjepa import VJEPA

        self.torch, self.device = torch, torch.device(device)
        self.model = VJEPA(cfg={
            "pretrained_path": str(checkpoint), "training_mode": "frozen", "out_layers": [PRIVI_LAYER],
            "frames_per_clip": CLIP_FRAMES, "dtype": "float16" if self.device.type == "cuda" else "float32",
        }, device=str(self.device)).requires_grad_(False).eval().to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1, 1)

    def features(self, clips: np.ndarray) -> np.ndarray:
        """(B, 16, 224, 224, 3) uint8 -> (B, 1024) float32: tokens averaged over space and time."""
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(clips).to(self.device).permute(0, 4, 1, 2, 3).float().div_(255.0)
            tokens = self.model((x - self.mean) / self.std)[PRIVI_LAYER].float()
            if tokens.shape[1] != 8 * 14 * 14:
                raise ValueError(f"Unexpected PriVi token count {tokens.shape[1]}")
            return tokens.mean(dim=1).cpu().numpy()


class SavedHead:
    """A head saved by notebooks/classifier_v3_final_models.ipynb (standardisation + logreg or MLP)."""

    def __init__(self, path):
        import torch
        from torch import nn

        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("format_version") != HEAD_FORMAT_VERSION:
            raise ValueError(f"{Path(path).name} is not a v3 final-head file.")
        self.torch = torch
        self.backbone, self.kind, self.setting = saved["backbone"], saved["head"], saved["setting"]
        self.class_names = tuple(saved["class_names"])
        self.mean = np.asarray(saved["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(saved["scaler_scale"], dtype=np.float32)
        if self.kind == "logreg":
            self.weight, self.bias = saved["params"]["weight"].float(), saved["params"]["bias"].float()
            self.model = None
        else:
            s = saved["head_settings"]
            d, k = len(self.mean), len(self.class_names)
            self.model = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, s["hidden"]), nn.GELU(),
                                       nn.Dropout(s["dropout"]), nn.Linear(s["hidden"], k))
            self.model.load_state_dict(saved["params"])
            self.model.eval()

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy((np.asarray(features, dtype=np.float32) - self.mean) / self.scale)
        with self.torch.no_grad():
            logits = x @ self.weight + self.bias if self.model is None else self.model(x)
            return logits.softmax(1).numpy()


def classify_tracks(video_path, detections, action_frames, metadata, backbone, head,
                    progress=None, batch_size=8):
    """Classify every tracked chimp on every action frame.

    ``detections``: the tracker's DataFrame (frame, track_id, x1, y1, x2, y2, detection_score), ideally
    on every frame. Returns one dict per (action frame, track): the frame's box and score, the 16
    probabilities and the top class.
    """
    if head.backbone != "privi":
        raise ValueError(f"This classifier needs a PriVi head, not {head.backbone!r}.")
    if detections.empty:
        return []
    width, height = int(metadata["width"]), int(metadata["height"])
    fps, frame_count = float(metadata["fps"]), int(metadata["frame_count"])
    tracks = {str(track): group.sort_values("frame") for track, group in detections.groupby("track_id")}
    anchors = detections[detections["frame"].isin(set(int(f) for f in action_frames))]
    plan, anchor_rows = [], {}
    for row in anchors.itertuples(index=False):
        indices = window_indices(int(row.frame), fps, frame_count)
        track = tracks[str(row.track_id)]
        inside = track[(track["frame"] >= indices[0]) & (track["frame"] <= indices[-1])]
        crop = window_crop(inside[["x1", "y1", "x2", "y2"]].to_numpy(), width, height)
        key = (int(row.frame), str(row.track_id))
        plan.append((key, indices, crop))
        anchor_rows[key] = row

    results, keys, clips = [], [], []

    def flush():
        probabilities = head.predict_proba(backbone.features(np.stack(clips)))
        for key, p in zip(keys, probabilities):
            row = anchor_rows[key]
            top = int(p.argmax())
            results.append({
                "frame": key[0], "track_id": key[1],
                "bbox": [float(row.x1), float(row.y1), float(row.x2), float(row.y2)],
                "score": float(row.detection_score),
                "top_id": top, "top_name": head.class_names[top], "top_score": float(p[top]),
                "probabilities": {name: round(float(v), 6) for name, v in zip(head.class_names, p)},
            })
        keys.clear(), clips.clear()
        if progress:
            progress(len(results), len(plan))

    for key, clip in iter_clips(video_path, plan):
        keys.append(key), clips.append(clip)
        if len(clips) == batch_size:
            flush()
    if clips:
        flush()
    return sorted(results, key=lambda r: (r["frame"], r["track_id"]))
