"""Behaviour classifier v3 for the dashboard: tracked chimp -> v3 clip -> model -> 16 probabilities.

The clips are cut exactly as the v3 training windows were (``data/chimp_merge_v3/merge_core.py``),
so the cross-validation scores apply:

- 16 frames over 0.8 s around the classified frame: offsets -0.40, -0.35, ..., +0.35 s, each the
  nearest source frame (an exact tie takes the earlier frame); the classified frame is slot 8.
- One crop for all 16 frames: the union of the chimp's tracked boxes from the first to the last of
  those frames, made square (longest side x 1.3, i.e. a 15% margin each side), centred, clipped to
  the image. The crop is resized to 224 x 224 with INTER_AREA.

The models (one behaviour per chimp: the most probable of the 16 classes):

- ``v3_privi``: frozen PriVi (ViT-L, 16 frames, layer 23 tokens averaged) + a saved final head.
- ``v3_mobilenet``: frozen MobileNetV3-Large (each frame, last conv map averaged) + a saved final head.
- ``v3_videomae``: VideoMAE-B fine-tuned on all 19 recordings. Its frames go through the same JPEG
  (quality 90) round trip as its training cache.
- ``v3_privi_videomae``: the average of the ``v3_privi`` and ``v3_videomae`` probabilities.

Differences from training that cannot be avoided: boxes come from the detector and tracker, not from
annotations, and near the start and end of a video the missing frames repeat the first or last frame
(v3 had no windows there).

Self-contained (NumPy, OpenCV, PyTorch, torchvision, transformers and the vendored PriVi code), so it
runs both in this checkout and in the staged Hugging Face bundle.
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
CLASS_NAMES = ("moving", "climbing", "resting", "sleeping", "solitary object playing", "eating",
               "manipulating object", "grooming", "being groomed", "embracing", "carrying",
               "being carried", "nursing", "being nursed", "playing", "touching")

# The weight files each adapter needs (keys of the registry entry's "weights").
ADAPTER_WEIGHTS = {
    "v3_privi": ("backbone", "head"),
    "v3_mobilenet": ("head",),
    "v3_videomae": ("model",),
    "v3_privi_videomae": ("backbone", "head", "model"),
}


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


def jpeg_round_trip(clip: np.ndarray, quality: int = 90) -> np.ndarray:
    """(16, 224, 224, 3) RGB uint8 through JPEG and back, as the fine-tuning clip cache stored frames."""
    out = []
    for frame in clip:
        ok, encoded = cv2.imencode(".jpg", frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        out.append(cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    return np.stack(out)


class FrozenPriVi:
    """PriVi with the v3 extraction settings: 16 frames, layer 23, float16 on CUDA, float32 on CPU."""

    name = "privi"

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


class FrozenMobileNet:
    """MobileNetV3-Large (ImageNet) as in the v3 extraction: each frame, last conv map averaged (960)."""

    name = "mobilenet_v3_large"

    def __init__(self, device):
        import torch
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        self.torch, self.device = torch, torch.device(device)
        self.model = mobilenet_v3_large(weights=weights).features.requires_grad_(False).eval().to(self.device)
        self.mean = torch.tensor(weights.transforms().mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(weights.transforms().std, device=self.device).view(1, 3, 1, 1)

    def features(self, clips: np.ndarray) -> np.ndarray:
        torch = self.torch
        b, t = clips.shape[:2]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            x = torch.from_numpy(clips).to(self.device).reshape(b * t, *clips.shape[2:]).permute(0, 3, 1, 2)
            maps = self.model((x.float().div_(255.0) - self.mean) / self.std)       # (B*T, 960, 7, 7)
        return maps.float().reshape(b, t, *maps.shape[1:]).mean(dim=(1, 3, 4)).cpu().numpy()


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


class FrozenScorer:
    """Frozen backbone + saved head."""

    def __init__(self, backbone, head):
        if head.backbone != backbone.name:
            raise ValueError(f"The head was trained on {head.backbone} features, not {backbone.name}.")
        self.backbone, self.head, self.class_names = backbone, head, head.class_names

    def predict(self, clips: np.ndarray) -> np.ndarray:
        return self.head.predict_proba(self.backbone.features(clips))


class FineTunedVideoMAE:
    """VideoMAE-B fine-tuned on v3 (classifier_v3_phase_a2_finetune_videomae_all.ipynb), in 32-bit."""

    def __init__(self, path, device):
        import torch
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        saved = torch.load(path, map_location="cpu", weights_only=False)
        settings = saved.get("settings", {})
        if settings.get("backbone") != "videomae_b" or settings.get("image_size") != IMAGE_SIZE:
            raise ValueError(f"{Path(path).name} is not a fine-tuned v3 VideoMAE-B checkpoint.")
        self.torch, self.device = torch, torch.device(device)
        self.quality = int(settings["jpeg_quality"])
        config = VideoMAEConfig.from_pretrained(settings["videomae_weights"], num_labels=len(CLASS_NAMES))
        self.net = VideoMAEForVideoClassification(config)
        state = {k.removeprefix("net."): v.float() for k, v in saved["model"].items()}
        self.net.load_state_dict(state)
        self.net.requires_grad_(False).eval().to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 1, 3, 1, 1)
        self.class_names = CLASS_NAMES

    def predict(self, clips: np.ndarray) -> np.ndarray:
        torch = self.torch
        clips = np.stack([jpeg_round_trip(clip, self.quality) for clip in clips])
        with torch.no_grad():
            x = torch.from_numpy(clips).to(self.device).permute(0, 1, 4, 2, 3).float().div_(255.0)   # (B, T, 3, H, W)
            tokens = self.net.videomae(pixel_values=(x - self.mean) / self.std).last_hidden_state
            logits = self.net.classifier(self.net.fc_norm(tokens.mean(1)))
            return logits.float().softmax(1).cpu().numpy()


class AverageScorer:
    """The average of several models' probabilities (equal weights, fixed in advance)."""

    def __init__(self, *scorers):
        if len({s.class_names for s in scorers}) != 1:
            raise ValueError("The combined models must use the same classes in the same order.")
        self.scorers, self.class_names = scorers, scorers[0].class_names

    def predict(self, clips: np.ndarray) -> np.ndarray:
        return np.mean([s.predict(clips) for s in self.scorers], axis=0)


def check_weights(adapter: str, weights: dict, class_names) -> None:
    """Cheap checks before tracking starts: the heads' backbone and classes."""
    if adapter not in ADAPTER_WEIGHTS:
        raise ValueError(f"Unknown classifier v3 adapter {adapter!r}.")
    if tuple(class_names) != CLASS_NAMES:
        raise ValueError("Classifier v3 entries must list the 16 v3 class_names in order.")
    if "head" in weights:
        head = SavedHead(weights["head"])
        wanted = "mobilenet_v3_large" if adapter == "v3_mobilenet" else "privi"
        if head.backbone != wanted or head.class_names != CLASS_NAMES:
            raise ValueError(f"The head file must be a {wanted} head with the 16 v3 classes.")


def build_scorer(adapter: str, weights: dict, device):
    """The model for a registry entry. ``weights`` maps the ADAPTER_WEIGHTS keys to file paths."""
    if adapter == "v3_privi":
        return FrozenScorer(FrozenPriVi(weights["backbone"], device), SavedHead(weights["head"]))
    if adapter == "v3_mobilenet":
        return FrozenScorer(FrozenMobileNet(device), SavedHead(weights["head"]))
    if adapter == "v3_videomae":
        return FineTunedVideoMAE(weights["model"], device)
    if adapter == "v3_privi_videomae":
        return AverageScorer(FrozenScorer(FrozenPriVi(weights["backbone"], device), SavedHead(weights["head"])),
                             FineTunedVideoMAE(weights["model"], device))
    raise ValueError(f"Unknown classifier v3 adapter {adapter!r}.")


def classify_tracks(video_path, detections, action_frames, metadata, scorer, progress=None, batch_size=8):
    """Classify every tracked chimp on every action frame.

    ``detections``: the tracker's DataFrame (frame, track_id, x1, y1, x2, y2, detection_score), ideally
    on every frame. Returns one dict per (action frame, track): the frame's box and score, the 16
    probabilities and the top class.
    """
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
        probabilities = scorer.predict(np.stack(clips))
        for key, p in zip(keys, probabilities):
            row = anchor_rows[key]
            top = int(p.argmax())
            results.append({
                "frame": key[0], "track_id": key[1],
                "bbox": [float(row.x1), float(row.y1), float(row.x2), float(row.y2)],
                "score": float(row.detection_score),
                "top_id": top, "top_name": scorer.class_names[top], "top_score": float(p[top]),
                "probabilities": {name: round(float(v), 6) for name, v in zip(scorer.class_names, p)},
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

def smooth_results(results, fps, window_seconds=8.4):                 # rows from classify_tracks; frames per second
    """Average each tracked chimp's 16 probabilities over a centred time window, then retake the top label."""
    if not results or window_seconds <= 0:                             # smoothing switched off
        return results
    half = (window_seconds - 0.4) / 2 + 1e-6                           # ±4.0 s, exactly as in the notebook
    names = list(results[0]["probabilities"])                          # the 16 class names, in model order
    by_track = {}                                                      # chimp ID -> its rows
    for row in results:
        by_track.setdefault(row["track_id"], []).append(row)          # group rows by chimp
    for rows in by_track.values():                                     # one chimp at a time, never mixed
        rows.sort(key=lambda r: r["frame"])                            # time order
        times = np.array([r["frame"] / fps for r in rows])             # seconds
        probs = np.array([[r["probabilities"][n] for n in names] for r in rows])  # (n, 16)
        cumulative = np.vstack([np.zeros((1, len(names))), np.cumsum(probs, axis=0)])  # running totals
        lo = np.searchsorted(times, times - half, side="left")         # first sample in the window
        hi = np.searchsorted(times, times + half, side="right")        # one past the last sample
        smoothed = (cumulative[hi] - cumulative[lo]) / (hi - lo)[:, None]  # window average, gaps respected
        for row, p in zip(rows, smoothed):
            top = int(p.argmax())                                      # top behaviour after smoothing
            row["probabilities"] = {n: round(float(v), 6) for n, v in zip(names, p)}
            row["top_id"], row["top_name"], row["top_score"] = top, names[top], float(p[top])
    return results