"""Small detection helpers for the ChimpACT frame-level baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .video import read_video_centered


_FRAME_COLUMNS = (
    "sample_id",
    "video_id",
    "video_path",
    "centre_frame",
    "split",
    "gt_boxes",
    "gt_chimp_ids",
    "num_chimps",
)


def build_frame_detection_manifest(per_chimp_manifest: pd.DataFrame) -> pd.DataFrame:
    """Group per-chimp rows into one detection sample per annotated RGB frame."""

    required = {
        "video_id",
        "video_path",
        "centre_frame",
        "chimp_id",
        "bbox_xyxy",
        "split",
    }
    missing = required - set(per_chimp_manifest.columns)
    if missing:
        raise ValueError(f"Per-chimp manifest is missing columns: {sorted(missing)}")
    if per_chimp_manifest.empty:
        raise ValueError("Cannot build detection samples from an empty manifest.")
    if per_chimp_manifest.groupby("video_id")["split"].nunique().max() != 1:
        raise ValueError("A video appears in more than one split.")

    rows: list[dict[str, object]] = []
    grouped = per_chimp_manifest.groupby(
        ["video_id", "centre_frame"], sort=True, observed=True
    )
    for (video_id, centre_frame), group in grouped:
        video_paths = group["video_path"].astype(str).unique()
        splits = group["split"].astype(str).unique()
        if len(video_paths) != 1 or len(splits) != 1:
            raise ValueError(f"Inconsistent frame metadata for {video_id} frame {centre_frame}.")

        boxes: list[list[float]] = []
        chimp_ids: list[str] = []
        for box, chimp_id in zip(group["bbox_xyxy"], group["chimp_id"]):
            if not isinstance(box, (list, tuple, np.ndarray)) or len(box) != 4:
                raise ValueError(f"Invalid box for {video_id} frame {centre_frame}: {box!r}")
            numeric_box = [float(value) for value in box]
            if numeric_box[2] <= numeric_box[0] or numeric_box[3] <= numeric_box[1]:
                raise ValueError(
                    f"Non-positive box area for {video_id} frame {centre_frame}: {numeric_box}"
                )
            boxes.append(numeric_box)
            chimp_ids.append(str(chimp_id))

        rows.append(
            {
                "sample_id": f"{video_id}__f{int(centre_frame):06d}",
                "video_id": str(video_id),
                "video_path": video_paths[0],
                "centre_frame": int(centre_frame),
                "split": splits[0],
                "gt_boxes": boxes,
                "gt_chimp_ids": chimp_ids,
                "num_chimps": len(boxes),
            }
        )

    result = pd.DataFrame(rows, columns=_FRAME_COLUMNS)
    if result.empty or (result["num_chimps"] < 1).any():
        raise ValueError("Every frame-level detection sample must contain at least one chimp.")
    return result


def sample_frames_across_videos(
    frame_manifest: pd.DataFrame,
    limits: Mapping[str, int],
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically cap each split while spreading samples across videos."""

    rng = np.random.default_rng(seed)
    sampled: list[pd.DataFrame] = []
    for split, split_frame in frame_manifest.groupby("split", sort=False):
        limit = int(limits.get(str(split), len(split_frame)))
        if limit <= 0:
            continue
        work = split_frame.copy()
        work["_random_order"] = rng.random(len(work))
        work = work.sort_values("_random_order")
        work["_within_video_rank"] = work.groupby("video_id", sort=False).cumcount()
        work = work.sort_values(["_within_video_rank", "_random_order"])
        sampled.append(work.head(limit).drop(columns=["_random_order", "_within_video_rank"]))
    if not sampled:
        return frame_manifest.iloc[0:0].copy()
    return (
        pd.concat(sampled, ignore_index=True)
        .sort_values(["split", "video_id", "centre_frame"])
        .reset_index(drop=True)
    )


class ChimpDetectionDataset(Dataset):
    """Load one annotated RGB frame and all chimp boxes visible in it."""

    def __init__(
        self,
        frame_manifest: pd.DataFrame,
        *,
        project_root: str | Path | None = None,
        training: bool = False,
        flip_probability: float = 0.5,
        color_jitter: float = 0.1,
    ) -> None:
        self.frame = frame_manifest.reset_index(drop=True).copy()
        self.project_root = Path(project_root) if project_root is not None else None
        self.training = bool(training)
        self.flip_probability = float(flip_probability)
        self.color_jitter = float(color_jitter)
        if not 0.0 <= self.flip_probability <= 1.0:
            raise ValueError("flip_probability must be between zero and one.")
        if self.color_jitter < 0.0:
            raise ValueError("color_jitter must be non-negative.")

    def __len__(self) -> int:
        return len(self.frame)

    def _video_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute() or self.project_root is None:
            return path
        return self.project_root / path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.frame.iloc[index]
        rgb = read_video_centered(
            self._video_path(row.video_path),
            centre_frame=int(row.centre_frame),
            num_frames=1,
            temporal_window_frames=1,
        )[0]
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        boxes = torch.as_tensor(row.gt_boxes, dtype=torch.float32).reshape(-1, 4).clone()

        if self.training and torch.rand(()) < self.flip_probability:
            image = torch.flip(image, dims=(2,))
            width = image.shape[2]
            old_x1 = boxes[:, 0].clone()
            boxes[:, 0] = width - boxes[:, 2]
            boxes[:, 2] = width - old_x1
        if self.training and self.color_jitter > 0:
            contrast = 1.0 + float(torch.empty(1).uniform_(-self.color_jitter, self.color_jitter))
            brightness = float(torch.empty(1).uniform_(-self.color_jitter, self.color_jitter))
            image = (image * contrast + brightness).clamp(0.0, 1.0)

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target = {
            "boxes": boxes,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return image, target


def collate_detection_samples(batch):
    """Keep variable-size images and variable-length targets as Python lists."""

    images, targets = zip(*batch)
    return list(images), list(targets)


def box_iou_matrix(boxes_a: Sequence[Sequence[float]], boxes_b: Sequence[Sequence[float]]) -> np.ndarray:
    """Return pairwise IoU for two ``xyxy`` box collections."""

    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0.0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0.0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0.0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def greedy_iou_match(
    predicted_boxes: Sequence[Sequence[float]],   # boxes produced by detector
    ground_truth_boxes: Sequence[Sequence[float]],# annotated boxes
    *,
    min_iou: float = 0.5,  # minimum overlap to be counted as valid match
) -> tuple[
        list[tuple[int, int, float]], 
        list[int], 
        list[int]
    ]:
    """Greedily make one-to-one matches in descending IoU order."""

    if not 0.0 <= min_iou <= 1.0:
        raise ValueError("min_iou must be between zero and one.")
    
    ious = box_iou_matrix(predicted_boxes, ground_truth_boxes)
    candidates = [
        (float(ious[pred_index, gt_index]), pred_index, gt_index)
        for pred_index in range(ious.shape[0])
        for gt_index in range(ious.shape[1])
        if ious[pred_index, gt_index] >= min_iou
    ]
    matches: list[tuple[int, int, float]] = []
    used_predictions: set[int] = set()
    used_ground_truth: set[int] = set()
    for iou, pred_index, gt_index in sorted(candidates, reverse=True):
        if pred_index in used_predictions or gt_index in used_ground_truth:
            continue
        used_predictions.add(pred_index)
        used_ground_truth.add(gt_index)
        matches.append((pred_index, gt_index, iou))
    unmatched_predictions = sorted(set(range(ious.shape[0])) - used_predictions)
    unmatched_ground_truth = sorted(set(range(ious.shape[1])) - used_ground_truth)
    return matches, unmatched_predictions, unmatched_ground_truth


def build_fasterrcnn_detector(
    *,
    num_classes: int = 2,   # background or chimps
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,  # how much of ResNet 50 is tuned
    min_size: int = 480,
    max_size: int = 800,
):
    """Create Faster R-CNN and replace its predictor for background + chimp."""

    if num_classes < 2:
        raise ValueError("num_classes must include background and at least one foreground class.")
    if not 0 <= trainable_backbone_layers <= 5:
        raise ValueError("trainable_backbone_layers must be between zero and five.")

    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        weights_backbone=None,
        # TorchVision otherwise ignores this setting when loading a checkpoint
        # into a model initially constructed without pretrained weights.
        trainable_backbone_layers=trainable_backbone_layers if pretrained else None,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    trainable_names = ["layer4", "layer3", "layer2", "layer1", "conv1"][
        :trainable_backbone_layers   
    ]
    if trainable_backbone_layers == 5:
        trainable_names.append("bn1")  # batch norm layer only when whole resnet backbone being fine tuned
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad = any(name.startswith(layer) for layer in trainable_names)  # set require_grad to True if its in trainable_names
    return model
