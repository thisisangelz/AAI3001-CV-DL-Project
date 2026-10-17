"""Reusable per-chimp datasets and multi-label target encoding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .video import crop_rgb_frames, preprocess_frames_for_privi, read_video_centered


def encode_multilabel_target(
    action_ids: Sequence[int],
    action_id_to_index: Mapping[int, int],
    num_classes: int | None = None,
    *,
    unknown_action: str = "error",
) -> torch.Tensor:
    """Encode action IDs as a float32 multi-hot target.

    ``unknown_action="ignore"`` is useful when a notebook trains only a
    documented primary subset of the full ChimpACT vocabulary. The default is
    deliberately strict so accidental label-map mismatches fail loudly.
    """

    if unknown_action not in {"error", "ignore"}:
        raise ValueError("unknown_action must be 'error' or 'ignore'.")
    mapping = {int(action_id): int(index) for action_id, index in action_id_to_index.items()}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("action_id_to_index must map actions to unique indices.")
    if any(index < 0 for index in mapping.values()):
        raise ValueError("action_id_to_index indices must be non-negative.")

    inferred_classes = max(mapping.values(), default=-1) + 1
    output_classes = inferred_classes if num_classes is None else int(num_classes)
    if output_classes <= 0:
        raise ValueError("num_classes must be positive.")
    if inferred_classes > output_classes:
        raise ValueError("num_classes is smaller than an index in action_id_to_index.")

    target = torch.zeros(output_classes, dtype=torch.float32)
    for value in action_ids:
        if isinstance(value, bool):
            raise ValueError("action_ids cannot contain booleans.")
        action_id = int(value)
        if action_id not in mapping:
            if unknown_action == "ignore":
                continue
            raise KeyError(f"Action ID {action_id} is absent from action_id_to_index.")
        target[mapping[action_id]] = 1.0
    return target


class PerChimpRGBDataset(Dataset):
    """Load one centred RGB clip and multi-label target per manifest row.

    One centre-frame box is expanded and applied to the complete temporal
    window, matching the frozen-feature baseline. ``clip_transform`` receives
    the cropped RGB uint8 array ``(T,H,W,3)`` and may implement training-only
    augmentation as long as it returns a PriVi-ready tensor ``(C,T,H,W)``.
    A future moving-box tracker dataset should be a separate class rather than
    silently changing this baseline contract.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        action_id_to_index: Mapping[int, int],
        project_root: str | Path | None = None,
        num_classes: int | None = None,
        num_frames: int = 16,
        temporal_window_frames: int = 64,
        image_size: int = 224,
        context_scale: float = 1.4,
        unknown_action: str = "error",
        clip_transform: Callable[[np.ndarray], torch.Tensor] | None = None,
        metadata_columns: Sequence[str] = (
            "sample_id",
            "chimp_id",
            "video_id",
            "centre_frame",
        ),
    ) -> None:
        required = {
            "video_path",
            "centre_frame",
            "bbox_xyxy",
            "action_ids",
            *metadata_columns,
        }
        missing = required - set(manifest.columns)
        if missing:
            raise ValueError(f"Manifest is missing dataset columns: {sorted(missing)}")
        if num_frames <= 0 or temporal_window_frames <= 0 or image_size <= 0:
            raise ValueError("num_frames, temporal_window_frames, and image_size must be positive.")
        if context_scale <= 0:
            raise ValueError("context_scale must be positive.")

        self.frame = manifest.reset_index(drop=True).copy()
        self.action_id_to_index = {
            int(action_id): int(index) for action_id, index in action_id_to_index.items()
        }
        inferred_classes = max(self.action_id_to_index.values(), default=-1) + 1
        self.num_classes = inferred_classes if num_classes is None else int(num_classes)
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.project_root = Path(project_root) if project_root is not None else None
        self.num_frames = int(num_frames)
        self.temporal_window_frames = int(temporal_window_frames)
        self.image_size = int(image_size)
        self.context_scale = float(context_scale)
        self.unknown_action = unknown_action
        self.metadata_columns = tuple(metadata_columns)
        self.clip_transform = clip_transform or (
            lambda crop: preprocess_frames_for_privi(crop, image_size=self.image_size)
        )

    def __len__(self) -> int:
        return len(self.frame)

    def resolve_video_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute() or self.project_root is None:
            return path
        return self.project_root / path

    def load_rgb_clip(self, index: int) -> tuple[pd.Series, np.ndarray, np.ndarray]:
        """Return the manifest row, uncropped frames, and fixed-box RGB crop."""

        row = self.frame.iloc[index]
        frames = read_video_centered(
            self.resolve_video_path(row.video_path),
            centre_frame=int(row.centre_frame),
            num_frames=self.num_frames,
            temporal_window_frames=self.temporal_window_frames,
        )
        crop = crop_rgb_frames(
            frames,
            row.bbox_xyxy,
            context_scale=self.context_scale,
        )
        return row, frames, crop

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row, _frames, crop = self.load_rgb_clip(index)
        video_tensor = self.clip_transform(crop)
        if not isinstance(video_tensor, torch.Tensor):
            raise TypeError("clip_transform must return a torch.Tensor.")
        expected_shape = (3, self.num_frames, self.image_size, self.image_size)
        if tuple(video_tensor.shape) != expected_shape:
            raise ValueError(
                f"clip_transform returned shape {tuple(video_tensor.shape)}; "
                f"expected {expected_shape}."
            )

        target = encode_multilabel_target(
            row.action_ids,
            self.action_id_to_index,
            self.num_classes,
            unknown_action=self.unknown_action,
        )
        metadata = {column: row[column] for column in self.metadata_columns}
        if "centre_frame" in metadata:
            metadata["centre_frame"] = int(metadata["centre_frame"])
        for column in ("sample_id", "chimp_id", "video_id"):
            if column in metadata:
                metadata[column] = str(metadata[column])
        return video_tensor, target, metadata


def collate_per_chimp_samples(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, Mapping[str, Any]]],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Stack per-chimp tensors while preserving row metadata as dictionaries."""

    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    videos, targets, metadata = zip(*batch)
    return torch.stack(videos), torch.stack(targets), [dict(item) for item in metadata]
