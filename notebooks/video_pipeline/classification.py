"""Small action heads trained on frozen PriVi clip features."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn


class LinearActionHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class MLPActionHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def load_action_head(
    path: str | Path,
    *,
    expected_head: str | None = None,
    expected_class_names: Sequence[str] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict]:
    """Load a trusted locally trained linear or MLP action-head checkpoint."""

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Action-head checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = tuple(str(value) for value in checkpoint["class_names"])
    if expected_class_names is not None and class_names != tuple(expected_class_names):
        raise ValueError("Action-head class names/order do not match the expected taxonomy.")
    head_name = str(checkpoint["head"])
    if expected_head is not None and head_name != expected_head:
        raise ValueError(
            f"Expected a {expected_head!r} action head, but checkpoint contains {head_name!r}."
        )
    embedding_dim = int(checkpoint["embedding_dim"])
    if head_name == "linear":
        model = LinearActionHead(embedding_dim, len(class_names))
    elif head_name == "mlp":
        model = MLPActionHead(embedding_dim, len(class_names))
    else:
        raise ValueError(f"Unsupported action head: {head_name!r}")
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def predict_action_probabilities(
    model: nn.Module,
    features: torch.Tensor,
    *,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return sigmoid probabilities for one or more PriVi feature vectors."""

    if features.ndim != 2 or len(features) == 0:
        raise ValueError("features must have shape (samples, embedding_dim).")
    device = next(model.parameters()).device
    batches = []
    for start in range(0, len(features), batch_size):
        logits = model(features[start : start + batch_size].float().to(device))
        batches.append(torch.sigmoid(logits).cpu())
    return torch.cat(batches).numpy()
