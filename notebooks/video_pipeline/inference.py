"""Inference-time loading and application of calibrated action thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ActionThresholdConfig:
    """One ordered threshold per action for a specific classifier head."""

    head: str
    method: str
    action_ids: tuple[int, ...]
    action_names: tuple[str, ...]
    thresholds: tuple[float, ...]


def load_action_thresholds(
    path: str | Path,
    *,
    expected_action_names: Sequence[str] | None = None,
) -> ActionThresholdConfig:
    """Load and validate ``selected_action_thresholds.csv``."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Action threshold file does not exist: {source}")
    table = pd.read_csv(source)
    required = {"head", "method", "action_id", "action", "threshold"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Threshold table is missing columns: {sorted(missing)}")
    if table.empty:
        raise ValueError("Threshold table cannot be empty.")
    if table["head"].nunique() != 1 or table["method"].nunique() != 1:
        raise ValueError("Threshold table must describe exactly one head and method.")

    table = table.sort_values("action_id").reset_index(drop=True)
    action_ids = tuple(int(value) for value in table["action_id"])
    expected_ids = tuple(range(1, len(table) + 1))
    if action_ids != expected_ids:
        raise ValueError(f"action_id must be consecutive 1..{len(table)}.")
    action_names = tuple(str(value) for value in table["action"])
    if expected_action_names is not None and action_names != tuple(expected_action_names):
        raise ValueError("Threshold action names/order do not match the classifier taxonomy.")

    threshold_array = table["threshold"].to_numpy(dtype=np.float64)
    if not np.isfinite(threshold_array).all() or (
        (threshold_array < 0) | (threshold_array > 1)
    ).any():
        raise ValueError("Threshold values must be finite and lie in [0, 1].")
    return ActionThresholdConfig(
        head=str(table.loc[0, "head"]),
        method=str(table.loc[0, "method"]),
        action_ids=action_ids,
        action_names=action_names,
        thresholds=tuple(float(value) for value in threshold_array),
    )


def decode_action_probabilities(
    probabilities: np.ndarray,
    config: ActionThresholdConfig,
) -> list[tuple[str, ...]]:
    """Convert one or more probability rows into calibrated action labels."""

    probability_array = np.asarray(probabilities, dtype=np.float64)
    if probability_array.ndim == 1:
        probability_array = probability_array.reshape(1, -1)
    if probability_array.ndim != 2:
        raise ValueError("probabilities must have shape (samples, classes).")
    if probability_array.shape[1] != len(config.action_names):
        raise ValueError(
            "Probability class count does not match the calibrated action thresholds."
        )
    if not np.isfinite(probability_array).all() or (
        (probability_array < 0) | (probability_array > 1)
    ).any():
        raise ValueError("Probabilities must be finite and lie in [0, 1].")

    positive = probability_array >= np.asarray(config.thresholds).reshape(1, -1)
    return [
        tuple(config.action_names[index] for index in np.flatnonzero(row))
        for row in positive
    ]
