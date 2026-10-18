"""Consistent multi-label action-classification evaluation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def _validated_arrays(
    targets: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    targets_array = np.asarray(targets)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if targets_array.ndim != 2 or probability_array.ndim != 2:
        raise ValueError("targets and probabilities must both have shape (samples, classes).")
    if targets_array.shape != probability_array.shape:
        raise ValueError(
            f"targets shape {targets_array.shape} does not match "
            f"probabilities shape {probability_array.shape}."
        )
    if targets_array.shape[0] == 0 or targets_array.shape[1] == 0:
        raise ValueError("targets and probabilities cannot be empty.")
    if not np.isin(targets_array, (0, 1)).all():
        raise ValueError("targets must be binary values 0 or 1.")
    if not np.isfinite(probability_array).all():
        raise ValueError("probabilities must be finite.")
    if ((probability_array < 0) | (probability_array > 1)).any():
        raise ValueError("probabilities must lie in [0, 1].")
    return targets_array.astype(np.int8, copy=False), probability_array


def per_class_average_precision(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    action_ids: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Return support, prevalence, and AP for every class.

    Average precision is ``NaN`` when a split has no positive example for the
    class. Keeping that row makes unsupported classes explicit while allowing
    macro AP to exclude them in a documented way.
    """

    target_array, probability_array = _validated_arrays(targets, probabilities)
    num_classes = target_array.shape[1]
    names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    ids = list(action_ids) if action_ids is not None else list(range(num_classes))
    if len(names) != num_classes or len(ids) != num_classes:
        raise ValueError("class_names and action_ids must match the number of classes.")

    rows: list[dict[str, object]] = []
    for index in range(num_classes):
        support = int(target_array[:, index].sum())
        ap = (
            float(average_precision_score(target_array[:, index], probability_array[:, index]))
            if support > 0
            else float("nan")
        )
        rows.append(
            {
                "class_index": index,
                "action_id": ids[index],
                "action": names[index],
                "support": support,
                "prevalence": support / len(target_array),
                "average_precision": ap,
                "included_in_macro": support > 0,
            }
        )
    return pd.DataFrame(rows)


def multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Calculate ranking and fixed-threshold metrics for multi-label outputs."""

    target_array, probability_array = _validated_arrays(targets, probabilities)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1].")
    class_table = per_class_average_precision(target_array, probability_array)
    included = class_table["included_in_macro"].to_numpy(dtype=bool)
    support = class_table["support"].to_numpy(dtype=np.int64)
    ap = class_table["average_precision"].to_numpy(dtype=np.float64)
    predictions = probability_array >= float(threshold)

    if included.any():
        macro_ap = float(np.nanmean(ap))
        weighted_ap = float(np.nansum(ap * support) / support[included].sum())
    else:
        macro_ap = weighted_ap = float("nan")
    return {
        "macro_ap": macro_ap,
        "included_classes": int(included.sum()),
        "weighted_ap": weighted_ap,
        "threshold": float(threshold),
        "micro_precision": float(
            precision_score(target_array, predictions, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(target_array, predictions, average="micro", zero_division=0)
        ),
        "micro_f1": float(f1_score(target_array, predictions, average="micro", zero_division=0)),
        "avg_predicted_labels_per_sample": float(predictions.sum(axis=1).mean()),
        "avg_true_labels_per_sample": float(target_array.sum(axis=1).mean()),
    }


def no_skill_macro_ap(targets: np.ndarray) -> float:
    """Return expected macro AP for random ranking: mean supported prevalence."""

    target_array = np.asarray(targets)
    if target_array.ndim != 2 or target_array.shape[0] == 0 or target_array.shape[1] == 0:
        raise ValueError("targets must be a non-empty (samples, classes) array.")
    if not np.isin(target_array, (0, 1)).all():
        raise ValueError("targets must be binary values 0 or 1.")
    support = target_array.sum(axis=0)
    included = support > 0
    if not included.any():
        return float("nan")
    return float((support[included] / len(target_array)).mean())


def threshold_diagnostics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Evaluate global thresholds without altering threshold-free AP metrics."""

    target_array, probability_array = _validated_arrays(targets, probabilities)
    candidates = list(thresholds) if thresholds is not None else np.linspace(0.1, 0.9, 17).tolist()
    if not candidates:
        raise ValueError("At least one threshold is required.")
    rows: list[dict[str, float]] = []
    for threshold in candidates:
        numeric_threshold = float(threshold)
        metrics = multilabel_metrics(
            target_array,
            probability_array,
            threshold=numeric_threshold,
        )
        rows.append(
            {
                "threshold": numeric_threshold,
                "micro_precision": float(metrics["micro_precision"]),
                "micro_recall": float(metrics["micro_recall"]),
                "micro_f1": float(metrics["micro_f1"]),
                "avg_predicted_labels_per_sample": float(
                    metrics["avg_predicted_labels_per_sample"]
                ),
                "avg_true_labels_per_sample": float(metrics["avg_true_labels_per_sample"]),
            }
        )
    return pd.DataFrame(rows)


def select_global_threshold(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: Iterable[float] | None = None,
    *,
    metric: str = "micro_f1",
) -> tuple[float, pd.DataFrame]:
    """Select one validation threshold and return the complete diagnostics table."""

    allowed_metrics = {"micro_f1", "micro_precision", "micro_recall"}
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of {sorted(allowed_metrics)}.")
    diagnostics = threshold_diagnostics(targets, probabilities, thresholds)
    best = diagnostics.sort_values(
        [metric, "micro_precision", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]
    return float(best["threshold"]), diagnostics
