"""Calibrate PriVi action thresholds from saved features and classifier heads.

This script performs inference and validation-based threshold selection only. It
does not extract PriVi features and does not train either classifier head.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from notebooks.video_pipeline import (
    calibrated_multilabel_metrics,
    load_action_head,
    multilabel_metrics,
    predict_action_probabilities,
    select_global_threshold,
    select_per_class_thresholds,
)


def _load_bundle(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature cache: {path}")
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    required = {"features", "targets", "class_names", "sample_ids"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"{path.name} is missing keys: {sorted(missing)}")
    if bundle["features"].ndim != 2 or bundle["targets"].ndim != 2:
        raise ValueError(f"{path.name} features and targets must be two-dimensional.")
    if len(bundle["features"]) != len(bundle["targets"]):
        raise ValueError(f"{path.name} feature and target counts do not match.")
    return bundle


def calibrate(artifact_dir: Path, *, min_support: int = 50) -> dict[str, object]:
    artifact_dir = artifact_dir.resolve()
    bundles = {
        split: _load_bundle(artifact_dir / f"{split}_privi_features_fast.pt")
        for split in ("val", "test")
    }
    class_names = list(bundles["val"]["class_names"])
    if list(bundles["test"]["class_names"]) != class_names:
        raise ValueError("Validation and test caches use different class orders.")
    num_classes = len(class_names)
    action_ids = list(range(1, num_classes + 1))
    threshold_grid = np.round(np.arange(0.05, 1.0, 0.05), 2)

    probabilities: dict[tuple[str, str], np.ndarray] = {}
    checkpoints: dict[str, dict] = {}
    diagnostics_frames = []
    threshold_frames = []
    metric_rows = []
    selected_by_head: dict[str, dict[str, float | np.ndarray]] = {}

    for head_name in ("linear", "mlp"):
        model, checkpoint = load_action_head(
            artifact_dir / f"{head_name}_head.pt",
            expected_head=head_name,
            expected_class_names=class_names,
        )
        checkpoints[head_name] = checkpoint
        if list(checkpoint.get("class_names", class_names)) != class_names:
            raise ValueError(f"{head_name}_head.pt uses a different class order.")

        for split, bundle in bundles.items():
            probabilities[(head_name, split)] = predict_action_probabilities(
                model, bundle["features"]
            )

        val_targets = bundles["val"]["targets"].numpy()
        val_probabilities = probabilities[(head_name, "val")]
        global_threshold, diagnostics = select_global_threshold(
            val_targets, val_probabilities, threshold_grid, metric="micro_f1"
        )
        diagnostics.insert(0, "head", head_name)
        diagnostics_frames.append(diagnostics)

        per_class_thresholds, threshold_table = select_per_class_thresholds(
            val_targets,
            val_probabilities,
            threshold_grid,
            class_names=class_names,
            action_ids=action_ids,
            min_support=min_support,
            fallback_threshold=global_threshold,
        )
        threshold_table.insert(0, "head", head_name)
        threshold_table.insert(1, "global_threshold", global_threshold)
        threshold_frames.append(threshold_table)
        selected_by_head[head_name] = {
            "fixed_0.5": 0.5,
            "global_validation": global_threshold,
            "per_class_validation": per_class_thresholds,
        }

        for method, thresholds in selected_by_head[head_name].items():
            for split, bundle in bundles.items():
                targets = bundle["targets"].numpy()
                fixed_metrics = calibrated_multilabel_metrics(
                    targets, probabilities[(head_name, split)], thresholds
                )
                ranking_metrics = multilabel_metrics(
                    targets, probabilities[(head_name, split)], threshold=0.5
                )
                metric_rows.append(
                    {
                        "head": head_name,
                        "method": method,
                        "split": split,
                        "macro_ap": ranking_metrics["macro_ap"],
                        "weighted_ap": ranking_metrics["weighted_ap"],
                        **fixed_metrics,
                    }
                )

    diagnostics_table = pd.concat(diagnostics_frames, ignore_index=True)
    threshold_table = pd.concat(threshold_frames, ignore_index=True)
    metrics_table = pd.DataFrame(metric_rows)

    diagnostics_table.to_csv(artifact_dir / "threshold_diagnostics.csv", index=False)
    threshold_table.to_csv(artifact_dir / "calibrated_thresholds.csv", index=False)
    metrics_table.to_csv(artifact_dir / "calibration_metrics.csv", index=False)

    best_head = max(
        checkpoints,
        key=lambda name: float(checkpoints[name]["best_validation_macro_ap"]),
    )
    method_priority = {"fixed_0.5": 0, "global_validation": 1, "per_class_validation": 2}
    validation_candidates = metrics_table.query(
        "head == @best_head and split == 'val'"
    ).copy()
    validation_candidates["method_priority"] = validation_candidates["method"].map(
        method_priority
    )
    best_method_row = validation_candidates.sort_values(
        ["micro_f1", "micro_precision", "method_priority"],
        ascending=[False, False, True],
    ).iloc[0]
    best_method = str(best_method_row["method"])
    chosen = selected_by_head[best_head][best_method]
    chosen_array = (
        np.full(num_classes, float(chosen), dtype=np.float64)
        if np.asarray(chosen).ndim == 0
        else np.asarray(chosen, dtype=np.float64)
    )
    deployment_table = pd.DataFrame(
        {
            "head": best_head,
            "method": best_method,
            "action_id": action_ids,
            "action": class_names,
            "threshold": chosen_array,
        }
    )
    deployment_table.to_csv(
        artifact_dir / "selected_action_thresholds.csv", index=False
    )

    selection = {
        "selected_head": best_head,
        "head_validation_macro_ap": float(
            checkpoints[best_head]["best_validation_macro_ap"]
        ),
        "selected_method": best_method,
        "selection_metric": "validation micro_f1; precision tie-break; simpler method tie-break",
        "min_validation_support_for_per_class_threshold": min_support,
    }
    (artifact_dir / "threshold_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    print("\nValidation comparison")
    print(
        metrics_table.query("split == 'val'")[
            [
                "head",
                "method",
                "micro_precision",
                "micro_recall",
                "micro_f1",
                "avg_predicted_labels_per_sample",
                "avg_true_labels_per_sample",
            ]
        ].to_string(index=False)
    )
    print("\nSelected configuration")
    print(json.dumps(selection, indent=2))
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("notebooks/work/privi_per_chimp_classifier_artifacts"),
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=50,
        help="Minimum validation positives required to tune an action separately.",
    )
    args = parser.parse_args()
    calibrate(args.artifact_dir, min_support=args.min_support)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
