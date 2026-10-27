import csv
import hashlib
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


REPO_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = [
    "sitting",
    "standing",
    "walking",
    "hanging",
    "climbing_up",
    "climbing_down",
    "running",
]

SEED = 42
N_FOLDS = 5


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest_path = (
        REPO_ROOT / "reports/chimpbehave/clip_manifest.csv"
    )
    feature_path = (
        REPO_ROOT / "audit_work/chimpbehave/features/features.npz"
    )
    prediction_dir = REPO_ROOT / "audit_work/chimpbehave/predictions"
    report_dir = REPO_ROOT / "reports/chimpbehave"

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    with np.load(feature_path, allow_pickle=False) as saved:
        features = saved["features"].copy()
        labels = saved["label_ids"].copy()
        groups = saved["source_recordings"].copy()
        clip_names = saved["clip_names"].copy()
        saved_manifest_hash = str(saved["manifest_sha256"].item())

    current_manifest_hash = file_hash(manifest_path)

    if saved_manifest_hash != current_manifest_hash:
        raise ValueError("The manifest changed after feature extraction.")

    if clip_names.tolist() != [row["clip_name"] for row in rows]:
        raise ValueError("Features and manifest are in different orders.")

    expected_labels = np.array(
        [int(row["label_id"]) for row in rows], dtype=np.int64
    )
    expected_groups = np.array(
        [row["source_recording"] for row in rows], dtype=str
    )

    if not np.array_equal(labels, expected_labels):
        raise ValueError("Feature labels do not match the manifest.")

    if not np.array_equal(groups, expected_groups):
        raise ValueError("Source recordings do not match the manifest.")

    classes = np.arange(len(CLASS_NAMES))

    if not np.array_equal(np.unique(labels), classes):
        raise ValueError("Expected all seven class IDs, from 0 to 6.")

    if features.shape != (len(rows), 1024):
        raise ValueError(f"Unexpected feature shape: {features.shape}")

    if not np.isfinite(features).all():
        raise ValueError("Features contain invalid numbers.")

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )
    folds = list(splitter.split(features, labels, groups))

    # Check every fold before spending time training.
    for fold_number, (train_indices, held_out_indices) in enumerate(
        folds, start=1
    ):
        train_sources = set(groups[train_indices])
        held_out_sources = set(groups[held_out_indices])

        if train_sources & held_out_sources:
            raise ValueError(f"Source overlap in fold {fold_number}.")

        missing = sorted(set(classes) - set(labels[train_indices]))
        if missing:
            names = [CLASS_NAMES[index] for index in missing]
            raise ValueError(
                f"Fold {fold_number} has no training examples for {names}. "
                "Review the fold assignments before continuing."
            )

    probabilities = np.full(
        (len(rows), len(CLASS_NAMES)), np.nan, dtype=np.float64
    )
    fold_ids = np.full(len(rows), -1, dtype=np.int64)
    prediction_counts = np.zeros(len(rows), dtype=np.int64)
    baseline_predictions = np.full(len(rows), -1, dtype=np.int64)
    fold_details = []

    for fold_number, (train_indices, held_out_indices) in enumerate(
        folds, start=1
    ):
        print(
            f"\nFold {fold_number}/{N_FOLDS}: "
            f"{len(train_indices):,} training clips, "
            f"{len(held_out_indices):,} held-out clips",
            flush=True,
        )

        # The scaler learns only from this fold's training clips.
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                solver="lbfgs",
                max_iter=3000,
                random_state=SEED,
            ),
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            with threadpool_limits(limits=4):
                model.fit(features[train_indices], labels[train_indices])
                fold_probs = model.predict_proba(
                    features[held_out_indices]
                )

        if not np.array_equal(model.classes_, classes):
            raise ValueError("Classifier probability columns are unexpected.")

        probabilities[held_out_indices] = fold_probs
        fold_ids[held_out_indices] = fold_number
        prediction_counts[held_out_indices] += 1

        majority_class = int(
            np.bincount(labels[train_indices], minlength=7).argmax()
        )
        baseline_predictions[held_out_indices] = majority_class

        predicted = fold_probs.argmax(axis=1)
        accuracy = accuracy_score(labels[held_out_indices], predicted)

        fold_details.append({
            "fold": fold_number,
            "training_clips": len(train_indices),
            "held_out_clips": len(held_out_indices),
            "training_sources": sorted(set(groups[train_indices].tolist())),
            "held_out_sources": sorted(
                set(groups[held_out_indices].tolist())
            ),
            "training_class_counts": np.bincount(
                labels[train_indices], minlength=7
            ).tolist(),
            "held_out_class_counts": np.bincount(
                labels[held_out_indices], minlength=7
            ).tolist(),
            "accuracy": float(accuracy),
        })

        print(f"Fold accuracy: {accuracy:.3f}", flush=True)

    if not np.all(prediction_counts == 1):
        raise ValueError("Every clip must receive exactly one prediction.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Some predicted probabilities are missing or invalid.")

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=1), 1.0)
    ):
        raise ValueError("Invalid probability values or row totals.")

    predicted = probabilities.argmax(axis=1)
    per_class = classification_report(
        labels,
        predicted,
        labels=classes,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report = {
        "purpose": "Grouped out-of-fold predictions for label auditing",
        "not_an_untouched_test_benchmark": True,
        "clip_count": len(rows),
        "source_count": len(set(groups)),
        "fold_count": N_FOLDS,
        "seed": SEED,
        "grouping": "source_recording",
        "source_overlap_within_each_fold": 0,
        "classifier": "StandardScaler + LogisticRegression",
        "classifier_C": 0.1,
        "class_weight": None,
        "probabilities_calibrated": False,
        "backbone_pretraining_overlap": "Not verified",
        "broader_leakage_audit": "Deferred",
        "manifest_sha256": current_manifest_hash,
        "features_sha256": file_hash(feature_path),
        "script_sha256": file_hash(Path(__file__)),
        "versions": {
            name: version(name)
            for name in ("numpy", "scikit-learn")
        },
        "class_names": CLASS_NAMES,
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(
            f1_score(
                labels,
                predicted,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "majority_baseline_accuracy": float(
            accuracy_score(labels, baseline_predictions)
        ),
        "log_loss": float(
            log_loss(labels, probabilities, labels=classes)
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            labels, predicted, labels=classes
        ).tolist(),
        "folds": fold_details,
    }

    prediction_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    output_path = prediction_dir / "oof_predictions.npz"
    temporary = output_path.with_suffix(".tmp")

    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            pred_probs=probabilities,
            labels=labels,
            clip_names=clip_names,
            source_recordings=groups,
            fold_ids=fold_ids,
            class_names=np.asarray(CLASS_NAMES, dtype=str),
            manifest_sha256=np.asarray(current_manifest_hash),
        )
    temporary.replace(output_path)

    report["predictions_sha256"] = file_hash(output_path)
    report_path = report_dir / "classifier_report.json"
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nHeld-out prediction results:")
    print(
        classification_report(
            labels,
            predicted,
            labels=classes,
            target_names=CLASS_NAMES,
            digits=3,
            zero_division=0,
        )
    )
    print(f"Classifier accuracy: {report['accuracy']:.3f}")
    print(f"Macro F1: {report['macro_f1']:.3f}")
    print(
        "Majority-only baseline accuracy: "
        f"{report['majority_baseline_accuracy']:.3f}"
    )
    print(f"\nPredictions saved to: {output_path}")
    print(f"Report saved to: {report_path}")
    print("No dataset files were changed. Cleanlab has not run yet.")


if __name__ == "__main__":
    main()