import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from sklearn.metrics import log_loss


REPO_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.99]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    report_dir = REPO_ROOT / "reports/chimpbehave"
    manifest_path = report_dir / "clip_manifest.csv"
    classifier_report_path = report_dir / "classifier_report.json"
    prediction_path = (
        REPO_ROOT
        / "audit_work/chimpbehave/predictions/oof_predictions.npz"
    )

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    classifier_report = json.loads(
        classifier_report_path.read_text(encoding="utf-8")
    )

    with np.load(prediction_path, allow_pickle=False) as saved:
        probabilities = saved["pred_probs"].astype(np.float64, copy=True)
        labels = saved["labels"].copy()
        clip_names = saved["clip_names"].tolist()
        sources = saved["source_recordings"].tolist()
        fold_ids = saved["fold_ids"].copy()
        class_names = saved["class_names"].tolist()
        manifest_hash = str(saved["manifest_sha256"].item())

    prediction_hash = file_hash(prediction_path)

    if prediction_hash != classifier_report["predictions_sha256"]:
        raise ValueError("Predictions do not match the classifier report.")

    if manifest_hash != file_hash(manifest_path):
        raise ValueError("The manifest changed after predictions were made.")

    if manifest_hash != classifier_report["manifest_sha256"]:
        raise ValueError("The classifier report uses a different manifest.")

    if class_names != classifier_report["class_names"]:
        raise ValueError("Class order does not match the classifier report.")

    if clip_names != [row["clip_name"] for row in manifest]:
        raise ValueError("Clip order does not match the manifest.")

    expected_labels = np.array(
        [int(row["label_id"]) for row in manifest], dtype=np.int64
    )
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Labels do not match the manifest.")

    if sources != [row["source_recording"] for row in manifest]:
        raise ValueError("Source recordings do not match the manifest.")

    if fold_ids.shape != labels.shape or np.any(fold_ids < 1):
        raise ValueError("Invalid held-out fold assignments.")

    source_folds = {}
    for source, fold_id in zip(sources, fold_ids):
        source_folds.setdefault(source, set()).add(int(fold_id))

    if any(len(folds) != 1 for folds in source_folds.values()):
        raise ValueError("A source recording spans multiple held-out folds.")

    if probabilities.shape != (len(manifest), len(class_names)):
        raise ValueError("Unexpected probability array shape.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain invalid numbers.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities must be between 0 and 1.")

    row_totals = probabilities.sum(axis=1, keepdims=True)
    maximum_error = float(np.abs(row_totals - 1.0).max())

    if maximum_error > 1e-6:
        raise ValueError(
            f"Row-total error is too large for a rounding correction: "
            f"{maximum_error}"
        )

    # Correct rounding in memory; leave the saved predictions unchanged.
    probabilities /= row_totals

    print(f"Cleanlab version: {version('cleanlab')}")
    print(f"Clips: {len(manifest):,}")
    print(f"Largest row-total correction: {maximum_error:.3e}")
    print("Finding potential label issues...", flush=True)

    flagged = find_label_issues(
        labels=labels,
        pred_probs=probabilities,
        filter_by="prune_by_noise_rate",
        n_jobs=1,
    )

    label_quality = get_label_quality_scores(
        labels=labels,
        pred_probs=probabilities,
        method="self_confidence",
        adjust_pred_probs=False,
    )

    review_scores = 1.0 - label_quality
    suggestions = probabilities.argmax(axis=1)

    results = []
    for index, row in enumerate(manifest):
        label_id = int(labels[index])
        suggested_id = int(suggestions[index])
        label_name = class_names[label_id]
        class_metrics = classifier_report["per_class"][label_name]

        results.append({
            "clip_name": row["clip_name"],
            "zip_member": row["zip_member"],
            "source_recording": row["source_recording"],
            "original_segment": row["original_segment"],
            "existing_label": label_name,
            "model_suggestion": class_names[suggested_id],
            "cleanlab_flag": bool(flagged[index]),
            "review_score": float(review_scores[index]),
            "existing_label_probability": float(
                probabilities[index, label_id]
            ),
            "suggested_label_probability": float(
                probabilities[index, suggested_id]
            ),
            "held_out_fold": int(fold_ids[index]),
            "existing_class_precision": class_metrics["precision"],
            "existing_class_recall": class_metrics["recall"],
            "existing_class_f1": class_metrics["f1-score"],
        })

    flagged_rows = sorted(
        (row for row in results if row["cleanlab_flag"]),
        key=lambda row: (-row["review_score"], row["clip_name"]),
    )

    threshold_rows = []
    for threshold in THRESHOLDS:
        selected = [
            row for row in flagged_rows
            if row["review_score"] >= threshold
        ]
        threshold_rows.append({
            "review_score_cutoff": threshold,
            "flagged_clips": len(selected),
            "original_segments": len({
                row["original_segment"] for row in selected
            }),
            "source_recordings": len({
                row["source_recording"] for row in selected
            }),
        })

    report_dir.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])

    write_csv(
        report_dir / "cleanlab_all_scores.csv",
        results,
        fields,
    )
    write_csv(
        report_dir / "cleanlab_flagged_clips.csv",
        flagged_rows,
        fields,
    )
    write_csv(
        report_dir / "cleanlab_threshold_counts.csv",
        threshold_rows,
        list(threshold_rows[0]),
    )

    run_record = {
        "versions": {
            name: version(name)
            for name in ("cleanlab", "numpy", "scikit-learn")
        },
        "manifest_sha256": manifest_hash,
        "predictions_sha256": prediction_hash,
        "script_sha256": file_hash(Path(__file__)),
        "filter_by": "prune_by_noise_rate",
        "label_quality_method": "self_confidence",
        "adjust_pred_probs": False,
        "review_score_definition": "1 - P(existing label)",
        "review_score_is_calibrated_error_probability": False,
        "probabilities_normalized_in_memory": True,
        "maximum_original_row_sum_error": maximum_error,
        "log_loss_after_normalization": float(
            log_loss(
                labels,
                probabilities,
                labels=np.arange(len(class_names)),
            )
        ),
        "clips_scored": len(results),
        "cleanlab_flags": len(flagged_rows),
        "threshold_counts": threshold_rows,
        "labels_modified": False,
        "clips_removed": 0,
        "limitations": [
            "Flags are candidates for manual review, not confirmed errors.",
            "Classifier performance is weak for several rare actions.",
            "Probabilities have not been calibrated.",
            "Broader leakage checks were deferred.",
            "Backbone pretraining overlap has not been verified.",
        ],
    }

    (report_dir / "cleanlab_run.json").write_text(
        json.dumps(run_record, indent=2),
        encoding="utf-8",
    )

    print(f"\nTotal Cleanlab flags: {len(flagged_rows):,}")
    print("\nCutoff    Clips    Original segments    Source recordings")
    for row in threshold_rows:
        print(
            f"{row['review_score_cutoff']:.2f}"
            f"      {row['flagged_clips']:5d}"
            f"    {row['original_segments']:17d}"
            f"    {row['source_recordings']:17d}"
        )

    at_starting_cutoff = [
        row for row in flagged_rows if row["review_score"] >= 0.75
    ]
    counts = Counter(
        row["existing_label"] for row in at_starting_cutoff
    )

    print("\nFlagged clips at cutoff 0.75, by existing label:")
    for name in class_names:
        print(f"  {name}: {counts[name]}")

    print(f"\nReports saved to: {report_dir}")
    print("No videos, labels or saved predictions were modified.")
    print("No flags have been automatically accepted as errors.")


if __name__ == "__main__":
    main()