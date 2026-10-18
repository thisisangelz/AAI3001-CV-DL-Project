"""Evaluate ChimpACT pose checkpoints on labelled validation frames.

The evaluator compares one or more Keypoint R-CNN checkpoints on the exact
same frames. It reports detection precision/recall/F1 at several confidence
thresholds, matched-box IoU, object-normalised keypoint accuracy (PCK), and
model inference time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .train_chimpact_pose import (
        KEYPOINT_NAMES,
        ChimpACTPoseDataset,
        build_pose_model,
    )
except ImportError:  # Allows direct execution from notebooks/exploration.
    from train_chimpact_pose import (
        KEYPOINT_NAMES,
        ChimpACTPoseDataset,
        build_pose_model,
    )


DEFAULT_THRESHOLDS = (0.50, 0.65, 0.75, 0.85, 0.90)


def _box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def match_detections(
    predicted_boxes: Sequence[Sequence[float]],
    predicted_scores: Sequence[float],
    ground_truth_boxes: Sequence[Sequence[float]],
    score_threshold: float,
    iou_threshold: float = 0.50,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedily match score-sorted predictions to distinct ground-truth boxes."""

    candidates = sorted(
        (
            (index, float(score))
            for index, score in enumerate(predicted_scores)
            if float(score) >= score_threshold
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    unmatched_ground_truth = set(range(len(ground_truth_boxes)))
    matches: list[tuple[int, int, float]] = []
    false_positive_indices: list[int] = []

    for prediction_index, _ in candidates:
        best_ground_truth, best_iou = None, 0.0
        for ground_truth_index in unmatched_ground_truth:
            overlap = _box_iou(
                predicted_boxes[prediction_index], ground_truth_boxes[ground_truth_index]
            )
            if overlap > best_iou:
                best_ground_truth, best_iou = ground_truth_index, overlap
        if best_ground_truth is not None and best_iou >= iou_threshold:
            matches.append((prediction_index, best_ground_truth, best_iou))
            unmatched_ground_truth.remove(best_ground_truth)
        else:
            false_positive_indices.append(prediction_index)

    return matches, false_positive_indices, sorted(unmatched_ground_truth)


def keypoint_statistics(
    predicted_keypoints: Sequence[Sequence[float]],
    ground_truth_keypoints: Sequence[Sequence[float]],
    ground_truth_box: Sequence[float],
    pck_threshold: float = 0.20,
) -> tuple[int, int, float]:
    """Return correct, visible, and normalised-error sum for one matched chimp.

    PCK is normalised by the longest side of the ground-truth bounding box.
    Only labelled ground-truth keypoints (visibility > 0) contribute.
    """

    width = max(float(ground_truth_box[2]) - float(ground_truth_box[0]), 1.0)
    height = max(float(ground_truth_box[3]) - float(ground_truth_box[1]), 1.0)
    normaliser = max(width, height)
    correct, visible, normalised_error_sum = 0, 0, 0.0
    for predicted, ground_truth in zip(predicted_keypoints, ground_truth_keypoints):
        if len(ground_truth) < 3 or float(ground_truth[2]) <= 0.0:
            continue
        distance = math.hypot(
            float(predicted[0]) - float(ground_truth[0]),
            float(predicted[1]) - float(ground_truth[1]),
        )
        normalised_error = distance / normaliser
        visible += 1
        normalised_error_sum += normalised_error
        correct += int(normalised_error <= pck_threshold)
    return correct, visible, normalised_error_sum


def _empty_accumulator() -> dict[str, float | int]:
    return {
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "matched_iou_sum": 0.0,
        "matched_box_count": 0,
        "keypoints_correct": 0,
        "keypoints_visible": 0,
        "keypoint_normalised_error_sum": 0.0,
    }


def summarise_accumulator(accumulator: Mapping[str, float | int]) -> dict[str, float | int]:
    true_positives = int(accumulator["true_positives"])
    false_positives = int(accumulator["false_positives"])
    false_negatives = int(accumulator["false_negatives"])
    matched_box_count = int(accumulator["matched_box_count"])
    keypoints_visible = int(accumulator["keypoints_visible"])
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_box_iou": (
            float(accumulator["matched_iou_sum"]) / matched_box_count
            if matched_box_count else 0.0
        ),
        "pck": (
            int(accumulator["keypoints_correct"]) / keypoints_visible
            if keypoints_visible else 0.0
        ),
        "mean_normalised_keypoint_error": (
            float(accumulator["keypoint_normalised_error_sum"]) / keypoints_visible
            if keypoints_visible else 0.0
        ),
        "matched_box_count": matched_box_count,
        "visible_keypoint_count": keypoints_visible,
    }


def _parse_thresholds(value: str) -> tuple[float, ...]:
    try:
        thresholds = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thresholds must be comma-separated numbers") from exc
    if not thresholds or any(item < 0.0 or item > 1.0 for item in thresholds):
        raise argparse.ArgumentTypeError("thresholds must contain values between 0 and 1")
    return tuple(sorted(set(thresholds)))


def _parse_checkpoint(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        if not name.strip() or not path.strip():
            raise argparse.ArgumentTypeError("checkpoint must be NAME=PATH or PATH")
        return name.strip(), Path(path.strip())
    path = Path(value)
    return path.stem, path


def _synchronise(device: Any) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _to_lists(value: Any) -> list[Any]:
    return value.detach().cpu().tolist()


def evaluate_checkpoint(
    name: str,
    checkpoint_path: str | Path,
    dataset: ChimpACTPoseDataset,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    iou_threshold: float = 0.50,
    pck_threshold: float = 0.20,
    device_name: str = "auto",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one checkpoint and return summary rows, frame rows, and metadata."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pose evaluation requires torch and torchvision") from exc

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available() else
        "cpu" if device_name == "auto" else device_name
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint.get("num_keypoints", 0)) != len(KEYPOINT_NAMES):
        raise ValueError(f"{checkpoint_path} does not contain 16 ChimpACT keypoints")
    model = build_pose_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    accumulators = {float(threshold): _empty_accumulator() for threshold in thresholds}
    frame_rows: list[dict[str, Any]] = []
    inference_seconds = 0.0

    # Exclude one-time CUDA/kernel initialisation from the model comparison.
    warmup_image, _ = dataset[0]
    with torch.inference_mode():
        model([warmup_image.to(device)])
    _synchronise(device)
    evaluation_started = time.perf_counter()

    with torch.inference_mode():
        for index in range(len(dataset)):
            image, target = dataset[index]
            sample = dataset.samples[index]
            _synchronise(device)
            inference_started = time.perf_counter()
            prediction = model([image.to(device)])[0]
            _synchronise(device)
            frame_inference_seconds = time.perf_counter() - inference_started
            inference_seconds += frame_inference_seconds

            predicted_boxes = _to_lists(prediction["boxes"])
            predicted_scores = _to_lists(prediction["scores"])
            predicted_keypoints = _to_lists(prediction["keypoints"])
            ground_truth_boxes = _to_lists(target["boxes"])
            ground_truth_keypoints = _to_lists(target["keypoints"])

            for threshold in thresholds:
                threshold = float(threshold)
                matches, false_positives, false_negatives = match_detections(
                    predicted_boxes,
                    predicted_scores,
                    ground_truth_boxes,
                    threshold,
                    iou_threshold,
                )
                accumulator = accumulators[threshold]
                accumulator["true_positives"] += len(matches)
                accumulator["false_positives"] += len(false_positives)
                accumulator["false_negatives"] += len(false_negatives)
                accumulator["matched_iou_sum"] += sum(match[2] for match in matches)
                accumulator["matched_box_count"] += len(matches)

                keypoints_correct, keypoints_visible, keypoint_error_sum = 0, 0, 0.0
                for prediction_index, ground_truth_index, _ in matches:
                    correct, visible, error_sum = keypoint_statistics(
                        predicted_keypoints[prediction_index],
                        ground_truth_keypoints[ground_truth_index],
                        ground_truth_boxes[ground_truth_index],
                        pck_threshold,
                    )
                    keypoints_correct += correct
                    keypoints_visible += visible
                    keypoint_error_sum += error_sum
                accumulator["keypoints_correct"] += keypoints_correct
                accumulator["keypoints_visible"] += keypoints_visible
                accumulator["keypoint_normalised_error_sum"] += keypoint_error_sum

                kept_predictions = sum(float(score) >= threshold for score in predicted_scores)
                frame_rows.append(
                    {
                        "model": name,
                        "checkpoint": str(checkpoint_path),
                        "threshold": threshold,
                        "video": Path(sample["video_path"]).name,
                        "frame": int(sample["frame"]),
                        "image_id": int(sample["image_id"]),
                        "ground_truth_chimps": len(ground_truth_boxes),
                        "predicted_chimps": kept_predictions,
                        "true_positives": len(matches),
                        "false_positives": len(false_positives),
                        "false_negatives": len(false_negatives),
                        "mean_matched_box_iou": (
                            sum(match[2] for match in matches) / len(matches) if matches else 0.0
                        ),
                        "keypoints_correct": keypoints_correct,
                        "keypoints_visible": keypoints_visible,
                        "pck": keypoints_correct / keypoints_visible if keypoints_visible else 0.0,
                        "inference_seconds": frame_inference_seconds,
                    }
                )

            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(f"{name}: evaluated {index + 1}/{len(dataset)} frames", flush=True)

    evaluation_seconds = time.perf_counter() - evaluation_started
    summary_rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        summary = summarise_accumulator(accumulators[float(threshold)])
        summary_rows.append(
            {
                "model": name,
                "checkpoint": str(checkpoint_path),
                "threshold": float(threshold),
                "iou_threshold": iou_threshold,
                "pck_threshold": pck_threshold,
                "evaluated_frames": len(dataset),
                **summary,
                "false_positives_per_frame": (
                    int(summary["false_positives"]) / len(dataset) if len(dataset) else 0.0
                ),
                "false_negatives_per_frame": (
                    int(summary["false_negatives"]) / len(dataset) if len(dataset) else 0.0
                ),
                "inference_seconds": inference_seconds,
                "inference_frames_per_second": (
                    len(dataset) / inference_seconds if inference_seconds else 0.0
                ),
                "evaluation_seconds_including_video_io": evaluation_seconds,
            }
        )

    metadata = {
        "name": name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_augmentation_profile": checkpoint.get("augmentation_profile"),
        "device": str(device),
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary_rows, frame_rows, metadata


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_models(
    labels_dir: str | Path,
    videos_dir: str | Path,
    checkpoints: Sequence[tuple[str, Path]],
    output_dir: str | Path,
    split: str = "val",
    max_samples: int | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    iou_threshold: float = 0.50,
    pck_threshold: float = 0.20,
    device_name: str = "auto",
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = ChimpACTPoseDataset(
        labels_dir,
        videos_dir,
        split,
        augmentation_profile="none",
        max_samples=max_samples,
    )
    if not dataset.samples:
        raise ValueError("no evaluation samples found; check the split and dataset paths")

    all_summary_rows: list[dict[str, Any]] = []
    all_frame_rows: list[dict[str, Any]] = []
    model_metadata: list[dict[str, Any]] = []
    try:
        for name, checkpoint in checkpoints:
            summary_rows, frame_rows, metadata = evaluate_checkpoint(
                name,
                checkpoint,
                dataset,
                thresholds,
                iou_threshold,
                pck_threshold,
                device_name,
            )
            all_summary_rows.extend(summary_rows)
            all_frame_rows.extend(frame_rows)
            model_metadata.append(metadata)
    finally:
        dataset.close()

    _write_csv(output_dir / "pose_model_comparison.csv", all_summary_rows)
    _write_csv(output_dir / "pose_frame_errors.csv", all_frame_rows)
    result = {
        "split": split,
        "evaluated_frames": len(dataset),
        "random_sample_seed": 7 if max_samples is not None else None,
        "max_samples": max_samples,
        "thresholds": [float(value) for value in thresholds],
        "iou_threshold": iou_threshold,
        "pck_threshold": pck_threshold,
        "pck_normalisation": "longest ground-truth bounding-box side",
        "missing_evaluation_videos": dataset.missing_videos,
        "models": model_metadata,
        "results": all_summary_rows,
    }
    (output_dir / "pose_model_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        type=_parse_checkpoint,
        metavar="NAME=PATH",
        help="checkpoint to compare; repeat for multiple models (NAME=PATH or PATH)",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--max-samples", type=int, help="fixed-seed random frame subset")
    parser.add_argument(
        "--thresholds",
        type=_parse_thresholds,
        default=DEFAULT_THRESHOLDS,
        help="comma-separated confidence thresholds (default: 0.50,0.65,0.75,0.85,0.90)",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--pck-threshold", type=float, default=0.20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = evaluate_models(
        labels_dir=args.labels_dir,
        videos_dir=args.videos_dir,
        checkpoints=args.checkpoint,
        output_dir=args.output_dir,
        split=args.split,
        max_samples=args.max_samples,
        thresholds=args.thresholds,
        iou_threshold=args.iou_threshold,
        pck_threshold=args.pck_threshold,
        device_name=args.device,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
