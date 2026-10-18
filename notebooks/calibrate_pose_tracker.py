"""Calibrate the simple IoU tracker on ChimpACT validation identities.

The pose detector is run once on temporally ordered validation frames. Its
boxes are cached, then every tracker setting is replayed cheaply against the
stable ``bbox_id_ori`` chimp identities in the ChimpACT JSON annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

from notebooks.exploration.train_chimpact_pose import (
    KEYPOINT_NAMES,
    ChimpACTPoseDataset,
    build_pose_model,
)
from notebooks.video_pipeline import IoUTracker, greedy_iou_match, summarize_tracking


def _parse_floats(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values or any(item < 0.0 or item > 1.0 for item in values):
        raise argparse.ArgumentTypeError("values must be between zero and one")
    return tuple(sorted(set(values)))


def _parse_non_negative_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("values must be non-negative integers")
    return tuple(sorted(set(values)))


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _load_pose_model(path: Path, device: torch.device) -> torch.nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"Pose checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if int(checkpoint.get("num_keypoints", 0)) != len(KEYPOINT_NAMES):
        raise ValueError("Pose checkpoint does not contain 16 ChimpACT keypoints.")
    model = build_pose_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _ground_truth_from_sample(sample: Mapping[str, Any]) -> list[dict[str, object]]:
    ground_truth: list[dict[str, object]] = []
    for annotation in sample["annotations"]:
        x, y, width, height = (float(value) for value in annotation["bbox"])
        chimp_id = annotation.get("bbox_id_ori", annotation.get("bbox_id"))
        if chimp_id is None:
            raise ValueError("ChimpACT annotation is missing bbox_id_ori and bbox_id.")
        ground_truth.append(
            {
                "chimp_id": str(chimp_id),
                "box": [x, y, x + width, y + height],
            }
        )
    return ground_truth


def _limit_ordered_samples(
    dataset: ChimpACTPoseDataset,
    *,
    max_videos: int | None,
    max_frames_per_video: int | None,
) -> None:
    samples = sorted(
        dataset.samples,
        key=lambda sample: (Path(sample["video_path"]).stem, int(sample["frame"])),
    )
    video_ids = sorted({Path(sample["video_path"]).stem for sample in samples})
    if max_videos is not None:
        video_ids = video_ids[:max_videos]
    allowed = set(video_ids)
    counts: dict[str, int] = {}
    selected = []
    for sample in samples:
        video_id = Path(sample["video_path"]).stem
        if video_id not in allowed:
            continue
        count = counts.get(video_id, 0)
        if max_frames_per_video is not None and count >= max_frames_per_video:
            continue
        selected.append(sample)
        counts[video_id] = count + 1
    dataset.samples = selected


@torch.inference_mode()
def build_detector_cache(
    dataset: ChimpACTPoseDataset,
    checkpoint_path: Path,
    *,
    score_threshold: float,
    nms_iou: float,
    device_name: str,
) -> dict[str, object]:
    """Run the detector once and retain boxes plus ground-truth identities."""

    device = _resolve_device(device_name)
    model = _load_pose_model(checkpoint_path, device)
    frames: list[dict[str, object]] = []
    try:
        for index in range(len(dataset)):
            image, _target = dataset[index]
            sample = dataset.samples[index]
            prediction = model([image.to(device)])[0]
            scores = prediction["scores"]
            boxes = prediction["boxes"]
            candidates = torch.nonzero(scores >= score_threshold, as_tuple=False).flatten()
            if len(candidates):
                kept = candidates[nms(boxes[candidates], scores[candidates], nms_iou)]
                kept_boxes = boxes[kept].detach().cpu().tolist()
                kept_scores = scores[kept].detach().cpu().tolist()
            else:
                kept_boxes, kept_scores = [], []

            frames.append(
                {
                    "video_id": Path(sample["video_path"]).stem,
                    "frame": int(sample["frame"]),
                    "ground_truth": _ground_truth_from_sample(sample),
                    "predictions": [
                        {"box": [float(value) for value in box], "score": float(score)}
                        for box, score in zip(kept_boxes, kept_scores)
                    ],
                }
            )
            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(f"detector: evaluated {index + 1}/{len(dataset)} frames", flush=True)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "metadata": {
            "split": dataset.split,
            "checkpoint": str(checkpoint_path),
            "score_threshold": score_threshold,
            "nms_iou": nms_iou,
            "device": str(device),
            "evaluated_frames": len(frames),
            "evaluated_videos": len({str(frame["video_id"]) for frame in frames}),
            "missing_validation_videos": dataset.missing_videos,
        },
        "frames": frames,
    }


def evaluate_tracker_setting(
    frames: Sequence[Mapping[str, Any]],
    *,
    tracker_iou: float,
    max_missed: int,
    match_iou: float,
) -> tuple[dict[str, float | int], pd.DataFrame, pd.DataFrame]:
    """Replay one tracker setting and compare its IDs with ChimpACT IDs."""

    assignments: list[dict[str, object]] = []
    observations: list[dict[str, object]] = []
    tracker: IoUTracker | None = None
    previous_video: str | None = None

    for frame_record in sorted(frames, key=lambda row: (str(row["video_id"]), int(row["frame"]))):
        video_id = str(frame_record["video_id"])
        frame_number = int(frame_record["frame"])
        if tracker is None or video_id != previous_video:
            tracker = IoUTracker(min_iou=tracker_iou, max_missed=max_missed)
            previous_video = video_id

        predictions = list(frame_record["predictions"])
        predicted_boxes = [prediction["box"] for prediction in predictions]
        track_ids = tracker.update(predicted_boxes)
        for prediction, track_id in zip(predictions, track_ids):
            observations.append(
                {
                    "video_id": video_id,
                    "frame": frame_number,
                    "pred_track_id": int(track_id),
                    "detection_score": float(prediction["score"]),
                    "box": prediction["box"],
                }
            )

        ground_truth = list(frame_record["ground_truth"])
        ground_truth_boxes = [entry["box"] for entry in ground_truth]
        matches, _unmatched_predictions, _unmatched_ground_truth = greedy_iou_match(
            predicted_boxes, ground_truth_boxes, min_iou=match_iou
        )
        predicted_id_by_ground_truth = {
            ground_truth_index: int(track_ids[prediction_index])
            for prediction_index, ground_truth_index, _overlap in matches
        }
        for ground_truth_index, entry in enumerate(ground_truth):
            assignments.append(
                {
                    "video_id": video_id,
                    "frame": frame_number,
                    "gt_chimp_id": str(entry["chimp_id"]),
                    "pred_track_id": predicted_id_by_ground_truth.get(ground_truth_index),
                }
            )

    assignment_frame = pd.DataFrame(
        assignments, columns=["video_id", "frame", "gt_chimp_id", "pred_track_id"]
    )
    observation_frame = pd.DataFrame(
        observations,
        columns=["video_id", "frame", "pred_track_id", "detection_score", "box"],
    )
    metrics = summarize_tracking(assignment_frame, observation_frame)
    metrics.update({"tracker_iou": tracker_iou, "max_missed": max_missed})
    return metrics, assignment_frame, observation_frame


def _selection_order(grid: pd.DataFrame) -> pd.DataFrame:
    ranked = grid.copy()
    ranked["track_count_error"] = (
        ranked["predicted_tracks"] - ranked["ground_truth_tracks"]
    ).abs()
    return ranked.sort_values(
        [
            "identity_assignment_coverage",
            "identity_consistent_coverage",
            "identity_purity",
            "id_switches",
            "fragmentation",
            "identity_merges",
            "unmatched_detector_tracks",
            "track_count_error",
            "max_missed",
            "tracker_iou",
        ],
        ascending=[False, False, False, True, True, True, True, True, True, False],
        kind="stable",
    )


def calibrate_tracker(
    cache: Mapping[str, Any],
    output_dir: Path,
    *,
    tracker_ious: Sequence[float],
    max_missed_values: Sequence[int],
    match_iou: float,
) -> dict[str, object]:
    """Evaluate a grid, select on validation identity consistency, and save it."""

    output_dir.mkdir(parents=True, exist_ok=True)
    frames = cache["frames"]
    rows: list[dict[str, float | int]] = []
    replayed: dict[tuple[float, int], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for tracker_iou in tracker_ious:
        for max_missed in max_missed_values:
            metrics, assignments, observations = evaluate_tracker_setting(
                frames,
                tracker_iou=float(tracker_iou),
                max_missed=int(max_missed),
                match_iou=match_iou,
            )
            rows.append(metrics)
            replayed[(float(tracker_iou), int(max_missed))] = (assignments, observations)

    grid = pd.DataFrame(rows)
    ranked = _selection_order(grid)
    selected = ranked.iloc[0].to_dict()
    selected_key = (float(selected["tracker_iou"]), int(selected["max_missed"]))
    assignments, observations = replayed[selected_key]

    grid.to_csv(output_dir / "tracker_calibration_grid.csv", index=False)
    assignments.to_csv(output_dir / "selected_tracker_assignments.csv", index=False)
    observations.assign(box=observations["box"].map(json.dumps)).to_csv(
        output_dir / "selected_tracker_detections.csv", index=False
    )

    result = {
        "selected_tracker_iou": selected_key[0],
        "selected_max_missed": selected_key[1],
        "match_iou": match_iou,
        "selection_split": cache["metadata"].get("split", "val"),
        "selection_rule": (
            "maximize one-to-one identity-assignment coverage, identity-consistent "
            "coverage, and identity purity; then minimize ID switches, fragmentation, "
            "identity merges, unmatched detector tracks, and track-count error"
        ),
        "selected_metrics": {
            key: (int(value) if isinstance(value, (np.integer,)) else float(value))
            for key, value in selected.items()
            if key not in {"tracker_iou", "max_missed"}
        },
        "detector_cache_metadata": cache["metadata"],
    }
    (output_dir / "selected_tracker_settings.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument(
        "--pose-checkpoint",
        type=Path,
        default=Path("data/chimpact_pose_stage1_augmented.pth"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/tracker_calibration")
    )
    parser.add_argument("--pose-threshold", type=float, default=0.9)
    parser.add_argument("--pose-nms-iou", type=float, default=0.4)
    parser.add_argument(
        "--tracker-ious",
        type=_parse_floats,
        default=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    )
    parser.add_argument(
        "--max-missed-values",
        type=_parse_non_negative_ints,
        default=(0, 1, 2, 5, 10),
    )
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--max-frames-per-video", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--reuse-detector-cache",
        action="store_true",
        help="reuse output-dir/detector_cache.json instead of rerunning the detector",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("--match-iou must be between zero and one")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "detector_cache.json"
    if args.reuse_detector_cache:
        if not cache_path.is_file():
            raise FileNotFoundError(f"Detector cache does not exist: {cache_path}")
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        dataset = ChimpACTPoseDataset(
            args.labels_dir,
            args.videos_dir,
            "val",
            augmentation_profile="none",
        )
        _limit_ordered_samples(
            dataset,
            max_videos=args.max_videos,
            max_frames_per_video=args.max_frames_per_video,
        )
        if not dataset.samples:
            raise ValueError("No available validation frames were found.")
        try:
            cache = build_detector_cache(
                dataset,
                args.pose_checkpoint,
                score_threshold=args.pose_threshold,
                nms_iou=args.pose_nms_iou,
                device_name=args.device,
            )
        finally:
            dataset.close()
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    result = calibrate_tracker(
        cache,
        args.output_dir,
        tracker_ious=args.tracker_ious,
        max_missed_values=args.max_missed_values,
        match_iou=args.match_iou,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
