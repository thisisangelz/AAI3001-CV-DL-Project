"""Run and compare the three frozen PriVi raw-video tracking configurations.

Each video is written below ``OUTPUT_ROOT/VIDEO_STEM``.  The command preserves
the normal inference artefacts for every tracker and additionally writes:

* ``comparison_metrics.csv`` for the current video;
* ``all_video_metrics.csv`` containing every completed video; and
* ``aggregate_metrics.csv`` summarising results across completed videos.

Existing complete tracker outputs are reused unless ``--force`` is supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from notebooks.predict_privi_raw_video import (
    load_confidence_tracker_settings,
    load_pose_threshold_setting,
    load_tracker_method_setting,
    load_tracker_settings,
    predict_video,
)
from notebooks.video_pipeline import greedy_iou_match, summarize_tracking


DEFAULT_POSE_CHECKPOINT = Path("data/chimpact_pose_stage1_augmented.pth")
DEFAULT_PRIVI_CHECKPOINT = Path("notebooks/privi-main/data/privi_original.pth")
DEFAULT_PATCHED_PRIVI_CHECKPOINT = Path(
    "notebooks/work/shared_privi/privi_original_with_epoch.pth"
)
DEFAULT_ACTION_HEAD = Path(
    "notebooks/work/privi_per_chimp_classifier_artifacts/mlp_head.pt"
)
DEFAULT_THRESHOLDS = Path(
    "notebooks/work/privi_per_chimp_classifier_artifacts/selected_action_thresholds.csv"
)
DEFAULT_IOU_SETTINGS = Path(
    "notebooks/work/tracker_artifacts/selected_tracker_settings.json"
)
DEFAULT_CONFIDENCE_SETTINGS = Path(
    "notebooks/work/tracker_artifacts/confidence_tracker_settings.json"
)

METHOD_ORDER = ("calibrated_iou", "bytetrack_inspired", "motion_aware")


def _settings_config(path: Path, *, fallback_pose_threshold: float) -> dict[str, Any]:
    tracker_iou, max_missed = load_tracker_settings(path)
    tracker_type, center_distance = load_tracker_method_setting(path)
    high_threshold, low_iou = load_confidence_tracker_settings(path)
    return {
        "pose_threshold": load_pose_threshold_setting(path) or fallback_pose_threshold,
        "tracker_iou": tracker_iou,
        "tracker_max_missed": max_missed,
        "tracker_type": tracker_type,
        "tracker_center_distance": center_distance,
        "tracker_high_threshold": high_threshold,
        "tracker_low_iou": low_iou,
    }


def tracker_configs(
    iou_settings: Path,
    confidence_settings: Path,
) -> dict[str, dict[str, Any]]:
    """Return the three validation-frozen tracker configurations."""

    iou = _settings_config(iou_settings, fallback_pose_threshold=0.9)
    if iou["tracker_type"] != "iou":
        raise ValueError("The calibrated IoU settings must select tracker_type='iou'.")
    confidence = _settings_config(confidence_settings, fallback_pose_threshold=0.75)
    if confidence["tracker_type"] != "confidence":
        raise ValueError(
            "The ByteTrack-inspired settings must select tracker_type='confidence'."
        )
    return {
        "calibrated_iou": iou,
        "bytetrack_inspired": confidence,
        "motion_aware": {
            "pose_threshold": 0.90,
            "tracker_iou": 0.05,
            "tracker_max_missed": 10,
            "tracker_type": "motion",
            "tracker_center_distance": 0.75,
            "tracker_high_threshold": 0.90,
            "tracker_low_iou": 0.10,
        },
    }


def _load_ground_truth(label_path: Path) -> dict[int, list[dict[str, object]]]:
    if not label_path.is_file():
        raise FileNotFoundError(f"ChimpACT label file does not exist: {label_path}")
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    frame_by_image = {
        int(image["id"]): int(Path(image["file_name"]).stem) * 10
        for image in payload.get("images", [])
    }
    ground_truth: dict[int, list[dict[str, object]]] = {}
    for annotation in payload.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id not in frame_by_image:
            continue
        x, y, width, height = (float(value) for value in annotation["bbox"])
        chimp_id = annotation.get("bbox_id_ori", annotation.get("bbox_id"))
        if chimp_id is None:
            raise ValueError("ChimpACT annotation has no bbox identity.")
        ground_truth.setdefault(frame_by_image[image_id], []).append(
            {
                "chimp_id": str(chimp_id),
                "box": [x, y, x + width, y + height],
            }
        )
    if not ground_truth:
        raise ValueError(f"No annotated frames were found in {label_path}.")
    return ground_truth


def evaluate_tracker_output(
    detections_path: Path,
    label_path: Path,
    *,
    method: str,
    video_id: str,
    match_iou: float = 0.5,
) -> dict[str, object]:
    """Evaluate one saved tracker output against ChimpACT identities."""

    detections = pd.read_csv(detections_path)
    required = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(detections.columns)
    if missing:
        raise ValueError(f"{detections_path} is missing columns: {sorted(missing)}")
    ground_truth = _load_ground_truth(label_path)
    assignments: list[dict[str, object]] = []
    observations: list[dict[str, object]] = []

    for frame_number in sorted(ground_truth):
        frame_detections = detections[detections["frame"] == frame_number]
        predicted_boxes = frame_detections[["x1", "y1", "x2", "y2"]].to_numpy().tolist()
        predicted_ids = frame_detections["track_id"].astype(int).tolist()
        frame_ground_truth = ground_truth[frame_number]
        matches, _unmatched_predictions, _unmatched_ground_truth = greedy_iou_match(
            predicted_boxes,
            [entry["box"] for entry in frame_ground_truth],
            min_iou=match_iou,
        )
        predicted_id_by_ground_truth = {
            ground_truth_index: predicted_ids[prediction_index]
            for prediction_index, ground_truth_index, _overlap in matches
        }
        for index, entry in enumerate(frame_ground_truth):
            assignments.append(
                {
                    "video_id": video_id,
                    "frame": frame_number,
                    "gt_chimp_id": entry["chimp_id"],
                    "pred_track_id": predicted_id_by_ground_truth.get(index),
                }
            )

    for row in detections.itertuples(index=False):
        observations.append(
            {
                "video_id": video_id,
                "frame": int(row.frame),
                "pred_track_id": int(row.track_id),
            }
        )

    metrics = summarize_tracking(
        pd.DataFrame(assignments),
        pd.DataFrame(observations),
    )
    metrics["track_count_error"] = abs(
        int(metrics["predicted_tracks"]) - int(metrics["ground_truth_tracks"])
    )
    return {"video_id": video_id, "method": method, "match_iou": match_iou, **metrics}


def _write_comparisons(
    video_dir: Path,
    output_root: Path,
    label_path: Path,
    *,
    match_iou: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        detections_path = video_dir / method / "detections.csv"
        if detections_path.is_file():
            rows.append(
                evaluate_tracker_output(
                    detections_path,
                    label_path,
                    method=method,
                    video_id=video_dir.name,
                    match_iou=match_iou,
                )
            )
    comparison = pd.DataFrame(rows)
    if comparison.empty:
        return comparison
    comparison["method"] = pd.Categorical(
        comparison["method"], categories=METHOD_ORDER, ordered=True
    )
    comparison = comparison.sort_values("method").reset_index(drop=True)
    comparison["method"] = comparison["method"].astype(str)
    comparison.to_csv(video_dir / "comparison_metrics.csv", index=False)

    all_path = output_root / "all_video_metrics.csv"
    if all_path.is_file():
        all_metrics = pd.read_csv(all_path)
        all_metrics = all_metrics[all_metrics["video_id"] != video_dir.name]
        all_metrics = pd.concat([all_metrics, comparison], ignore_index=True)
    else:
        all_metrics = comparison.copy()
    all_metrics = all_metrics.sort_values(["video_id", "method"]).reset_index(drop=True)
    all_metrics.to_csv(all_path, index=False)

    aggregate = (
        all_metrics.groupby("method", sort=False)
        .agg(
            videos=("video_id", "nunique"),
            ground_truth_tracks_total=("ground_truth_tracks", "sum"),
            predicted_tracks_total=("predicted_tracks", "sum"),
            track_count_error_total=("track_count_error", "sum"),
            identity_f1_mean=("identity_f1", "mean"),
            track_coverage_mean=("track_coverage", "mean"),
            identity_assignment_coverage_mean=("identity_assignment_coverage", "mean"),
            identity_purity_mean=("identity_purity", "mean"),
            id_switches_total=("id_switches", "sum"),
            fragmentation_total=("fragmentation", "sum"),
            identity_merges_total=("identity_merges", "sum"),
            unmatched_detector_tracks_total=("unmatched_detector_tracks", "sum"),
            missed_ground_truth_observations_total=(
                "missed_ground_truth_observations",
                "sum",
            ),
        )
        .reset_index()
    )
    aggregate.to_csv(output_root / "aggregate_metrics.csv", index=False)
    return comparison


def run_comparison(
    video_path: Path,
    output_root: Path,
    labels_dir: Path,
    *,
    pose_checkpoint: Path,
    privi_checkpoint: Path,
    patched_privi_checkpoint: Path,
    action_head: Path,
    thresholds: Path,
    iou_settings: Path,
    confidence_settings: Path,
    frame_stride: int,
    device: str,
    match_iou: float,
    force: bool,
    annotated_video: bool,
) -> pd.DataFrame:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    video_id = video_path.stem
    label_path = labels_dir / f"{video_id}.json"
    if not label_path.is_file():
        raise FileNotFoundError(f"Matching ChimpACT labels do not exist: {label_path}")
    video_dir = output_root / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    configs = tracker_configs(iou_settings, confidence_settings)
    for method in METHOD_ORDER:
        method_dir = video_dir / method
        complete = (method_dir / "summary.json").is_file() and (
            method_dir / "detections.csv"
        ).is_file()
        if complete and not force:
            print(f"{method}: reusing {method_dir}", flush=True)
        else:
            print(f"{method}: running inference", flush=True)
            predict_video(
                video_path,
                method_dir,
                pose_checkpoint=pose_checkpoint,
                privi_checkpoint=privi_checkpoint,
                patched_privi_checkpoint=patched_privi_checkpoint,
                action_head_checkpoint=action_head,
                threshold_path=thresholds,
                frame_stride=frame_stride,
                device_name=device,
                annotated_video=annotated_video,
                **configs[method],
            )
        comparison = _write_comparisons(
            video_dir,
            output_root,
            label_path,
            match_iou=match_iou,
        )
        print(comparison.to_string(index=False), flush=True)
    return comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/tracker_comparison"))
    parser.add_argument(
        "--labels-dir", type=Path, default=Path("data/ChimpACT_release_v1/labels")
    )
    parser.add_argument("--pose-checkpoint", type=Path, default=DEFAULT_POSE_CHECKPOINT)
    parser.add_argument("--privi-checkpoint", type=Path, default=DEFAULT_PRIVI_CHECKPOINT)
    parser.add_argument(
        "--patched-privi-checkpoint",
        type=Path,
        default=DEFAULT_PATCHED_PRIVI_CHECKPOINT,
    )
    parser.add_argument("--action-head", type=Path, default=DEFAULT_ACTION_HEAD)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--iou-settings", type=Path, default=DEFAULT_IOU_SETTINGS)
    parser.add_argument(
        "--confidence-settings", type=Path, default=DEFAULT_CONFIDENCE_SETTINGS
    )
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-annotated-video", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0.0 <= args.match_iou <= 1.0:
        raise ValueError("--match-iou must be between zero and one.")
    comparison = run_comparison(
        args.video,
        args.output_root,
        args.labels_dir,
        pose_checkpoint=args.pose_checkpoint,
        privi_checkpoint=args.privi_checkpoint,
        patched_privi_checkpoint=args.patched_privi_checkpoint,
        action_head=args.action_head,
        thresholds=args.thresholds,
        iou_settings=args.iou_settings,
        confidence_settings=args.confidence_settings,
        frame_stride=args.frame_stride,
        device=args.device,
        match_iou=args.match_iou,
        force=args.force,
        annotated_video=not args.no_annotated_video,
    )
    print(json.dumps(comparison.to_dict(orient="records"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
