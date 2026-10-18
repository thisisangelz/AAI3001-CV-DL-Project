"""Run calibrated PriVi per-chimp action inference on a raw video.

This is an action-only baseline. Chimp boxes come from the trained ChimpACT
pose detector, anonymous track IDs come from the IoU tracker, and each detected
chimp crop is classified by the frozen PriVi backbone plus the selected action
head and validation-calibrated thresholds.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

from notebooks.exploration.train_chimpact_pose import KEYPOINT_NAMES, build_pose_model
from notebooks.video_pipeline import (
    ConfidenceIoUTracker,
    IoUTracker,
    MotionIoUTracker,
    crop_rgb_frames,
    decode_action_probabilities,
    load_action_head,
    load_action_thresholds,
    load_frozen_privi,
    pool_privi_tokens,
    predict_action_probabilities,
    preprocess_frames_for_privi,
    read_video_centered,
)


NUM_FRAMES = 16
TEMPORAL_WINDOW_FRAMES = 64
IMAGE_SIZE = 224
CONTEXT_SCALE = 1.4
FEATURE_LAYER = 23


def build_sampling_plan(
    frame_count: int,
    *,
    action_stride: int,
    tracking_stride: int,
    max_action_samples: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return action frames and the denser tracking frames needed between them."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")
    if action_stride <= 0 or tracking_stride <= 0:
        raise ValueError("action_stride and tracking_stride must be positive.")
    if tracking_stride > action_stride:
        raise ValueError("tracking_stride cannot be larger than action_stride.")
    action_frames = list(range(0, frame_count, action_stride))
    if max_action_samples is not None:
        if max_action_samples <= 0:
            raise ValueError("max_action_samples must be positive.")
        action_frames = action_frames[:max_action_samples]
    if not action_frames:
        raise ValueError("No frames were selected for inference.")
    last_action_frame = action_frames[-1]
    tracking_frames = sorted(
        set(range(0, last_action_frame + 1, tracking_stride)).union(action_frames)
    )
    return action_frames, tracking_frames


def load_tracker_settings(path: str | Path) -> tuple[float, int]:
    """Load validation-selected IoU tracker settings from calibration JSON."""

    settings_path = Path(path)
    if not settings_path.is_file():
        raise FileNotFoundError(f"Tracker settings do not exist: {settings_path}")
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    try:
        tracker_iou = float(payload["selected_tracker_iou"])
        max_missed = int(payload["selected_max_missed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Tracker settings need selected_tracker_iou and selected_max_missed."
        ) from exc
    if not 0.0 <= tracker_iou <= 1.0 or max_missed < 0:
        raise ValueError("Tracker settings contain values outside their valid ranges.")
    return tracker_iou, max_missed


def load_pose_threshold_setting(path: str | Path) -> float | None:
    """Return a jointly calibrated detector threshold when the file provides one."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    value = payload.get("selected_pose_threshold")
    if value is None:
        return None
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Selected pose threshold must be between zero and one.")
    return threshold


def load_tracker_method_setting(path: str | Path) -> tuple[str, float]:
    """Load optional tracker method fields, retaining IoU compatibility."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tracker_type = str(payload.get("selected_tracker_type", "iou"))
    if tracker_type not in {"iou", "motion", "confidence"}:
        raise ValueError("Selected tracker type must be iou, motion, or confidence.")
    center_distance = float(payload.get("selected_max_center_distance", 0.5))
    if center_distance <= 0.0:
        raise ValueError("Selected maximum centre distance must be positive.")
    return tracker_type, center_distance


def load_confidence_tracker_settings(path: str | Path) -> tuple[float, float]:
    """Load optional high-score and second-stage IoU thresholds."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    high_threshold = float(payload.get("selected_high_score_threshold", 0.9))
    low_iou = float(payload.get("selected_low_match_iou", 0.1))
    if not 0.0 <= high_threshold <= 1.0 or not 0.0 <= low_iou <= 1.0:
        raise ValueError("Confidence-tracker thresholds must be between zero and one.")
    return high_threshold, low_iou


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
        raise ValueError("Pose checkpoint does not contain the expected ChimpACT keypoints.")
    model = build_pose_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _video_metadata(path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
        return {
            "fps": fps,
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


@torch.inference_mode()
def _detect_and_track(
    video_path: Path,
    pose_model: torch.nn.Module,
    device: torch.device,
    centre_frames: Sequence[int],
    *,
    score_threshold: float,
    nms_iou: float,
    tracker_iou: float,
    tracker_max_missed: int,
    tracker_type: str,
    tracker_center_distance: float,
    tracker_high_threshold: float,
    tracker_low_iou: float,
) -> pd.DataFrame:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    if tracker_type == "iou":
        tracker = IoUTracker(min_iou=tracker_iou, max_missed=tracker_max_missed)
    elif tracker_type == "motion":
        tracker = MotionIoUTracker(
            min_iou=tracker_iou,
            max_missed=tracker_max_missed,
            max_center_distance=tracker_center_distance,
        )
    elif tracker_type == "confidence":
        tracker = ConfidenceIoUTracker(
            high_score_threshold=tracker_high_threshold,
            min_iou=tracker_iou,
            low_min_iou=tracker_low_iou,
            max_missed=tracker_max_missed,
        )
    else:
        raise ValueError("tracker_type must be iou, motion, or confidence.")
    rows: list[dict[str, float | int]] = []
    try:
        for sample_index, frame_number in enumerate(centre_frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            ok, bgr = capture.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = (
                torch.from_numpy(np.ascontiguousarray(rgb))
                .permute(2, 0, 1)
                .float()
                .div(255.0)
                .to(device)
            )
            prediction = pose_model([image])[0]
            scores = prediction["scores"]
            boxes = prediction["boxes"]
            candidate_indices = torch.nonzero(
                scores >= score_threshold, as_tuple=False
            ).flatten()
            if len(candidate_indices):
                keep_relative = nms(
                    boxes[candidate_indices], scores[candidate_indices], nms_iou
                )
                kept = candidate_indices[keep_relative]
                kept_boxes = boxes[kept].detach().cpu().numpy()
                kept_scores = scores[kept].detach().cpu().numpy()
            else:
                kept_boxes = np.empty((0, 4), dtype=np.float32)
                kept_scores = np.empty((0,), dtype=np.float32)

            if tracker_type == "confidence":
                track_ids = tracker.update(kept_boxes, kept_scores)
            else:
                track_ids = tracker.update(kept_boxes)
            for box, score, track_id in zip(kept_boxes, kept_scores, track_ids):
                if track_id < 0:
                    continue
                rows.append(
                    {
                        "sample_index": sample_index,
                        "frame": int(frame_number),
                        "track_id": int(track_id),
                        "detection_score": float(score),
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                    }
                )
    finally:
        capture.release()
    return pd.DataFrame(rows)


@torch.inference_mode()
def _classify_detections(
    video_path: Path,
    detections: pd.DataFrame,
    backbone: torch.nn.Module,
    action_head: torch.nn.Module,
    threshold_config,
    device: torch.device,
    fps: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame_number, frame_detections in detections.groupby("frame", sort=True):
        frames = read_video_centered(
            video_path,
            centre_frame=int(frame_number),
            num_frames=NUM_FRAMES,
            temporal_window_frames=TEMPORAL_WINDOW_FRAMES,
        )
        for detection in frame_detections.itertuples(index=False):
            box = (detection.x1, detection.y1, detection.x2, detection.y2)
            crop = crop_rgb_frames(frames, box, context_scale=CONTEXT_SCALE)
            clip = preprocess_frames_for_privi(crop, image_size=IMAGE_SIZE).unsqueeze(0)
            amp_context = (
                torch.autocast("cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            try:
                with amp_context:
                    tokens = backbone.forward(clip.to(device))[FEATURE_LAYER]
                    feature = pool_privi_tokens(tokens, "mean").float().cpu()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise RuntimeError(
                        "CUDA ran out of memory during PriVi inference. Close other GPU "
                        "applications or rerun with --device cpu."
                    ) from exc
                raise

            probabilities = predict_action_probabilities(action_head, feature)[0]
            labels = decode_action_probabilities(probabilities, threshold_config)[0]
            top_indices = np.argsort(-probabilities)[:5]
            rows.append(
                {
                    **detection._asdict(),
                    "time_s": float(frame_number) / fps,
                    "actions": "|".join(labels),
                    "top_scores": "|".join(
                        f"{threshold_config.action_names[index]}:{probabilities[index]:.4f}"
                        for index in top_indices
                    ),
                    "probabilities_json": json.dumps(
                        {
                            action: round(float(probability), 6)
                            for action, probability in zip(
                                threshold_config.action_names, probabilities
                            )
                        },
                        separators=(",", ":"),
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_action_durations(
    predictions: pd.DataFrame,
    *,
    sample_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return approximate visible time and multi-label action time per track."""

    if sample_seconds <= 0:
        raise ValueError("sample_seconds must be positive.")
    required = {"track_id", "actions"}
    if required - set(predictions.columns):
        raise ValueError("predictions is missing track_id or actions.")

    track_rows = []
    action_rows = []
    for track_id, track in predictions.groupby("track_id", sort=True):
        visible_samples = len(track)
        visible_seconds = visible_samples * sample_seconds
        track_rows.append(
            {
                "chimp_id": f"chimp_{int(track_id)}",
                "track_id": int(track_id),
                "visible_samples": visible_samples,
                "estimated_visible_seconds": visible_seconds,
            }
        )
        counts: dict[str, int] = {}
        for packed_actions in track["actions"].fillna("").astype(str):
            for action in filter(None, packed_actions.split("|")):
                counts[action] = counts.get(action, 0) + 1
        for action, count in sorted(counts.items()):
            action_rows.append(
                {
                    "chimp_id": f"chimp_{int(track_id)}",
                    "track_id": int(track_id),
                    "action": action,
                    "samples": count,
                    "estimated_seconds": count * sample_seconds,
                    "percent_of_visible_time": 100.0 * count / visible_samples,
                    "estimated_visible_seconds": visible_seconds,
                }
            )
    return pd.DataFrame(track_rows), pd.DataFrame(action_rows)


def _write_sampled_video(
    video_path: Path,
    predictions: pd.DataFrame,
    output_path: Path,
    *,
    source_fps: float,
    frame_stride: int,
    width: int,
    height: int,
) -> None:
    capture = cv2.VideoCapture(str(video_path))
    output_fps = max(1.0, source_fps / frame_stride)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create annotated video: {output_path}")
    try:
        for frame_number, frame_predictions in predictions.groupby("frame", sort=True):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            for prediction in frame_predictions.itertuples(index=False):
                x1, y1, x2, y2 = (
                    int(round(prediction.x1)),
                    int(round(prediction.y1)),
                    int(round(prediction.x2)),
                    int(round(prediction.y2)),
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 220, 30), 2)
                labels = prediction.actions.split("|") if prediction.actions else ["uncertain"]
                caption = f"chimp_{prediction.track_id}: {', '.join(labels[:2])}"
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (30, 220, 30),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(frame)
    finally:
        capture.release()
        writer.release()


def predict_video(
    video_path: Path,
    output_dir: Path,
    *,
    pose_checkpoint: Path,
    privi_checkpoint: Path,
    patched_privi_checkpoint: Path,
    action_head_checkpoint: Path,
    threshold_path: Path,
    frame_stride: int = 10,
    tracking_stride: int | None = None,
    pose_threshold: float = 0.9,
    pose_nms_iou: float = 0.4,
    tracker_iou: float = 0.3,
    tracker_max_missed: int = 2,
    tracker_type: str = "iou",
    tracker_center_distance: float = 0.5,
    tracker_high_threshold: float = 0.9,
    tracker_low_iou: float = 0.1,
    max_samples: int | None = None,
    device_name: str = "auto",
    annotated_video: bool = True,
) -> dict[str, object]:
    tracking_stride = frame_stride if tracking_stride is None else tracking_stride
    video_path = video_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = _video_metadata(video_path)
    if int(metadata["frame_count"]) <= 0:
        raise RuntimeError("Video reports no frames.")
    centre_frames, tracking_frames = build_sampling_plan(
        int(metadata["frame_count"]),
        action_stride=frame_stride,
        tracking_stride=tracking_stride,
        max_action_samples=max_samples,
    )
    effective_tracker_max_missed = math.ceil(
        tracker_max_missed * frame_stride / tracking_stride
    )

    device = _resolve_device(device_name)
    pose_model = _load_pose_model(pose_checkpoint, device)
    detections = _detect_and_track(
        video_path,
        pose_model,
        device,
        tracking_frames,
        score_threshold=pose_threshold,
        nms_iou=pose_nms_iou,
        tracker_iou=tracker_iou,
        tracker_max_missed=effective_tracker_max_missed,
        tracker_type=tracker_type,
        tracker_center_distance=tracker_center_distance,
        tracker_high_threshold=tracker_high_threshold,
        tracker_low_iou=tracker_low_iou,
    )
    del pose_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if detections.empty:
        raise RuntimeError("No chimpanzees were detected above --pose-threshold.")
    detections.to_csv(output_dir / "detections.csv", index=False)
    action_frame_set = set(centre_frames)
    action_detections = detections[detections["frame"].isin(action_frame_set)].copy()
    if action_detections.empty:
        raise RuntimeError("No chimpanzees were detected on action-classification frames.")

    threshold_config = load_action_thresholds(threshold_path)
    action_head, _checkpoint = load_action_head(
        action_head_checkpoint,
        expected_head=threshold_config.head,
        expected_class_names=threshold_config.action_names,
        device="cpu",
    )
    backbone = load_frozen_privi(
        privi_root=Path("notebooks/privi-main"),
        checkpoint_path=privi_checkpoint,
        patched_checkpoint_path=patched_privi_checkpoint,
        device=device,
        feature_layers=(FEATURE_LAYER,),
    )
    predictions = _classify_detections(
        video_path,
        action_detections,
        backbone,
        action_head,
        threshold_config,
        device,
        float(metadata["fps"]),
    )
    predictions.to_csv(output_dir / "frame_predictions.csv", index=False)

    sample_seconds = frame_stride / float(metadata["fps"])
    track_statistics, action_statistics = summarize_action_durations(
        predictions, sample_seconds=sample_seconds
    )
    track_statistics.to_csv(output_dir / "track_statistics.csv", index=False)
    action_statistics.to_csv(output_dir / "action_statistics.csv", index=False)
    if annotated_video:
        _write_sampled_video(
            video_path,
            predictions,
            output_dir / "annotated_samples.mp4",
            source_fps=float(metadata["fps"]),
            frame_stride=frame_stride,
            width=int(metadata["width"]),
            height=int(metadata["height"]),
        )

    summary = {
        "video": str(video_path),
        "device": str(device),
        "fps": float(metadata["fps"]),
        "frame_count": int(metadata["frame_count"]),
        "sampled_frames": len(centre_frames),
        "action_sampled_frames": len(centre_frames),
        "tracking_sampled_frames": len(tracking_frames),
        "chimp_observations": len(predictions),
        "tracking_observations": len(detections),
        "anonymous_tracks": int(predictions["track_id"].nunique()),
        "frame_stride": frame_stride,
        "tracking_stride": tracking_stride,
        "sample_seconds": sample_seconds,
        "pose_threshold": pose_threshold,
        "tracker_iou": tracker_iou,
        "tracker_max_missed": tracker_max_missed,
        "effective_tracker_max_missed": effective_tracker_max_missed,
        "tracker_type": tracker_type,
        "tracker_center_distance": tracker_center_distance,
        "tracker_high_threshold": tracker_high_threshold,
        "tracker_low_iou": tracker_low_iou,
        "action_head": threshold_config.head,
        "threshold_method": threshold_config.method,
        "duration_note": (
            "Durations are approximate sampled-frame totals. Actions are multi-label, "
            "so their durations may overlap and sum above visible time. Track IDs are anonymous."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pose-checkpoint",
        type=Path,
        default=Path("data/chimpact_pose_stage1_augmented.pth"),
    )
    parser.add_argument(
        "--privi-checkpoint",
        type=Path,
        default=Path("notebooks/privi-main/data/privi_original.pth"),
    )
    parser.add_argument(
        "--patched-privi-checkpoint",
        type=Path,
        default=Path("notebooks/work/shared_privi/privi_original_with_epoch.pth"),
    )
    parser.add_argument(
        "--action-head",
        type=Path,
        default=Path(
            "notebooks/work/privi_per_chimp_classifier_artifacts/mlp_head.pt"
        ),
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=Path(
            "notebooks/work/privi_per_chimp_classifier_artifacts/selected_action_thresholds.csv"
        ),
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="run PriVi action classification every N source frames",
    )
    parser.add_argument(
        "--tracking-stride",
        type=int,
        help="detect/track every N frames (default: same as --frame-stride)",
    )
    parser.add_argument("--pose-threshold", type=float, default=0.9)
    parser.add_argument("--pose-nms-iou", type=float, default=0.4)
    parser.add_argument("--tracker-iou", type=float, default=0.3)
    parser.add_argument("--tracker-max-missed", type=int, default=2)
    parser.add_argument(
        "--tracker-type", choices=("iou", "motion", "confidence"), default="iou"
    )
    parser.add_argument("--tracker-center-distance", type=float, default=0.5)
    parser.add_argument("--tracker-high-threshold", type=float, default=0.9)
    parser.add_argument("--tracker-low-iou", type=float, default=0.1)
    parser.add_argument(
        "--tracker-settings",
        type=Path,
        help="selected_tracker_settings.json from notebooks.calibrate_pose_tracker",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-annotated-video", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracker_iou, tracker_max_missed = args.tracker_iou, args.tracker_max_missed
    pose_threshold = args.pose_threshold
    tracker_type = args.tracker_type
    tracker_center_distance = args.tracker_center_distance
    tracker_high_threshold = args.tracker_high_threshold
    tracker_low_iou = args.tracker_low_iou
    if args.tracker_settings is not None:
        tracker_iou, tracker_max_missed = load_tracker_settings(args.tracker_settings)
        tracker_type, tracker_center_distance = load_tracker_method_setting(
            args.tracker_settings
        )
        tracker_high_threshold, tracker_low_iou = load_confidence_tracker_settings(
            args.tracker_settings
        )
        calibrated_pose_threshold = load_pose_threshold_setting(args.tracker_settings)
        if calibrated_pose_threshold is not None:
            pose_threshold = calibrated_pose_threshold
    summary = predict_video(
        args.video,
        args.output_dir,
        pose_checkpoint=args.pose_checkpoint,
        privi_checkpoint=args.privi_checkpoint,
        patched_privi_checkpoint=args.patched_privi_checkpoint,
        action_head_checkpoint=args.action_head,
        threshold_path=args.thresholds,
        frame_stride=args.frame_stride,
        tracking_stride=args.tracking_stride,
        pose_threshold=pose_threshold,
        pose_nms_iou=args.pose_nms_iou,
        tracker_iou=tracker_iou,
        tracker_max_missed=tracker_max_missed,
        tracker_type=tracker_type,
        tracker_center_distance=tracker_center_distance,
        tracker_high_threshold=tracker_high_threshold,
        tracker_low_iou=tracker_low_iou,
        max_samples=args.max_samples,
        device_name=args.device,
        annotated_video=not args.no_annotated_video,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
