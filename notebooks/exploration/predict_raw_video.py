"""Run end-to-end chimp action and interaction inference on a raw video."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .fusion_baseline import (
        ACTION_NAMES,
        Observation,
        _choose_social_partner,
        _object_features,
        _pose_features,
        _predict,
        _social_features,
        canonical_object_label,
        write_statistics,
    )
    from .train_chimpact_pose import KEYPOINT_NAMES, build_pose_model
except ImportError:  # Allows direct execution from notebooks/exploration.
    from fusion_baseline import (
        ACTION_NAMES,
        Observation,
        _choose_social_partner,
        _object_features,
        _pose_features,
        _predict,
        _social_features,
        canonical_object_label,
        write_statistics,
    )
    from train_chimpact_pose import KEYPOINT_NAMES, build_pose_model


OBJECT_PROMPT = (
    "burlap sack . cloth . blanket . rope . fire hose . hanging rope . "
    "feeder . plastic tube . puzzle feeder . ball . barrel . plastic container . "
    "net . wire mesh . fence ."
)

SKELETON_EDGES = (
    (0, 1), (1, 2), (0, 3), (3, 4),  # legs
    (0, 5),                            # torso
    (5, 10), (10, 11), (11, 12),      # right arm
    (5, 13), (13, 14), (14, 15),      # left arm
    (5, 6), (6, 7), (6, 8), (6, 9),   # head and face
)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


@dataclass
class _Track:
    track_id: int
    box: tuple[float, float, float, float]
    missed: int = 0


class GreedyIoUTracker:
    """Small deterministic tracker suitable for a transparent baseline."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 3):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: dict[int, _Track] = {}
        self.next_id = 1

    def update(self, boxes: Sequence[Sequence[float]]) -> list[int]:
        assignments: list[int | None] = [None] * len(boxes)
        candidates = sorted(
            (
                (_iou(track.box, box), track_id, detection_index)
                for track_id, track in self.tracks.items()
                for detection_index, box in enumerate(boxes)
            ),
            reverse=True,
        )
        used_tracks, used_detections = set(), set()
        for overlap, track_id, detection_index in candidates:
            if overlap < self.iou_threshold:
                break
            if track_id in used_tracks or detection_index in used_detections:
                continue
            assignments[detection_index] = track_id
            used_tracks.add(track_id)
            used_detections.add(detection_index)

        for track_id, track in list(self.tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self.tracks[track_id]
        for detection_index, box in enumerate(boxes):
            track_id = assignments[detection_index]
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = _Track(track_id, tuple(float(v) for v in box))
                assignments[detection_index] = track_id
            else:
                self.tracks[track_id].box = tuple(float(v) for v in box)
                self.tracks[track_id].missed = 0
        return [int(track_id) for track_id in assignments]


class GroundingDinoObjects:
    def __init__(
        self,
        model_id: str,
        device: Any,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ):
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("object inference requires transformers; install requirements-e2e.txt") from exc
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def __call__(self, rgb: Any) -> list[dict[str, Any]]:
        import inspect
        import torch
        from PIL import Image

        image = Image.fromarray(rgb)
        inputs = self.processor(images=image, text=OBJECT_PROMPT, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        postprocess = self.processor.post_process_grounded_object_detection
        threshold_name = (
            "box_threshold" if "box_threshold" in inspect.signature(postprocess).parameters else "threshold"
        )
        postprocess_args = {
            threshold_name: self.box_threshold,
            "text_threshold": self.text_threshold,
            "target_sizes": [image.size[::-1]],
        }
        result = postprocess(outputs, inputs.input_ids, **postprocess_args)[0]
        labels = result.get("text_labels", result.get("labels", []))
        detections = []
        for box, score, raw_label in zip(result["boxes"], result["scores"], labels):
            label = canonical_object_label(str(raw_label))
            if label is None:
                continue
            detections.append(
                {
                    "label": label,
                    "confidence": float(score.detach().cpu()),
                    "bbox": tuple(float(value) for value in box.detach().cpu().tolist()),
                }
            )
        return detections


def _load_pose(checkpoint_path: str | Path, device: Any) -> Any:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint.get("num_keypoints", 0)) != len(KEYPOINT_NAMES):
        raise ValueError("pose checkpoint does not contain the expected 16 ChimpACT keypoints")
    model = build_pose_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _pose_annotations(prediction: Mapping[str, Any], score_threshold: float) -> list[dict[str, Any]]:
    annotations = []
    scores = prediction["scores"].detach().cpu().tolist()
    boxes = prediction["boxes"].detach().cpu().tolist()
    keypoints = prediction["keypoints"].detach().cpu().tolist()
    keypoint_scores = prediction.get("keypoints_scores")
    keypoint_scores = keypoint_scores.detach().cpu().tolist() if keypoint_scores is not None else None
    for index, score in enumerate(scores):
        if float(score) < score_threshold:
            continue
        x1, y1, x2, y2 = (float(value) for value in boxes[index])
        flat_keypoints = []
        for joint_index, joint in enumerate(keypoints[index]):
            confidence = keypoint_scores[index][joint_index] if keypoint_scores is not None else 1.0
            visibility = 2 if float(confidence) >= 0.2 else 0
            flat_keypoints.extend([float(joint[0]), float(joint[1]), visibility])
        annotations.append(
            {
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "keypoints": flat_keypoints,
                "bbox_vis": 0,
                "score": float(score),
                "behaviors": [],
            }
        )
    return annotations


def _build_observations(
    video_name: str,
    frame_number: int,
    fps: float,
    width: int,
    height: int,
    annotations: list[dict[str, Any]],
    object_detections: Sequence[Mapping[str, Any]],
    previous_by_track: dict[str, tuple[int, tuple[float, float, float, float]]],
) -> list[Observation]:
    observations = []
    for annotation in annotations:
        track_id = str(annotation["bbox_id"])
        box = (
            float(annotation["bbox"][0]),
            float(annotation["bbox"][1]),
            float(annotation["bbox"][0] + annotation["bbox"][2]),
            float(annotation["bbox"][1] + annotation["bbox"][3]),
        )
        features = _pose_features(
            annotation, float(width), float(height), previous_by_track.get(track_id), frame_number
        )
        object_features, object_matches = _object_features(
            annotation, object_detections, float(width), float(height)
        )
        features.update(object_features)
        features.update(_social_features(annotation, annotations, float(width), float(height)))
        observations.append(
            Observation(
                video=video_name,
                split="inference",
                frame=frame_number,
                time_s=frame_number / fps,
                track_id=track_id,
                bbox=box,
                labels=(),
                features=features,
                objects=object_matches,
                social_partner=_choose_social_partner(annotation, annotations),
            )
        )
        previous_by_track[track_id] = (frame_number, box)
    return observations


def _draw_video(
    video_path: Path,
    output_path: Path,
    observations: Sequence[Observation],
    labels: Sequence[Sequence[str]],
    fps: float,
    width: int,
    height: int,
    processed_frames: set[int],
    objects_by_frame: Mapping[int, Sequence[Mapping[str, Any]]],
    max_frames: int | None = None,
) -> None:
    import cv2

    by_frame: dict[int, list[tuple[Observation, Sequence[str]]]] = {}
    for observation, action_labels in zip(observations, labels):
        by_frame.setdefault(observation.frame, []).append((observation, action_labels))
    capture = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create annotated video: {output_path}")
    current: list[tuple[Observation, Sequence[str]]] = []
    current_objects: Sequence[Mapping[str, Any]] = []
    frame_number = 0
    try:
        while True:
            if max_frames is not None and frame_number >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number in processed_frames:
                current = by_frame.get(frame_number, [])
                current_objects = objects_by_frame.get(frame_number, [])
            for detected_object in current_objects:
                ox1, oy1, ox2, oy2 = (
                    int(round(value)) for value in detected_object["bbox"]
                )
                cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 165, 255), 2)
                object_caption = (
                    f"object {detected_object['label']}: "
                    f"{float(detected_object['confidence']):.2f}"
                )
                cv2.putText(
                    frame, object_caption, (ox1, max(18, oy1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1, cv2.LINE_AA,
                )
            for observation, action_labels in current:
                x1, y1, x2, y2 = (int(round(value)) for value in observation.bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 220, 30), 2)
                box_width = max(x2 - x1, 1)
                box_height = max(y2 - y1, 1)
                points: dict[int, tuple[int, int]] = {}
                for joint_index in range(len(KEYPOINT_NAMES)):
                    if observation.features.get(f"pose_v_{joint_index}", 0.0) <= 0.0:
                        continue
                    point = (
                        int(round(x1 + observation.features[f"pose_x_{joint_index}"] * box_width)),
                        int(round(y1 + observation.features[f"pose_y_{joint_index}"] * box_height)),
                    )
                    points[joint_index] = point
                for start, end in SKELETON_EDGES:
                    if start in points and end in points:
                        cv2.line(frame, points[start], points[end], (255, 180, 30), 2, cv2.LINE_AA)
                for point in points.values():
                    cv2.circle(frame, point, 3, (30, 80, 255), -1, cv2.LINE_AA)
                caption = f"chimp {observation.track_id}: {', '.join(action_labels[:2]) or 'uncertain'}"
                cv2.putText(
                    frame, caption, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (30, 220, 30), 1, cv2.LINE_AA,
                )
            writer.write(frame)
            frame_number += 1
    finally:
        capture.release()
        writer.release()


def predict_video(
    video_path: str | Path,
    pose_checkpoint: str | Path,
    fusion_model: str | Path,
    output_dir: str | Path,
    frame_stride: int = 10,
    pose_threshold: float = 0.65,
    object_model: str = "IDEA-Research/grounding-dino-tiny",
    object_stride: int = 30,
    device_name: str = "auto",
    skip_objects: bool = False,
    annotated_video: bool = True,
    max_frames: int | None = None,
) -> dict[str, Any]:
    try:
        import cv2
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("raw-video inference requires packages from requirements-e2e.txt") from exc

    video_path, output_dir = Path(video_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available() else
        "cpu" if device_name == "auto" else device_name
    )
    pose_model = _load_pose(pose_checkpoint, device)
    object_detector = None if skip_objects else GroundingDinoObjects(object_model, device)
    tracker = GreedyIoUTracker()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    observations: list[Observation] = []
    previous_by_track: dict[str, tuple[int, tuple[float, float, float, float]]] = {}
    latest_objects: list[dict[str, Any]] = []
    objects_by_frame: dict[int, list[dict[str, Any]]] = {}
    processed_frames: set[int] = set()
    frame_number = 0
    try:
        while True:
            if max_frames is not None and frame_number >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % frame_stride:
                frame_number += 1
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processed_frames.add(frame_number)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
            with torch.inference_mode():
                prediction = pose_model([tensor])[0]
            annotations = _pose_annotations(prediction, pose_threshold)
            boxes = [
                [ann["bbox"][0], ann["bbox"][1], ann["bbox"][0] + ann["bbox"][2], ann["bbox"][1] + ann["bbox"][3]]
                for ann in annotations
            ]
            track_ids = tracker.update(boxes)
            for annotation, track_id in zip(annotations, track_ids):
                annotation["bbox_id"] = track_id
            if object_detector is not None and frame_number % object_stride == 0:
                latest_objects = object_detector(rgb)
            objects_by_frame[frame_number] = [dict(item) for item in latest_objects]
            observations.extend(
                _build_observations(
                    video_path.name, frame_number, fps, width, height,
                    annotations, latest_objects, previous_by_track,
                )
            )
            frame_number += 1
    finally:
        capture.release()

    if not observations:
        raise RuntimeError("the pose detector found no chimpanzees above --pose-threshold")
    labels, probabilities = _predict(observations, fusion_model)
    summary = write_statistics(
        observations,
        labels,
        output_dir,
        fps=fps,
        probabilities=probabilities,
        source=f"raw_video:{video_path.name}",
        sample_stride=frame_stride,
    )
    summary.update(
        raw_video=str(video_path),
        device=str(device),
        pose_checkpoint=str(pose_checkpoint),
        fusion_model=str(fusion_model),
        frame_stride=frame_stride,
        object_model=None if skip_objects else object_model,
        anonymous_tracks=True,
        max_frames=max_frames,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if annotated_video:
        _draw_video(
            video_path, output_dir / "annotated.mp4", observations, labels, fps, width, height,
            processed_frames, objects_by_frame, max_frames=max_frames,
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--pose-checkpoint", required=True)
    parser.add_argument("--fusion-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--pose-threshold", type=float, default=0.65)
    parser.add_argument("--object-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--object-stride", type=int, default=30)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--skip-objects", action="store_true")
    parser.add_argument("--no-annotated-video", action="store_true")
    parser.add_argument("--max-frames", type=int, help="limit decoded frames for a smoke test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = predict_video(
        args.video,
        args.pose_checkpoint,
        args.fusion_model,
        args.output_dir,
        frame_stride=args.frame_stride,
        pose_threshold=args.pose_threshold,
        object_model=args.object_model,
        object_stride=args.object_stride,
        device_name=args.device,
        skip_objects=args.skip_objects,
        annotated_video=not args.no_annotated_video,
        max_frames=args.max_frames,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
