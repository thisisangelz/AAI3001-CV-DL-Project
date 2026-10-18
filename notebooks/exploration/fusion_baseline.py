"""Pose + object late-fusion baseline for ChimpACT.

The module joins ChimpACT's per-chimp COCO annotations with sparse object
detections, trains a small multi-label linear model, and turns either model
predictions or ground-truth behaviours into time-weighted ethogram statistics.

It deliberately does not decode video.  ChimpACT annotates every tenth frame,
and the GroundingDINO output already contains frame numbers, so joining by the
nearest sampled frame is deterministic and inexpensive.

Examples
--------
Train a baseline (requires the packages in requirements.txt)::

    python -m notebooks.exploration.fusion_baseline train \
      --labels-dir data/ChimpACT_release_v1/labels \
      --objects notebooks/grounding_dino/video_item_detections.json \
      --model-out data/fusion_baseline.joblib

Create statistics from model predictions::

    python -m notebooks.exploration.fusion_baseline stats \
      --labels-dir data/ChimpACT_release_v1/labels \
      --objects notebooks/grounding_dino/video_item_detections.json \
      --model data/fusion_baseline.joblib \
      --split test --output-dir data/fusion_stats/test

Omit ``--model`` to validate the aggregation with ground-truth behaviours.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


KEYFRAME_STRIDE = 10
DEFAULT_FPS = 25.0

ACTION_NAMES = (
    "moving",
    "climbing",
    "resting",
    "sleeping",
    "solitary object playing",
    "eating",
    "manipulating object",
    "grooming",
    "being groomed",
    "aggressing",
    "embracing",
    "begging",
    "being begged from",
    "taking object",
    "losing object",
    "carrying",
    "being carried",
    "nursing",
    "being nursed",
    "playing",
    "touching",
    "erection",
    "displaying",
)

ACTION_GROUP = {
    **{name: "locomotion" for name in ACTION_NAMES[0:4]},
    **{name: "object_interaction" for name in ACTION_NAMES[4:7]},
    **{name: "social_interaction" for name in ACTION_NAMES[7:21]},
    **{name: "other" for name in ACTION_NAMES[21:23]},
}

OBJECT_ACTIONS = frozenset(ACTION_NAMES[4:7])
SOCIAL_ACTIONS = frozenset(ACTION_NAMES[7:21])
OBJECT_CLASSES = ("bedding_sack", "rope_hose", "puzzle_feeder", "tactile_toy", "net_mesh")

# Official splits from ChimpACT's create_coco_format.py.  Duplicated here to
# keep this light-weight module importable without decord.
VAL_VIDEOS = {
    "Azibo_ObsChimp_2015_11_25_d_clip_23000_24000",
    "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000",
    "Azibo_ObsChimp_2016_08_02_c_clip_32000_33000",
    "Azibo_ObsChimp_2017_02_27_a_clip_13000_14000",
    "Azibo_ObsChimp_2017_11_10_clip_7000_8000",
    "Azibo_ObsChimp_2017_11_10_clip_8000_9000",
    "Azibo_ObsChimp_2017_06_22_c_clip_46000_47000",
    "Azibo_ObsChimp_2017_06_22_c_clip_67000_68000",
    "Azibo_ObsChimp_2018_07_11_c_clip_0_1000",
    "Azibo_ObsChimp_2018_07_11_c_clip_1000_2000",
    "Azibo_ObsChimp_2018_07_11_c_clip_3000_4000",
    "Azibo_ObsChimp_2018_07_11_c_clip_6000_7000",
    "Azibo_ObsChimp_2018_07_11_c_clip_17000_18000",
    "Azibo_ObsChimp_2018_07_11_c_clip_18000_19000",
    "Azibo_ObsChimp_2018_08_06_a_clip_7000_8000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_15000_16000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_16000_17000",
}

TEST_VIDEOS = {
    "Azibo_ObsChimp_2015_11_25_d_clip_1000_2000",
    "Azibo_ObsChimp_2015_11_26_a_clip_0_1000",
    "Azibo_ObsChimp_2015_11_26_a_clip_2000_3000",
    "Azibo_ObsChimp_2016_08_02_c_clip_33000_34000",
    "Azibo_ObsChimp_2016_08_15_b_clip_2000_3000",
    "Azibo_ObsChimp_2016_10_27_c_clip_0_1000",
    "Azibo_ObsChimp_2017_02_27_a_clip_14000_15000",
    "Azibo_ObsChimp_2017_11_10_clip_6000_7000",
    "Azibo_ObsChimp_2017_06_22_c_clip_44000_45000",
    "Azibo_ObsChimp_2017_06_22_c_clip_68000_69000",
    "Azibo_ObsChimp_2018_07_06_d_clip_0_696",
    "Azibo_ObsChimp_2018_07_11_c_clip_2000_3000",
    "Azibo_ObsChimp_2018_07_11_c_clip_8000_9000",
    "Azibo_ObsChimp_2018_07_11_c_clip_16000_17000",
    "Azibo_ObsChimp_2018_07_11_c_clip_19000_20000",
    "Azibo_ObsChimp_2018_08_06_a_clip_6000_7000",
    "Azibo_ObsChimp_2018_08_06_a_clip_8000_9000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_14000_15000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_17000_17712",
}


def split_of(video_stem: str) -> str:
    """Return the official ChimpACT split for a video stem."""

    if video_stem in VAL_VIDEOS:
        return "val"
    if video_stem in TEST_VIDEOS:
        return "test"
    return "train"


def canonical_object_label(label: str) -> str | None:
    """Map noisy GroundingDINO prompt phrases to four stable object classes."""

    clean = re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()
    tokens = clean.split()
    # GroundingDINO sometimes returns duplicated phrases such as ``rope rope``.
    deduped = " ".join(dict.fromkeys(tokens))
    if "chimp" in deduped:
        return None
    if any(term in deduped for term in ("burlap", "sack", "cloth", "blanket", "bedding")):
        return "bedding_sack"
    if any(term in deduped for term in ("rope", "hose")):
        return "rope_hose"
    if any(term in deduped for term in ("feeder", "plastic tube")):
        return "puzzle_feeder"
    if any(term in deduped for term in ("ball", "barrel", "container", "toy")):
        return "tactile_toy"
    if any(term in deduped for term in ("net", "mesh", "fence")):
        return "net_mesh"
    return None


def _xyxy_from_coco(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in bbox)
    return x, y, x + w, y + h


def _scalar(value: Any, field: str) -> float:
    """Read a numeric COCO field, accepting a known one-item-list defect."""

    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{field} must be numeric or a one-item list, got {value!r}")
        value = value[0]
    return float(value)


def _box_center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _point_box_distance(x: float, y: float, box: Sequence[float]) -> float:
    dx = max(float(box[0]) - x, 0.0, x - float(box[2]))
    dy = max(float(box[1]) - y, 0.0, y - float(box[3]))
    return math.hypot(dx, dy)


def _box_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return math.hypot(ax - bx, ay - by)


def _visible_keypoints(keypoints: Sequence[float]) -> list[tuple[float, float, int]]:
    points = []
    for index in range(0, len(keypoints), 3):
        if index + 2 >= len(keypoints):
            break
        x, y, visibility = keypoints[index : index + 3]
        if int(visibility) > 0:
            points.append((float(x), float(y), int(visibility)))
    return points


@dataclass(frozen=True)
class ObjectMatch:
    label: str
    confidence: float
    distance_norm: float
    contact: bool


@dataclass
class Observation:
    video: str
    split: str
    frame: int
    time_s: float
    track_id: str
    bbox: tuple[float, float, float, float]
    labels: tuple[str, ...]
    features: dict[str, float]
    objects: tuple[ObjectMatch, ...]
    social_partner: str | None = None


class ObjectDetectionIndex:
    """Frame index over the GroundingDINO JSON output."""

    def __init__(self, detections: Mapping[str, Sequence[Mapping[str, Any]]]):
        self._frames: dict[str, dict[int, list[dict[str, Any]]]] = {}
        for video_name, rows in detections.items():
            normalized_name = Path(video_name).name
            by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                label = canonical_object_label(str(row.get("label", "")))
                bbox = row.get("bbox")
                if label is None or not isinstance(bbox, Sequence) or len(bbox) != 4:
                    continue
                by_frame[int(row["frame"])].append(
                    {
                        "label": label,
                        "confidence": float(row.get("confidence", 0.0)),
                        "bbox": tuple(float(value) for value in bbox),
                    }
                )
            self._frames[normalized_name] = dict(by_frame)

    @classmethod
    def from_json(cls, path: str | Path | None) -> "ObjectDetectionIndex":
        if path is None:
            return cls({})
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("object detections must be a JSON object keyed by video filename")
        return cls(payload)

    def nearest(self, video_name: str, frame: int, tolerance: int = 8) -> list[dict[str, Any]]:
        by_frame = self._frames.get(Path(video_name).name, {})
        if not by_frame:
            return []
        nearest_frame = min(by_frame, key=lambda candidate: abs(candidate - frame))
        if abs(nearest_frame - frame) > tolerance:
            return []
        return by_frame[nearest_frame]

    def has_video(self, video_name: str) -> bool:
        """Whether the detector JSON contains a log for this video."""

        return Path(video_name).name in self._frames


def _pose_features(
    annotation: Mapping[str, Any],
    width: float,
    height: float,
    previous: tuple[int, tuple[float, float, float, float]] | None,
    frame: int,
) -> dict[str, float]:
    box = _xyxy_from_coco(annotation["bbox"])
    x1, y1, x2, y2 = box
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = _box_center(box)
    features: dict[str, float] = {
        "bbox_cx": cx / width,
        "bbox_cy": cy / height,
        "bbox_w": bw / width,
        "bbox_h": bh / height,
        "bbox_aspect": bw / bh,
        "bbox_visible": float(annotation.get("bbox_vis", 0)),
    }
    keypoints = list(annotation.get("keypoints", []))
    for joint in range(16):
        offset = joint * 3
        if offset + 2 < len(keypoints):
            px, py, visibility = keypoints[offset : offset + 3]
            visible = float(int(visibility) > 0)
            features[f"pose_x_{joint}"] = ((float(px) - x1) / bw) if visible else 0.0
            features[f"pose_y_{joint}"] = ((float(py) - y1) / bh) if visible else 0.0
            features[f"pose_v_{joint}"] = float(visibility) / 2.0
        else:
            features[f"pose_x_{joint}"] = 0.0
            features[f"pose_y_{joint}"] = 0.0
            features[f"pose_v_{joint}"] = 0.0

    features["motion_dx"] = 0.0
    features["motion_dy"] = 0.0
    features["motion_speed"] = 0.0
    features["motion_available"] = 0.0
    if previous is not None:
        previous_frame, previous_box = previous
        elapsed = max(frame - previous_frame, 1)
        pcx, pcy = _box_center(previous_box)
        dx = ((cx - pcx) / width) * KEYFRAME_STRIDE / elapsed
        dy = ((cy - pcy) / height) * KEYFRAME_STRIDE / elapsed
        features.update(
            motion_dx=dx,
            motion_dy=dy,
            motion_speed=math.hypot(dx, dy),
            motion_available=1.0,
        )
    return features


def _object_features(
    annotation: Mapping[str, Any],
    detections: Sequence[Mapping[str, Any]],
    width: float,
    height: float,
) -> tuple[dict[str, float], tuple[ObjectMatch, ...]]:
    chimp_box = _xyxy_from_coco(annotation["bbox"])
    diagonal = max(math.hypot(width, height), 1.0)
    points = _visible_keypoints(annotation.get("keypoints", []))
    features: dict[str, float] = {}
    matches: list[ObjectMatch] = []
    for label in OBJECT_CLASSES:
        candidates = [item for item in detections if item["label"] == label]
        best: ObjectMatch | None = None
        for item in candidates:
            object_box = item["bbox"]
            point_distance = min(
                (_point_box_distance(x, y, object_box) for x, y, _ in points),
                default=_box_distance(chimp_box, object_box),
            )
            distance_norm = point_distance / diagonal
            contact_margin = 0.015 * diagonal
            contact = point_distance <= contact_margin or _box_iou(chimp_box, object_box) > 0.02
            candidate = ObjectMatch(label, float(item["confidence"]), distance_norm, contact)
            if best is None or (candidate.distance_norm, -candidate.confidence) < (
                best.distance_norm,
                -best.confidence,
            ):
                best = candidate
        prefix = f"object_{label}"
        features[f"{prefix}_present"] = float(best is not None)
        features[f"{prefix}_confidence"] = best.confidence if best else 0.0
        features[f"{prefix}_distance"] = best.distance_norm if best else 1.0
        features[f"{prefix}_contact"] = float(best.contact) if best else 0.0
        if best is not None:
            matches.append(best)
    features["object_count"] = float(len(detections))
    features["object_any_contact"] = float(any(match.contact for match in matches))
    return features, tuple(matches)


def _social_features(
    annotation: Mapping[str, Any],
    frame_annotations: Sequence[Mapping[str, Any]],
    width: float,
    height: float,
) -> dict[str, float]:
    box = _xyxy_from_coco(annotation["bbox"])
    diagonal = max(math.hypot(width, height), 1.0)
    others = [item for item in frame_annotations if item is not annotation]
    distances = [_box_distance(box, _xyxy_from_coco(item["bbox"])) / diagonal for item in others]
    ious = [_box_iou(box, _xyxy_from_coco(item["bbox"])) for item in others]
    return {
        "social_chimp_count": float(len(others)),
        "social_nearest_distance": min(distances, default=1.0),
        "social_max_iou": max(ious, default=0.0),
        "social_nearby_count": float(sum(distance <= 0.25 for distance in distances)),
    }


def _choose_social_partner(
    source: Mapping[str, Any],
    frame_annotations: Sequence[Mapping[str, Any]],
) -> str | None:
    """Choose the closest visible chimp without consulting behaviour labels."""

    others = [item for item in frame_annotations if item is not source]
    if not others:
        return None
    source_box = _xyxy_from_coco(source["bbox"])
    partner = min(others, key=lambda item: _box_distance(source_box, _xyxy_from_coco(item["bbox"])))
    return str(partner.get("bbox_id", partner.get("bbox_id_ori", partner.get("id", "unknown"))))


def iter_observations(
    label_path: str | Path,
    object_index: ObjectDetectionIndex | None = None,
    fps: float = DEFAULT_FPS,
    object_frame_tolerance: int = 8,
) -> Iterator[Observation]:
    """Yield fused per-chimp observations from one ChimpACT label JSON."""

    label_path = Path(label_path)
    with label_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    video = f"{label_path.stem}.mp4"
    object_index = object_index or ObjectDetectionIndex({})
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    previous_by_track: dict[str, tuple[int, tuple[float, float, float, float]]] = {}
    images = sorted(
        payload.get("images", []),
        key=lambda image: int(Path(image["file_name"]).stem),
    )
    for image in images:
        frame = int(Path(image["file_name"]).stem) * KEYFRAME_STRIDE
        width = _scalar(image["width"], "image.width")
        height = _scalar(image["height"], "image.height")
        frame_annotations = annotations_by_image.get(int(image["id"]), [])
        object_detections = object_index.nearest(video, frame, object_frame_tolerance)
        for annotation in frame_annotations:
            track_id = str(
                annotation.get("bbox_id", annotation.get("bbox_id_ori", annotation.get("id", "unknown")))
            )
            labels = tuple(
                ACTION_NAMES[int(index)]
                for index in annotation.get("behaviors", [])
                if 0 <= int(index) < len(ACTION_NAMES)
            )
            box = _xyxy_from_coco(annotation["bbox"])
            features = _pose_features(
                annotation,
                width,
                height,
                previous_by_track.get(track_id),
                frame,
            )
            object_features, object_matches = _object_features(
                annotation, object_detections, width, height
            )
            features.update(object_features)
            features.update(_social_features(annotation, frame_annotations, width, height))
            # This is computed for every observation from geometry only.  It is
            # therefore safe to use for both ground-truth and model-prediction
            # statistics without leaking the annotated action label.
            social_partner = _choose_social_partner(annotation, frame_annotations)
            yield Observation(
                video=video,
                split=split_of(label_path.stem),
                frame=frame,
                time_s=frame / fps,
                track_id=track_id,
                bbox=box,
                labels=labels,
                features=features,
                objects=object_matches,
                social_partner=social_partner,
            )
            previous_by_track[track_id] = (frame, box)


def iter_dataset(
    labels_dir: str | Path,
    object_index: ObjectDetectionIndex,
    split: str = "all",
    videos: set[str] | None = None,
    fps: float = DEFAULT_FPS,
    object_frame_tolerance: int = 8,
) -> Iterator[Observation]:
    labels_dir = Path(labels_dir)
    for path in sorted(labels_dir.glob("*.json")):
        if split != "all" and split_of(path.stem) != split:
            continue
        if videos and path.stem not in videos and f"{path.stem}.mp4" not in videos:
            continue
        yield from iter_observations(path, object_index, fps, object_frame_tolerance)


def _fit_thresholds(y_true: Any, probabilities: Any) -> list[float]:
    """Choose per-class validation thresholds by maximum F1."""

    thresholds: list[float] = []
    for class_index in range(len(ACTION_NAMES)):
        best_threshold, best_f1 = 0.5, -1.0
        for step in range(5, 96, 5):
            threshold = step / 100
            truth = y_true[:, class_index]
            predicted = probabilities[:, class_index] >= threshold
            tp = int(((truth == 1) & predicted).sum())
            fp = int(((truth == 0) & predicted).sum())
            fn = int(((truth == 1) & ~predicted).sum())
            denominator = 2 * tp + fp + fn
            f1 = 2 * tp / denominator if denominator else 0.0
            if f1 > best_f1:
                best_threshold, best_f1 = threshold, f1
        thresholds.append(best_threshold)
    return thresholds


def _matrix(observations: Sequence[Observation], vectorizer: Any | None = None) -> tuple[Any, Any, Any]:
    try:
        import numpy as np
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.preprocessing import MultiLabelBinarizer
    except ImportError as exc:  # pragma: no cover - exercised in a minimal environment
        raise RuntimeError("training requires numpy and scikit-learn; install requirements.txt") from exc

    if vectorizer is None:
        vectorizer = DictVectorizer(sparse=True)
        features = vectorizer.fit_transform(item.features for item in observations)
    else:
        features = vectorizer.transform(item.features for item in observations)
    # Newer SciPy/DictVectorizer combinations may choose int64 CSR indices.
    # Several scikit-learn linear estimators still require int32 sparse indices,
    # even for matrices far below the 32-bit size limit.
    features = features.tocsr()
    if features.indices.dtype != np.int32:
        features.indices = features.indices.astype(np.int32)
    if features.indptr.dtype != np.int32:
        features.indptr = features.indptr.astype(np.int32)
    labeler = MultiLabelBinarizer(classes=list(ACTION_NAMES))
    labels = labeler.fit_transform(item.labels for item in observations).astype(np.int8)
    return features, labels, vectorizer


def train_baseline(
    labels_dir: str | Path,
    objects_path: str | Path,
    model_out: str | Path,
    fps: float = DEFAULT_FPS,
    object_frame_tolerance: int = 8,
    random_state: int = 7,
) -> dict[str, Any]:
    """Fit and save a multi-label logistic SGD late-fusion baseline."""

    try:
        import joblib
        import numpy as np
        from sklearn.linear_model import SGDClassifier
        from sklearn.metrics import average_precision_score, f1_score
        from sklearn.multiclass import OneVsRestClassifier
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("training requires packages from requirements.txt") from exc

    object_index = ObjectDetectionIndex.from_json(objects_path)
    train_rows = list(iter_dataset(labels_dir, object_index, "train", fps=fps, object_frame_tolerance=object_frame_tolerance))
    val_rows = list(iter_dataset(labels_dir, object_index, "val", fps=fps, object_frame_tolerance=object_frame_tolerance))
    if not train_rows or not val_rows:
        raise ValueError("both train and validation observations are required")

    x_train, y_train, vectorizer = _matrix(train_rows)
    x_val, y_val, _ = _matrix(val_rows, vectorizer)
    estimator = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=1e-4,
        l1_ratio=0.05,
        class_weight="balanced",
        max_iter=2000,
        tol=1e-4,
        random_state=random_state,
        average=True,
    )
    model = OneVsRestClassifier(estimator, n_jobs=-1)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_val)
    thresholds = _fit_thresholds(y_val, probabilities)
    predicted = probabilities >= np.asarray(thresholds)
    per_class_ap = {}
    for index, action in enumerate(ACTION_NAMES):
        positives = int(y_val[:, index].sum())
        per_class_ap[action] = (
            float(average_precision_score(y_val[:, index], probabilities[:, index]))
            if positives
            else None
        )
    valid_ap = [value for value in per_class_ap.values() if value is not None]
    metrics = {
        "train_observations": len(train_rows),
        "validation_observations": len(val_rows),
        "validation_macro_average_precision": sum(valid_ap) / len(valid_ap),
        "validation_micro_f1": float(f1_score(y_val, predicted, average="micro", zero_division=0)),
        "validation_macro_f1": float(f1_score(y_val, predicted, average="macro", zero_division=0)),
        "per_class_average_precision": per_class_ap,
    }
    artifact = {
        "format_version": 1,
        "model": model,
        "vectorizer": vectorizer,
        "thresholds": thresholds,
        "action_names": ACTION_NAMES,
        "object_classes": OBJECT_CLASSES,
        "fps": fps,
        "object_frame_tolerance": object_frame_tolerance,
        "validation_metrics": metrics,
    }
    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)
    metrics_path = model_out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _predict(observations: Sequence[Observation], model_path: str | Path) -> tuple[list[tuple[str, ...]], Any]:
    try:
        import joblib
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("prediction requires packages from requirements.txt") from exc
    artifact = joblib.load(model_path)
    action_names = tuple(artifact["action_names"])
    if action_names != ACTION_NAMES:
        raise ValueError("model action taxonomy does not match this baseline")
    x, _, _ = _matrix(observations, artifact["vectorizer"])
    probabilities = artifact["model"].predict_proba(x)
    positive = probabilities >= np.asarray(artifact["thresholds"])
    labels = [tuple(action_names[index] for index in row.nonzero()[0]) for row in positive]
    return labels, probabilities


def aggregate_statistics(
    observations: Sequence[Observation],
    assigned_labels: Sequence[Sequence[str]],
    fps: float = DEFAULT_FPS,
    sample_stride: int = KEYFRAME_STRIDE,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate time-weighted action, object, and social statistics."""

    if len(observations) != len(assigned_labels):
        raise ValueError("one assigned label sequence is required per observation")
    sample_seconds = sample_stride / fps
    observed_counts: Counter[tuple[str, str]] = Counter()
    action_counts: Counter[tuple[str, str, str]] = Counter()
    object_near_counts: Counter[tuple[str, str, str, str]] = Counter()
    social_counts: Counter[tuple[str, str, str, str]] = Counter()

    for observation, labels in zip(observations, assigned_labels):
        track_key = (observation.video, observation.track_id)
        observed_counts[track_key] += 1
        normalized_labels = tuple(label for label in labels if label in ACTION_GROUP)
        for action in normalized_labels:
            action_counts[(observation.video, observation.track_id, action)] += 1
        object_interaction = bool(OBJECT_ACTIONS.intersection(normalized_labels))
        for match in observation.objects:
            if match.distance_norm <= 0.10 or match.contact:
                relation = "interacting" if match.contact and object_interaction else "near"
                object_near_counts[(observation.video, observation.track_id, match.label, relation)] += 1
        for action in SOCIAL_ACTIONS.intersection(normalized_labels):
            partner = observation.social_partner or "unknown"
            social_counts[(observation.video, observation.track_id, partner, action)] += 1

    action_rows: list[dict[str, Any]] = []
    for (video, track_id, action), count in sorted(action_counts.items()):
        observed = observed_counts[(video, track_id)]
        action_rows.append(
            {
                "video": video,
                "chimp_id": track_id,
                "action": action,
                "category": ACTION_GROUP[action],
                "samples": count,
                "estimated_seconds": round(count * sample_seconds, 3),
                "percent_of_visible_time": round(100 * count / observed, 2),
                "visible_seconds": round(observed * sample_seconds, 3),
            }
        )

    object_rows = [
        {
            "video": video,
            "chimp_id": track_id,
            "object": object_label,
            "relation": relation,
            "samples": count,
            "estimated_seconds": round(count * sample_seconds, 3),
        }
        for (video, track_id, object_label, relation), count in sorted(object_near_counts.items())
    ]
    social_rows = [
        {
            "video": video,
            "chimp_id": track_id,
            "partner_chimp_id": partner,
            "action": action,
            "samples": count,
            "estimated_seconds": round(count * sample_seconds, 3),
        }
        for (video, track_id, partner, action), count in sorted(social_counts.items())
    ]
    return {"actions": action_rows, "objects": object_rows, "social": social_rows}


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_statistics(
    observations: Sequence[Observation],
    assigned_labels: Sequence[Sequence[str]],
    output_dir: str | Path,
    fps: float = DEFAULT_FPS,
    probabilities: Any | None = None,
    source: str = "ground_truth",
    sample_stride: int = KEYFRAME_STRIDE,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = aggregate_statistics(observations, assigned_labels, fps, sample_stride)
    observation_rows = []
    for index, (observation, labels) in enumerate(zip(observations, assigned_labels)):
        row = {
            "video": observation.video,
            "split": observation.split,
            "frame": observation.frame,
            "time_s": round(observation.time_s, 3),
            "chimp_id": observation.track_id,
            "x1": round(observation.bbox[0], 2),
            "y1": round(observation.bbox[1], 2),
            "x2": round(observation.bbox[2], 2),
            "y2": round(observation.bbox[3], 2),
            "actions": "|".join(labels),
            "categories": "|".join(sorted({ACTION_GROUP[label] for label in labels if label in ACTION_GROUP})),
            "near_objects": "|".join(match.label for match in observation.objects if match.distance_norm <= 0.10),
            "contact_objects": "|".join(match.label for match in observation.objects if match.contact),
            "social_partner": observation.social_partner or "",
        }
        if probabilities is not None:
            ranked = sorted(enumerate(probabilities[index]), key=lambda pair: pair[1], reverse=True)[:3]
            row["top_scores"] = "|".join(f"{ACTION_NAMES[i]}:{float(score):.4f}" for i, score in ranked)
        else:
            row["top_scores"] = ""
        observation_rows.append(row)

    _write_csv(
        output_dir / "observations.csv",
        observation_rows,
        (
            "video", "split", "frame", "time_s", "chimp_id", "x1", "y1", "x2", "y2",
            "actions", "categories", "near_objects", "contact_objects", "social_partner", "top_scores",
        ),
    )
    _write_csv(
        output_dir / "action_statistics.csv",
        tables["actions"],
        ("video", "chimp_id", "action", "category", "samples", "estimated_seconds", "percent_of_visible_time", "visible_seconds"),
    )
    _write_csv(
        output_dir / "object_interaction_statistics.csv",
        tables["objects"],
        ("video", "chimp_id", "object", "relation", "samples", "estimated_seconds"),
    )
    _write_csv(
        output_dir / "social_interaction_statistics.csv",
        tables["social"],
        ("video", "chimp_id", "partner_chimp_id", "action", "samples", "estimated_seconds"),
    )

    video_names = sorted({observation.video for observation in observations})
    chimp_tracks = {(observation.video, observation.track_id) for observation in observations}
    summary = {
        "source": source,
        "videos": len(video_names),
        "video_names": video_names,
        "chimp_tracks": len(chimp_tracks),
        "observations": len(observations),
        "sample_seconds": sample_stride / fps,
        "action_rows": len(tables["actions"]),
        "object_interaction_rows": len(tables["objects"]),
        "social_interaction_rows": len(tables["social"]),
        "notes": [
            "ChimpACT behaviours are multi-label, so action percentages can sum above 100%.",
            "Seconds are estimates from annotated keyframes, not continuous-frame measurements.",
            "Social partners are inferred as the nearest visible chimp by spatial proximity.",
            "Object interaction requires both predicted/annotated object-interaction behaviour and pose/box contact.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_stats(
    labels_dir: str | Path,
    objects_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    split: str = "all",
    videos: set[str] | None = None,
    fps: float = DEFAULT_FPS,
    object_frame_tolerance: int = 8,
) -> dict[str, Any]:
    object_index = ObjectDetectionIndex.from_json(objects_path)
    observations = list(
        iter_dataset(
            labels_dir,
            object_index,
            split=split,
            videos=videos,
            fps=fps,
            object_frame_tolerance=object_frame_tolerance,
        )
    )
    if not observations:
        raise ValueError("no observations matched the selected labels/split/videos")
    if model_path:
        labels, probabilities = _predict(observations, model_path)
        source = f"model:{Path(model_path).name}"
    else:
        labels = [observation.labels for observation in observations]
        probabilities = None
        source = "ground_truth"
    summary = write_statistics(observations, labels, output_dir, fps, probabilities, source)
    selected_videos = sorted({observation.video for observation in observations})
    missing_objects = [video for video in selected_videos if not object_index.has_video(video)]
    summary["object_detection_videos"] = len(selected_videos) - len(missing_objects)
    summary["videos_without_object_detection_log"] = missing_objects
    if missing_objects:
        summary["notes"].append(
            "Videos without an object-detection log have missing object features; they are not confirmed object absences."
        )
    (Path(output_dir) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_videos(values: Iterable[str] | None) -> set[str] | None:
    if not values:
        return None
    videos: set[str] = set()
    for value in values:
        videos.update(item.strip() for item in value.split(",") if item.strip())
    return videos or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train the pose + object multi-label baseline")
    train.add_argument("--labels-dir", required=True)
    train.add_argument("--objects", required=True)
    train.add_argument("--model-out", required=True)
    train.add_argument("--fps", type=float, default=DEFAULT_FPS)
    train.add_argument("--object-frame-tolerance", type=int, default=8)
    train.add_argument("--random-state", type=int, default=7)

    stats = subparsers.add_parser("stats", help="write per-chimp action and interaction statistics")
    stats.add_argument("--labels-dir", required=True)
    stats.add_argument("--objects", required=True)
    stats.add_argument("--output-dir", required=True)
    stats.add_argument("--model", help="joblib model; omit for ground-truth/oracle statistics")
    stats.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    stats.add_argument("--video", action="append", help="video stem/name; may be repeated or comma-separated")
    stats.add_argument("--fps", type=float, default=DEFAULT_FPS)
    stats.add_argument("--object-frame-tolerance", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        result = train_baseline(
            args.labels_dir,
            args.objects,
            args.model_out,
            fps=args.fps,
            object_frame_tolerance=args.object_frame_tolerance,
            random_state=args.random_state,
        )
    else:
        result = run_stats(
            args.labels_dir,
            args.objects,
            args.output_dir,
            model_path=args.model,
            split=args.split,
            videos=_parse_videos(args.video),
            fps=args.fps,
            object_frame_tolerance=args.object_frame_tolerance,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
