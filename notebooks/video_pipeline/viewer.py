"""Notebook video comparison without inference. See docs/VIDEO_VIEWER.md.

Frames are ORIGINAL zero-based source indices; boxes are original pixel xyxy.
Imports define functions/classes only. Optional widgets/video imports are lazy.
Dataset adapters probe ONLY the explicitly supplied videos, never model weights.
"""
from __future__ import annotations

import asyncio
import bisect
import colorsys
import copy
import csv
import hashlib
import html
import json
import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

__all__ = ["dataset_from_manifest", "dataset_from_chimpact",
           "prediction_source_from_records", "load_detector_cache",
           "load_track_csv", "compare_video"]


@dataclass(frozen=True)
class Box:
    xyxy: tuple
    class_id: object = None
    class_name: str | None = None
    score: float | None = None
    identity: str | None = None
    actions: tuple = ()
    action_scores: tuple = ()


@dataclass
class Source:
    name: str
    kind: str
    frames: dict
    coverage_known: bool = True
    metadata: dict = field(default_factory=dict)
    class_names: dict = field(default_factory=dict)
    image_sizes: dict = field(default_factory=dict)

    def coverage(self, video_id):
        return sorted(f for v, f in self.frames if v == video_id)

    def at(self, video_id, frame):
        key = (video_id, frame)
        if key in self.frames:
            boxes = self.frames[key]
            return boxes, ("available" if boxes else
                           "explicitly annotated empty" if self.kind == "ground_truth"
                           else "no boxes in submitted annotation" if self.kind == "annotation"
                           else "processed; no outputs")
        return None, ("ground truth unavailable" if self.kind == "ground_truth" else
                      "annotation unavailable" if self.kind == "annotation" else
                      "not processed" if self.coverage_known else
                      "coverage unknown; no exported rows")


@dataclass
class VideoDataset:
    videos: dict
    ground_truth: Source
    info: dict
    selection: dict
    splits: dict = field(default_factory=dict)
    class_names: dict = field(default_factory=dict)
    action_names: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def contains(self, video_id, frame):
        return (video_id in self.videos and 0 <= frame < self.info[video_id]["count"]
                and (self.selection[video_id] is None or frame in self.selection[video_id]))


def _records(value):
    if value is None:
        return []
    if hasattr(value, "to_dict"):
        return value.to_dict("records")
    return [dict(r) for r in value]


def _value(value, default=None):
    return default if value is None or isinstance(value, float) and math.isnan(value) else value


def _list(value):
    value = _value(value, [])
    if isinstance(value, str):
        return json.loads(value)  # CSV manifests serialize their array columns as JSON.
    return list(value)


def _integer(value, label="frame"):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) != int(value) or int(value) < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}.")
    return int(value)


def _key(row):
    return str(row["video_id"]), _integer(row.get("frame", row.get("centre_frame")))


def _coverage(value):
    if isinstance(value, Source):
        return set(value.frames)
    if isinstance(value, dict):
        return {(str(v), _integer(f)) for v, frames in value.items() for f in frames}
    return {_key(r) for r in _records(value)}


def _vocabulary(value):
    return dict(value) if isinstance(value, dict) else dict(enumerate(value or []))


def _path(value, root):
    path = Path(value).expanduser()
    if not path.is_absolute():
        if root is None:
            raise ValueError(f"Relative path {path}: supply project_root explicitly.")
        path = Path(root) / path
    return path.resolve()


def _dimension(value):
    # ChimpACT has a known singleton-list width/height typo.
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    result = _integer(value, "image dimension")
    if result == 0:
        raise ValueError("Image dimensions must be positive.")
    return result


def _probe(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": float(cap.get(cv2.CAP_PROP_FPS))}
        if min(info["width"], info["height"], info["count"]) <= 0 or not math.isfinite(info["fps"]) or info["fps"] <= 0:
            raise ValueError(f"Video has invalid dimensions/count/FPS: {path}")
        return info
    finally:
        cap.release()


def _score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Confidence/action scores must be finite in [0, 1], got {value}.")
    return value


def _xyxy(value, size=None):
    coords = tuple(map(float, value))
    if len(coords) != 4 or not all(map(math.isfinite, coords)) or coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError(f"Expected finite positive-area pixel xyxy box, got {value}.")
    if min(coords) < -1e-3 or size and (max(coords[0], coords[2]) > size[0] + 1e-3 or max(coords[1], coords[3]) > size[1] + 1e-3):
        raise ValueError(f"Box {coords} exceeds original-image bounds {size}. Supply explicit coordinate conversion metadata.")
    return coords


def _objects(row, *, kind, class_names=None, action_names=None, class_map=None,
             coordinate_space="original", coordinate_metadata=None):
    """Normalize a frame record; deliberately never read gt_* for predictions."""
    classes, actions = _vocabulary(class_names), _vocabulary(action_names)
    prefix = "gt_" if kind == "ground_truth" else ""
    boxes_key = "gt_boxes" if prefix else "track_boxes" if kind == "tracker" and "track_boxes" in row else "pred_boxes" if "pred_boxes" in row else "boxes"
    if boxes_key not in row:
        raise ValueError(f"Frame {_key(row)} needs {boxes_key}; use [] for a processed empty frame.")
    coords = _list(row[boxes_key])
    n = len(coords)

    def aligned(keys, default=None):
        key = next((k for k in keys if k in row and _value(row[k]) is not None), None)
        result = _list(row[key]) if key else [default] * n
        if len(result) != n:
            raise ValueError(f"{_key(row)}: {key or keys[0]} length {len(result)} does not match {n} boxes.")
        return result

    ids = aligned(["gt_track_ids", "gt_chimp_ids", "gt_ids"] if prefix else ["track_ids"])
    if kind == "detector" and any(i is not None for i in ids):
        raise ValueError("Persistent track_ids require kind='tracker'; detectors have no automatic identities.")
    scores = aligned(["gt_scores"] if prefix else ["track_scores", "scores"] if kind == "tracker" else ["scores"])
    class_ids = aligned([prefix + "class_ids"])
    names = aligned([prefix + "class_names"])
    behaviours = aligned([prefix + "actions"], ())
    behaviour_scores = aligned([prefix + "action_scores"], ())
    transform = dict(coordinate_metadata or {})
    original = transform.get("original_size")
    if original is None and _value(row.get("width")) is not None and _value(row.get("height")) is not None:
        original = (_dimension(row["width"]), _dimension(row["height"]))
    if original is not None:
        original = tuple(_dimension(v) for v in original)
        if len(original) != 2:
            raise ValueError("original_size must be [width, height].")
    if coordinate_space not in {"original", "normalized", "resized"}:
        raise ValueError("coordinate_space must be original, normalized, or resized.")
    if coordinate_space != "original" and original is None:
        raise ValueError("Coordinate conversion requires explicit original_size.")
    if coordinate_space == "resized" and "input_size" not in transform and "scale" not in transform:
        raise ValueError("Resized coordinates need input_size or explicit scale and offset.")
    result = []
    for i, box in enumerate(coords):
        box = list(map(float, box))
        if len(box) != 4:
            raise ValueError("Each box must have four xyxy coordinates.")
        if coordinate_space == "normalized":
            if not all(0 <= v <= 1 for v in box):
                raise ValueError("Normalized xyxy coordinates must lie in [0, 1].")
            box = [v * original[j % 2] for j, v in enumerate(box)]
        elif coordinate_space == "resized":
            if "offset" in transform and "scale" not in transform:
                raise ValueError("Letterboxed coordinates require explicit scale as well as offset.")
            scale = transform.get("scale")
            if scale is None:
                scale = [transform["input_size"][j] / original[j] for j in range(2)]
            offset = transform.get("offset", (0, 0))
            if len(scale) != 2 or len(offset) != 2 or not all(math.isfinite(float(s)) and s > 0 for s in scale):
                raise ValueError("scale must contain two finite positive values; offset needs two values.")
            box = [(v - offset[j % 2]) / scale[j % 2] for j, v in enumerate(box)]
        cid, name = class_ids[i], names[i]
        if cid is not None and class_map is not None:
            if cid not in class_map:
                raise ValueError(f"Class {cid!r} absent from explicit class_map.")
            cid = class_map[cid]
        if cid is None and name is None and len(classes) == 1:
            cid = next(iter(classes))
        if cid is not None and classes:
            if cid not in classes:
                raise ValueError(f"Unknown class ID {cid!r}; supply the actual vocabulary/class_map.")
            if name is not None and name != classes[cid]:
                raise ValueError("class_ids and class_names disagree.")
            name = classes[cid]
        if name is not None and classes and name not in classes.values():
            raise ValueError(f"Unknown class name {name!r}.")
        raw_actions = behaviours[i]
        if isinstance(raw_actions, (str, int)):
            raw_actions = [raw_actions]
        names_actions = []
        for action in _list(raw_actions):
            if isinstance(action, str) and (not actions or action in actions.values()):
                names_actions.append(action)
            elif action in actions:
                names_actions.append(actions[action])
            else:
                raise ValueError(f"Unknown action {action!r}; supply action_names.")
        action_scores = tuple(_score(s) for s in _list(behaviour_scores[i]))
        if action_scores and len(action_scores) != len(names_actions):
            raise ValueError("Each action needs one aligned action score.")
        result.append(Box(_xyxy(box, original), cid, name,
                          None if scores[i] is None else _score(scores[i]),
                          None if ids[i] is None else str(ids[i]), tuple(names_actions), action_scores))
    identities = [b.identity for b in result if b.identity is not None]
    if len(identities) != len(set(identities)):
        raise ValueError(f"{_key(row)}: duplicate identity within one source frame.")
    return tuple(result)


def prediction_source_from_records(records, *, name="Predictions", kind="detector",
                                   class_names=None, action_names=None, class_map=None,
                                   coordinate_space="original", coordinate_metadata=None,
                                   processed_frames=None, frame_manifest=None, metadata=None,
                                   coverage_known=True):
    """Accept frame dictionaries/DataFrames, including pred_* and track_* conventions.

    Each record is a processed frame, including boxes=[]; absent frames are not
    processed unless coverage_known=False. processed_frames supplies known empty
    frames too. frame_manifest explicitly restricts caches to a notebook subset.
    No gt_* field is used. Actions must be genuine model outputs.
    """
    if kind not in {"detector", "tracker"}:
        raise ValueError("kind must be detector or tracker.")
    selected = None if frame_manifest is None else _coverage(frame_manifest)
    frames, sizes = {}, {}
    for row in _records(records):
        key = _key(row)
        if selected is not None and key not in selected:
            continue
        if key in frames:
            raise ValueError(f"Duplicate prediction frame {key}; group per-object records first.")
        frames[key] = _objects(row, kind=kind, class_names=class_names,
                               action_names=action_names, class_map=class_map,
                               coordinate_space=coordinate_space, coordinate_metadata=coordinate_metadata)
        size = (coordinate_metadata or {}).get("original_size")
        if size is None and _value(row.get("width")) is not None and _value(row.get("height")) is not None:
            size = (row["width"], row["height"])
        if size is not None:
            sizes[key] = tuple(_dimension(v) for v in size)
    if processed_frames is not None:
        covered = _coverage(processed_frames)
        if selected is not None:
            covered &= selected
        if not set(frames) <= covered:
            raise ValueError("Prediction rows lie outside the supplied processed-frame coverage.")
        frames = {key: frames.get(key, ()) for key in covered}
        coverage_known = True
    details = copy.deepcopy(metadata or {})
    details["coordinate_conversion"] = {"space": coordinate_space, "metadata": coordinate_metadata}
    details["label_mapping"] = {"class_names": _vocabulary(class_names),
                                "action_names": _vocabulary(action_names), "class_map": class_map}
    return Source(str(name), kind, frames, coverage_known, details, _vocabulary(class_names), sizes)


def load_detector_cache(path, *, name=None, **kwargs):
    """Read existing {metadata, records} JSON, preserving provenance, never inference."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload["records"] if isinstance(payload, dict) else payload
    metadata = {**(payload.get("metadata", {}) if isinstance(payload, dict) else {}),
                "prediction_file": str(path.resolve()), **kwargs.pop("metadata", {})}
    return prediction_source_from_records(records, name=name or path.stem,
                                          kind="detector", metadata=metadata, **kwargs)


def load_track_csv(path, *, name=None, processed_frames=None, **kwargs):
    """Read prediction-only exports. CSV rows alone cannot establish empty coverage.

    processed_frames may be a frame manifest, {video: frames}, or matching detector
    Source. Association settings belong in metadata; score filtering is display only.
    matched_ground_truth_* columns from older exports are deliberately ignored.
    """
    path = Path(path)
    grouped = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = _key(row)
            out = grouped.setdefault(key, {"video_id": key[0], "frame": key[1],
                                          "track_boxes": [], "track_ids": [], "track_scores": []})
            out["track_boxes"].append([float(row[c]) for c in ("x1", "y1", "x2", "y2")])
            out["track_ids"].append(row["track_id"])
            score = row.get("score", row.get("detector_confidence"))
            out["track_scores"].append(None if score in (None, "") else float(score))
    metadata = {"prediction_file": str(path.resolve()), **kwargs.pop("metadata", {})}
    return prediction_source_from_records(grouped.values(), name=name or path.stem, kind="tracker",
                                         processed_frames=processed_frames, coverage_known=processed_frames is not None,
                                         metadata=metadata, **kwargs)


def dataset_from_manifest(frame_manifest, *, project_root=None, videos=None,
                          per_object_annotations=None, class_names=None, action_names=None,
                          annotation_coverage=None, allowed_video_ids=None):
    """Use only supplied frames/labels, resolving relative paths against explicit root.

    Frame rows use frame/centre_frame, video_id, video_path, gt_boxes (pixel xyxy),
    optional gt_class_ids/gt_track_ids/gt_actions. gt_boxes=[] verifies empty GT.
    Omitted gt_boxes means annotation unavailable. JSON array strings are accepted.
    Per-object rows use bbox_xyxy, track_id/chimp_id, actions or canonical action_ids.
    Additional object rows cannot expand the frame/video selection.
    """
    classes, actions = _vocabulary(class_names), _vocabulary(action_names)
    rows = _records(frame_manifest)
    allowed = None if allowed_video_ids is None else set(map(str, allowed_video_ids))
    rows = [r for r in rows if allowed is None or str(r["video_id"]) in allowed]
    paths, selection, splits = {}, {}, {}
    video_map = {str(k): v for k, v in (videos or {}).items()}
    for row in rows:
        video, frame = _key(row)
        path = _path(row.get("video_path", video_map.get(video)), project_root)
        if video in paths and paths[video] != path:
            raise ValueError(f"Conflicting video paths for {video}.")
        paths[video] = path
        selection.setdefault(video, set()).add(frame)
        split = _value(row.get("split"), "unassigned")
        if video in splits and splits[video] != split:
            raise ValueError(f"Conflicting splits for {video}.")
        splits[video] = split
    # An explicit video mapping with no frame rows permits raw/unlabelled viewing.
    if not rows:
        paths = {v: _path(p, project_root) for v, p in video_map.items() if allowed is None or v in allowed}
        selection = {v: None for v in paths}
    if not paths:
        raise ValueError("Dataset selection is empty.")
    info = {v: _probe(p) for v, p in paths.items()}
    gt, seen = {}, set()
    for row in rows:
        key = _key(row)
        if key in seen:
            raise ValueError(f"Duplicate frame row {key}. Use per_object_annotations for object rows.")
        seen.add(key)
        meta = info[key[0]]
        if key[1] >= meta["count"]:
            raise ValueError(f"{key}: frame exceeds video length.")
        for dimension in ("width", "height"):
            if _value(row.get(dimension)) is not None and _dimension(row[dimension]) != meta[dimension]:
                raise ValueError(f"{key}: annotation/video {dimension} disagree.")
        if "gt_boxes" in row and _value(row["gt_boxes"]) is not None:
            gt[key] = _objects({**row, "width": meta["width"], "height": meta["height"]},
                               kind="ground_truth", class_names=classes, action_names=actions)
    extra = {}
    for row in _records(per_object_annotations):
        key = _key(row)
        if key not in seen:
            continue
        identity = _value(row.get("track_id", row.get("chimp_id")))
        names = _value(row.get("actions"))
        if names is None:
            names = _list(row.get("action_ids"))
        meta = info[key[0]]
        normalized = _objects({"video_id": key[0], "frame": key[1], "gt_boxes": [_list(row["bbox_xyxy"])],
                               "gt_track_ids": [identity], "gt_actions": [_list(names)],
                               "gt_class_ids": [_value(row.get("class_id"))],
                               "width": meta["width"], "height": meta["height"]},
                              kind="ground_truth", class_names=classes, action_names=actions)
        extra.setdefault(key, []).extend(normalized)
    for key, objects in extra.items():
        if key not in gt:
            gt[key] = tuple(objects)
            continue
        merged = list(gt[key])
        for box in objects:
            matches = [i for i, old in enumerate(merged) if
                       (old.identity is not None and old.identity == box.identity) or
                       all(abs(a - b) <= 1e-3 for a, b in zip(old.xyxy, box.xyxy))]
            if len(matches) != 1:
                raise ValueError(f"{key}: per-object labels need a unique matching identity or box.")
            index = matches[0]
            old = merged[index]
            if not all(abs(a - b) <= 1 for a, b in zip(old.xyxy, box.xyxy)):
                raise ValueError(f"{key}: per-object and frame boxes disagree.")
            merged[index] = replace(old, identity=old.identity or box.identity, actions=old.actions or box.actions)
        gt[key] = tuple(merged)
    if annotation_coverage is not None:
        coverage = _coverage(annotation_coverage)
        if not set(gt) <= coverage:
            raise ValueError("Ground-truth boxes lie outside annotation_coverage.")
        for key in coverage:
            if key not in seen:
                raise ValueError("annotation_coverage cannot expand the supplied frame selection.")
            gt.setdefault(key, ())
    source = Source("Ground truth", "ground_truth", gt, class_names=classes)
    return VideoDataset(paths, source, info,
                        {v: None if frames is None else frozenset(frames) for v, frames in selection.items()},
                        splits, classes, actions)


def dataset_from_chimpact(dataset_root, *, video_ids=None, split=None, annotation_stride=10):
    """Explicit ChimpACT adapter; preserves UUID tracks, multi-actions and verified empties.

    Only images with objects or box_cnt=0 establish annotation coverage. Missing
    annotation rows with nonzero/unknown box_cnt are unavailable, never empty.
    Ground-truth identities are annotation tracks, not verified animal names.
    """
    from .chimpact import parse_chimpact_action_list, chimpact_behavior_index_to_action_id
    root = Path(dataset_root).expanduser().resolve()
    stride = _integer(annotation_stride, "annotation_stride")
    if not stride:
        raise ValueError("annotation_stride must be positive.")
    action_map = parse_chimpact_action_list(root / "action_list.txt")
    assignments = {}
    for s in ("train", "val", "test"):
        path = root / "splits" / f"{s}.csv"
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name = Path(line.split(",")[0].strip().strip('"').replace("\\", "/")).stem
                if name and name.lower() != "video_id":
                    if name in assignments and assignments[name] != s:
                        raise ValueError(f"Video {name} occurs in multiple splits.")
                    assignments[name] = s
    paths = {p.stem: p for p in sorted((root / "videos_full").iterdir())
             if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}}
    requested = set(paths) if video_ids is None else set(map(str, video_ids))
    if requested - paths.keys():
        raise ValueError(f"Missing ChimpACT videos: {sorted(requested - paths.keys())[:5]}")
    rows, issues = [], []
    for video in sorted(requested):
        if split is not None and assignments.get(video) != split:
            continue
        path = paths[video]
        label = root / "labels" / f"{video}.json"
        if not label.exists():
            # Keep raw viewing without manufacturing annotation coverage.
            rows.append({"video_id": video, "video_path": path, "frame": 0, "split": assignments.get(video, "unassigned")})
            continue
        payload = json.loads(label.read_text(encoding="utf-8-sig"))
        image_ids = {image["id"] for image in payload["images"]}
        if len(image_ids) != len(payload["images"]) or any(ann["image_id"] not in image_ids for ann in payload["annotations"]):
            raise ValueError(f"{video}: duplicate image IDs or annotations referencing unknown images.")
        grouped = {}
        for ann in payload["annotations"]:
            grouped.setdefault(ann["image_id"], []).append(ann)
        for image in payload["images"]:
            width, height = _dimension(image["width"]), _dimension(image["height"])
            if isinstance(image["width"], list) or isinstance(image["height"], list):
                issues.append(f"{video}: singleton image dimension normalized and checked against video.")
            frame = int(Path(image["file_name"].replace("\\", "/")).stem) * stride
            row = {"video_id": video, "video_path": path, "frame": frame, "width": width, "height": height,
                   "split": assignments.get(video, "unassigned")}
            anns = grouped.get(image["id"], [])
            if anns or image.get("box_cnt") == 0:
                boxes, identities, behaviours = [], [], []
                for ann in anns:
                    x, y, w, h = map(float, ann["bbox"])
                    if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
                        raise ValueError(f"{video} f{frame}: invalid COCO xywh box.")
                    boxes.append(_xyxy((max(0, x), max(0, y), min(width, x + w), min(height, y + h)), (width, height)))
                    identities.append(str(ann.get("bbox_id_ori") or ann["bbox_id"]))
                    behaviours.append([chimpact_behavior_index_to_action_id(i, action_map) for i in ann.get("behaviors", [])])
                row.update(gt_boxes=boxes, gt_track_ids=identities, gt_actions=behaviours)
            rows.append(row)
    dataset = dataset_from_manifest(rows, class_names={0: "chimpanzee"},
                                    action_names={i: a["name"] for i, a in action_map.items()})
    dataset.selection = {v: None for v in dataset.videos}  # Original videos remain fully inspectable.
    dataset.metadata = {"adapter": "ChimpACT", "annotation_stride": stride, "notes": sorted(set(issues))}
    return dataset


def compare_video(*, dataset, sources=None, video_id=None, left="ground_truth", right=None,
                  confidence=.50, output_dir=None, **options):
    """Create (never display) a viewer. Call display(viewer.ui), then viewer.close().

    Panel names are raw, ground_truth, or a key in sources. All viewing controls
    also have Python access through configure/seek/step/play/pause/inspect_box,
    diagnostics/jump_error/available_frames/watch_original/screenshot/export_clip.
    """
    return VideoComparisonViewer(dataset, sources or {}, video_id=video_id, left=left,
                                 right=right or next(iter(sources or {}), "raw"),
                                 confidence=confidence, output_dir=output_dir, **options)


class VideoComparisonViewer:
    """One instance owns one decoder, its widgets, colours and cancellable tasks."""

    def __init__(self, dataset, sources, *, video_id, left, right, confidence, output_dir,
                 single_panel=False, display_width=640, hold_max=0, iou=.5, **options):
        import cv2
        import numpy as np
        import ipywidgets as W
        self.cv2, self.np, self.W = cv2, np, W
        self.dataset = copy.deepcopy(dataset)
        self.sources = {"ground_truth": self.dataset.ground_truth, **copy.deepcopy(sources)}
        if {"raw", "ground_truth"} & sources.keys():
            raise ValueError("Source names raw and ground_truth are reserved.")
        self.output_dir = None if output_dir is None else Path(output_dir).expanduser().resolve()
        self._cap = self._image = None
        self._play_task = self._job_task = None
        self._cancel = threading.Event()
        self._closed, self._busy = False, True
        self._colours, self._visible, self._diagnostics_cache = {}, [], {}
        self._validate_sources()
        self.video_id = None
        self._coverage = {(s, v): source.coverage(v) for s, source in self.sources.items() for v in dataset.videos}
        wrap = lambda children: W.HBox(children, layout=W.Layout(flex_flow="row wrap", align_items="center"))
        dropdown = lambda label, choices, value=None, width="220px": W.Dropdown(
            description=label, options=choices, value=value, style={"description_width": "65px"}, layout=W.Layout(width=width))
        source_options = [("Raw", "raw"), ("Ground truth", "ground_truth"), *[(k, k) for k in sources]]
        if left not in dict((v, k) for k, v in source_options) or right not in dict((v, k) for k, v in source_options):
            raise ValueError("Choose raw, ground_truth, or an explicitly loaded source name.")
        self.controls = {}
        c = self.controls
        c["search"] = W.Text(description="Search", continuous_update=False, placeholder="Video name; Enter",
                             layout=W.Layout(flex="1 1 220px", width="auto"))
        c["split"] = dropdown("Split", ["all", *sorted(set(dataset.splits.values()))], "all", "180px")
        c["video"] = dropdown("Video", [], width="100%")
        c["left"], c["right"] = dropdown("Left", source_options, left), dropdown("Right", source_options, right)
        c["single_panel"] = W.Checkbox(value=single_panel, description="Single panel", indent=False, layout=W.Layout(width="140px"))
        c["frame"] = W.SelectionSlider(description="Frame", options=[0], value=0, continuous_update=False, layout=W.Layout(width="100%"))
        c["confidence"] = W.FloatSlider(description="Detector ≥", min=0, max=1, step=.01, value=confidence,
                                        continuous_update=False, readout_format=".2f", layout=W.Layout(width="280px"))
        c["tracker_score"] = W.FloatSlider(description="Track display ≥", min=0, max=1, step=.01, value=0,
                                            continuous_update=False, style={"description_width": "105px"})
        c["iou"] = W.FloatSlider(description="Match IoU", min=.01, max=1, step=.01, value=iou, continuous_update=False)
        c["diagnostic_source"] = dropdown("Compare", list(sources), right if right in sources else next(iter(sources), None))
        c["diagnostic_overlay"] = W.Checkbox(value=False, description="TP green · FP magenta · missed GT red", indent=False)
        c["classes"] = W.SelectMultiple(description="Classes", options=[], rows=3, layout=W.Layout(width="48%"))
        c["ids"] = W.SelectMultiple(description="IDs", options=[], rows=3, layout=W.Layout(width="48%"))
        c["actions"] = W.SelectMultiple(description="Actions", options=[], rows=3, layout=W.Layout(width="48%"))
        c["text"] = dropdown("Text", ["Concise", "Full", "None"], "Concise")
        c["show_actions"] = W.Checkbox(value=False, description="Show actions", indent=False)
        c["show_ids"] = W.Checkbox(value=True, description="Show track IDs", indent=False)
        c["show_scores"] = W.Checkbox(value=True, description="Show scores", indent=False)
        c["colour_by"] = dropdown("Colour", ["Identity / source", "Class / source"], "Identity / source")
        c["line"] = W.IntSlider(description="Line", min=1, max=5, value=2, continuous_update=False, layout=W.Layout(width="210px"))
        sizes = sorted({400, 640, 900, 1120, display_width})
        c["display_width"] = dropdown("Width", sizes, display_width, "180px")
        c["display_height"] = W.BoundedIntText(description="Max height", min=100, max=1000, value=300, layout=W.Layout(width="180px"))
        c["hold_max"] = W.BoundedIntText(description="Hold ≤ frames", min=0, max=100, value=hold_max,
                                         style={"description_width": "100px"}, layout=W.Layout(width="220px"))
        c["speed"] = dropdown("Speed", [.25, .5, 1., 2.], 1., "170px")
        c["play_step"] = dropdown("Step", [1, 5, 10], 1, "160px")
        c["navigation"] = dropdown("Frames", ["Shared", "Either"], "Shared", "190px")
        c["crop"] = dropdown("Inspect", [("Choose a visible box", None)], width="100%")
        c["crop_margin"] = W.FloatSlider(description="Context", min=0, max=1, step=.05, value=.2, continuous_update=False)
        c["box_colour"] = W.ColorPicker(description="Box colour", value="#66ddff", concise=True)
        c["start"] = W.BoundedIntText(description="From frame", min=0, max=10**9, value=0, layout=W.Layout(width="210px"))
        c["end"] = W.BoundedIntText(description="To (excl.)", min=1, max=10**9, value=1, layout=W.Layout(width="210px"))
        c["include_unselected_frames"] = W.Checkbox(description="Allow raw frames outside the supplied selection in exports", indent=False)
        self.image = W.Image(format="jpeg", layout=W.Layout(width="100%", max_width=f"{display_width}px", height="auto"))
        self.crop_image = W.Image(format="jpeg", layout=W.Layout(max_width="320px"))
        self.status, self.message, self.counts = W.HTML(), W.HTML(), W.HTML()
        self.table = W.HTML(layout=W.Layout(max_height="180px", overflow="auto"))
        self.metadata = W.HTML(layout=W.Layout(max_height="200px", overflow="auto"))
        self.media = W.Output()
        self.play_button = self._button("▶", self.play, "Play/pause; sparse steps retain original source time.")
        filters = W.Accordion(children=[W.VBox([
            wrap([c["split"], self._button("Reset filters", self.reset_filters)]),
            wrap([c["classes"], c["ids"]]), wrap([c["actions"], c["text"], c["colour_by"]]),
            wrap([c["show_actions"], c["show_ids"], c["show_scores"]]),
            wrap([c["line"], c["display_width"], c["display_height"]]),
            wrap([c["speed"], c["play_step"], c["hold_max"]]),
            W.HTML("Hold 0 = exact. Nonzero hold is bounded and approximate; held overlays never produce error counts.")])],
            selected_index=None, titles=("Filters & appearance",))
        advanced = W.Accordion(children=[
            W.VBox([c["diagnostic_source"], wrap([c["iou"], c["navigation"]]), c["diagnostic_overlay"],
                    c["tracker_score"], W.HTML("Counts use all GT and detector-thresholded predictions; class/ID/action and tracker score filters affect display only. Tracker association is never recomputed.")]),
            W.VBox([self.table, c["crop"], wrap([c["crop_margin"], c["box_colour"]]), self.crop_image]),
            self.metadata,
            W.VBox([wrap([self._button("Watch original", self.watch_original),
                           self._button("Save PNG", self.screenshot)]),
                    wrap([c["start"], c["end"], self._button("Render MP4", self._start_export),
                          self._button("Cancel", self.cancel)]), c["include_unselected_frames"],
                    W.HTML("MP4: every source frame at source FPS, no audio; at most 60s. Exports use a frozen copy of these settings.")])],
            selected_index=None, titles=("Diagnostics & matching", "Boxes & crop inspector", "Source metadata", "Playback & export"))
        self.ui = W.VBox([
            wrap([c["search"], self._button("Random", self._random)]), c["video"],
            wrap([c["left"], c["right"], c["single_panel"]]), filters, self.image, c["frame"],
            wrap([self.play_button, self._button("−1", lambda: self.step(-1), "Previous permitted source frame"),
                  self._button("+1", lambda: self.step(1), "Next permitted source frame"),
                  self._button("← Available", lambda: self.step(-1, available=True)),
                  self._button("Available →", lambda: self.step(1, available=True)), c["confidence"]]),
            self.status, self.counts,
            wrap([self._button("← FP", lambda: self.jump_error("FP", -1)), self._button("FP →", lambda: self.jump_error("FP")),
                  self._button("← FN", lambda: self.jump_error("FN", -1)), self._button("FN →", lambda: self.jump_error("FN"))]),
            advanced, self.message, self.media], layout=W.Layout(width="100%", max_width="960px"))
        for name, widget in c.items():
            if name in {"start", "end", "include_unselected_frames"}:
                continue
            callback = (self._filter_videos if name in {"search", "split"} else self._load if name == "video" else
                        self._crop_changed if name in {"crop", "crop_margin"} else self._colour_changed if name == "box_colour" else
                        self._text_changed if name == "text" else self.refresh)
            widget.observe(lambda change, fn=callback: self._safe(fn) if not self._busy else None, names="value")
        self._busy = False
        self._filter_videos(video_id)
        self.configure(**options)

    def _validate_sources(self):
        for name, source in self.sources.items():
            if not isinstance(source, Source):
                raise TypeError(f"{name}: use prediction_source_from_records/load_detector_cache/load_track_csv.")
            for (video, frame), boxes in source.frames.items():
                if video not in self.dataset.videos:
                    raise ValueError(f"{name}: unknown video {video}. Pass frame_manifest to the source adapter to restrict it explicitly.")
                if not self.dataset.contains(video, frame):
                    raise ValueError(f"{name}: frame {(video, frame)} is outside the supplied dataset selection.")
                info = self.dataset.info[video]
                if (video, frame) in source.image_sizes and source.image_sizes[video, frame] != (info["width"], info["height"]):
                    raise ValueError(f"{name}: declared original dimensions disagree with video {video}. Supply explicit coordinate conversion metadata.")
                for box in boxes:
                    _xyxy(box.xyxy, (info["width"], info["height"]))
                    if self.dataset.class_names and box.class_id is not None and box.class_id not in self.dataset.class_names:
                        raise ValueError(f"{name}: class ID {box.class_id!r} needs an explicit mapping to the dataset vocabulary.")
                    if self.dataset.class_names and box.class_name and box.class_name not in self.dataset.class_names.values():
                        raise ValueError(f"{name}: class {box.class_name!r} is not in the dataset vocabulary.")

    def _safe(self, fn):
        try:
            return fn()
        except Exception as exc:
            self.pause()
            self.message.value = "<b>Action needed:</b> " + html.escape(str(exc))

    def _button(self, text, fn, tooltip=""):
        button = self.W.Button(description=text, tooltip=tooltip, layout=self.W.Layout(width="auto", min_width="36px"))
        button.on_click(lambda b: self._safe(fn))
        return button

    def _filter_videos(self, requested=None):
        c = self.controls
        names = [v for v in self.dataset.videos if c["search"].value.lower().strip() in v.lower()
                 and (c["split"].value == "all" or self.dataset.splits.get(v, "unassigned") == c["split"].value)]
        options = [(v + " · " + " | ".join(
            f"{s}: {len(self._coverage[s, v])}f" + (" (coverage ?)" if not source.coverage_known else "")
            for s, source in self.sources.items()), v) for v in names]
        previous = requested or self.video_id
        self._busy = True
        try:
            c["video"].options = options
            c["video"].value = previous if previous in names else next(iter(names), None)
        finally:
            self._busy = False
        if requested is not None and requested not in names:
            raise ValueError(f"Requested video {requested!r} is outside the dataset/filter selection.")
        self._load()

    def _random(self):
        import random
        choices = [value for _, value in self.controls["video"].options]
        if choices:
            self.select_video(random.choice(choices))

    def select_video(self, video_id):
        """Select explicitly, pausing playback and closing the previous video."""
        if self._closed:
            raise RuntimeError("Viewer is closed; create a new compare_video instance.")
        values = [v for _, v in self.controls["video"].options]
        if video_id not in values:
            raise ValueError("Video is outside the current dataset/search/split selection.")
        if self.controls["video"].value == video_id:
            return
        self.controls["video"].value = video_id

    def _load(self):
        self.pause()
        self.cancel()
        if self._cap is not None:
            self._cap.release()
        self._cap = self._image = None
        self.media.clear_output()
        self.video_id = self.controls["video"].value
        self.image.value = b""
        self.crop_image.value = b""
        self._visible = []
        if self.video_id is None:
            self.status.value = "No matching videos. Clear Search or change Split."
            self.counts.value = ""
            self.table.value = self.metadata.value = ""
            return
        self._cap = self.cv2.VideoCapture(str(self.dataset.videos[self.video_id]))
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise ValueError("Cannot open selected video; check the path and codec.")
        selected = self.dataset.selection[self.video_id]
        self._allowed = tuple(range(self.dataset.info[self.video_id]["count"])) if selected is None else tuple(sorted(selected))
        self._busy = True
        try:
            self.controls["frame"].options = self._allowed
            self.controls["frame"].value = self._allowed[0]
            self.controls["start"].value = self._allowed[0]
            self.controls["end"].value = min(self.dataset.info[self.video_id]["count"],
                                            self._allowed[0] + round(5 * self.dataset.info[self.video_id]["fps"]))
            objects = [(name, box) for name, source in self.sources.items()
                       for (v, f), boxes in source.frames.items() if v == self.video_id for box in boxes]
            choices = {"classes": sorted({self._class_name(b) for _, b in objects}),
                       "ids": sorted({self._identity_key(s, b) for s, b in objects if b.identity is not None}),
                       "actions": sorted({a for _, b in objects for a in b.actions})}
            for key, values in choices.items():
                self.controls[key].options = values
                self.controls[key].value = ()  # Empty = no display restriction.
        finally:
            self._busy = False
        self.message.value = ""
        self.metadata.value = "<pre>" + html.escape(json.dumps(_small_metadata({
            "dataset": self.dataset.metadata,
            "sources": {s: {"kind": x.kind, "coverage_known": x.coverage_known, **x.metadata}
                        for s, x in self.sources.items()}}), indent=2, default=str)) + "</pre>"
        self.refresh()

    @property
    def frame(self):
        return self.controls["frame"].value

    def configure(self, **settings):
        """Set any named control in controls (except video/frame/crop); no UI clicks required.

        Empty classes/ids/actions means all. ID filter values are source:identity.
        tracker_score is DISPLAY ONLY. confidence filters detectors before matching.
        hold_max=0 is exact; positive values allow bounded, labelled approximation.
        """
        for key in settings:
            if key not in self.controls or key in {"video", "frame", "crop"}:
                raise ValueError(f"Unknown setting {key!r}; available: {sorted(self.controls)}")
        self._busy = True
        try:
            if "text" in settings and "show_actions" not in settings:
                self.controls["show_actions"].value = settings["text"] == "Full"
            for key, value in settings.items():
                self.controls[key].value = tuple(value) if key in {"classes", "ids", "actions"} else value
        finally:
            self._busy = False
        if {"search", "split"} & settings.keys():
            self._filter_videos()
        else:
            self.refresh()
        return self

    def _text_changed(self):
        # Preserve Full/Concise presets while allowing an independent action toggle.
        self.configure(show_actions=self.controls["text"].value == "Full")

    def reset_filters(self):
        self.configure(classes=(), ids=(), actions=(), tracker_score=0)

    def seek(self, frame, *, video_id=None):
        if video_id is not None:
            self.select_video(video_id)
        frame = _integer(frame)
        if not self.dataset.contains(self.video_id, frame):
            raise ValueError("Frame is outside the supplied video/frame selection.")
        if self.frame == frame:
            self.refresh()
        else:
            self.controls["frame"].value = frame
        return self

    def _settings(self):
        return {key: copy.deepcopy(widget.value) for key, widget in self.controls.items()
                if key not in {"video", "frame", "crop", "box_colour", "start", "end"}}

    def available_frames(self, *, shared=True):
        """Exact frames covered by both panels, or either; unknown empty coverage is excluded."""
        names = [self.controls["left"].value]
        if not self.controls["single_panel"].value:
            names.append(self.controls["right"].value)
        sets = [set(self._allowed) if name == "raw" else set(self._coverage[name, self.video_id]) for name in names]
        frames = set.intersection(*sets) if shared else set.union(*sets)
        return sorted(frames & set(self._allowed))

    def step(self, direction=1, *, available=False):
        if self.video_id is None:
            return
        frames = self.available_frames(shared=self.controls["navigation"].value == "Shared") if available else self._allowed
        choices = [f for f in frames if (f - self.frame) * direction > 0]
        if choices:
            self.seek(choices[0] if direction > 0 else choices[-1])
        else:
            self.message.value = "No further exact comparison frames in that direction."

    def _decode(self, frame, cap=None):
        cap = cap if cap is not None else self._cap
        if cap is self._cap and self._image is not None and self._decoded_frame == frame:
            return self._image
        if cap is None:
            raise RuntimeError("No video selected, or viewer has been closed.")
        if int(round(cap.get(self.cv2.CAP_PROP_POS_FRAMES))) != frame:
            if not cap.set(self.cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError(f"Codec could not seek to source frame {frame}.")
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode source frame {frame}; no substitute frame was used.")
        if cap is self._cap:
            self._image, self._decoded_frame = image, frame
        return image  # OpenCV BGR throughout rendering; encoder input conversion is explicit.

    def _class_name(self, box):
        return str(box.class_name or self.dataset.class_names.get(box.class_id,
                   next(iter(self.dataset.class_names.values())) if len(self.dataset.class_names) == 1 else
                   f"class {box.class_id}" if box.class_id is not None else "unknown class"))

    @staticmethod
    def _identity_key(source, box):
        return f"{source}:{box.identity}"

    def _thresholded(self, source, boxes, settings, *, display=False):
        if self.sources[source].kind == "detector":
            boxes = tuple(b for b in boxes if b.score is None or b.score >= settings["confidence"])
        elif display and self.sources[source].kind == "tracker":
            boxes = tuple(b for b in boxes if b.score is None or b.score >= settings["tracker_score"])
        return boxes

    def _overlay(self, source, frame, settings, video_id=None):
        video = video_id or self.video_id
        if source == "raw":
            return (), "raw video", frame, False
        boxes, status = self.sources[source].at(video, frame)
        origin, approximate = frame, False
        if boxes is None and settings["hold_max"]:
            frames = self._coverage[source, video]
            index = bisect.bisect_right(frames, frame) - 1
            if index >= 0 and 0 < frame - frames[index] <= settings["hold_max"]:
                origin = frames[index]
                boxes = self.sources[source].frames[video, origin]
                approximate = True
                status = f"APPROXIMATE: held from f{origin} ({frame - origin} frames)"
        if boxes is None:
            return (), status, origin, approximate
        kept = self._thresholded(source, boxes, settings, display=True)
        kept = tuple(b for b in kept
                     if (not settings["classes"] or self._class_name(b) in settings["classes"])
                     and (not settings["ids"] or self._identity_key(source, b) in settings["ids"])
                     and (not settings["actions"] or set(b.actions) & set(settings["actions"])))
        if not approximate and boxes:
            status = f"available: {len(kept)}/{len(boxes)} boxes shown"
            if not kept:
                status = "processed; no retained detections" if self.sources[source].kind in {"detector", "tracker"} else "annotated; all boxes hidden by display filters"
        if self.sources[source].kind in {"detector", "tracker"} and any(b.score is None for b in boxes):
            status += "; unscored boxes kept without score filtering"
        return kept, status, origin, approximate

    def diagnostics(self, source=None, *, frame=None, video_id=None, settings=None):
        """Full-frame greedy IoU counts on exact GT/predictions only; never held overlays.

        Multi-class matching partitions by canonical class NAME, using the existing
        greedy matcher in each partition. Unknown classes in a multi-class dataset
        disable counts rather than silently using class-agnostic matching.
        """
        source = source or self.controls["diagnostic_source"].value
        settings = settings or self._settings()
        video, frame = video_id or self.video_id, self.frame if frame is None else frame
        if source not in self.sources or self.sources[source].kind not in {"detector", "tracker"}:
            return {"available": False, "reason": "Choose a prediction source for diagnostics."}
        gt, gt_status = self.sources["ground_truth"].at(video, frame)
        pred, pred_status = self.sources[source].at(video, frame)
        if gt is None or pred is None:
            return {"available": False, "reason": f"Exact diagnostics unavailable: {gt_status}; {pred_status}."}
        pred = self._thresholded(source, pred, settings)
        key = (video, frame, source, settings["confidence"], settings["iou"])
        if key in self._diagnostics_cache:
            return self._diagnostics_cache[key]
        from .detection import greedy_iou_match
        classes = {self._class_name(b) for b in (*gt, *pred)}
        if "unknown class" in classes and (len(self.dataset.class_names) > 1 or len(classes) > 1):
            return {"available": False, "reason": "Diagnostics need explicit class mappings for every box."}
        matches, extras, missed = [], [], []
        for name in sorted(classes):
            pi = [i for i, b in enumerate(pred) if self._class_name(b) == name]
            gi = [i for i, b in enumerate(gt) if self._class_name(b) == name]
            m, fp, fn = greedy_iou_match([pred[i].xyxy for i in pi], [gt[i].xyxy for i in gi], min_iou=settings["iou"])
            matches.extend((pi[p], gi[g], score) for p, g, score in m)
            extras.extend(pi[p] for p in fp)
            missed.extend(gi[g] for g in fn)
        result = {"available": True, "TP": len(matches), "FP": len(extras), "FN": len(missed),
                  "matches": matches, "unmatched_predictions": extras, "missed_ground_truth": missed,
                  "predictions": pred, "ground_truth": gt}
        if len(self._diagnostics_cache) >= 512:
            self._diagnostics_cache.clear()
        self._diagnostics_cache[key] = result
        return result

    def jump_error(self, error="FP", direction=1):
        """Navigate exact comparison frames; no inference or held-frame diagnostics."""
        if error not in {"FP", "FN"}:
            raise ValueError("error must be FP or FN.")
        source = self.controls["diagnostic_source"].value
        if source is None:
            self.message.value = "Load/select a prediction source first."
            return
        frames = set(self._coverage["ground_truth", self.video_id]) & set(self._coverage[source, self.video_id]) & set(self._allowed)
        frames = sorted((f for f in frames if (f - self.frame) * direction > 0), reverse=direction < 0)
        self.pause()
        for index, frame in enumerate(frames):
            if index % 25 == 0:
                self.message.value = f"Checking cached {error} diagnostics: {index}/{len(frames)}…"
            result = self.diagnostics(source, frame=frame)
            if result["available"] and result[error]:
                self.seek(frame)
                self.message.value = f"{error} at exact source frame {frame}."
                return frame
        self.message.value = f"No further {error} frames with exact GT/prediction coverage."
        return None

    def _colour_key(self, source, box, settings, video_id=None):
        label = box.identity if box.identity is not None and settings["colour_by"] == "Identity / source" else self._class_name(box)
        return f"{source}:{video_id or self.video_id}:{label}"

    def _colour(self, source, box, settings, colours, video_id=None):
        key = self._colour_key(source, box, settings, video_id)
        if key in colours:
            value = colours[key].lstrip("#")
            return tuple(int(value[i:i + 2], 16) for i in (4, 2, 0))
        hue = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rgb = colorsys.hsv_to_rgb(hue, .7, 1)
        return tuple(round(255 * v) for v in reversed(rgb))

    def _stamp(self, image, text, xy, colour=(255, 255, 255), scale=.45):
        # OpenCV's simple font is ASCII; retain full Unicode text in the HTML table.
        text = str(text).encode("ascii", "replace").decode()
        width = image.shape[1]
        max_chars = max(8, int((width - max(0, xy[0]) - 6) / (10 * scale)))
        text = text[:max_chars]
        self.cv2.putText(image, text, tuple(map(int, xy)), self.cv2.FONT_HERSHEY_SIMPLEX,
                         scale, colour, 1, self.cv2.LINE_AA)

    def _render_panel(self, image, name, frame, settings, colours, diagnostic, *, outside=False, video_id=None):
        video = video_id or self.video_id
        total = 1 if settings["single_panel"] else 2
        scale = min(settings["display_width"] / total / image.shape[1],
                    settings["display_height"] / image.shape[0], 1.)
        width, height = max(2, int(image.shape[1] * scale) // 2 * 2), max(2, int(image.shape[0] * scale) // 2 * 2)
        panel = self.cv2.resize(image, (width, height))
        boxes, status, origin, held = ((), "outside supplied selection; raw only", frame, False) if outside else self._overlay(name, frame, settings, video)
        sx, sy = width / image.shape[1], height / image.shape[0]

        def rectangle(box, colour, text=""):
            x1, y1, x2, y2 = box.xyxy
            p1, p2 = (round(x1 * sx), round(y1 * sy)), (min(width - 1, round(x2 * sx)), min(height - 1, round(y2 * sy)))
            self.cv2.rectangle(panel, p1, p2, colour, settings["line"], self.cv2.LINE_AA)
            if text:
                lines = text.split("\n")
                y = max(13, p1[1] - 4 - 14 * (len(lines) - 1))
                for line_index, line in enumerate(lines):
                    self._stamp(panel, line, (max(0, p1[0]), min(height - 4, y + 14 * line_index)), colour)

        active = settings["diagnostic_overlay"] and diagnostic.get("available") and not held and not outside
        for box in boxes:
            colour = self._colour(name, box, settings, colours, video)
            if active and name == settings["diagnostic_source"]:
                index = diagnostic["predictions"].index(box)
                colour = (200, 60, 240) if index in diagnostic["unmatched_predictions"] else (80, 230, 80)
            elif active and name == "ground_truth":
                index = diagnostic["ground_truth"].index(box)
                colour = (40, 60, 255) if index in diagnostic["missed_ground_truth"] else (80, 230, 80)
            label = self._class_name(box)
            if settings["show_ids"] and box.identity is not None:
                label += " ID " + box.identity[:8]  # Source header supplies namespace; never rename via GT.
            if settings["show_scores"] and box.score is not None:
                label += f" {box.score:.2f}"
            if settings["show_actions"] and box.actions:
                label += "\n" + ", ".join(box.actions)
            rectangle(box, colour, "" if settings["text"] == "None" else label)
        if active and name == settings["diagnostic_source"]:
            for index in diagnostic["missed_ground_truth"]:
                rectangle(diagnostic["ground_truth"][index], (40, 60, 255), "missed GT")
        header = self.np.full((40, width, 3), 24, dtype=self.np.uint8)
        self._stamp(header, "Ground truth" if name == "ground_truth" else name, (5, 14))
        self._stamp(header, f"f{frame} | {frame / self.dataset.info[video]['fps']:.3f}s | {status}", (5, 32),
                    (100, 190, 255) if held else (200, 200, 200), .4)
        return self.np.vstack([header, panel]), (name, boxes, status, origin, held)

    def _render(self, image, frame, settings, colours=None, *, video_id=None, outside=False):
        video = video_id or self.video_id
        diagnostic = ({"available": False} if outside else
                      self.diagnostics(settings["diagnostic_source"], frame=frame, video_id=video, settings=settings))
        names = [settings["left"]] + ([] if settings["single_panel"] else [settings["right"]])
        parts = [self._render_panel(image, name, frame, settings, colours or self._colours,
                                    diagnostic, outside=outside, video_id=video) for name in names]
        return self.np.hstack([p[0] for p in parts]), [p[1] for p in parts], diagnostic

    def _jpeg(self, image):
        ok, encoded = self.cv2.imencode(".jpg", image, [self.cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("JPEG preview encoding failed.")
        return encoded.tobytes()

    def refresh(self):
        if self._busy or self._closed or self.video_id is None or self._cap is None:
            return
        settings = self._settings()
        self.controls["right"].disabled = settings["single_panel"]
        image, panels, diagnostic = self._render(self._decode(self.frame), self.frame, settings)
        self.image.layout.max_width = f"{settings['display_width']}px"
        self.image.value = self._jpeg(image)
        self.status.value = (f"<b>Source frame {self.frame} · {self.frame / self.dataset.info[self.video_id]['fps']:.3f}s</b><br>" +
                             "<br>".join(f"<b>{html.escape(s)}</b>: {html.escape(status)}" for s, _, status, _, _ in panels))
        self.counts.value = (f"Full-frame {html.escape(str(settings['diagnostic_source']))}: "
                             f"<b>TP {diagnostic['TP']} · FP {diagnostic['FP']} · FN {diagnostic['FN']}</b>"
                             " · exact frames · display filters excluded from matching"
                             if diagnostic["available"] else html.escape(diagnostic.get("reason", "Diagnostics unavailable.")))
        self._visible = [(name, box, origin, held) for name, boxes, _, origin, held in panels for box in boxes]
        columns = ("Source", "Label frame", "Approx.", "Box", "Class", "Score", "Track ID", "Actions", "Action scores", "xyxy")
        rows = []
        for index, (source, box, origin, held) in enumerate(self._visible):
            values = (source, origin, held, index, self._class_name(box),
                      "" if box.score is None else f"{box.score:.3f}", box.identity or "",
                      ", ".join(box.actions), box.action_scores, tuple(round(v, 1) for v in box.xyxy))
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
        self.table.value = ("<table><tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>" +
                            "".join(rows) + "</table>" if rows else "<i>No visible boxes on this frame.</i>")
        self._busy = True
        try:
            previous = self.controls["crop"].value
            self.controls["crop"].options = [("Choose a visible box (box numbers are frame-local, not IDs)", None)] + [
                (f"{i}: {s} · {self._class_name(b)}" + (f" · ID {b.identity}" if b.identity is not None else ""), i)
                for i, (s, b, _, _) in enumerate(self._visible)]
            self.controls["crop"].value = previous if previous is not None and previous < len(self._visible) else None
        finally:
            self._busy = False
        self._crop_changed()

    def box_table(self):
        """Return current visible-box records, including genuine actions and namespaces."""
        return [{"source": s, "video_id": self.video_id, "frame": self.frame,
                 "label_frame": f, "approximate": a, "boxes_xyxy": b.xyxy,
                 "class_name": self._class_name(b), "score": b.score,
                 "track_id": b.identity, "actions": b.actions, "action_scores": b.action_scores}
                for s, b, f, a in self._visible]

    def inspect_box(self, source, index=0, *, margin=None):
        """Return (BGR crop, metadata) for a visible box in the requested panel source."""
        rows = [(s, b, f, a) for s, b, f, a in self._visible if s == source]
        if index < 0 or index >= len(rows):
            raise ValueError("Choose a box from the current visible-box table.")
        _, box, origin, held = rows[index]
        margin = self.controls["crop_margin"].value if margin is None else float(margin)
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Crop context margin must be finite and nonnegative.")
        image = self._decode(self.frame)
        x1, y1, x2, y2 = box.xyxy
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        bounds = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
                  min(image.shape[1], math.ceil(x2 + dx)), min(image.shape[0], math.ceil(y2 + dy)))
        crop = image[bounds[1]:bounds[3], bounds[0]:bounds[2]].copy()
        return crop, {"source": source, "frame": self.frame, "label_frame": origin, "approximate": held,
                      "track_id": box.identity, "actions": box.actions, "crop_xyxy": bounds}

    def _crop_changed(self):
        index = self.controls["crop"].value
        if index is None or index >= len(self._visible):
            self.crop_image.value = b""
            return
        source, box, _, _ = self._visible[index]
        within_source = sum(s == source for s, _, _, _ in self._visible[:index])
        crop, _ = self.inspect_box(source, within_source)
        scale = min(1., 320 / max(crop.shape[:2]))
        crop = self.cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))))
        self.crop_image.value = self._jpeg(crop)
        self._busy = True
        try:
            colour = self._colour(source, box, self._settings(), self._colours)
            self.controls["box_colour"].value = "#" + "".join(f"{v:02x}" for v in reversed(colour))
        finally:
            self._busy = False

    def _colour_changed(self):
        index = self.controls["crop"].value
        if index is not None and index < len(self._visible):
            source, box, _, _ = self._visible[index]
            self._colours[self._colour_key(source, box, self._settings())] = self.controls["box_colour"].value
            self.refresh()

    def set_colour(self, source, index, colour):
        """Customise a visible identity/class colour using the same namespace as the UI."""
        boxes = [b for s, b, _, _ in self._visible if s == source]
        if not 0 <= index < len(boxes) or not isinstance(colour, str) or len(colour) != 7 or not colour.startswith("#"):
            raise ValueError("Choose an existing visible box and a #RRGGBB colour.")
        int(colour[1:], 16)
        self._colours[self._colour_key(source, boxes[index], self._settings())] = colour
        self.refresh()

    async def _play(self):
        task = asyncio.current_task()
        try:
            started, first = time.monotonic(), self.frame
            rate, expected = self.controls["speed"].value, self.frame
            step = self.controls["play_step"].value
            presented = started
            while not self._closed and self._play_task is task and self.frame < self._allowed[-1]:
                current = self.frame
                if (current != expected or self.controls["speed"].value != rate
                        or self.controls["play_step"].value != step):
                    started, first, rate = time.monotonic(), current, self.controls["speed"].value
                    step = self.controls["play_step"].value
                index = bisect.bisect_right(self._allowed, self.frame)
                next_index = min(len(self._allowed) - 1, index + step - 1)
                target = self._allowed[next_index]
                delay = (target - first) / (self.dataset.info[self.video_id]["fps"] * rate)
                # Leave a real idle interval for notebook comm events. Do not
                # flood the frontend with catch-up renders when decoding is slow.
                now = time.monotonic()
                await asyncio.sleep(max(.05, started + delay - now, presented + .125 - now))
                if self._closed or self._play_task is not task:
                    break
                if (self.frame != current or self.controls["speed"].value != rate
                        or self.controls["play_step"].value != step):
                    continue
                # Preserve source-time playback at up to eight preview updates/s.
                # Exact frame inspection is still available through seek/steps.
                due_frame = first + (time.monotonic() - started) * self.dataset.info[self.video_id]["fps"] * rate
                due_index = bisect.bisect_right(self._allowed, due_frame) - 1
                first_index = bisect.bisect_left(self._allowed, first)
                grid_index = first_index + max(0, (due_index - first_index) // step) * step
                target = self._allowed[min(len(self._allowed)-1,max(next_index,grid_index))]
                self.seek(target)
                expected = target
                presented = time.monotonic()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.message.value = "Playback stopped: " + html.escape(str(exc))
        finally:
            if self._play_task is asyncio.current_task():
                self._play_task = None
                self.play_button.description = "▶"

    def play(self):
        """Toggle playback; call from a notebook's running async event loop."""
        if self._play_task is not None:
            self.pause()
            return
        if self._closed or self._cap is None:
            raise ValueError("Select an open video first.")
        if self.frame == self._allowed[-1]:
            self.seek(self._allowed[0])
        self._play_task = asyncio.get_running_loop().create_task(self._play())
        self.play_button.description = "❚❚"

    def pause(self):
        if self._play_task is not None:
            self._play_task.cancel()
            self._play_task = None
        if hasattr(self, "play_button"):
            self.play_button.description = "▶"

    def cancel(self):
        """Cancel the current export at the next decoded frame."""
        self._cancel.set()

    def close(self):
        """Idempotently stop playback/export and release the decoder."""
        self.pause()
        self.cancel()
        if self._job_task is not None:
            self._job_task.cancel()
            self._job_task = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._image = None
        self._closed = True
        self.media.clear_output()

    def watch_original(self, *, embed=True):
        """Display the selected original video, with source audio if present.

        This explicit action plays the entire source video even for a frame subset.
        """
        from IPython.display import Video, clear_output, display
        self.pause()
        if self.video_id is None:
            raise ValueError("Select a video first.")
        with self.media:
            clear_output(wait=True)
            display(Video(filename=str(self.dataset.videos[self.video_id]), embed=embed,
                          width=self.controls["display_width"].value))

    def _export_path(self, suffix, path=None, *, video_id=None, frame=None):
        if path is None:
            if self.output_dir is None:
                raise ValueError("Set output_dir in compare_video, or pass an explicit export path.")
            video = self.video_id if video_id is None else video_id
            frame = self.frame if frame is None else frame
            stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(video))[:120] or "video"
            path = self.output_dir / f"{stem}__f{frame:06d}__{uuid4().hex[:8]}{suffix}"
        path = Path(path).expanduser().resolve()
        # Avoid overwriting caller/source data, including metadata sidecars.
        if path.exists() or path.with_suffix(path.suffix + ".json").exists():
            raise ValueError(f"Export already exists; choose a new filename: {path}")
        if path.suffix.lower() != suffix:
            raise ValueError(f"Export path must end in {suffix}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _export_metadata(self, video, start, end, settings, *, approximate, outside=False):
        panels = [settings["left"]] + ([] if settings["single_panel"] else [settings["right"]])
        return {"video_id": video, "video_path": str(self.dataset.videos[video]), "frame_range_half_open": [start, end],
                "time_range_seconds": [start / self.dataset.info[video]["fps"], end / self.dataset.info[video]["fps"]],
                "fps": self.dataset.info[video]["fps"], "panels": panels, "settings": settings,
                "dataset": {"class_names": _small_metadata(self.dataset.class_names),
                            "action_names": _small_metadata(self.dataset.action_names),
                            "metadata": _small_metadata(self.dataset.metadata),
                            "frame_selection": _small_metadata(sorted(self.dataset.selection[video]))
                            if self.dataset.selection[video] is not None else "all source frames"},
                "sources": {s: {"kind": self.sources[s].kind, "coverage_known": self.sources[s].coverage_known,
                                "metadata": _small_metadata(self.sources[s].metadata)}
                            for s in panels if s != "raw"},
                "colours": dict(self._colours), "approximate_overlays_used": approximate,
                "unselected_raw_frames_included": outside, "audio": False,
                "diagnostics": "exact full-frame; detector confidence applied; display filters excluded",
                "identity_note": "GT/predicted IDs have separate source namespaces; matches are evaluation correspondences only."}

    def screenshot(self, path=None, *, frame=None):
        """Write synchronized PNG plus .png.json metadata. Explicit action only."""
        if self._closed or self.video_id is None:
            raise ValueError("Select an open video first.")
        frame = self.frame if frame is None else _integer(frame)
        if not self.dataset.contains(self.video_id, frame):
            raise ValueError("Screenshot frame is outside the supplied selection.")
        self.pause()
        settings = self._settings()
        image, panels, _ = self._render(self._decode(frame), frame, settings)
        path = self._export_path(".png", path, frame=frame)
        if not self.cv2.imwrite(str(path), image):
            raise ValueError("Could not write PNG.")
        metadata = self._export_metadata(self.video_id, frame, frame + 1, settings,
                                          approximate=any(p[4] for p in panels))
        path.with_suffix(".png.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        self.message.value = "Saved synchronized PNG and metadata: " + html.escape(str(path))
        return path

    def export_clip(self, path=None, *, start_frame=None, end_frame=None, seconds=5,
                    include_unselected_frames=False, progress=None, cancel=None,
                    _snapshot=None):
        """Write [start_frame, end_frame) at ORIGINAL FPS, silent; maximum 60 seconds.

        Sparse manifest gaps require explicit include_unselected_frames=True; gap
        frames then show raw pixels only and say outside selection. No prediction
        densification, interpolation, inference, or evaluation is performed.
        progress(done,total) and cancel() are optional Python callbacks.
        """
        if self._closed or self.video_id is None:
            raise ValueError("Select an open video first.")
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("MP4 encoding is optional: run %pip install imageio-ffmpeg, then retry.") from exc
        video, settings, colours = _snapshot or (self.video_id, self._settings(), dict(self._colours))
        fps, count = self.dataset.info[video]["fps"], self.dataset.info[video]["count"]
        start = self.frame if start_frame is None else _integer(start_frame)
        end = min(count, start + round(seconds * fps)) if end_frame is None else _integer(end_frame)
        if not 0 <= start < end <= count or (end - start) / fps > 60:
            raise ValueError("Choose a nonempty interval within the video and at most 60 seconds.")
        selected = self.dataset.selection[video]
        outside = selected is not None and any(f not in selected for f in range(start, end))
        if outside and not include_unselected_frames:
            raise ValueError("This manifest is sparse. Enable include_unselected_frames=True to explicitly render raw-only gap frames.")
        path = self._export_path(".mp4", path, video_id=video, frame=start)
        cap, writer = self.cv2.VideoCapture(str(self.dataset.videos[video])), None
        used_hold, completed = False, False
        try:
            for done, frame in enumerate(range(start, end), 1):
                if cancel is not None and cancel():
                    raise InterruptedError("Export cancelled; partial MP4 removed.")
                image, panels, _ = self._render(self._decode(frame, cap), frame, settings, colours,
                                                video_id=video, outside=selected is not None and frame not in selected)
                used_hold |= any(p[4] for p in panels)
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(str(path), (image.shape[1], image.shape[0]),
                                fps=fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                macro_block_size=2, ffmpeg_log_level="error")
                    next(writer)
                writer.send(self.cv2.cvtColor(image, self.cv2.COLOR_BGR2RGB))
                if progress is not None:
                    progress(done, end - start)
            completed = True
        finally:
            cap.release()
            try:
                if writer is not None:
                    writer.close()
            except Exception:
                completed = False
                raise
            finally:
                if not completed and path.exists():
                    path.unlink()
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError("Encoder produced no video; check imageio-ffmpeg installation.")
        metadata = self._export_metadata(video, start, end, settings, approximate=used_hold, outside=outside)
        metadata["colours"] = colours
        path.with_suffix(".mp4.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        return path

    def _start_export(self):
        if self._job_task is not None and not self._job_task.done():
            raise ValueError("An export is already running; cancel it or wait.")
        self.pause()
        self._cancel = threading.Event()
        snapshot = self.video_id, self._settings(), dict(self._colours)
        start, end = self.controls["start"].value, self.controls["end"].value
        include = self.controls["include_unselected_frames"].value
        cancel = self._cancel
        loop = asyncio.get_running_loop()

        def progress(done, total):
            loop.call_soon_threadsafe(setattr, self.message, "value", f"Rendering {done}/{total} source frames…")

        async def render():
            try:
                path = await asyncio.to_thread(self.export_clip, start_frame=start, end_frame=end,
                        include_unselected_frames=include, progress=progress, cancel=cancel.is_set, _snapshot=snapshot)
                if cancel.is_set():
                    return
                from IPython.display import Video, clear_output, display
                with self.media:
                    clear_output(wait=True)
                    display(Video(filename=str(path), embed=True, width=snapshot[1]["display_width"]))
                self.message.value = "Saved silent MP4 + metadata: " + html.escape(str(path))
            except asyncio.CancelledError:
                cancel.set()
            except Exception as exc:
                self.message.value = html.escape(str(exc))
        self._job_task = loop.create_task(render())


def _small_metadata(value):
    """Keep provenance identities but summarize very long frame/pixel lists."""
    if isinstance(value, dict):
        return {str(k): _small_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 8:
            return {"items": len(value), "first": list(value[:3]),
                    "sha256": hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()}
        return [_small_metadata(v) for v in value]
    return value
