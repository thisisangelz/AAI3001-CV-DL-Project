"""ChimpACT-specific annotation parsing and video-manifest construction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


class ChimpACTAnnotationError(ValueError):
    """Raised when a ChimpACT action list or JSON annotation is malformed."""


class ManifestValidationError(ValueError):
    """Raised when a manifest does not meet the common manifest contract."""


_ITEM_RE = re.compile(r"item\s*\{(.*?)\}", flags=re.DOTALL)
_ID_RE = re.compile(r"\bid\s*:\s*(\d+)")
_NAME_RE = re.compile(r'\bname\s*:\s*"([^"]+)"')
_TYPE_RE = re.compile(r'\blabel_type\s*:\s*(?:"([^"]+)"|([^\r\n}]+))')
_CLIP_RE = re.compile(r"^(?P<group>.+)_clip_\d+_\d+$")
_VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}
_PER_CHIMP_COLUMNS = (
    "sample_id",
    "video_id",
    "video_path",
    "centre_frame",
    "chimp_id",
    "bbox_xyxy",
    "action_ids",
    "actions",
    "split",
)
_PER_CHIMP_LIST_COLUMNS = ("bbox_xyxy", "action_ids", "actions")
PER_CHIMP_MANIFEST_FORMAT_VERSION = 2
_PER_CHIMP_MANIFEST_METADATA_SUFFIX = ".meta.json"
_CHIMPACT_BEHAVIOR_ENCODING = "zero-based action-list index"


@dataclass(frozen=True)
class ChimpACTManifestResult:
    """A matched manifest plus diagnostics which must be reviewed by callers."""

    manifest: pd.DataFrame
    unmatched_video_files: tuple[Path, ...]
    unmatched_label_files: tuple[Path, ...]
    unknown_behavior_ids: Counter[int]


@dataclass(frozen=True)
class PerChimpManifestResult:
    """Per-chimp samples and the source of their train/val/test assignment."""

    manifest: pd.DataFrame
    split_source: str
    split_warning: str | None = None


def _require_file(path: str | Path, description: str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} does not exist: {resolved}")
    return resolved


def parse_chimpact_action_list(path: str | Path) -> dict[int, dict[str, str]]:
    """Parse ChimpACT action_list.txt pbtxt into {id: {name, label_type}}.

    Raises FileNotFoundError for a missing list and ChimpACTAnnotationError for
    a missing item, a malformed item, or duplicate action identifiers.
    """

    action_path = _require_file(path, "ChimpACT action list")
    text = action_path.read_text(encoding="utf-8")
    action_map: dict[int, dict[str, str]] = {}
    blocks = _ITEM_RE.findall(text)
    if not blocks:
        raise ChimpACTAnnotationError(f"No item blocks found in action list: {action_path}")

    for position, block in enumerate(blocks, start=1):
        id_match = _ID_RE.search(block)
        name_match = _NAME_RE.search(block)
        type_match = _TYPE_RE.search(block)
        if not id_match or not name_match:
            raise ChimpACTAnnotationError(
                f"Action-list item {position} needs both id and quoted name."
            )
        action_id = int(id_match.group(1))
        if action_id in action_map:
            raise ChimpACTAnnotationError(f"Duplicate action id {action_id} in {action_path}.")
        action_map[action_id] = {
            "name": name_match.group(1).strip(),
            "label_type": (
                (type_match.group(1) or type_match.group(2)).strip()
                if type_match
                else "Unknown"
            ),
        }
    return action_map


def _flatten_behavior_values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        flattened: list[Any] = []
        for nested in value.values():
            flattened.extend(_flatten_behavior_values(nested))
        return flattened
    if isinstance(value, (list, tuple, set)):
        flattened = []
        for nested in value:
            flattened.extend(_flatten_behavior_values(nested))
        return flattened
    return [value]


def _annotation_behavior_values(annotation: Mapping[str, Any]) -> list[Any]:
    for key in ("behaviors", "behavior_ids", "behavior_id", "actions", "action_ids"):
        if key in annotation:
            return _flatten_behavior_values(annotation[key])
    return []


def _as_behavior_index(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def chimpact_behavior_index_to_action_id(
    behavior_index: int,
    action_map: Mapping[int, Mapping[str, str]],
) -> int:
    """Convert a raw ChimpACT ``behaviors`` index to an action-list ID.

    ChimpACT's COCO JSON stores zero-based class indices (0..22), whereas
    ``action_list.txt`` and AVA annotations use one-based IDs (1..23). This is
    the single import boundary where those two representations are reconciled;
    manifests and all downstream APIs use canonical action-list IDs.
    """

    if isinstance(behavior_index, bool) or not isinstance(behavior_index, int):
        raise ChimpACTAnnotationError(
            f"ChimpACT behavior index must be an integer, got {behavior_index!r}."
        )
    ordered_action_ids = sorted(int(action_id) for action_id in action_map)
    expected_action_ids = list(range(1, len(ordered_action_ids) + 1))
    if ordered_action_ids != expected_action_ids:
        raise ChimpACTAnnotationError(
            "ChimpACT action-list IDs must be contiguous and one-based; "
            f"found {ordered_action_ids}."
        )
    if behavior_index < 0 or behavior_index >= len(ordered_action_ids):
        raise ChimpACTAnnotationError(
            f"Unknown ChimpACT behavior index {behavior_index}; expected "
            f"0..{len(ordered_action_ids) - 1}."
        )
    return ordered_action_ids[behavior_index]


def extract_chimpact_actions(
    label_path: str | Path, action_map: Mapping[int, Mapping[str, str]]
) -> tuple[list[str], Counter[int]]:
    """Extract unique action names and unknown behaviour-ID counts from one JSON.

    Only behaviour fields are interpreted. Object ``category_id`` is
    intentionally ignored. Numeric values in raw ``behaviors`` fields are
    zero-based action-list indices and are converted here to canonical,
    one-based action IDs. The second returned value reports invalid raw
    behaviour indices. Invalid indices do not become labels.

    Raises FileNotFoundError for a missing JSON and ChimpACTAnnotationError for
    invalid JSON or an annotation structure that is not a list.
    """

    json_path = _require_file(label_path, "ChimpACT annotation")
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChimpACTAnnotationError(f"Could not parse annotation JSON: {json_path}") from exc
    if not isinstance(payload, Mapping):
        raise ChimpACTAnnotationError(f"Annotation root must be an object: {json_path}")

    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        raise ChimpACTAnnotationError(f"annotations must be a list: {json_path}")

    actions: set[str] = set()
    unknown_ids: Counter[int] = Counter()
    known_names = {entry.get("name") for entry in action_map.values()}

    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, Mapping):
            raise ChimpACTAnnotationError(
                f"annotations[{index}] must be an object: {json_path}"
            )
        for value in _annotation_behavior_values(annotation):
            behavior_index = _as_behavior_index(value)
            if behavior_index is not None:
                try:
                    action_id = chimpact_behavior_index_to_action_id(
                        behavior_index, action_map
                    )
                except ChimpACTAnnotationError:
                    unknown_ids[behavior_index] += 1
                else:
                    actions.add(action_map[action_id]["name"])
            elif isinstance(value, str) and value.strip() in known_names:
                actions.add(value.strip())

    return sorted(actions), unknown_ids


def _files_by_stem(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    paths = sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in suffixes),
        key=lambda path: str(path).casefold(),
    )
    by_stem: dict[str, Path] = {}
    for path in paths:
        if path.stem in by_stem:
            raise ManifestValidationError(
                f"Duplicate file stem {path.stem!r}: {by_stem[path.stem]} and {path}"
            )
        by_stem[path.stem] = path
    return by_stem


def recording_group_from_video_id(video_id: str) -> str:
    """Return the parent recording-session name for a ChimpACT clip ID."""

    match = _CLIP_RE.fullmatch(video_id)
    return match.group("group") if match else video_id


def _read_split_mapping(
    split_csv_paths: Mapping[str, str | Path],
    *,
    allow_recording_group_overlap: bool = False,
) -> dict[str, str] | None:
    expected = {"train", "val", "test"}
    if set(split_csv_paths) != expected:
        raise ManifestValidationError(
            f"split_csv_paths must contain exactly {sorted(expected)}."
        )
    paths = {split: Path(path) for split, path in split_csv_paths.items()}
    if not all(path.is_file() for path in paths.values()):
        return None

    mapping: dict[str, str] = {}
    for split, path in paths.items():
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, row in enumerate(csv.reader(handle), start=1):
                if not row:
                    continue
                video_id = Path(row[0].replace("\\", "/")).stem
                if video_id.lower() == "video_id":
                    continue
                previous = mapping.get(video_id)
                if previous is not None and previous != split:
                    raise ManifestValidationError(
                        f"{video_id!r} appears in both {previous} and {split} "
                        f"({path}:{line_number})."
                    )
                mapping[video_id] = split

    group_splits: dict[str, set[str]] = {}
    for video_id, split in mapping.items():
        group = recording_group_from_video_id(video_id)
        group_splits.setdefault(group, set()).add(split)
    overlapping_groups = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) > 1
    }
    if overlapping_groups and not allow_recording_group_overlap:
        examples = list(overlapping_groups.items())[:5]
        raise ManifestValidationError(
            "Recording groups must not cross train/validation/test boundaries. "
            f"Overlapping groups: {examples}"
        )
    return mapping


def _fallback_group_splits(video_ids: list[str], seed: int) -> dict[str, str]:
    groups = sorted({recording_group_from_video_id(video_id) for video_id in video_ids})
    if len(groups) < 3:
        raise ManifestValidationError(
            "At least three recording groups are needed for the fallback split."
        )
    ranked = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(),
    )
    train_end = min(len(ranked) - 2, max(1, round(0.70 * len(ranked))))
    val_count = min(len(ranked) - train_end - 1, max(1, round(0.15 * len(ranked))))
    val_end = train_end + val_count
    group_to_split = {
        group: "train" if index < train_end else "val" if index < val_end else "test"
        for index, group in enumerate(ranked)
    }
    return {
        video_id: group_to_split[recording_group_from_video_id(video_id)]
        for video_id in video_ids
    }


def _portable_path(path: Path, path_root: str | Path | None) -> str:
    if path_root is None:
        return str(path.resolve())
    try:
        return Path(os.path.relpath(path.resolve(), Path(path_root).resolve())).as_posix()
    except ValueError:
        return str(path.resolve())


def build_per_chimp_manifest(
    video_dir: str | Path,
    label_dir: str | Path,
    action_list_path: str | Path,
    *,
    split_csv_paths: Mapping[str, str | Path] | None = None,
    annotation_frame_stride: int = 10,
    seed: int = 42,
    path_root: str | Path | None = None,
    allow_recording_group_overlap: bool = False,
) -> PerChimpManifestResult:
    """Build one compact row per video, annotated frame, and chimp track.

    Raw ChimpACT boxes are converted from ``xywh`` to clipped ``xyxy``. The
    stable ``bbox_id_ori`` track identifier is used as ``chimp_id``. Raw
    ``behaviors`` values are zero-based class indices and are converted to the
    one-based IDs from ``action_list.txt``. Duplicate annotations for the same
    sample are merged.

    Supplied split CSVs are used when all three paths are available. Recording
    groups are disjoint by default; callers reproducing ChimpACT's official
    clip-level split must opt in with ``allow_recording_group_overlap=True``.
    Otherwise, complete recording groups are assigned deterministically to
    70/15/15 train/validation/test splits and a warning is returned.
    """

    if isinstance(annotation_frame_stride, bool) or annotation_frame_stride <= 0:
        raise ManifestValidationError("annotation_frame_stride must be a positive integer.")

    videos_root, labels_root = Path(video_dir), Path(label_dir)
    if not videos_root.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {videos_root}")
    if not labels_root.is_dir():
        raise NotADirectoryError(f"Label directory does not exist: {labels_root}")

    action_map = parse_chimpact_action_list(action_list_path)
    videos = _files_by_stem(videos_root, _VIDEO_SUFFIXES)
    labels = _files_by_stem(labels_root, {".json"})
    if set(videos) != set(labels):
        missing_videos = sorted(set(labels) - set(videos))
        missing_labels = sorted(set(videos) - set(labels))
        raise ManifestValidationError(
            "Video/annotation stems do not match exactly. "
            f"Missing videos={missing_videos[:5]}, missing labels={missing_labels[:5]}"
        )
    video_ids = sorted(videos)
    if not video_ids:
        raise ManifestValidationError("No matched ChimpACT videos and annotations were found.")

    split_map = (
        _read_split_mapping(
            split_csv_paths,
            allow_recording_group_overlap=allow_recording_group_overlap,
        )
        if split_csv_paths is not None
        else None
    )
    if split_map is None:
        split_map = _fallback_group_splits(video_ids, seed)
        split_source = "deterministic recording-group fallback"
        split_warning = (
            "Complete train/validation/test split CSVs were unavailable; using a "
            "deterministic recording-group split."
        )
    else:
        missing = sorted(set(video_ids) - set(split_map))
        if missing:
            raise ManifestValidationError(
                f"Provided split CSVs do not cover these videos: {missing[:10]}"
            )
        if allow_recording_group_overlap:
            split_source = "provided clip-level video mapping"
            split_warning = (
                "Recording-group overlap was explicitly allowed for the provided "
                "clip-level split; review the split audit."
            )
        else:
            split_source = "provided recording-group-safe video mapping"
            split_warning = None

    merged: dict[tuple[str, int, str], dict[str, object]] = {}
    for video_id in video_ids:
        label_path = labels[video_id]
        stored_video_path = _portable_path(videos[video_id], path_root)
        try:
            payload = json.loads(label_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ChimpACTAnnotationError(f"Could not parse {label_path}") from exc
        if not isinstance(payload, Mapping):
            raise ChimpACTAnnotationError(f"Annotation root must be an object: {label_path}")
        images = payload.get("images")
        annotations = payload.get("annotations")
        if not isinstance(images, list) or not isinstance(annotations, list):
            raise ChimpACTAnnotationError(
                f"images and annotations must be lists: {label_path}"
            )
        image_by_id = {
            image.get("id"): image for image in images if isinstance(image, Mapping)
        }

        for index, annotation in enumerate(annotations):
            context = f"{label_path.name}: annotations[{index}]"
            if not isinstance(annotation, Mapping):
                raise ChimpACTAnnotationError(f"{context} must be an object.")
            image = image_by_id.get(annotation.get("image_id"))
            if image is None:
                raise ChimpACTAnnotationError(f"{context} references an unknown image.")
            try:
                width, height = int(image["width"]), int(image["height"])
                frame_name = Path(str(image["file_name"]).replace("\\", "/")).stem
                centre_frame = int(frame_name) * int(annotation_frame_stride)
                x, y, box_width, box_height = map(float, annotation["bbox"])
                if box_width <= 0 or box_height <= 0:
                    raise ValueError("bounding box has non-positive area")
                bbox = [
                    max(0.0, x),
                    max(0.0, y),
                    min(float(width), x + box_width),
                    min(float(height), y + box_height),
                ]
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    raise ValueError("bounding box is outside the image")
                chimp_id = str(annotation.get("bbox_id_ori", "")).strip()
                if not chimp_id:
                    chimp_id = str(annotation["bbox_id"])
                raw_behaviours = annotation.get("behaviors")
                if not isinstance(raw_behaviours, list):
                    raise ValueError("behaviors must be a list")
                action_ids: set[int] = set()
                for raw_index in raw_behaviours:
                    try:
                        action_id = chimpact_behavior_index_to_action_id(
                            raw_index, action_map
                        )
                    except ChimpACTAnnotationError as exc:
                        raise ValueError(str(exc)) from exc
                    action_ids.add(action_id)
            except (KeyError, TypeError, ValueError) as exc:
                raise ChimpACTAnnotationError(f"Invalid {context}: {exc}") from exc

            key = (video_id, centre_frame, chimp_id)
            if key in merged:
                existing = merged[key]
                if any(
                    abs(float(left) - float(right)) > 1.0
                    for left, right in zip(existing["bbox_xyxy"], bbox)
                ):
                    raise ChimpACTAnnotationError(
                        f"Duplicate sample {key} has conflicting bounding boxes."
                    )
                existing["action_ids"].update(action_ids)
                continue
            merged[key] = {
                "sample_id": f"{video_id}__f{centre_frame:06d}__chimp{chimp_id}",
                "video_id": video_id,
                "video_path": stored_video_path,
                "centre_frame": centre_frame,
                "chimp_id": chimp_id,
                "bbox_xyxy": bbox,
                "action_ids": action_ids,
                "split": split_map[video_id],
            }

    rows: list[dict[str, object]] = []
    for sample in merged.values():
        row = dict(sample)
        row["action_ids"] = sorted(row["action_ids"])
        row["actions"] = [action_map[action_id]["name"] for action_id in row["action_ids"]]
        rows.append(row)
    columns = [
        "sample_id",
        "video_id",
        "video_path",
        "centre_frame",
        "chimp_id",
        "bbox_xyxy",
        "action_ids",
        "actions",
        "split",
    ]
    manifest = pd.DataFrame(rows, columns=columns).sort_values(
        ["split", "video_id", "chimp_id", "centre_frame"]
    ).reset_index(drop=True)
    if manifest.empty:
        raise ManifestValidationError("Per-chimp manifest is empty.")
    if manifest["sample_id"].duplicated().any():
        raise ManifestValidationError("Per-chimp manifest contains duplicate sample IDs.")
    return PerChimpManifestResult(manifest, split_source, split_warning)


def build_chimpact_manifest(
    video_dir: str | Path, label_dir: str | Path, action_list_path: str | Path
) -> ChimpACTManifestResult:
    """Build the exact-stem matched ChimpACT video-label manifest.

    The manifest always has video_id, video_path, recording_group, and actions
    columns, plus label_path. No fuzzy filename fallback is used. Unmatched
    video/JSON files and unknown behaviour IDs are returned as diagnostics rather
    than silently discarded. The manifest contains matched items only.

    Raises FileNotFoundError, NotADirectoryError, ChimpACTAnnotationError, or
    ManifestValidationError for invalid inputs.
    """

    videos_root = Path(video_dir)
    labels_root = Path(label_dir)
    if not videos_root.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {videos_root}")
    if not labels_root.is_dir():
        raise NotADirectoryError(f"Label directory does not exist: {labels_root}")

    action_map = parse_chimpact_action_list(action_list_path)
    videos = _files_by_stem(videos_root, _VIDEO_SUFFIXES)
    labels = _files_by_stem(labels_root, {".json"})
    shared_ids = sorted(videos.keys() & labels.keys())
    unknown_ids: Counter[int] = Counter()
    rows: list[dict[str, object]] = []

    for video_id in shared_ids:
        actions, file_unknown_ids = extract_chimpact_actions(labels[video_id], action_map)
        unknown_ids.update(file_unknown_ids)
        rows.append(
            {
                "video_id": video_id,
                "video_path": str(videos[video_id]),
                "recording_group": recording_group_from_video_id(video_id),
                "actions": actions,
                "label_path": str(labels[video_id]),
            }
        )

    manifest = pd.DataFrame(
        rows,
        columns=["video_id", "video_path", "recording_group", "actions", "label_path"],
    )
    return ChimpACTManifestResult(
        manifest=manifest,
        unmatched_video_files=tuple(videos[stem] for stem in sorted(videos.keys() - labels.keys())),
        unmatched_label_files=tuple(labels[stem] for stem in sorted(labels.keys() - videos.keys())),
        unknown_behavior_ids=unknown_ids,
    )


def validate_video_manifest(
    manifest: pd.DataFrame, require_labels: bool = False, require_groups: bool = False
) -> pd.DataFrame:
    """Validate and return a copy of a common video manifest.

    Required columns are video_id, video_path, recording_group, and actions.
    actions may be None for unlabeled data unless require_labels=True. Existing
    video paths must be files. require_groups additionally requires non-empty
    recording groups, suitable for leakage-safe group splitting.

    Raises ManifestValidationError for any contract violation.
    """

    if not isinstance(manifest, pd.DataFrame):
        raise ManifestValidationError("manifest must be a pandas DataFrame.")
    required = {"video_id", "video_path", "recording_group", "actions"}
    missing = required - set(manifest.columns)
    if missing:
        raise ManifestValidationError(f"Manifest is missing required columns: {sorted(missing)}")
    if manifest.empty:
        raise ManifestValidationError("Manifest contains no videos.")

    result = manifest.copy()
    if result["video_id"].isna().any() or (result["video_id"].astype(str).str.strip() == "").any():
        raise ManifestValidationError("Every video_id must be non-empty.")
    if result["video_id"].duplicated().any():
        duplicates = result.loc[result["video_id"].duplicated(), "video_id"].tolist()
        raise ManifestValidationError(f"Duplicate video_id values: {duplicates}")

    for row_index, row in result.iterrows():
        video_path = Path(row["video_path"])
        if not video_path.is_file():
            raise ManifestValidationError(f"video_path at row {row_index} is missing: {video_path}")
        actions = row["actions"]
        is_unlabeled = actions is None or (
            not isinstance(actions, (list, tuple, set)) and pd.isna(actions)
        )
        if is_unlabeled:
            if require_labels:
                raise ManifestValidationError(f"actions is None at labeled row {row_index}.")
        elif not isinstance(actions, (list, tuple, set)) or not all(
            isinstance(action, str) and action.strip() for action in actions
        ):
            raise ManifestValidationError(
                f"actions at row {row_index} must be None or a collection of non-empty strings."
            )
        if require_groups and (
            pd.isna(row["recording_group"]) or not str(row["recording_group"]).strip()
        ):
            raise ManifestValidationError(f"recording_group is missing at row {row_index}.")

    return result


def validate_per_chimp_manifest(
    manifest: pd.DataFrame,
    *,
    valid_action_ids: Iterable[int] | None = None,
    allowed_splits: Sequence[str] = ("train", "val", "test"),
    path_root: str | Path | None = None,
    require_video_paths: bool = False,
) -> pd.DataFrame:
    """Validate and normalise the common per-chimp manifest contract.

    The returned copy has numeric centre frames, float ``xyxy`` boxes, sorted
    integer action IDs, and list-valued action names. Portable relative video
    paths are allowed. Set ``require_video_paths`` and optionally ``path_root``
    when the caller needs to verify that every referenced video exists.
    """

    if not isinstance(manifest, pd.DataFrame):
        raise ManifestValidationError("manifest must be a pandas DataFrame.")
    missing = set(_PER_CHIMP_COLUMNS) - set(manifest.columns)
    if missing:
        raise ManifestValidationError(
            f"Per-chimp manifest is missing required columns: {sorted(missing)}"
        )
    if manifest.empty:
        raise ManifestValidationError("Per-chimp manifest contains no samples.")

    result = manifest.copy()
    for column in ("sample_id", "video_id", "video_path", "chimp_id", "split"):
        if result[column].isna().any() or (result[column].astype(str).str.strip() == "").any():
            raise ManifestValidationError(f"Every {column} value must be non-empty.")
        result[column] = result[column].astype(str)

    if result["sample_id"].duplicated().any():
        duplicates = result.loc[result["sample_id"].duplicated(), "sample_id"].head(5).tolist()
        raise ManifestValidationError(f"Duplicate sample_id values: {duplicates}")

    allowed = set(map(str, allowed_splits))
    unexpected_splits = sorted(set(result["split"]) - allowed)
    if unexpected_splits:
        raise ManifestValidationError(f"Unexpected split names: {unexpected_splits}")

    valid_ids = None if valid_action_ids is None else {int(value) for value in valid_action_ids}
    root = Path(path_root) if path_root is not None else None
    normalised_boxes: list[list[float]] = []
    normalised_ids: list[list[int]] = []
    normalised_actions: list[list[str]] = []
    normalised_frames: list[int] = []

    for row_index, row in result.iterrows():
        centre_frame = row["centre_frame"]
        if isinstance(centre_frame, bool):
            raise ManifestValidationError(f"centre_frame at row {row_index} must be an integer.")
        try:
            numeric_frame = int(centre_frame)
        except (TypeError, ValueError) as exc:
            raise ManifestValidationError(
                f"centre_frame at row {row_index} must be an integer."
            ) from exc
        if numeric_frame < 0 or float(centre_frame) != numeric_frame:
            raise ManifestValidationError(
                f"centre_frame at row {row_index} must be a non-negative integer."
            )
        normalised_frames.append(numeric_frame)

        box = row["bbox_xyxy"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ManifestValidationError(
                f"bbox_xyxy at row {row_index} must contain four values."
            )
        try:
            numeric_box = [float(value) for value in box]
        except (TypeError, ValueError) as exc:
            raise ManifestValidationError(
                f"bbox_xyxy at row {row_index} must be numeric."
            ) from exc
        if numeric_box[2] <= numeric_box[0] or numeric_box[3] <= numeric_box[1]:
            raise ManifestValidationError(
                f"bbox_xyxy at row {row_index} has non-positive area."
            )
        normalised_boxes.append(numeric_box)

        action_ids = row["action_ids"]
        if not isinstance(action_ids, (list, tuple, set)):
            raise ManifestValidationError(
                f"action_ids at row {row_index} must be a collection."
            )
        row_ids: list[int] = []
        for action_id in action_ids:
            if isinstance(action_id, bool):
                raise ManifestValidationError(
                    f"action_ids at row {row_index} contains a boolean."
                )
            try:
                numeric_id = int(action_id)
            except (TypeError, ValueError) as exc:
                raise ManifestValidationError(
                    f"action_ids at row {row_index} contains a non-integer value."
                ) from exc
            if float(action_id) != numeric_id:
                raise ManifestValidationError(
                    f"action_ids at row {row_index} contains a non-integer value."
                )
            if valid_ids is not None and numeric_id not in valid_ids:
                raise ManifestValidationError(
                    f"action_ids at row {row_index} contains unknown ID {numeric_id}."
                )
            row_ids.append(numeric_id)
        normalised_ids.append(sorted(set(row_ids)))

        actions = row["actions"]
        if not isinstance(actions, (list, tuple, set)) or not all(
            isinstance(action, str) and action.strip() for action in actions
        ):
            raise ManifestValidationError(
                f"actions at row {row_index} must be a collection of non-empty strings."
            )
        normalised_actions.append([str(action).strip() for action in actions])

        if require_video_paths:
            video_path = Path(row["video_path"])
            resolved = video_path if video_path.is_absolute() or root is None else root / video_path
            if not resolved.is_file():
                raise ManifestValidationError(
                    f"video_path at row {row_index} is missing: {resolved}"
                )

    result["centre_frame"] = normalised_frames
    result["bbox_xyxy"] = normalised_boxes
    result["action_ids"] = normalised_ids
    result["actions"] = normalised_actions
    if result.groupby("video_id")["split"].nunique().max() != 1:
        raise ManifestValidationError("Samples from the same video occur in multiple splits.")
    return result


def load_per_chimp_manifest(
    path: str | Path,
    *,
    valid_action_ids: Iterable[int] | None = None,
    path_root: str | Path | None = None,
    require_video_paths: bool = False,
    validate: bool = True,
    require_current_format: bool = False,
) -> pd.DataFrame:
    """Load a per-chimp CSV and restore its JSON-encoded list columns.

    Set ``require_current_format`` for reusable caches. It rejects manifests
    created before the raw-zero-based/canonical-one-based label boundary was
    made explicit, so silently mislabelled cached CSVs cannot be reused.
    """

    manifest_path = _require_file(path, "Per-chimp manifest")
    if require_current_format:
        metadata_path = Path(f"{manifest_path}{_PER_CHIMP_MANIFEST_METADATA_SUFFIX}")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ManifestValidationError(
                f"Per-chimp manifest metadata is missing: {metadata_path}"
            ) from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestValidationError(
                f"Per-chimp manifest metadata is invalid: {metadata_path}"
            ) from exc
        if not isinstance(metadata, Mapping):
            raise ManifestValidationError(
                f"Per-chimp manifest metadata must be an object: {metadata_path}"
            )
        if metadata.get("format_version") != PER_CHIMP_MANIFEST_FORMAT_VERSION:
            raise ManifestValidationError(
                "Per-chimp manifest uses an obsolete format version; rebuild it "
                "from the raw ChimpACT annotations."
            )
        if metadata.get("raw_behavior_encoding") != _CHIMPACT_BEHAVIOR_ENCODING:
            raise ManifestValidationError(
                "Per-chimp manifest has an incompatible raw-behavior encoding; "
                "rebuild it from the raw ChimpACT annotations."
            )
    manifest = pd.read_csv(manifest_path)
    for column in _PER_CHIMP_LIST_COLUMNS:
        if column not in manifest.columns:
            raise ManifestValidationError(f"Per-chimp manifest is missing column {column!r}.")
        restored: list[list[Any]] = []
        for row_index, value in manifest[column].items():
            if isinstance(value, list):
                restored.append(value)
                continue
            try:
                decoded = json.loads(value)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ManifestValidationError(
                    f"{column} at row {row_index} is not a JSON list."
                ) from exc
            if not isinstance(decoded, list):
                raise ManifestValidationError(
                    f"{column} at row {row_index} is not a JSON list."
                )
            restored.append(decoded)
        manifest[column] = restored
    if not validate:
        return manifest
    return validate_per_chimp_manifest(
        manifest,
        valid_action_ids=valid_action_ids,
        path_root=path_root,
        require_video_paths=require_video_paths,
    )


def save_per_chimp_manifest(
    manifest: pd.DataFrame,
    path: str | Path,
    *,
    valid_action_ids: Iterable[int] | None = None,
    validate: bool = True,
) -> Path:
    """Save a versioned per-chimp manifest with stable list-column encoding."""

    frame = (
        validate_per_chimp_manifest(manifest, valid_action_ids=valid_action_ids)
        if validate
        else manifest.copy()
    )
    for column in _PER_CHIMP_LIST_COLUMNS:
        if column not in frame.columns:
            raise ManifestValidationError(f"Per-chimp manifest is missing column {column!r}.")
        frame[column] = frame[column].map(json.dumps)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    metadata_path = Path(f"{destination}{_PER_CHIMP_MANIFEST_METADATA_SUFFIX}")
    metadata_path.write_text(
        json.dumps(
            {
                "format_version": PER_CHIMP_MANIFEST_FORMAT_VERSION,
                "raw_behavior_encoding": _CHIMPACT_BEHAVIOR_ENCODING,
                "manifest_action_ids": "one-based action_list.txt IDs",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def audit_manifest_splits(
    manifest: pd.DataFrame,
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    examples_limit: int = 3,
) -> pd.DataFrame:
    """Report video, chimp-track, and recording-session overlap by split pair."""

    if examples_limit < 0:
        raise ValueError("examples_limit must be non-negative.")
    required = {"split", "video_id", "chimp_id"}
    missing = required - set(manifest.columns)
    if missing:
        raise ManifestValidationError(f"Manifest is missing audit columns: {sorted(missing)}")

    audit = manifest.loc[:, ["split", "video_id", "chimp_id"]].copy()
    audit["recording_group"] = audit["video_id"].astype(str).map(
        recording_group_from_video_id
    )
    rows: list[dict[str, object]] = []
    for left_index, left_split in enumerate(splits):
        for right_split in splits[left_index + 1 :]:
            for unit, column in (
                ("video", "video_id"),
                ("chimp ID", "chimp_id"),
                ("recording group", "recording_group"),
            ):
                left = set(audit.loc[audit["split"] == left_split, column].astype(str))
                right = set(audit.loc[audit["split"] == right_split, column].astype(str))
                overlap = sorted(left & right)
                rows.append(
                    {
                        "split_pair": f"{left_split} vs {right_split}",
                        "unit": unit,
                        "overlap_count": len(overlap),
                        "examples": "; ".join(overlap[:examples_limit]),
                    }
                )
    return pd.DataFrame(rows, columns=["split_pair", "unit", "overlap_count", "examples"])


def summarize_action_support(
    manifest: pd.DataFrame,
    action_info: pd.DataFrame,
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    train_split: str = "train",
    min_train_positives: int = 20,
) -> pd.DataFrame:
    """Count per-action positives and attach a compact support-status label."""

    if min_train_positives < 1:
        raise ValueError("min_train_positives must be at least one.")
    if train_split not in splits:
        raise ValueError("train_split must be included in splits.")
    if "action_ids" not in manifest.columns:
        raise ManifestValidationError("Manifest is missing action_ids.")
    required_info = {"action_id", "action"}
    missing_info = required_info - set(action_info.columns)
    if missing_info:
        raise ManifestValidationError(
            f"action_info is missing required columns: {sorted(missing_info)}"
        )

    rows: list[dict[str, object]] = []
    for info in action_info.loc[:, ["action_id", "action"]].itertuples(index=False):
        action_id = int(info.action_id)
        counts = {
            split: int(
                manifest.loc[manifest["split"] == split, "action_ids"]
                .map(lambda values, target=action_id: target in values)
                .sum()
            )
            for split in splits
        }
        train_count = counts[train_split]
        evaluation_counts = [count for split, count in counts.items() if split != train_split]
        if train_count == 0:
            status = "no train positives"
        elif train_count < min_train_positives:
            status = "low train support"
        elif any(count == 0 for count in evaluation_counts):
            status = "missing evaluation positives"
        else:
            status = "supported"
        row: dict[str, object] = {"action_id": action_id, "action": str(info.action)}
        row.update({f"{split}_positives": counts[split] for split in splits})
        row["support_status"] = status
        rows.append(row)
    return pd.DataFrame(rows)
