"""ChimpACT-specific annotation parsing and video-manifest construction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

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


@dataclass(frozen=True)
class ChimpACTManifestResult:
    """A matched manifest plus diagnostics which must be reviewed by callers."""

    manifest: pd.DataFrame
    unmatched_video_files: tuple[Path, ...]
    unmatched_label_files: tuple[Path, ...]
    unknown_behavior_ids: Counter[int]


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


def _as_behavior_id(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def extract_chimpact_actions(
    label_path: str | Path, action_map: Mapping[int, Mapping[str, str]]
) -> tuple[list[str], Counter[int]]:
    """Extract unique action names and unknown behaviour-ID counts from one JSON.

    Only behaviour fields are interpreted. Object category_id is intentionally
    ignored. Behaviour ID 0 is ChimpACT background and is ignored. The second
    returned value explicitly reports numeric behaviour IDs absent from
    action_map. Unknown IDs do not become labels.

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
            behavior_id = _as_behavior_id(value)
            if behavior_id is not None:
                if behavior_id == 0:
                    continue
                action = action_map.get(behavior_id)
                if action is None:
                    unknown_ids[behavior_id] += 1
                else:
                    actions.add(action["name"])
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


def _recording_group(video_id: str) -> str:
    match = _CLIP_RE.fullmatch(video_id)
    return match.group("group") if match else video_id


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
                "recording_group": _recording_group(video_id),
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
