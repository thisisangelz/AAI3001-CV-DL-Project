from __future__ import annotations

import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

REPO_ROOT = Path.cwd()

HARMONISATION_DIR = REPO_ROOT / "dataset_harmonisation"
OUTPUT_DIR = REPO_ROOT / "manual_mapping_review"

N_VIDEOS_PER_LABEL = 3
RANDOM_SEED = 42

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}

# Local canonical annotation files.
# These may be gitignored, but they should still exist locally.
ANNOTATION_FILES = {
    "ChimpACT": HARMONISATION_DIR / "chimpact_chimp_annotations.csv",
    "PanAf500": HARMONISATION_DIR / "panaf500_chimp_annotations.csv",
    "ChimpBehave": HARMONISATION_DIR / "chimpbehave_canonical_annotations.csv",
}

# Local video roots.
# Codex should adjust these ONLY if your actual local structure differs.
VIDEO_ROOTS = {
    "ChimpACT": REPO_ROOT / "data" / "ChimpACT_release_v1" / "videos_full",
    "PanAf500": REPO_ROOT / "data" / "PanAf500" / "videos",
    "ChimpBehave": REPO_ROOT / "data" / "chimpbehave" / "original",
}

# Candidate mapping relationships already identified during harmonisation.
# Do NOT invent additional mappings here without manual review.
CANDIDATE_MAPPINGS = {
    "horizontal_locomotion": {
        "suggested_status": "ACCEPT",
        "labels": {
            "ChimpACT": ["moving"],
            "PanAf500": ["walking", "running"],
            "ChimpBehave": ["walking", "running"],
        },
    },

    "vertical_locomotion": {
        "suggested_status": "ACCEPT",
        "labels": {
            "ChimpACT": ["climbing"],
            "PanAf500": ["climbing_up", "climbing_down"],
            "ChimpBehave": ["climbing_up", "climbing_down"],
        },
    },

    "hanging": {
        "suggested_status": "ACCEPT",
        "labels": {
            "PanAf500": ["hanging"],
            "ChimpBehave": ["hanging"],
        },
    },

    "stationary_posture": {
        "suggested_status": "REVIEW",
        "labels": {
            "ChimpACT": ["resting"],
            "PanAf500": ["sitting", "standing"],
            "ChimpBehave": ["sitting", "standing"],
        },
    },
}


# ============================================================
# COLUMN DISCOVERY
# ============================================================

COLUMN_ALIASES = {
    "action": [
        "original_action",
        "action",
        "actions",
        "behaviour",
        "behavior",
        "behaviours",
        "behaviors",
        "action_name",
        "behavior_name",
        "behaviour_name",
        "label",
        "labels",
    ],

    "video": [
        "source_video_path",
        "video_path",
        "source_video",
        "video",
        "video_file",
        "video_filename",
        "filename",
        "file_name",
        "clip",
        "clip_name",
        "video_id",
        "sequence",
        "sequence_id",
    ],

    "frame": [
        "frame",
        "frame_id",
        "frame_idx",
        "frame_index",
        "frame_number",
        "frame_no",
    ],

    "timestamp": ["timestamp", "timestamp_seconds", "time_seconds"],

    "fps": [
        "fps",
        "video_fps",
        "frame_rate",
        "framerate",
    ],

    "bbox": [
        "bbox",
        "bounding_box",
        "bbox_xyxy",
        "bbox_xywh",
    ],

    "annotation_id": [
        "source_annotation_id",
        "annotation_id",
        "ann_id",
        "bbox_id",
        "bbox_id_ori",
        "track_id",
    ],
}


def find_column(df: pd.DataFrame, category: str) -> str | None:
    lookup = {c.lower(): c for c in df.columns}

    for alias in COLUMN_ALIASES[category]:
        if alias.lower() in lookup:
            return lookup[alias.lower()]

    return None


# ============================================================
# ACTION PARSING
# ============================================================

def parse_actions(value) -> list[str]:
    """
    Converts action cells into a list while preserving normal action names.

    Supports:
      moving
      ['moving', 'touching']
      moving;touching
      moving|touching
    """
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return [str(x).strip() for x in value]

    text = str(value).strip()

    # Try JSON/Python-like list.
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
        except Exception:
            pass

    for separator in [";", "|"]:
        if separator in text:
            return [x.strip() for x in text.split(separator) if x.strip()]

    return [text]


def row_contains_action(row, action_col: str, target_action: str) -> bool:
    actions = parse_actions(row[action_col])
    return target_action.lower() in {x.lower() for x in actions}


def valid_temporal_number(value, *, integer: bool = False) -> float | None:
    """Zero is valid; missing, negative, infinite and fractional frames are not."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0 or (integer and not number.is_integer()):
        return None
    return number


def representative_annotation(items, frame_col, timestamp_col):
    """Choose the lower observed median row, never an invented midpoint.

    All matching rows for this action/video participate, including frame 0 and
    repeated annotations. Equal temporal values retain canonical source order.
    """
    if not items:
        raise ValueError("No matching annotations for selected video/action")
    for column, integer in [(frame_col, True), (timestamp_col, False)]:
        if column is None:
            continue
        eligible = []
        for position, item in enumerate(items):
            value = valid_temporal_number(item[1][column], integer=integer)
            if value is not None:
                eligible.append((value, position, item))
        if eligible:
            eligible.sort(key=lambda item: (item[0], item[1]))
            return eligible[(len(eligible) - 1) // 2][2]
    raise ValueError("Matching annotations have no valid frame or timestamp")


def reference_record(dataset, common_action, source_label, status, item, destination, columns):
    idx, row, source_video = item
    frame_col, fps_col, bbox_col, annotation_col, action_col, timestamp_col = columns
    number = valid_temporal_number(row[frame_col], integer=True) if frame_col else None
    frame = int(number) if number is not None else ""
    fps = ""
    if fps_col is not None:
        value = valid_temporal_number(row[fps_col])
        if value is not None and value > 0:
            fps = value
    timestamp = ""
    if isinstance(frame, int) and isinstance(fps, float) and fps > 0:
        timestamp = round(frame / fps, 3)
    # Approved canonical timestamp fallback, including a legitimate zero.
    if timestamp == "" and timestamp_col is not None:
        value = valid_temporal_number(row[timestamp_col])
        if value is not None:
            timestamp = round(value, 3)
    bbox = str(row[bbox_col]) if bbox_col is not None and not pd.isna(row[bbox_col]) else ""
    annotation_id = str(row[annotation_col]) if annotation_col is not None and not pd.isna(row[annotation_col]) else ""
    return dict(candidate_common_action=common_action, suggested_status=status, dataset=dataset,
        original_action=source_label, all_original_actions=";".join(parse_actions(row[action_col])),
        source_video=str(source_video), copied_video=str(destination.relative_to(OUTPUT_DIR)),
        frame=frame, fps=fps, timestamp_seconds=timestamp, annotation_id=annotation_id,
        bbox=bbox, annotation_row_index=idx)


def refresh_label_references():
    """Update representative rows only; preserve videos and reviewer decisions."""
    validate_chimpact_index_mapping()
    reference_path = OUTPUT_DIR / "label_reference.csv"
    with reference_path.open(encoding="utf-8-sig", newline="") as stream:
        previous = list(csv.DictReader(stream))
    rebuilt = []
    for dataset, annotation_path in ANNOTATION_FILES.items():
        df = pd.read_csv(annotation_path, low_memory=False)
        action_col = find_column(df, "action")
        video_col = find_column(df, "video")
        frame_col = find_column(df, "frame")
        timestamp_col = find_column(df, "timestamp")
        if action_col is None or video_col is None:
            raise ValueError(f"Missing required canonical columns for {dataset}")
        columns = (frame_col, find_column(df, "fps"), find_column(df, "bbox"),
                   find_column(df, "annotation_id"), action_col, timestamp_col)
        video_stems = df[video_col].map(lambda value: Path(str(value)).stem.casefold())
        for old in (r for r in previous if r["dataset"] == dataset):
            common, action = old["candidate_common_action"], old["original_action"]
            assert action in CANDIDATE_MAPPINGS[common]["labels"].get(dataset, [])
            assert old["suggested_status"] == CANDIDATE_MAPPINGS[common]["suggested_status"]
            video = Path(old["source_video"])
            matching = df[video_stems == video.stem.casefold()]
            matching = matching[matching.apply(lambda row: row_contains_action(row, action_col, action), axis=1)]
            items = [(idx, row, video) for idx, row in matching.iterrows()]
            item = representative_annotation(items, frame_col, timestamp_col)
            destination = OUTPUT_DIR / old["copied_video"]
            if not video.is_file() or not destination.is_file():
                raise FileNotFoundError(f"Existing selected source/copy missing: {video}")
            rebuilt.append(reference_record(dataset, common, action, old["suggested_status"], item, destination, columns))
    # Keep the reference-file ordering as well as the already selected videos.
    keyed = {(r["dataset"], r["original_action"], r["candidate_common_action"], r["source_video"]):r for r in rebuilt}
    rebuilt = [keyed[r["dataset"],r["original_action"],r["candidate_common_action"],r["source_video"]] for r in previous]
    pd.DataFrame(rebuilt).to_csv(reference_path, index=False)
    print(f"Updated {len(rebuilt)} median representative rows; no videos recopied or review templates rewritten.")


# ============================================================
# CHIMPACT INDEXING BUG SAFEGUARD
# ============================================================

def validate_chimpact_index_mapping() -> None:
    """
    Prevents the historical ChimpACT zero-based indexing bug from
    contaminating the review package.
    """

    mapping_path = HARMONISATION_DIR / "chimpact_action_id_mapping.csv"

    if not mapping_path.exists():
        raise FileNotFoundError(
            "Missing corrected ChimpACT mapping file:\n"
            f"{mapping_path}\n\n"
            "Do NOT continue using an old ChimpACT parser."
        )

    df = pd.read_csv(mapping_path)

    # Try to locate ID and action-name columns.
    id_candidates = [
        "raw_action_id",
        "raw_behavior_id",
        "raw_behaviour_id",
        "raw_id",
        "behavior_id",
        "behaviour_id",
        "id",
    ]

    name_candidates = [
        "original_action",
        "action",
        "action_name",
        "behavior",
        "behaviour",
        "label",
    ]

    id_col = None
    name_col = None

    lower_cols = {c.lower(): c for c in df.columns}

    for c in id_candidates:
        if c.lower() in lower_cols:
            id_col = lower_cols[c.lower()]
            break

    for c in name_candidates:
        if c.lower() in lower_cols:
            name_col = lower_cols[c.lower()]
            break

    if id_col is None or name_col is None:
        raise RuntimeError(
            "Could not automatically identify ChimpACT ID/action columns in:\n"
            f"{mapping_path}\n"
            f"Columns found: {list(df.columns)}"
        )

    expected = {
        0: "moving",
        1: "climbing",
        2: "resting",
        22: "displaying",
    }

    observed = {}

    for raw_id, expected_name in expected.items():
        matches = df[df[id_col].astype(str) == str(raw_id)]

        if matches.empty:
            raise RuntimeError(
                f"ChimpACT validation FAILED: raw ID {raw_id} missing."
            )

        actual = str(matches.iloc[0][name_col]).strip().lower()
        observed[raw_id] = actual

        if actual != expected_name:
            raise RuntimeError(
                "\nChimpACT INDEX VALIDATION FAILED\n"
                f"Raw ID {raw_id}: expected '{expected_name}', "
                f"found '{actual}'.\n\n"
                "STOPPING to avoid reproducing the historical indexing bug."
            )

    print("ChimpACT indexing validation PASS:")
    for raw_id, action in observed.items():
        print(f"  {raw_id:>2} -> {action}")


# ============================================================
# VIDEO INDEX
# ============================================================

def build_video_index(root: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """
    Builds indexes by full filename and by stem.
    """

    if not root.exists():
        raise FileNotFoundError(f"Video root does not exist: {root}")

    by_name: dict[str, Path] = {}
    by_stem: dict[str, list[Path]] = {}

    print(f"Indexing videos under: {root}")

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        by_name.setdefault(path.name.lower(), path)
        by_stem.setdefault(path.stem.lower(), []).append(path)

    print(f"  Found {len(by_name):,} video filenames.")

    return by_name, by_stem


def resolve_video(
    value,
    root: Path,
    by_name: dict[str, Path],
    by_stem: dict[str, list[Path]],
) -> Path | None:

    if pd.isna(value):
        return None

    raw = str(value).strip()

    # 1. Path stored directly in annotation.
    candidate = Path(raw)

    if candidate.exists() and candidate.is_file():
        return candidate.resolve()

    # 2. Relative to dataset root.
    candidate = root / raw

    if candidate.exists() and candidate.is_file():
        return candidate.resolve()

    # 3. Match filename.
    basename = Path(raw).name.lower()

    if basename in by_name:
        return by_name[basename]

    # 4. Match stem.
    stem = Path(raw).stem.lower()

    matches = by_stem.get(stem, [])

    if len(matches) == 1:
        return matches[0]

    # 5. Some annotations omit the extension.
    for ext in VIDEO_EXTENSIONS:
        name = (Path(raw).name + ext).lower()

        if name in by_name:
            return by_name[name]

    return None


# ============================================================
# COPYING
# ============================================================

def safe_copy_video(
    dataset: str,
    source: Path,
    destination_root: Path,
) -> Path:

    dataset_dir = destination_root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)

    destination = dataset_dir / source.name

    # If same filename refers to different paths, avoid overwrite.
    if destination.exists():
        try:
            if destination.stat().st_size == source.stat().st_size:
                return destination
        except OSError:
            pass

        destination = dataset_dir / f"{source.stem}__{abs(hash(str(source))) % 100000}{source.suffix}"

    shutil.copy2(source, destination)

    return destination


# ============================================================
# README / REVIEW FILES
# ============================================================

def create_readme() -> None:
    text = """# Manual Dataset Label Mapping Review

This folder contains selected original videos from ChimpACT, PanAf500 and
ChimpBehave for reviewing proposed cross-dataset action mappings.

## What to do

1. Open `manual_mapping_template.csv`.
2. Choose one candidate common action.
3. Look up examples in `label_reference.csv`.
4. Open the corresponding video in `videos/`.
5. Jump to the listed timestamp/frame where available.
6. Compare examples from the different datasets.
7. Record `ACCEPT`, `REVIEW`, or `REJECT` in `manual_mapping_template.csv`.
8. Add a short reason where the decision is not obvious.

Each reference uses the lower observed median matching frame, or the median
timestamp if no valid frames exist. This is an actual annotation row, not an
interpolated midpoint. Frame/timestamp 0 remains legitimate and is never excluded
just because it is zero. See `MEDIAN_REFERENCE_REPORT.md` for the latest audit.

## Decision meanings

### ACCEPT
The original label is sufficiently compatible with the proposed common/coarse
class for this project.

### REVIEW
The relationship is plausible but semantically uncertain.

### REJECT
The mapping would incorrectly combine different actions or behavioural concepts.

## Important rules

Visual similarity alone is not enough to merge labels.

Consider:

- behaviour meaning;
- posture versus behavioural state;
- movement direction;
- social role;
- label granularity;
- annotation protocol.

Original dataset labels must always be preserved.

`resting` must NOT automatically be treated as equivalent to `sitting` or
`standing`.

`hanging` must remain separate from `climbing`.

A behaviour missing from a dataset taxonomy does NOT automatically mean the
behaviour is absent. It may simply not have been annotated.

## ChimpACT indexing

The ChimpACT examples in this folder must use the corrected zero-based mapping:

- raw 0 = moving
- raw 1 = climbing
- raw 2 = resting
- raw 22 = displaying

The historical shifted-label parser must not be used.
"""

    (OUTPUT_DIR / "README.md").write_text(text, encoding="utf-8")


def create_mapping_template() -> None:
    rows = []

    for common_action, info in CANDIDATE_MAPPINGS.items():
        for dataset, labels in info["labels"].items():
            for label in labels:
                rows.append(
                    {
                        "candidate_common_action": common_action,
                        "dataset": dataset,
                        "original_action": label,
                        "suggested_status": info["suggested_status"],
                        "reviewer_decision": "",
                        "reviewer_name": "",
                        "reason": "",
                        "notes": "",
                    }
                )

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "manual_mapping_template.csv",
        index=False,
    )


def copy_taxonomy_files() -> None:
    taxonomy_dir = OUTPUT_DIR / "taxonomy"
    taxonomy_dir.mkdir(parents=True, exist_ok=True)

    names = [
        "candidate_common_actions_3datasets.csv",
        "action_taxonomy_comparison_3datasets.csv",
        "chimpbehave_panaf500_action_comparison.csv",
        "dataset_label_availability_3datasets.csv",
    ]

    for name in names:
        source = HARMONISATION_DIR / name

        if source.exists():
            shutil.copy2(source, taxonomy_dir / name)
        else:
            print(f"WARNING: taxonomy file not found: {source}")


# ============================================================
# MAIN SELECTION LOGIC
# ============================================================

def main() -> None:
    random.seed(RANDOM_SEED)

    print("=" * 70)
    print("BUILDING MANUAL MAPPING REVIEW FOLDER")
    print("=" * 70)

    # --------------------------------------------------------
    # Critical safeguard
    # --------------------------------------------------------

    validate_chimpact_index_mapping()

    # --------------------------------------------------------
    # Prepare output
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        print(f"\nOutput folder already exists:\n{OUTPUT_DIR}")
        print("Existing files will not be blindly deleted.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    videos_output = OUTPUT_DIR / "videos"
    videos_output.mkdir(parents=True, exist_ok=True)

    create_readme()
    create_mapping_template()
    copy_taxonomy_files()

    # --------------------------------------------------------
    # Index dataset videos
    # --------------------------------------------------------

    indexes = {}

    for dataset, root in VIDEO_ROOTS.items():
        indexes[dataset] = build_video_index(root)

    reference_rows = []
    copied_sources: set[tuple[str, str]] = set()

    # --------------------------------------------------------
    # Process datasets
    # --------------------------------------------------------

    for dataset, annotation_path in ANNOTATION_FILES.items():

        print("\n" + "=" * 70)
        print(dataset)
        print("=" * 70)

        if not annotation_path.exists():
            raise FileNotFoundError(
                f"Missing canonical annotation file for {dataset}:\n"
                f"{annotation_path}"
            )

        df = pd.read_csv(annotation_path, low_memory=False)

        action_col = find_column(df, "action")
        video_col = find_column(df, "video")
        frame_col = find_column(df, "frame")
        timestamp_col = find_column(df, "timestamp")
        fps_col = find_column(df, "fps")
        bbox_col = find_column(df, "bbox")
        annotation_col = find_column(df, "annotation_id")

        if action_col is None:
            raise RuntimeError(
                f"{dataset}: could not find action column.\n"
                f"Columns: {list(df.columns)}"
            )

        if video_col is None:
            raise RuntimeError(
                f"{dataset}: could not find video column.\n"
                f"Columns: {list(df.columns)}"
            )

        print(f"Action column: {action_col}")
        print(f"Video column:  {video_col}")
        print(f"Frame column:  {frame_col}")
        print(f"FPS column:    {fps_col}")

        by_name, by_stem = indexes[dataset]
        root = VIDEO_ROOTS[dataset]

        # Find mappings involving this dataset.
        mapping_targets = []

        for common_action, info in CANDIDATE_MAPPINGS.items():
            for source_label in info["labels"].get(dataset, []):
                mapping_targets.append(
                    (
                        common_action,
                        source_label,
                        info["suggested_status"],
                    )
                )

        for common_action, source_label, status in mapping_targets:

            print(f"\nSelecting {dataset}: {source_label}")

            matching = df[
                df.apply(
                    lambda row: row_contains_action(
                        row,
                        action_col,
                        source_label,
                    ),
                    axis=1,
                )
            ].copy()

            if matching.empty:
                print(
                    f"  WARNING: no rows found for '{source_label}'."
                )
                continue

            # Resolve videos.
            candidates = []

            for idx, row in matching.iterrows():

                video = resolve_video(
                    row[video_col],
                    root,
                    by_name,
                    by_stem,
                )

                if video is None:
                    continue

                candidates.append((idx, row, video))

            # Keep unique source videos.
            unique = {}
            video_matches = {}
            for item in candidates:
                video = item[2]
                unique.setdefault(str(video.resolve()), item)
                video_matches.setdefault(str(video.resolve()), []).append(item)

            candidate_list = list(unique.values())

            random.shuffle(candidate_list)

            selected = candidate_list[:N_VIDEOS_PER_LABEL]

            print(
                f"  Annotation rows: {len(matching):,}\n"
                f"  Resolved unique videos: {len(candidate_list):,}\n"
                f"  Selected: {len(selected)}"
            )

            for idx, row, source_video in selected:

                idx, row, source_video = representative_annotation(
                    video_matches[str(source_video.resolve())], frame_col, timestamp_col
                )

                key = (dataset, str(source_video.resolve()))

                destination = safe_copy_video(
                    dataset,
                    source_video,
                    videos_output,
                )

                copied_sources.add(key)

                reference_rows.append(reference_record(
                    dataset, common_action, source_label, status, (idx, row, source_video), destination,
                    (frame_col, fps_col, bbox_col, annotation_col, action_col, timestamp_col)
                ))

    # --------------------------------------------------------
    # Save reference table
    # --------------------------------------------------------

    reference_df = pd.DataFrame(reference_rows)

    reference_path = OUTPUT_DIR / "label_reference.csv"
    reference_df.to_csv(reference_path, index=False)

    # --------------------------------------------------------
    # Basic summary
    # --------------------------------------------------------

    total_size = sum(
        p.stat().st_size
        for p in OUTPUT_DIR.rglob("*")
        if p.is_file()
    )

    total_gb = total_size / (1024 ** 3)

    report = f"""# Manual Mapping Review Package Generation Report

## Summary

- Candidate common actions: {len(CANDIDATE_MAPPINGS)}
- Source-label relationships: {sum(len(v["labels"].get(d, [])) for v in CANDIDATE_MAPPINGS.values() for d in v["labels"])}
- Reference rows: {len(reference_rows)}
- Unique source videos copied: {len(copied_sources)}
- Package size: {total_gb:.2f} GB
- Sampling seed: {RANDOM_SEED}
- Requested videos per source label: {N_VIDEOS_PER_LABEL}

## ChimpACT indexing safeguard

Validation was performed before video selection.

Required mapping:

- raw 0 -> moving
- raw 1 -> climbing
- raw 2 -> resting
- raw 22 -> displaying

The script aborts if this validation fails.

## Important

No cross-dataset mappings were automatically applied.

The selected videos are reference material only.

Final mapping decisions must be entered manually in:

`manual_mapping_template.csv`
"""

    (OUTPUT_DIR / "GENERATION_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)

    print(f"\nReview folder:\n{OUTPUT_DIR.resolve()}")
    print(f"\nUnique videos copied: {len(copied_sources)}")
    print(f"Reference entries: {len(reference_rows)}")
    print(f"Approximate folder size: {total_gb:.2f} GB")

    print(
        "\nOpen label_reference.csv to see the exact "
        "frame/timestamp associated with each action."
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh-references"]:
        refresh_label_references()
    elif sys.argv[1:]:
        raise SystemExit("Usage: build_manual_mapping_review_folder.py [--refresh-references]")
    else:
        main()
