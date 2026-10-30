import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import av

from add_review_boxes import (
    load_boxes,
    original_crop,
    render_video,
    video_info,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit_work/chimpbehave_difficulty"

SPLIT_PREFIX = (
    "chimpbehave/official_metadata/"
    "cross_validation_annotations/chimpbehave/"
)

ADDITIONAL_FIELDS = [
    "split_protocol",
    "fold_1_split",
    "fold_2_split",
    "fold_3_split",
    "fold_4_split",
    "fold_5_split",
    "validation_split_status",
    "model_failure_verified",
    "view_obstructed",
    "problem_types",
    "clip_video",
    "context_video",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames


def save_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_splits(archive):
    assignments = {}

    for fold in range(1, 6):
        by_split = {}

        for split in ("train", "test"):
            member = SPLIT_PREFIX + f"CB_{split}_cv{fold}.txt"
            entries = set()

            for line in archive.read(member).decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                filename, label_id = line.rsplit(None, 1)
                int(label_id)
                entries.add(filename)

            by_split[split] = entries

        if by_split["train"] & by_split["test"]:
            raise ValueError(f"Filename overlap within official fold {fold}.")

        assignments[fold] = {
            name: split
            for split, names in by_split.items()
            for name in names
        }

    return assignments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    av.codec.Codec("libx264", "w")

    selection_csv = AUDIT_DIR / "difficulty_review_20.csv"
    selection_json = AUDIT_DIR / "difficulty_review_selection.json"
    measurements = AUDIT_DIR / "all_clip_measurements.csv"

    review_table = AUDIT_DIR / "difficulty_review_with_splits.csv"
    video_root = AUDIT_DIR / "review_videos"

    selected, original_fields = read_csv(selection_csv)
    selection = json.loads(selection_json.read_text(encoding="utf-8"))

    if hashlib.sha256(measurements.read_bytes()).hexdigest() != (
        selection["input_measurements_sha256"]
    ):
        raise ValueError("Measurements changed after review selection.")

    selected.sort(key=lambda row: int(row["review_number"]))

    if len(selected) != 20:
        raise ValueError("Expected 20 selected clips.")

    if [int(row["review_number"]) for row in selected] != list(range(1, 21)):
        raise ValueError("Expected unique review numbers 1–20.")

    if [row["clip_name"] for row in selected] != selection["selected_clip_names"]:
        raise ValueError("Checklist differs from the saved selection.")

    if len({row["original_segment"] for row in selected}) != 20:
        raise ValueError("Expected 20 distinct original segments.")

    # On reruns, preserve decisions from the expanded review table.
    previous_rows = {}
    if review_table.exists():
        previous, _ = read_csv(review_table)
        previous_rows = {row["clip_name"]: row for row in previous}

        if (
            len(previous) != 20
            or set(previous_rows) != {row["clip_name"] for row in selected}
        ):
            raise ValueError("Existing expanded table uses a different selection.")

    all_fields = original_fields + [
        field for field in ADDITIONAL_FIELDS
        if field not in original_fields
    ]

    table_rows = []

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names.")

        splits = load_splits(archive)

        # Validate requested ZIP paths before writing viewing copies.
        for row in selected:
            clip_name = row["clip_name"]
            segment = row["original_segment"]

            for name in (clip_name, segment):
                if "/" in name or "\\" in name or not name.endswith(".mp4"):
                    raise ValueError(f"Unexpected video filename: {name}")

            if row["zip_member"] != f"chimpbehave/miniclips/{clip_name}":
                raise ValueError("Unexpected miniclip path.")

            for member in (
                row["zip_member"],
                f"chimpbehave/original/{segment}",
                "chimpbehave/bboxes/"
                + segment.removesuffix(".mp4")
                + "_bboxes.json",
            ):
                archive.getinfo(member)

        for selected_row in selected:
            row = dict(selected_row)
            number = int(row["review_number"])
            filename = row["clip_name"]

            row["split_protocol"] = "official_ChimpBehave_five_folds"
            for fold in range(1, 6):
                row[f"fold_{fold}_split"] = splits[fold].get(
                    filename, "not_listed"
                )

            row["validation_split_status"] = (
                "not_provided_in_supplied_official_fold_files"
            )
            row["model_failure_verified"] = "not_evaluated"

            # Carry forward your manual entries without changing them.
            previous = previous_rows.get(filename, {})
            for field in (
                "warning_decision",
                "observed_problem",
                "notes",
                "view_obstructed",
                "problem_types",
            ):
                row[field] = previous.get(field, row.get(field, ""))

            folder = video_root / f"{number:02d}"
            if folder.resolve().parent != video_root.resolve():
                raise ValueError("Unexpected review output location.")

            folder.mkdir(parents=True, exist_ok=True)

            for name in (
                "clip.mp4",
                "context.mp4",
                "clip.boxed.tmp.mp4",
                "context.boxed.tmp.mp4",
                "instructions.txt",
            ):
                if (folder / name).is_symlink():
                    raise ValueError("Output files must not be symbolic links.")

            segment = row["original_segment"]
            start = int(row["clip_start_frame"])
            end = int(row["clip_end_frame"])

            boxes = load_boxes(archive, segment)
            if not (0 <= start <= end < len(boxes)) or end - start + 1 != 20:
                raise ValueError("Unexpected clip frame range.")

            clip_data = archive.read(row["zip_member"])
            if hashlib.sha256(clip_data).hexdigest() != row["content_sha256"]:
                raise ValueError(f"Clip differs from the scanned version: {filename}")

            context_data = archive.read(f"chimpbehave/original/{segment}")
            width, height, rate = video_info(context_data)
            clip_width, clip_height, clip_rate = video_info(clip_data)

            if (clip_width, clip_height) != (224, 224) or clip_rate != rate:
                raise ValueError("Unexpected miniclip properties.")

            crop = original_crop(boxes, start, end, width, height)

            print(f"Preparing review {number:02d}...", flush=True)

            staged_context = folder / "context.boxed.tmp.mp4"
            staged_clip = folder / "clip.boxed.tmp.mp4"

            render_video(
                context_data,
                staged_context,
                boxes,
                expected_frames=len(boxes),
                flagged_range=(start, end),
            )
            render_video(
                clip_data,
                staged_clip,
                boxes,
                expected_frames=20,
                frame_offset=start,
                crop=crop,
            )

            staged_context.replace(folder / "context.mp4")
            staged_clip.replace(folder / "clip.mp4")

            row["clip_video"] = (
                f"review_videos/{number:02d}/clip.mp4"
            )
            row["context_video"] = (
                f"review_videos/{number:02d}/context.mp4"
            )

            split_description = "\n".join(
                f"  Fold {fold}: {row[f'fold_{fold}_split']}"
                for fold in range(1, 6)
            )

            instructions = (
                f"DIFFICULTY REVIEW {number:02d}\n\n"
                f"Clip: {filename}\n"
                f"Existing action label: {row['existing_label']}\n"
                f"Primary warning: {row['primary_review_reason']}\n"
                f"Question: {row['review_question']}\n\n"
                f"Official split membership:\n{split_description}\n"
                "No separate validation split was supplied.\n\n"
                "Green box: annotated target, not model attention.\n"
                "Yellow strip in context.mp4: selected clip interval.\n"
                f"Context interval: {start / float(rate):.2f}–"
                f"{(end + 1) / float(rate):.2f} seconds.\n\n"
                "Judge the primary warning in warning_decision:\n"
                "  real_problem / acceptable / unclear\n\n"
                "Record any additional problems even when the primary "
                "warning is acceptable.\n"
                "view_obstructed: yes / no / unclear\n"
                "problem_types: use semicolon-separated terms such as:\n"
                "  overlapping_chimps; object_occlusion; self_occlusion;\n"
                "  target_cut_off; wrong_target_box; blur; poor_lighting;\n"
                "  action_transition; multiple_actions; label_concern; other\n\n"
                "Describe what you actually see in observed_problem.\n"
                "Use notes for context or uncertainty.\n"
                "A box touching an edge alone does not prove obstruction.\n"
                "Save decisions in difficulty_review_with_splits.csv.\n"
                "Actual model failure has not been measured.\n"
            )

            (folder / "instructions.txt").write_text(
                instructions, encoding="utf-8"
            )

            table_rows.append(row)

            print(
                f"Ready {number:02d}: {row['existing_label']} | "
                f"fold 1: {row['fold_1_split']}",
                flush=True,
            )

    save_csv(review_table, table_rows, all_fields)

    print(f"\nExpanded review table: {review_table}")
    print(f"Viewing copies: {video_root}")
    print("\nFold-1 membership among these 20 clips:")
    print(dict(Counter(row["fold_1_split"] for row in table_rows)))
    print("All five official fold assignments are included in the table.")
    print("Validation: not supplied in the original fold files.")
    print("No original videos, annotations or merged dataset files were changed.")


if __name__ == "__main__":
    main()