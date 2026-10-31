import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import av

from add_review_boxes import (
    load_boxes,
    original_crop,
    render_video,
    video_info,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ROUND_DIR = (
    REPO_ROOT / "audit_work/chimpbehave_difficulty/validation_round1"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    av.codec.Codec("libx264", "w")

    checklist_path = ROUND_DIR / "review_20.csv"
    selection_path = ROUND_DIR / "selection_record.json"
    video_root = ROUND_DIR / "review_videos"

    with checklist_path.open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = list(csv.DictReader(handle))

    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    # Read fingerprints internally without displaying screening groups.
    expected_hashes = {
        row["clip_name"]: row["content_sha256"]
        for row in selection["comparisons_for_after_review"]
    }

    rows.sort(key=lambda row: int(row["review_number"]))

    if (
        len(rows) != 20
        or [int(row["review_number"]) for row in rows]
        != list(range(1, 21))
    ):
        raise ValueError("Expected review numbers 1–20 exactly once.")

    if {row["clip_name"] for row in rows} != set(expected_hashes):
        raise ValueError("Checklist does not match the saved selection.")

    if len({row["source_recording"] for row in rows}) != 20:
        raise ValueError("Expected 20 distinct source recordings.")

    excluded = set(selection["excluded_source_recordings"])
    if any(row["source_recording"] in excluded for row in rows):
        raise ValueError("A previously reviewed source was selected.")

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names.")

        for row in rows:
            filename = row["clip_name"]
            segment = row["original_segment"]

            for name in (filename, segment):
                if "/" in name or "\\" in name or not name.endswith(".mp4"):
                    raise ValueError(f"Unexpected filename: {name}")

            if row["zip_member"] != f"chimpbehave/miniclips/{filename}":
                raise ValueError("Unexpected clip member path.")

            for member in (
                row["zip_member"],
                f"chimpbehave/original/{segment}",
                "chimpbehave/bboxes/"
                + segment.removesuffix(".mp4")
                + "_bboxes.json",
            ):
                archive.getinfo(member)

        for row in rows:
            number = int(row["review_number"])
            filename = row["clip_name"]
            segment = row["original_segment"]
            folder = video_root / f"{number:02d}"

            if folder.resolve().parent != video_root.resolve():
                raise ValueError("Unexpected output folder location.")

            folder.mkdir(parents=True, exist_ok=True)

            output_names = [
                "clip_original.mp4",
                "clip.mp4",
                "context.mp4",
                "clip.boxed.tmp.mp4",
                "context.boxed.tmp.mp4",
                "instructions.txt",
            ]
            for name in output_names:
                if (folder / name).is_symlink():
                    raise ValueError("Output files must not be symbolic links.")

            clip_data = archive.read(row["zip_member"])

            if hashlib.sha256(clip_data).hexdigest() != expected_hashes[filename]:
                raise ValueError(
                    f"Clip differs from the scanned version: {filename}"
                )

            context_data = archive.read(
                f"chimpbehave/original/{segment}"
            )
            boxes = load_boxes(archive, segment)

            start = int(row["clip_start_frame"])
            end = int(row["clip_end_frame"])

            if not (0 <= start <= end < len(boxes)) or end - start + 1 != 20:
                raise ValueError("Unexpected clip frame range.")

            width, height, rate = video_info(context_data)
            clip_width, clip_height, clip_rate = video_info(clip_data)

            if (clip_width, clip_height) != (224, 224) or clip_rate != rate:
                raise ValueError("Unexpected miniclip properties.")

            crop = original_crop(
                boxes, start, end, width, height
            )

            print(f"Preparing validation video {number:02d}...", flush=True)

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

            # This copy remains byte-identical to the original miniclip.
            original_copy = folder / "clip_original.mp4"
            if original_copy.exists():
                if original_copy.read_bytes() != clip_data:
                    raise ValueError(
                        f"Existing original copy differs: {original_copy}"
                    )
            else:
                with original_copy.open("xb") as handle:
                    handle.write(clip_data)

            instructions = (
                f"VALIDATION REVIEW {number:02d}\n\n"
                f"Clip: {filename}\n"
                f"Existing label: {row['existing_label']}\n\n"
                "1. Use clip.mp4 to locate the green-box target.\n"
                "2. Judge clip_original.mp4 for visibility and action "
                "evidence. This is an unchanged copy of the short clip.\n"
                "3. Use context.mp4 afterward for surrounding context.\n"
                "   The yellow strip marks the selected interval.\n"
                f"   Interval: {start / float(rate):.2f}–"
                f"{(end + 1) / float(rate):.2f} seconds.\n\n"
                "Record observations in validation_round1/review_20.csv.\n\n"
                "view_obstructed: yes / no / unclear\n"
                "visibility_difficulty: none / mild / substantial / unclear\n"
                "label_action_evidence: present / absent / unclear\n"
                "visible_actions: describe what occurs in the short clip\n"
                "problem_types: semicolon-separated observations, e.g.\n"
                "  object_occlusion; overlapping_chimps; target_cut_off;\n"
                "  blur; poor_lighting; wrong_target_box; action_transition;\n"
                "  label_concern; temporal_context_mismatch; other\n"
                "observations: describe the evidence\n"
                "review_basis: clip / clip_and_context\n"
                "notes: additional context or uncertainty\n\n"
                "Keep visibility separate from action-label agreement.\n"
                "If hidden body parts prevent judging the action, use "
                "unclear rather than assuming the action is absent.\n"
                "Do not infer short-clip evidence from context alone.\n"
                "If no problem is observed, problem_types may stay blank.\n"
                "Do not change existing labels or split assignments.\n"
                "Screening-group membership is deliberately not displayed.\n"
            )

            (folder / "instructions.txt").write_text(
                instructions, encoding="utf-8"
            )

            print(f"Ready {number:02d}", flush=True)

    print(f"\nVideos: {video_root}")
    print(f"Checklist: {checklist_path}")
    print("Screening groups and automatic warnings were not displayed.")
    print("The checklist, original datasets and previous reviews are unchanged.")


if __name__ == "__main__":
    main()