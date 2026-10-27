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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    av.codec.Codec("libx264", "w")

    reports = REPO_ROOT / "reports/chimpbehave"
    checklist = reports / "pilot_review_round2_20.csv"
    selection_path = reports / "pilot_selection_round2.json"
    manifest_path = reports / "clip_manifest.csv"

    output_root = REPO_ROOT / "audit_work/chimpbehave/pilot_videos_round2"
    work_root = (REPO_ROOT / "audit_work").resolve()

    if not output_root.resolve().is_relative_to(work_root):
        raise ValueError("Output folder is outside audit_work.")

    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_hash != selection["manifest_sha256"]:
        raise ValueError("The manifest changed after round-two selection.")

    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        manifest = {
            row["clip_name"]: row
            for row in csv.DictReader(handle)
        }

    with checklist.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    numbers = [int(row["review_number"]) for row in rows]
    if sorted(numbers) != list(range(1, 21)):
        raise ValueError("Expected review numbers 1–20 exactly once.")

    rows.sort(key=lambda row: int(row["review_number"]))

    if [row["clip_name"] for row in rows] != selection["selected_clip_names"]:
        raise ValueError("Checklist does not match round-two selection.")

    excluded_segments = set(selection["excluded_original_segments"])

    for row in rows:
        original = manifest[row["clip_name"]]

        for field in (
            "zip_member",
            "original_segment",
            "source_recording",
            "clip_start_frame",
            "clip_end_frame",
        ):
            if row[field] != original[field]:
                raise ValueError(
                    f"Manifest mismatch: {row['clip_name']} / {field}"
                )

        if row["existing_label"] != original["label"]:
            raise ValueError("An existing label was changed.")

        if row["original_segment"] in excluded_segments:
            raise ValueError("A first-round segment was selected again.")

        for name in (row["clip_name"], row["original_segment"]):
            if "/" in name or "\\" in name or not name.endswith(".mp4"):
                raise ValueError(f"Unexpected video filename: {name}")

    output_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("The ZIP contains duplicate member names.")

        # Check that all needed members exist before rendering.
        for row in rows:
            segment = row["original_segment"]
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
            folder = output_root / f"{number:02d}"

            if folder.resolve().parent != output_root.resolve():
                raise ValueError(f"Unexpected output location: {folder}")

            folder.mkdir(parents=True, exist_ok=True)

            for filename in (
                "clip.mp4",
                "context.mp4",
                "clip.boxed.tmp.mp4",
                "context.boxed.tmp.mp4",
                "instructions.txt",
            ):
                if (folder / filename).is_symlink():
                    raise ValueError("Output files must not be symbolic links.")

            segment = row["original_segment"]
            boxes = load_boxes(archive, segment)
            start = int(row["clip_start_frame"])
            end = int(row["clip_end_frame"])

            if not (0 <= start <= end < len(boxes)) or end - start + 1 != 20:
                raise ValueError("Unexpected selected clip frame range.")

            print(f"Preparing round two, video {number:02d}...", flush=True)

            context_data = archive.read(f"chimpbehave/original/{segment}")
            clip_data = archive.read(row["zip_member"])

            width, height, rate = video_info(context_data)
            clip_width, clip_height, clip_rate = video_info(clip_data)

            if (clip_width, clip_height) != (224, 224) or clip_rate != rate:
                raise ValueError("Unexpected supplied miniclip properties.")

            crop = original_crop(boxes, start, end, width, height)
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

            start_seconds = start / float(rate)
            end_seconds = (end + 1) / float(rate)

            instructions = (
                f"ROUND TWO — REVIEW {number:02d}\n\n"
                f"Existing label: {row['existing_label']}\n"
                f"Clip: {row['clip_name']}\n"
                f"Original segment: {segment}\n\n"
                "Green box: annotated target chimp.\n"
                "Yellow strip in context.mp4: flagged interval.\n"
                f"Context interval: {start_seconds:.2f}–"
                f"{end_seconds:.2f} seconds.\n\n"
                "Judge the existing label for the flagged interval.\n"
                "Use the longer video for context, not as a reason "
                "to assign one action to the entire segment.\n"
                "If the box follows the wrong chimp, note that concern.\n\n"
                "Record decisions in pilot_review_round2_20.csv:\n"
                "  correct: existing label fits\n"
                "  incorrect: existing label is wrong\n"
                "  unclear: cannot confidently judge\n\n"
                "Enter replacement_label only for an incorrect label "
                "when confident about the replacement.\n"
                "Keep existing_label unchanged.\n"
            )

            (folder / "instructions.txt").write_text(
                instructions, encoding="utf-8"
            )

            print(
                f"Ready {number:02d}: {row['existing_label']} | "
                f"{start_seconds:.2f}–{end_seconds:.2f}s",
                flush=True,
            )

    print(f"\nRound-two videos: {output_root}")
    print(f"Round-two checklist: {checklist}")
    print("The first review, both checklists and original ZIP are unchanged.")


if __name__ == "__main__":
    main()