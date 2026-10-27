import argparse
import csv
import hashlib
import shutil
import zipfile
from pathlib import Path

import av


REPO_ROOT = Path(__file__).resolve().parents[2]


def stream_hash(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def copy_member(archive, member, destination):
    info = archive.getinfo(member)

    if info.is_dir():
        raise ValueError(f"Expected a video file: {member}")

    # Reuse an existing copy only if its contents still match.
    if destination.exists():
        with destination.open("rb") as existing:
            existing_hash = stream_hash(existing)
        with archive.open(member, "r") as source:
            source_hash = stream_hash(source)

        if existing_hash != source_hash:
            raise ValueError(
                f"Existing copy differs from the ZIP: {destination}"
            )
        return

    temporary = destination.with_suffix(".partial")
    if temporary.exists():
        raise FileExistsError(
            f"An unfinished copy exists: {temporary}. "
            "Review it before rerunning."
        )

    with archive.open(member, "r") as source:
        with temporary.open("xb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)

    if temporary.stat().st_size != info.file_size:
        raise ValueError(f"Copied size does not match: {member}")

    temporary.rename(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    checklist = REPO_ROOT / "reports/chimpbehave/pilot_review_20.csv"
    output_dir = REPO_ROOT / "audit_work/chimpbehave/pilot_videos"

    with checklist.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != 20:
        raise ValueError("Expected exactly 20 pilot review rows.")

    numbers = [int(row["review_number"]) for row in rows]
    if sorted(numbers) != list(range(1, 21)):
        raise ValueError("Review numbers must be unique, from 1 to 20.")

    if len({row["original_segment"] for row in rows}) != 20:
        raise ValueError("Expected one selected clip per original segment.")

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()

        if len(names) != len(set(names)):
            raise ValueError("The ZIP has duplicate member names.")

        members = set(names)

        # Validate all requested paths before copying videos.
        for row in rows:
            clip_name = row["clip_name"]
            segment_name = row["original_segment"]

            for name in (clip_name, segment_name):
                if "/" in name or "\\" in name or not name.endswith(".mp4"):
                    raise ValueError(f"Unexpected video filename: {name}")

            expected_clip = f"chimpbehave/miniclips/{clip_name}"
            expected_context = f"chimpbehave/original/{segment_name}"

            if row["zip_member"] != expected_clip:
                raise ValueError(f"Unexpected ZIP path for {clip_name}")

            for member in (expected_clip, expected_context):
                if member not in members:
                    raise FileNotFoundError(f"Missing ZIP member: {member}")

        for row in sorted(rows, key=lambda item: int(item["review_number"])):
            number = int(row["review_number"])
            folder = output_dir / f"{number:02d}"
            folder.mkdir(parents=True, exist_ok=True)

            clip_path = folder / "clip.mp4"
            context_path = folder / "context.mp4"

            copy_member(archive, row["zip_member"], clip_path)
            copy_member(
                archive,
                f"chimpbehave/original/{row['original_segment']}",
                context_path,
            )

            with av.open(str(context_path)) as video:
                if len(video.streams.video) != 1:
                    raise ValueError("Expected one context video stream.")

                rate = video.streams.video[0].average_rate
                if rate is None or rate <= 0:
                    raise ValueError(
                        f"Could not determine frame rate: {context_path}"
                    )
                fps = float(rate)

            start_frame = int(row["clip_start_frame"])
            end_frame = int(row["clip_end_frame"])
            start_seconds = start_frame / fps
            end_seconds = (end_frame + 1) / fps

            instructions = (
                f"REVIEW {number:02d}\n\n"
                f"Existing label: {row['existing_label']}\n"
                f"Clip: {row['clip_name']}\n"
                f"Original segment: {row['original_segment']}\n"
                f"Source recording: {row['source_recording']}\n\n"
                "1. Watch clip.mp4 first. Replay it if necessary.\n"
                "2. Open context.mp4 if the action is unclear.\n"
                f"   The flagged clip corresponds approximately to "
                f"{start_seconds:.2f}–{end_seconds:.2f} seconds "
                f"within context.mp4 ({fps:g} fps).\n"
                "3. Judge the focal chimp shown in the cropped clip, "
                "not another chimp visible in the context video.\n"
                "4. Judge the action during the flagged interval, "
                "not the entire context segment.\n\n"
                "Record your decision in pilot_review_20.csv:\n"
                "  correct: the existing label fits the clip\n"
                "  incorrect: a different action clearly fits\n"
                "  unclear: ambiguous action, transition, poor visibility, "
                "or insufficient context\n\n"
                "Fill replacement_label only when you are confident "
                "the existing label is incorrect.\n"
                "Do not change the existing_label column.\n"
            )

            guide_path = folder / "instructions.txt"
            if not guide_path.exists():
                with guide_path.open("x", encoding="utf-8") as handle:
                    handle.write(instructions)

            print(
                f"Ready {number:02d}: {row['existing_label']} | "
                f"context interval "
                f"{start_seconds:.2f}–{end_seconds:.2f}s",
                flush=True,
            )

    print(f"\nReview videos: {output_dir}")
    print(f"Decision checklist: {checklist}")
    print("The original ZIP and review decisions were not modified.")


if __name__ == "__main__":
    main()