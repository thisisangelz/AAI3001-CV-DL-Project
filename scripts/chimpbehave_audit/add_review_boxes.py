import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path

import av
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
GREEN = (30, 255, 30)
YELLOW = (255, 220, 0)


def load_boxes(archive, segment_name):
    member = (
        "chimpbehave/bboxes/"
        + segment_name.removesuffix(".mp4")
        + "_bboxes.json"
    )
    annotations = json.loads(archive.read(member))
    boxes = []

    for index, frame in enumerate(annotations):
        if frame["frame_id"] != index:
            raise ValueError(f"Unexpected frame order in {member}")

        # Track 0 is the target used by the supplied cropping script.
        targets = [
            track
            for track in frame["track_bboxes"][0]
            if track[0] == 0
        ]

        if len(targets) != 1:
            raise ValueError(
                f"Expected one target in frame {index}: {member}"
            )

        box = np.asarray(targets[0][1:5], dtype=float)
        if (
            not np.isfinite(box).all()
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            raise ValueError(f"Invalid box in frame {index}: {member}")

        boxes.append(box)

    return boxes


def video_info(data):
    with av.open(io.BytesIO(data)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("Expected one video stream.")

        stream = container.streams.video[0]
        if stream.average_rate is None or stream.average_rate <= 0:
            raise ValueError("Video frame rate is unavailable.")

        return stream.width, stream.height, stream.average_rate


def original_crop(boxes, start, end, width, height):
    # Reproduce the crop calculation in the dataset's extraction script.
    selected = np.asarray(boxes[start:end + 1])
    x_min = selected[:, 0].min()
    y_min = selected[:, 1].min()
    x_max = selected[:, 2].max()
    y_max = selected[:, 3].max()

    side = max(x_max - x_min, y_max - y_min, 224)
    center_x = int((x_min + x_max) / 2)
    center_y = int((y_min + y_max) / 2)

    crop = (
        int(max(0, center_x - side // 2)),
        int(max(0, center_y - side // 2)),
        int(min(width, center_x + side // 2)),
        int(min(height, center_y + side // 2)),
    )

    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise ValueError("The calculated crop is empty.")

    return crop


def draw_box(image, box, thickness):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box

    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        raise ValueError("The annotated target is outside the image.")

    left = max(0, min(width - 1, math.floor(x1)))
    top = max(0, min(height - 1, math.floor(y1)))
    right = max(0, min(width - 1, math.ceil(x2)))
    bottom = max(0, min(height - 1, math.ceil(y2)))

    image[top:min(top + thickness, bottom + 1), left:right + 1] = GREEN
    image[max(top, bottom - thickness + 1):bottom + 1, left:right + 1] = GREEN
    image[top:bottom + 1, left:min(left + thickness, right + 1)] = GREEN
    image[top:bottom + 1, max(left, right - thickness + 1):right + 1] = GREEN


def render_video(
    source_data,
    destination,
    boxes,
    expected_frames,
    frame_offset=0,
    crop=None,
    flagged_range=None,
):
    width, height, rate = video_info(source_data)
    count = 0

    with av.open(io.BytesIO(source_data)) as source:
        with av.open(str(destination), mode="w", format="mp4") as output:
            stream = output.add_stream("libx264", rate=rate)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "veryfast"}
            stream.codec_context.thread_count = 4

            for index, frame in enumerate(source.decode(video=0)):
                if index >= expected_frames:
                    raise ValueError("Video contains more frames than expected.")

                box = np.array(boxes[frame_offset + index], copy=True)
                image = frame.to_ndarray(format="rgb24")

                if image.shape[:2] != (height, width):
                    raise ValueError("Video dimensions changed during decoding.")

                if crop is not None:
                    left, top, right, bottom = crop
                    box[[0, 2]] = (
                        (box[[0, 2]] - left) * width / (right - left)
                    )
                    box[[1, 3]] = (
                        (box[[1, 3]] - top) * height / (bottom - top)
                    )

                draw_box(image, box, thickness=2 if crop else 5)

                # Yellow at the top marks the selected interval in context.
                if flagged_range is not None:
                    start, end = flagged_range
                    if start <= index <= end:
                        image[:6, :, :] = YELLOW

                encoded_frame = av.VideoFrame.from_ndarray(
                    image, format="rgb24"
                )
                encoded_frame.pts = index
                encoded_frame.time_base = 1 / rate

                for packet in stream.encode(encoded_frame):
                    output.mux(packet)

                count += 1

            if count != expected_frames:
                raise ValueError(
                    f"Expected {expected_frames} frames, decoded {count}."
                )

            for packet in stream.encode():
                output.mux(packet)

    # Verify the replacement before touching the existing review copy.
    with av.open(str(destination)) as check:
        check_stream = check.streams.video[0]
        if (
            check_stream.width != width
            or check_stream.height != height
            or check_stream.average_rate != rate
        ):
            raise ValueError(f"Output video properties differ: {destination}")

        decoded_count = sum(1 for _ in check.decode(video=0))

    if decoded_count != expected_frames:
        raise ValueError(f"Output frame count differs: {destination}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    # Fail early if this PyAV installation cannot encode H.264.
    av.codec.Codec("libx264", "w")

    checklist = REPO_ROOT / "reports/chimpbehave/pilot_review_20.csv"
    review_root = REPO_ROOT / "audit_work/chimpbehave/pilot_videos"

    with checklist.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    numbers = [int(row["review_number"]) for row in rows]
    if sorted(numbers) != list(range(1, 21)):
        raise ValueError("Expected review numbers 1–20 exactly once.")

    # Confirm all replacement targets are inside the review folder.
    for number in numbers:
        folder = review_root / f"{number:02d}"
        if folder.resolve().parent != review_root.resolve():
            raise ValueError(f"Unexpected review folder location: {folder}")

        for name in ("clip.mp4", "context.mp4"):
            target = folder / name
            if not target.is_file() or target.is_symlink():
                raise ValueError(f"Expected a regular review video: {target}")

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("The ZIP contains duplicate member names.")

        for row in sorted(rows, key=lambda item: int(item["review_number"])):
            number = int(row["review_number"])
            folder = review_root / f"{number:02d}"

            segment = row["original_segment"]
            clip_name = row["clip_name"]
            for name in (segment, clip_name):
                if "/" in name or "\\" in name or not name.endswith(".mp4"):
                    raise ValueError(f"Unexpected video filename: {name}")

            clip_member = f"chimpbehave/miniclips/{clip_name}"
            if row["zip_member"] != clip_member:
                raise ValueError("Clip path does not match the checklist.")

            start = int(row["clip_start_frame"])
            end = int(row["clip_end_frame"])
            boxes = load_boxes(archive, segment)

            if not (0 <= start <= end < len(boxes)) or end - start + 1 != 20:
                raise ValueError("Unexpected selected clip frame range.")

            print(f"Adding boxes to review {number:02d}...", flush=True)

            context_data = archive.read(f"chimpbehave/original/{segment}")
            clip_data = archive.read(clip_member)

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

            # Both new videos passed verification before replacement.
            staged_context.replace(folder / "context.mp4")
            staged_clip.replace(folder / "clip.mp4")

            print(f"Replaced review videos {number:02d}.", flush=True)

    print("\nFinished: review copies in folders 01–20 now have target boxes.")
    print("Green box: annotated target chimp.")
    print("Yellow top strip: flagged interval within the context video.")
    print("The ZIP, features, predictions and review checklist are unchanged.")


if __name__ == "__main__":
    main()