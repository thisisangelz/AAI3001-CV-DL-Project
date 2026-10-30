import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]

CLASS_IDS = {
    "sitting": 0,
    "standing": 1,
    "walking": 2,
    "hanging": 3,
    "climbing_up": 4,
    "climbing_down": 5,
    "running": 6,
}

DYNAMIC_LABELS = {
    "walking", "running", "climbing_up", "climbing_down"
}

CLIP_PATTERN = re.compile(
    r"(?P<source>[A-Za-z]+\d+)_"
    r"(?P<segment_start>\d+)_(?P<segment_end>\d+)_"
    r"(?P<label>.+)_clip_"
    r"(?P<clip_start>\d+)_(?P<clip_end>\d+)\.mp4"
)

# These are screening settings, not validated error probabilities.
SETTINGS = {
    "expected_clip_frames": 20,
    "expected_width": 224,
    "expected_height": 224,
    "quality_sample_frames": [0, 5, 10, 15, 19],
    "blur_low_quantile_within_label": 0.05,
    "motion_low_quantile_within_dynamic_label": 0.05,
    "dark_pixel_threshold": 10,
    "bright_pixel_threshold": 245,
    "extreme_pixel_fraction": 0.80,
    "small_target_side_pixels": 48,
    "preview_count": 20,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_from_zip(archive, member):
    text = archive.read(member).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text, newline=None)))


def main():
    parser = argparse.ArgumentParser(
        description="Screen original ChimpBehave clips for difficulty candidates."
    )
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    if not args.zip.is_file():
        raise FileNotFoundError(args.zip)

    output = REPO_ROOT / "audit_work/chimpbehave_difficulty"

    # Preserve any earlier scan and manual decisions.
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}\n"
            "Keep it for now. Use a new output name before another scan."
        )

    cv2.setNumThreads(1)

    print("Reading the archive fingerprint...", flush=True)
    archive_hash = sha256_file(args.zip)

    results = []

    with zipfile.ZipFile(args.zip, "r") as archive:
        names = archive.namelist()

        if len(names) != len(set(names)):
            raise ValueError("The ZIP contains duplicate member names.")

        label_rows = csv_from_zip(archive, "chimpbehave/labels.csv")
        labels = {}
        duplicate_label_rows = 0

        for row in label_rows:
            name = row["new_filename_with_ext"].strip()
            label = row["class"].strip()
            label_id = int(row["class_id"])

            if CLASS_IDS.get(label) != label_id:
                raise ValueError(f"Unexpected label or class ID: {row}")

            value = (label, label_id)
            if name in labels:
                if labels[name] != value:
                    raise ValueError(f"Conflicting segment labels: {name}")
                duplicate_label_rows += 1

            labels[name] = value

        # These dimensions describe the supplied original segments.
        video_metadata = {
            row["filename"]: row
            for row in csv_from_zip(
                archive, "chimpbehave/original_video_verification.csv"
            )
        }

        segments_by_source = defaultdict(list)
        for name, (label, _) in labels.items():
            source, start, end = name.removesuffix(".mp4").rsplit("_", 2)
            segments_by_source[source].append(
                (int(start), int(end), label)
            )

        # Find inclusive source-frame intervals assigned different labels.
        conflicts = defaultdict(list)
        for source, segments in segments_by_source.items():
            for first, second in itertools.combinations(segments, 2):
                start = max(first[0], second[0])
                end = min(first[1], second[1])
                if start <= end and first[2] != second[2]:
                    conflicts[source].append((start, end))

        @lru_cache(maxsize=4)
        def get_boxes(segment_name):
            member = (
                "chimpbehave/bboxes/"
                + segment_name.removesuffix(".mp4")
                + "_bboxes.json"
            )
            return json.loads(archive.read(member))

        clip_members = sorted(
            name for name in names
            if name.startswith("chimpbehave/miniclips/")
            and name.endswith(".mp4")
        )

        print(f"Scanning {len(clip_members):,} clips.", flush=True)

        for member in tqdm(clip_members, desc="Difficulty scan", unit="clip"):
            filename = member.rsplit("/", 1)[-1]
            match = CLIP_PATTERN.fullmatch(filename)

            if match is None:
                raise ValueError(f"Unexpected clip filename: {filename}")

            fields = match.groupdict()
            source = fields["source"]
            segment_start = int(fields["segment_start"])
            segment_end = int(fields["segment_end"])
            start = int(fields["clip_start"])
            end = int(fields["clip_end"])

            segment_name = f"{source}_{segment_start}_{segment_end}.mp4"
            label, label_id = labels[segment_name]

            if fields["label"] != label:
                raise ValueError(f"Filename/annotation disagreement: {filename}")

            metadata = video_metadata[segment_name]
            original_width = int(float(metadata["width"]))
            original_height = int(float(metadata["height"]))

            technical = []
            warnings = []
            box_sides = []
            outside_frames = 0
            invalid_box_frames = 0

            try:
                annotations = get_boxes(segment_name)

                for index in range(start, end + 1):
                    frame = annotations[index]

                    if frame["frame_id"] != index:
                        raise ValueError("Unexpected annotation frame order.")

                    targets = [
                        box
                        for group in frame["track_bboxes"]
                        for box in group
                        if box[0] == 0
                    ]

                    if len(targets) != 1:
                        invalid_box_frames += 1
                        continue

                    box = np.asarray(targets[0][1:5], dtype=float)
                    if not np.isfinite(box).all():
                        invalid_box_frames += 1
                        continue

                    x1, y1, x2, y2 = box

                    if (
                        x2 <= x1 or y2 <= y1
                        or min(x2, original_width) <= max(x1, 0)
                        or min(y2, original_height) <= max(y1, 0)
                    ):
                        invalid_box_frames += 1
                        continue

                    outside_frames += int(
                        x1 < 0 or y1 < 0
                        or x2 > original_width
                        or y2 > original_height
                    )

                    box_sides.append(min(x2 - x1, y2 - y1))

            except (KeyError, IndexError, TypeError, ValueError) as error:
                technical.append("annotation_cannot_be_interpreted")
                annotation_error = str(error)
            else:
                annotation_error = ""

            if invalid_box_frames:
                technical.append("missing_or_invalid_target_box")

            if outside_frames:
                warnings.append("annotation_crosses_image_boundary")

            median_side = float(np.median(box_sides)) if box_sides else np.nan

            if (
                np.isfinite(median_side)
                and median_side < SETTINGS["small_target_side_pixels"]
            ):
                warnings.append("small_target_in_original_footage")

            absolute_start = segment_start + start
            absolute_end = segment_start + end

            touches_conflict = any(
                max(absolute_start, left) <= min(absolute_end, right)
                for left, right in conflicts[source]
            )
            if touches_conflict:
                warnings.append("conflicting_label_boundary_interval")

            sampled = []
            decoded_frames = 0
            dimensions = set()
            decode_error = ""
            content_hash = ""

            try:
                contents = archive.read(member)
                content_hash = hashlib.sha256(contents).hexdigest()

                with av.open(io.BytesIO(contents)) as container:
                    if len(container.streams.video) != 1:
                        raise ValueError("Expected exactly one video stream.")

                    for index, frame in enumerate(container.decode(video=0)):
                        decoded_frames += 1
                        dimensions.add((frame.width, frame.height))

                        if index in SETTINGS["quality_sample_frames"]:
                            gray = frame.to_ndarray(format="gray")
                            sampled.append(gray)

                if decoded_frames != SETTINGS["expected_clip_frames"]:
                    technical.append("unexpected_frame_count")

                expected_dimensions = {
                    (SETTINGS["expected_width"], SETTINGS["expected_height"])
                }
                if dimensions != expected_dimensions:
                    technical.append("unexpected_video_dimensions")

                if not sampled:
                    technical.append("no_quality_frames_available")

            except (av.FFmpegError, ValueError, OSError, zipfile.BadZipFile) as error:
                technical.append("video_read_or_decode_failure")
                decode_error = str(error)

            blur = np.nan
            dark_fraction = np.nan
            bright_fraction = np.nan
            motion = np.nan

            if sampled:
                blur = float(np.median([
                    cv2.Laplacian(frame, cv2.CV_64F).var()
                    for frame in sampled
                ]))

                dark_fraction = float(np.median([
                    np.mean(frame < SETTINGS["dark_pixel_threshold"])
                    for frame in sampled
                ]))

                bright_fraction = float(np.median([
                    np.mean(frame > SETTINGS["bright_pixel_threshold"])
                    for frame in sampled
                ]))

                if dark_fraction >= SETTINGS["extreme_pixel_fraction"]:
                    warnings.append("mostly_dark_sampled_frames")

                if bright_fraction >= SETTINGS["extreme_pixel_fraction"]:
                    warnings.append("mostly_bright_sampled_frames")

                if len(sampled) > 1 and len({f.shape for f in sampled}) == 1:
                    motion = float(np.median([
                        np.mean(
                            np.abs(
                                second.astype(np.float32)
                                - first.astype(np.float32)
                            )
                        ) / 255.0
                        for first, second in zip(sampled, sampled[1:])
                    ]))

            results.append({
                "clip_name": filename,
                "zip_member": member,
                "original_segment": segment_name,
                "source_recording": source,
                "existing_label": label,
                "label_id": label_id,
                "clip_start_frame": start,
                "clip_end_frame": end,
                "decoded_frames": decoded_frames,
                "invalid_target_box_frames": invalid_box_frames,
                "box_outside_image_frames": outside_frames,
                "median_target_short_side_original_px": median_side,
                "blur_laplacian_variance": blur,
                "median_dark_pixel_fraction": dark_fraction,
                "median_bright_pixel_fraction": bright_fraction,
                "sampled_frame_difference": motion,
                "content_sha256": content_hash,
                "technical_reasons": sorted(set(technical)),
                "review_reasons": sorted(set(warnings)),
                "annotation_error": annotation_error,
                "decode_error": decode_error,
            })

        get_boxes.cache_clear()

    frame = pd.DataFrame(results)

    # Relative screening within each label avoids one global blur cutoff.
    valid = frame["technical_reasons"].map(len).eq(0)

    blur_cutoffs = (
        frame.loc[valid]
        .groupby("existing_label")["blur_laplacian_variance"]
        .quantile(SETTINGS["blur_low_quantile_within_label"])
        .to_dict()
    )

    motion_cutoffs = (
        frame.loc[valid & frame["existing_label"].isin(DYNAMIC_LABELS)]
        .groupby("existing_label")["sampled_frame_difference"]
        .quantile(SETTINGS["motion_low_quantile_within_dynamic_label"])
        .to_dict()
    )

    for index, row in frame.iterrows():
        reasons = list(row["review_reasons"])
        label = row["existing_label"]

        blur_limit = blur_cutoffs.get(label, np.nan)
        if (
            valid.loc[index]
            and np.isfinite(row["blur_laplacian_variance"])
            and np.isfinite(blur_limit)
            and row["blur_laplacian_variance"] <= blur_limit
        ):
            reasons.append("relatively_low_sharpness_for_label")

        motion_limit = motion_cutoffs.get(label, np.nan)
        if (
            valid.loc[index]
            and label in DYNAMIC_LABELS
            and np.isfinite(row["sampled_frame_difference"])
            and np.isfinite(motion_limit)
            and row["sampled_frame_difference"] <= motion_limit
        ):
            reasons.append("relatively_little_visual_motion_for_dynamic_label")

        frame.at[index, "review_reasons"] = sorted(set(reasons))

    frame["technical_issue"] = frame["technical_reasons"].map(bool)
    frame["proxy_priority"] = frame["review_reasons"].map(len)
    frame["manual_review_candidate"] = (
        ~frame["technical_issue"] & frame["proxy_priority"].gt(0)
    )

    # Byte duplicates are recorded as redundancy, not proof of difficulty.
    hash_counts = frame.loc[
        frame["content_sha256"].ne(""), "content_sha256"
    ].value_counts()

    frame["byte_identical_copy_count"] = (
        frame["content_sha256"].map(hash_counts).fillna(0).astype(int)
    )

    candidates = frame.loc[frame["manual_review_candidate"]].sort_values(
        ["proxy_priority", "clip_name"],
        ascending=[False, True],
    )

    # One representative per segment for the initial preview.
    preview = (
        candidates.drop_duplicates("original_segment")
        .head(SETTINGS["preview_count"])
        .copy()
    )
    preview.insert(0, "review_number", range(1, len(preview) + 1))
    preview["decision"] = ""
    preview["observed_problem"] = ""
    preview["notes"] = ""

    reason_counts = Counter(
        reason
        for reasons in frame["review_reasons"]
        for reason in reasons
    )
    technical_counts = Counter(
        reason
        for reasons in frame["technical_reasons"]
        for reason in reasons
    )

    summary = {
        "dataset": "ChimpBehave only",
        "archive": str(args.zip.resolve()),
        "archive_sha256": archive_hash,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "versions": {
            name: version(name)
            for name in ("av", "numpy", "pandas", "opencv-python")
        },
        "settings": SETTINGS,
        "clips_scanned": len(frame),
        "technical_issue_clips": int(frame["technical_issue"].sum()),
        "manual_review_candidates": len(candidates),
        "preview_clips": len(preview),
        "technical_reason_counts": dict(technical_counts),
        "review_reason_counts": dict(reason_counts),
        "blur_cutoffs_by_label": {
            name: float(value) for name, value in blur_cutoffs.items()
        },
        "motion_cutoffs_by_label": {
            name: float(value) for name, value in motion_cutoffs.items()
        },
        "identical_repeated_label_rows": duplicate_label_rows,
        "model_predictions_used": False,
        "source_files_modified": False,
        "automatic_dataset_exclusions_applied": False,
        "limitations": [
            "Visual quality is measured on five sampled frames per clip.",
            "Blur and motion cutoffs are heuristic screening rules.",
            "Low visual motion does not establish an incorrect action label.",
            "A box crossing an edge does not prove the chimp is truncated.",
            "Occlusion, overlapping chimps and tracking correctness "
            "are not established by this scan.",
            "Proxy priority counts warning types; it is not a confidence "
            "or a measured probability of classification failure.",
            "This scan does not determine whether a model actually "
            "classifies a clip correctly.",
        ],
    }

    output.mkdir(parents=True)

    def save_table(table, name):
        table = table.copy()
        for column in ("technical_reasons", "review_reasons"):
            table[column] = table[column].map(json.dumps)
        table.to_csv(output / name, index=False, encoding="utf-8-sig")

    save_table(frame, "all_clip_measurements.csv")
    save_table(
        frame.loc[frame["technical_issue"]],
        "technical_issue_queue.csv",
    )
    save_table(candidates, "manual_review_candidates.csv")
    save_table(preview, "review_preview_20.csv")

    (output / "scan_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nClips scanned: {len(frame):,}")
    print(f"Clips with technical issues: {summary['technical_issue_clips']}")
    print(f"Manual review candidates: {len(candidates):,}")
    print(f"Initial preview: {len(preview)} clips from distinct segments")

    print("\nReview reason counts — reasons may overlap:")
    for reason, count in reason_counts.most_common():
        print(f"  {reason}: {count}")

    print(f"\nOutput: {output}")
    print("No clips were deleted, relabelled or changed.")
    print("The merged dataset was not accessed.")


if __name__ == "__main__":
    main()