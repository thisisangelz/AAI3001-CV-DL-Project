import argparse
import csv
import io
import re
import zipfile
from collections import Counter
from pathlib import Path


CLASS_IDS = {
    "sitting": 0,
    "standing": 1,
    "walking": 2,
    "hanging": 3,
    "climbing_up": 4,
    "climbing_down": 5,
    "running": 6,
}

CLIP_PATTERN = re.compile(
    r"(?P<source>[A-Za-z]+\d+)_"
    r"(?P<segment_start>\d+)_(?P<segment_end>\d+)_"
    r"(?P<label>.+)_clip_"
    r"(?P<clip_start>\d+)_(?P<clip_end>\d+)\.mp4"
)


def read_manifest(zip_path):
    rows = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        names = archive.namelist()

        if len(names) != len(set(names)):
            raise ValueError("The ZIP contains duplicate member names.")

        label_text = archive.read(
            "chimpbehave/labels.csv"
        ).decode("utf-8-sig")

        labels = {}
        repeated_label_rows = 0

        for record in csv.DictReader(io.StringIO(label_text, newline=None)):
            filename = record["new_filename_with_ext"].strip()
            label = record["class"].strip()
            label_id = int(record["class_id"])

            if CLASS_IDS.get(label) != label_id:
                raise ValueError(f"Unexpected label or class ID: {record}")

            value = (label, label_id)

            if filename in labels:
                if labels[filename] != value:
                    raise ValueError(
                        f"Conflicting labels for segment: {filename}"
                    )
                repeated_label_rows += 1

            labels[filename] = value

        for member in sorted(names):
            if not (
                member.startswith("chimpbehave/miniclips/")
                and member.endswith(".mp4")
            ):
                continue

            filename = member.rsplit("/", 1)[-1]
            match = CLIP_PATTERN.fullmatch(filename)

            if match is None:
                raise ValueError(f"Unexpected clip filename: {filename}")

            fields = match.groupdict()
            source = fields["source"]
            segment_start = int(fields["segment_start"])
            segment_end = int(fields["segment_end"])
            clip_start = int(fields["clip_start"])
            clip_end = int(fields["clip_end"])

            segment = f"{source}_{segment_start}_{segment_end}.mp4"

            if segment not in labels:
                raise ValueError(f"No annotation for segment: {segment}")

            label, label_id = labels[segment]

            if fields["label"] != label:
                raise ValueError(
                    f"Filename and annotation disagree: {filename}"
                )

            if not (
                0 <= clip_start <= clip_end
                and segment_start <= segment_end
                and clip_end <= segment_end - segment_start
            ):
                raise ValueError(f"Invalid frame range: {filename}")

            rows.append({
                "clip_name": filename,
                "zip_member": member,
                "source_recording": source,
                "chimp_identity": re.sub(r"\d+$", "", source),
                "original_segment": segment,
                "label": label,
                "label_id": label_id,
                "segment_start_frame": segment_start,
                "segment_end_frame": segment_end,
                "clip_start_frame": clip_start,
                "clip_end_frame": clip_end,
                "source_start_frame": segment_start + clip_start,
                "source_end_frame": segment_start + clip_end,
            })

    if not rows:
        raise ValueError("No ChimpBehave miniclips found in this ZIP.")

    return rows, repeated_label_rows


def main():
    parser = argparse.ArgumentParser(
        description="Read a ChimpBehave ZIP and list its clips and labels."
    )
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    if not args.zip.is_file():
        raise FileNotFoundError(f"ZIP not found: {args.zip}")

    rows, repeated_label_rows = read_manifest(args.zip)

    repo_root = Path(__file__).resolve().parents[2]
    output = repo_root / "reports" / "chimpbehave" / "clip_manifest.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["label"] for row in rows)

    print(f"Clips: {len(rows):,}")
    print(f"Source recordings: {len({r['source_recording'] for r in rows})}")
    print(f"Repeated identical annotation rows: {repeated_label_rows}")
    print("\nClips per action:")
    for label in CLASS_IDS:
        print(f"  {label}: {counts[label]:,}")

    print(f"\nManifest saved to: {output}")
    print("The original ZIP was opened read-only and was not modified.")


if __name__ == "__main__":
    main()