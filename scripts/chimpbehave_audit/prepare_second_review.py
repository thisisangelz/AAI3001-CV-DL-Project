import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports/chimpbehave"
REVIEW_COUNT = 20


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    first_review_path = REPORT_DIR / "pilot_review_20.csv"
    flags_path = REPORT_DIR / "cleanlab_flagged_clips.csv"
    manifest_path = REPORT_DIR / "clip_manifest.csv"

    output_path = REPORT_DIR / "pilot_review_round2_20.csv"
    selection_path = REPORT_DIR / "pilot_selection_round2.json"

    for path in (output_path, selection_path):
        if path.exists():
            raise FileExistsError(
                f"Already exists: {path}. "
                "Do not overwrite a checklist containing review decisions."
            )

    first_review = read_csv(first_review_path)
    if len(first_review) != 20:
        raise ValueError("Expected 20 entries in the first review.")

    if any(
        row["decision"].strip().lower()
        not in {"correct", "incorrect", "unclear"}
        for row in first_review
    ):
        raise ValueError("The first review has incomplete decisions.")

    excluded_segments = {
        row["original_segment"] for row in first_review
    }

    manifest = {
        row["clip_name"]: row
        for row in read_csv(manifest_path)
    }

    candidates = []
    for row in read_csv(flags_path):
        if row["cleanlab_flag"].strip().lower() != "true":
            continue
        if row["original_segment"] in excluded_segments:
            continue

        score = float(row["review_score"])
        if score < 0.99:
            continue

        original = manifest[row["clip_name"]]

        for field in ("zip_member", "original_segment", "source_recording"):
            if row[field] != original[field]:
                raise ValueError(
                    f"Manifest mismatch for {row['clip_name']}: {field}"
                )

        if row["existing_label"] != original["label"]:
            raise ValueError("Existing label does not match the manifest.")

        candidate = dict(row)
        candidate["review_score"] = score
        candidate["clip_start_frame"] = original["clip_start_frame"]
        candidate["clip_end_frame"] = original["clip_end_frame"]
        candidates.append(candidate)

    # Keep the highest-scoring clip from each unreviewed segment.
    best_by_segment = {}
    for row in sorted(
        candidates,
        key=lambda item: (-item["review_score"], item["clip_name"]),
    ):
        best_by_segment.setdefault(row["original_segment"], row)

    ranked = list(best_by_segment.values())
    if len(ranked) < REVIEW_COUNT:
        raise ValueError("Fewer than 20 eligible new segments remain.")

    selected = []
    for number, row in enumerate(ranked[:REVIEW_COUNT], start=1):
        selected.append({
            "review_number": number,
            **row,
            "decision": "",
            "replacement_label": "",
            "notes": "",
        })

    cutoff = selected[-1]["review_score"]
    label_counts = Counter(row["existing_label"] for row in selected)

    with output_path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)

    selection_record = {
        "round": 2,
        "selected_clips": len(selected),
        "selected_original_segments": len({
            row["original_segment"] for row in selected
        }),
        "selected_source_recordings": len({
            row["source_recording"] for row in selected
        }),
        "selected_label_counts": dict(label_counts),
        "cutoff": cutoff,
        "eligible_flagged_clips_at_0_99": len(candidates),
        "eligible_segments_at_0_99": len(ranked),
        "excluded_original_segments": sorted(excluded_segments),
        "method": (
            "Exclude first-review segments; retain the highest-scoring "
            "flagged clip per remaining segment; select the top 20. "
            "Break score ties by filename."
        ),
        "purpose": (
            "Review high-scoring candidates from new segments. "
            "Not a random sample or a dataset-wide error-rate estimate."
        ),
        "first_review_sha256": fingerprint(first_review_path),
        "flags_sha256": fingerprint(flags_path),
        "manifest_sha256": fingerprint(manifest_path),
        "selected_clip_names": [
            row["clip_name"] for row in selected
        ],
    }

    with selection_path.open("x", encoding="utf-8") as handle:
        json.dump(selection_record, handle, indent=2)

    print("Selected 20 new clips from 20 different segments.")
    print(f"Minimum selected review score: {cutoff:.17g}")
    print(
        "Source recordings represented:",
        selection_record["selected_source_recordings"],
    )

    print("\nSelected clips by existing label:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    print(f"\nNew checklist: {output_path}")
    print(f"Selection record: {selection_path}")
    print("The first review and original dataset were not changed.")


if __name__ == "__main__":
    main()