import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports/chimpbehave"

CUTOFF = 0.99
REVIEW_COUNT = 20


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    flags_path = REPORT_DIR / "cleanlab_flagged_clips.csv"
    manifest_path = REPORT_DIR / "clip_manifest.csv"
    output_path = REPORT_DIR / "pilot_review_20.csv"
    selection_path = REPORT_DIR / "pilot_selection.json"

    # Never overwrite a checklist that might contain your decisions.
    if output_path.exists() or selection_path.exists():
        raise FileExistsError(
            "A pilot review file already exists. "
            "Leave it in place so your review decisions are preserved."
        )

    manifest = {
        row["clip_name"]: row
        for row in read_csv(manifest_path)
    }

    candidates = []
    for row in read_csv(flags_path):
        if row["cleanlab_flag"].strip().lower() != "true":
            continue

        score = float(row["review_score"])
        if score < CUTOFF:
            continue

        clip_name = row["clip_name"]
        if clip_name not in manifest:
            raise ValueError(f"Clip missing from manifest: {clip_name}")

        original = manifest[clip_name]
        for field in (
            "zip_member",
            "source_recording",
            "original_segment",
        ):
            if row[field] != original[field]:
                raise ValueError(f"Manifest mismatch for {clip_name}")

        if row["existing_label"] != original["label"]:
            raise ValueError(f"Label mismatch for {clip_name}")

        candidate = dict(row)
        candidate["review_score"] = score
        candidate["clip_start_frame"] = original["clip_start_frame"]
        candidate["clip_end_frame"] = original["clip_end_frame"]
        candidates.append(candidate)

    # Keep the highest-scoring candidate from each original segment.
    best_by_segment = {}
    for row in sorted(
        candidates,
        key=lambda item: (-item["review_score"], item["clip_name"]),
    ):
        best_by_segment.setdefault(row["original_segment"], row)

    remaining = list(best_by_segment.values())

    if len(remaining) < REVIEW_COUNT:
        raise ValueError(
            f"Only {len(remaining)} eligible segments are available "
            f"at cutoff {CUTOFF}. Review the counts before continuing."
        )

    selected = []
    label_counts = Counter()
    source_counts = Counter()

    for number in range(1, REVIEW_COUNT + 1):
        # Prefer less-represented labels, then less-represented recordings.
        # Within those choices, prefer the higher review score.
        chosen = min(
            remaining,
            key=lambda row: (
                label_counts[row["existing_label"]],
                source_counts[row["source_recording"]],
                -row["review_score"],
                row["clip_name"],
            ),
        )
        remaining.remove(chosen)

        label_counts[chosen["existing_label"]] += 1
        source_counts[chosen["source_recording"]] += 1

        selected.append({
            "review_number": number,
            **chosen,
            "decision": "",
            "replacement_label": "",
            "notes": "",
        })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "x", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(selected[0]),
        )
        writer.writeheader()
        writer.writerows(selected)

    selection_record = {
        "cutoff": CUTOFF,
        "eligible_flagged_clips": len(candidates),
        "eligible_original_segments": len(best_by_segment),
        "selected_clips": len(selected),
        "selected_original_segments": len({
            row["original_segment"] for row in selected
        }),
        "selected_source_recordings": len(source_counts),
        "selected_label_counts": dict(label_counts),
        "method": (
            "Highest-scoring flagged clip per segment, then select "
            "by least-represented label, least-represented source, "
            "descending review score and filename."
        ),
        "purpose": (
            "Diverse pilot review, not a random sample or an estimate "
            "of the dataset-wide label error rate."
        ),
        "flags_sha256": hashlib.sha256(
            flags_path.read_bytes()
        ).hexdigest(),
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "selected_clip_names": [
            row["clip_name"] for row in selected
        ],
    }

    with selection_path.open("x", encoding="utf-8") as handle:
        json.dump(selection_record, handle, indent=2)

    print(f"Eligible flagged clips: {len(candidates)}")
    print(f"Eligible original segments: {len(best_by_segment)}")
    print(f"\nSelected: {len(selected)} clips from 20 different segments")
    print(f"Source recordings represented: {len(source_counts)}")

    print("\nSelected clips by existing label:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    print(f"\nReview checklist: {output_path}")
    print(f"Selection record: {selection_path}")
    print("No videos or labels were changed.")
    print("Leave the decision columns blank until you watch the clips.")


if __name__ == "__main__":
    main()