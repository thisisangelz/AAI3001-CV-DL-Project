import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit_work/chimpbehave_difficulty"

REASONS = [
    "relatively_low_sharpness_for_label",
    "annotation_crosses_image_boundary",
    "conflicting_label_boundary_interval",
    "relatively_little_visual_motion_for_dynamic_label",
]

PER_REASON = 5

REVIEW_QUESTIONS = {
    "relatively_low_sharpness_for_label": (
        "Is the chimp visibly blurry or lacking useful detail, "
        "rather than simply having a plain background?"
    ),
    "annotation_crosses_image_boundary": (
        "Is part of the target chimp actually cut off, "
        "or does only the annotation extend beyond the image?"
    ),
    "conflicting_label_boundary_interval": (
        "Does the selected clip contain a transition or ambiguous action "
        "that makes its existing label difficult to apply?"
    ),
    "relatively_little_visual_motion_for_dynamic_label": (
        "Is there too little visible evidence of the labelled movement, "
        "or is the action still clear despite small pixel differences?"
    ),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_value(row, field):
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def measurement_order(row, reason):
    # Used only after source and action diversity preferences.
    if reason == "relatively_low_sharpness_for_label":
        value = numeric_value(row, "blur_laplacian_variance")
        return value if value is not None else float("inf")

    if reason == "annotation_crosses_image_boundary":
        value = numeric_value(row, "box_outside_image_frames")
        return -value if value is not None else float("inf")

    if reason == "relatively_little_visual_motion_for_dynamic_label":
        value = numeric_value(row, "sampled_frame_difference")
        return value if value is not None else float("inf")

    # The boundary flag has no validated severity score.
    return 0.0


def main():
    input_path = AUDIT_DIR / "all_clip_measurements.csv"
    output_path = AUDIT_DIR / "difficulty_review_20.csv"
    record_path = AUDIT_DIR / "difficulty_review_selection.json"

    for path in (output_path, record_path):
        if path.exists():
            raise FileExistsError(
                f"Already exists: {path}\n"
                "Keep the existing checklist so review decisions "
                "are not overwritten."
            )

    rows = read_csv(input_path)
    if not rows:
        raise ValueError("The measurement file is empty.")

    eligible = []
    for row in rows:
        if row["technical_issue"].strip().lower() == "true":
            continue

        reasons = json.loads(row["review_reasons"])
        if not isinstance(reasons, list):
            raise ValueError("Unexpected review_reasons format.")

        eligible.append((row, reasons))

    selected = []
    used_segments = set()
    source_counts = Counter()
    label_counts = Counter()

    # Rotate through the four reasons so one reason does not consume
    # all segments that could also represent another reason.
    for round_number in range(PER_REASON):
        for reason in REASONS:
            available = [
                row
                for row, reasons in eligible
                if reason in reasons
                and row["original_segment"] not in used_segments
            ]

            if not available:
                raise ValueError(
                    f"Not enough distinct segments for reason {reason!r}. "
                    "No checklist was written. Review the allocation first."
                )

            chosen = min(
                available,
                key=lambda row: (
                    source_counts[row["source_recording"]],
                    label_counts[row["existing_label"]],
                    measurement_order(row, reason),
                    row["clip_name"],
                ),
            )

            used_segments.add(chosen["original_segment"])
            source_counts[chosen["source_recording"]] += 1
            label_counts[chosen["existing_label"]] += 1

            selected.append({
                "review_number": len(selected) + 1,
                "primary_review_reason": reason,
                "review_question": REVIEW_QUESTIONS[reason],
                **chosen,
                "warning_decision": "",
                "observed_problem": "",
                "notes": "",
            })

    if len(selected) != 20 or len(used_segments) != 20:
        raise ValueError("Expected 20 clips from 20 distinct segments.")

    with output_path.open(
        "x", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(selected[0])
        )
        writer.writeheader()
        writer.writerows(selected)

    record = {
        "purpose": "Pilot to assess the usefulness of difficulty warnings",
        "input_measurements_sha256": file_hash(input_path),
        "script_sha256": file_hash(Path(__file__).resolve()),
        "clips_selected": len(selected),
        "distinct_segments": len(used_segments),
        "distinct_source_recordings": len(source_counts),
        "primary_reason_counts": dict(Counter(
            row["primary_review_reason"] for row in selected
        )),
        "existing_label_counts": dict(label_counts),
        "selected_clip_names": [
            row["clip_name"] for row in selected
        ],
        "method": (
            "Five clips per primary reason, rotating between reasons. "
            "Use distinct segments and prefer less-represented sources "
            "and labels before measurement order and filename."
        ),
        "limitations": [
            "Selection is deliberately varied, not random.",
            "Results cannot estimate dataset-wide difficulty prevalence.",
            "One clip may have additional warnings beyond its primary reason.",
            "No model or Cleanlab results were used.",
        ],
    }

    with record_path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)

    print("Selected 20 clips from 20 different segments.")
    print("Source recordings represented:", len(source_counts))

    print("\nClips per primary review reason:")
    for reason in REASONS:
        print(f"  {reason}: {record['primary_reason_counts'][reason]}")

    print("\nClips per existing action label:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    print(f"\nChecklist: {output_path}")
    print(f"Selection record: {record_path}")
    print("No videos, labels or previous scan results were changed.")


if __name__ == "__main__":
    main()