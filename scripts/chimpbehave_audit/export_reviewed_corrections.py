import csv
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports/chimpbehave"

CLASS_IDS = {
    "sitting": 0,
    "standing": 1,
    "walking": 2,
    "hanging": 3,
    "climbing_up": 4,
    "climbing_down": 5,
    "running": 6,
}


def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    review_path = REPORT_DIR / "pilot_review_20.csv"
    summary_path = REPORT_DIR / "pilot_review_summary.json"

    corrections_path = REPORT_DIR / "reviewed_label_corrections.csv"
    unresolved_path = REPORT_DIR / "unresolved_reviews.csv"

    for path in (corrections_path, unresolved_path):
        if path.exists():
            raise FileExistsError(
                f"Already exists: {path}\n"
                "Review the existing file before replacing it."
            )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    review_hash = hashlib.sha256(review_path.read_bytes()).hexdigest()

    if summary["review_file_sha256"] != review_hash:
        raise ValueError(
            "The checklist changed after the summary was generated. "
            "Run summarize_review.py again first."
        )

    corrections = []
    unresolved = []

    for row in summary["all_review_decisions"]:
        decision = row["decision"]
        existing = row["existing_label"]
        replacement = row["replacement_label"]

        if decision == "incorrect":
            if replacement not in CLASS_IDS or replacement == existing:
                raise ValueError(
                    f"Review {row['review_number']} needs a valid "
                    "replacement before it can be exported."
                )

            corrections.append({
                "review_number": row["review_number"],
                "clip_name": row["clip_name"],
                "existing_label": existing,
                "existing_label_id": CLASS_IDS[existing],
                "reviewed_label": replacement,
                "reviewed_label_id": CLASS_IDS[replacement],
                "review_notes": row["notes"],
                "verification": "user_and_teammate_agree",
                "scope": "this_clip_only",
                "applied_to_dataset": False,
                "review_file_sha256": review_hash,
            })

        elif decision == "unclear":
            unresolved.append({
                "review_number": row["review_number"],
                "clip_name": row["clip_name"],
                "existing_label": existing,
                "review_notes": row["notes"],
                "status": "unresolved",
                "action": "no_label_change",
                "review_file_sha256": review_hash,
            })

    correction_fields = [
        "review_number",
        "clip_name",
        "existing_label",
        "existing_label_id",
        "reviewed_label",
        "reviewed_label_id",
        "review_notes",
        "verification",
        "scope",
        "applied_to_dataset",
        "review_file_sha256",
    ]

    unresolved_fields = [
        "review_number",
        "clip_name",
        "existing_label",
        "review_notes",
        "status",
        "action",
        "review_file_sha256",
    ]

    write_csv(corrections_path, corrections, correction_fields)
    write_csv(unresolved_path, unresolved, unresolved_fields)

    print(f"Reviewed corrections recorded: {len(corrections)}")
    for row in corrections:
        print(
            f"  Review {row['review_number']:02d}: "
            f"{row['existing_label']} -> {row['reviewed_label']}"
        )

    print(f"\nUnresolved cases recorded: {len(unresolved)}")
    print(f"\nCorrections: {corrections_path}")
    print(f"Unresolved cases: {unresolved_path}")
    print("\nThese files record review decisions only.")
    print("No dataset labels, videos, features or predictions were changed.")


if __name__ == "__main__":
    main()