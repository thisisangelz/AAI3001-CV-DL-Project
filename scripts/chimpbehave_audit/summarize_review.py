import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "reports/chimpbehave"

VALID_LABELS = [
    "sitting",
    "standing",
    "walking",
    "hanging",
    "climbing_up",
    "climbing_down",
    "running",
]
VALID_DECISIONS = {"correct", "incorrect", "unclear"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    review_path = REPORT_DIR / "pilot_review_20.csv"
    manifest_path = REPORT_DIR / "clip_manifest.csv"
    selection_path = REPORT_DIR / "pilot_selection.json"

    reviews = read_csv(review_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest = {
        row["clip_name"]: row
        for row in read_csv(manifest_path)
    }

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_hash != selection["manifest_sha256"]:
        raise ValueError("The manifest has changed since pilot selection.")

    expected_names = selection["selected_clip_names"]
    if len(reviews) != 20 or len(expected_names) != 20:
        raise ValueError("Expected exactly 20 review entries.")

    if Counter(row["clip_name"] for row in reviews) != Counter(expected_names):
        raise ValueError("The reviewed clips do not match the selected pilot.")

    errors = []
    normalized = []
    seen_numbers = set()

    for row in reviews:
        name = row["clip_name"]

        try:
            number = int(row["review_number"])
        except (TypeError, ValueError):
            errors.append(f"{name}: invalid review number.")
            continue

        if number in seen_numbers or not 1 <= number <= 20:
            errors.append(f"{name}: duplicate or out-of-range review number.")
            continue

        seen_numbers.add(number)

        if name != expected_names[number - 1]:
            errors.append(f"Review {number}: clip does not match this number.")

        original = manifest[name]
        if row["existing_label"] != original["label"]:
            errors.append(
                f"Review {number}: existing_label was changed. "
                f"It should be {original['label']!r}."
            )

        for field in ("source_recording", "original_segment", "zip_member"):
            if row[field] != original[field]:
                errors.append(f"Review {number}: {field} was changed.")

        decision = (row.get("decision") or "").strip().lower()
        replacement = (row.get("replacement_label") or "").strip().lower()
        notes = (row.get("notes") or "").strip()

        if decision not in VALID_DECISIONS:
            errors.append(
                f"Review {number}: decision must be "
                "'correct', 'incorrect', or 'unclear'."
            )

        if replacement and replacement not in VALID_LABELS:
            errors.append(
                f"Review {number}: unrecognized replacement_label "
                f"{replacement!r}. Use the original seven action names."
            )

        if decision in {"correct", "unclear"} and replacement:
            errors.append(
                f"Review {number}: leave replacement_label blank "
                f"when the decision is {decision!r}."
            )

        if decision == "incorrect" and replacement == original["label"]:
            errors.append(
                f"Review {number}: replacement matches the existing label."
            )

        normalized.append({
            "review_number": number,
            "clip_name": name,
            "existing_label": original["label"],
            "decision": decision,
            "replacement_label": replacement,
            "notes": notes,
        })

    if errors:
        print("Please check these entries before continuing:\n")
        for error in errors:
            print(f"- {error}")
        print("\nNo summary was written. Your checklist was not changed.")
        raise SystemExit(1)

    normalized.sort(key=lambda row: row["review_number"])
    totals = Counter(row["decision"] for row in normalized)

    by_label = []
    for label in VALID_LABELS:
        selected = [
            row for row in normalized if row["existing_label"] == label
        ]
        counts = Counter(row["decision"] for row in selected)
        by_label.append({
            "existing_label": label,
            "reviewed": len(selected),
            "correct": counts["correct"],
            "incorrect": counts["incorrect"],
            "unclear": counts["unclear"],
        })

    proposed_corrections = [
        row for row in normalized
        if row["decision"] == "incorrect" and row["replacement_label"]
    ]
    incorrect_without_replacement = [
        row for row in normalized
        if row["decision"] == "incorrect" and not row["replacement_label"]
    ]
    unclear = [
        row for row in normalized if row["decision"] == "unclear"
    ]

    summary = {
        "reviewed_clips": len(normalized),
        "cutoff": selection["cutoff"],
        "existing_label_correct": totals["correct"],
        "existing_label_incorrect": totals["incorrect"],
        "unclear": totals["unclear"],
        "by_existing_label": by_label,
        "proposed_corrections_not_applied": proposed_corrections,
        "incorrect_without_replacement": incorrect_without_replacement,
        "unclear_reviews": unclear,
        "all_review_decisions": normalized,
        "review_file_sha256": hashlib.sha256(
            review_path.read_bytes()
        ).hexdigest(),
        "dataset_modified": False,
        "interpretation": (
            "These are the reviewer's judgments on a deliberately varied "
            "20-clip pilot. They are not an estimate of the error rate "
            "across the dataset or across all Cleanlab flags."
        ),
    }

    json_path = REPORT_DIR / "pilot_review_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    csv_path = REPORT_DIR / "pilot_review_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_label[0]))
        writer.writeheader()
        writer.writerows(by_label)

    print("Review validation passed: all 20 entries are complete.\n")
    print(f"Existing label judged correct:   {totals['correct']}")
    print(f"Existing label judged incorrect: {totals['incorrect']}")
    print(f"Unclear:                         {totals['unclear']}")

    print("\nExisting label    Reviewed  Correct  Incorrect  Unclear")
    for row in by_label:
        print(
            f"{row['existing_label']:16s}"
            f"{row['reviewed']:8d}"
            f"{row['correct']:9d}"
            f"{row['incorrect']:11d}"
            f"{row['unclear']:9d}"
        )

    print(f"\nProposed replacements: {len(proposed_corrections)}")
    print(
        "Incorrect labels without a replacement: "
        f"{len(incorrect_without_replacement)}"
    )

    if proposed_corrections:
        print("\nProposed changes — not applied:")
        for row in proposed_corrections:
            print(
                f"  Review {row['review_number']:02d}: "
                f"{row['existing_label']} -> {row['replacement_label']}"
            )

    print(f"\nSummary: {json_path}")
    print(f"Summary table: {csv_path}")
    print("Your checklist, dataset labels and videos were not changed.")


if __name__ == "__main__":
    main()