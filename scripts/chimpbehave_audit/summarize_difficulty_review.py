import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    REPO_ROOT
    / "audit_work/chimpbehave_difficulty/difficulty_review_with_splits.csv"
)
OUTPUT = REPO_ROOT / "reports/chimpbehave_difficulty"


def csv_bytes(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def main():
    original_bytes = INPUT.read_bytes()
    input_hash = hashlib.sha256(original_bytes).hexdigest()

    reader = csv.DictReader(
        io.StringIO(original_bytes.decode("utf-8-sig"), newline="")
    )
    rows = list(reader)

    if len(rows) != 20:
        raise ValueError("Expected exactly 20 reviewed clips.")

    numbers = [int(row["review_number"]) for row in rows]
    if sorted(numbers) != list(range(1, 21)):
        raise ValueError("Expected unique review numbers 1–20.")

    errors = []

    for row in rows:
        number = row["review_number"]

        if row["warning_decision"] not in {
            "acceptable", "real_problem", "unclear"
        }:
            errors.append(f"Review {number}: invalid warning_decision.")

        if row["view_obstructed"] not in {"", "yes", "no", "unclear"}:
            errors.append(f"Review {number}: invalid obstruction response.")

        if row.get("visual_difficulty", "") not in {
            "", "none", "mild", "substantial", "unclear"
        }:
            errors.append(f"Review {number}: invalid visibility assessment.")

    if errors:
        raise ValueError("\n".join(errors))

    rows.sort(key=lambda row: int(row["review_number"]))

    totals = Counter(row["warning_decision"] for row in rows)
    reason_counts = defaultdict(Counter)
    problem_reviews = defaultdict(list)

    for row in rows:
        reason_counts[row["primary_review_reason"]][
            row["warning_decision"]
        ] += 1

        tags = {
            tag.strip()
            for tag in row["problem_types"].split(";")
            if tag.strip()
        }
        for tag in sorted(tags):
            problem_reviews[tag].append(int(row["review_number"]))

    warning_summary = []
    for reason, counts in sorted(reason_counts.items()):
        warning_summary.append({
            "primary_warning": reason,
            "reviewed": sum(counts.values()),
            "acceptable": counts["acceptable"],
            "real_problem": counts["real_problem"],
            "unclear": counts["unclear"],
        })

    concerns = [
        row for row in rows
        if row["problem_types"].strip()
        or row["warning_decision"] in {"real_problem", "unclear"}
    ]

    concern_fields = [
        "review_number",
        "clip_name",
        "existing_label",
        "primary_review_reason",
        "warning_decision",
        "view_obstructed",
        "visual_difficulty",
        "short_clip_action_evidence",
        "assessment_basis",
        "problem_types",
        "observed_problem",
        "notes",
        "fold_1_split",
        "fold_2_split",
        "fold_3_split",
        "fold_4_split",
        "fold_5_split",
        "validation_split_status",
        "model_failure_verified",
    ]

    missing_obstruction = [
        int(row["review_number"])
        for row in rows
        if not row["view_obstructed"].strip()
    ]

    missing_assessment_basis = [
        int(row["review_number"])
        for row in rows
        if not row.get("assessment_basis", "").strip()
    ]

    focused_assessments = [
        {
            "review_number": int(row["review_number"]),
            "visibility_assessment": row.get("visual_difficulty", ""),
            "short_clip_action_evidence": row.get(
                "short_clip_action_evidence", ""
            ),
            "assessment_basis": row.get("assessment_basis", ""),
            "observed_problem": row["observed_problem"],
        }
        for row in rows
        if row.get("visual_difficulty", "").strip()
        or row.get("short_clip_action_evidence", "").strip()
    ]

    summary = {
        "dataset": "ChimpBehave only",
        "review_file_sha256": input_hash,
        "reviewed_clips": len(rows),
        "distinct_segments": len({
            row["original_segment"] for row in rows
        }),
        "primary_warning_decisions": dict(totals),
        "warning_summary": warning_summary,
        "problem_types_and_review_numbers": dict(problem_reviews),
        "clips_with_recorded_concerns": len(concerns),
        "acceptable_primary_warning_with_additional_concern": [
            int(row["review_number"])
            for row in concerns
            if row["warning_decision"] == "acceptable"
        ],
        "obstruction_responses": dict(Counter(
            row["view_obstructed"] or "not_recorded"
            for row in rows
        )),
        "obstruction_response_not_recorded": missing_obstruction,
        "assessment_basis_not_recorded": missing_assessment_basis,
        "focused_assessments": focused_assessments,
        "fold_1_counts": dict(Counter(
            row["fold_1_split"] for row in rows
        )),
        "interpretation": [
            "Warning decisions assess the primary screening reason.",
            "An acceptable primary warning does not clear other concerns.",
            "The visual_difficulty field records visibility severity "
            "in focused assessments; label-specific action evidence "
            "is recorded separately.",
            "Substantial occlusion can coexist with visible action evidence.",
            "Clear visibility can coexist with insufficient evidence "
            "for the supplied action label.",
            "Blank fields mean not recorded, not no problem.",
            "Human observations do not establish model failure or success.",
            "This deliberately selected pilot cannot estimate "
            "dataset-wide difficulty or missed-problem rates.",
            "No unflagged control clips have been reviewed in this pilot.",
        ],
        "proposed_rules_for_further_validation": [
            "Do not automatically exclude clips solely because they "
            "fall in the lowest-sharpness tail.",
            "Do not automatically exclude clips solely because their "
            "annotation boxes cross the image boundary.",
            "Use low-motion and conflicting-boundary flags as review prompts.",
            "Assess occlusion extent and remaining action cues separately.",
            "Judge action evidence in the actual short clip before "
            "using longer context.",
            "Keep label concerns separate from visibility problems.",
        ],
        "automatic_exclusions_applied": False,
        "labels_changed": False,
        "cleanlab_used": False,
    }

    concern_rows = [
        {field: row.get(field, "") for field in concern_fields}
        for row in concerns
    ]

    artifacts = {
        "warning_review_counts.csv": csv_bytes(
            warning_summary, list(warning_summary[0])
        ),
        "reviewed_concerns.csv": csv_bytes(
            concern_rows, concern_fields
        ),
        # Publish the summary last; its hash identifies the source CSV.
        "review_summary.json": json.dumps(
            summary, indent=2
        ).encode("utf-8"),
    }

    if INPUT.read_bytes() != original_bytes:
        raise RuntimeError("The review CSV changed during analysis.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name in artifacts:
        target = OUTPUT / name
        if target.is_symlink():
            raise ValueError(f"Refusing to replace a symbolic link: {target}")
        if target.exists() and not target.is_file():
            raise ValueError(f"Expected a regular report file: {target}")

    for name, contents in artifacts.items():
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{name}.",
                suffix=".tmp",
                dir=OUTPUT,
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(contents)

            os.replace(temporary_path, OUTPUT / name)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    for name, expected in artifacts.items():
        if (OUTPUT / name).read_bytes() != expected:
            raise RuntimeError(f"Report verification failed: {name}")

    print("Review summary refreshed successfully.")
    print("Reviewed clips:", len(rows))
    print("Primary-warning assessments:", dict(totals))
    print("Clips with recorded concerns:", len(concerns))

    print("\nRecorded concerns — categories may overlap:")
    for problem, reviews in sorted(problem_reviews.items()):
        print(f"  {problem}: {len(reviews)} clips; reviews {reviews}")

    print("\nFocused assessments:")
    for item in focused_assessments:
        print(
            f"  Review {item['review_number']:02d}: "
            f"visibility={item['visibility_assessment'] or 'not recorded'}; "
            f"action evidence={item['short_clip_action_evidence'] or 'not recorded'}"
        )

    print("\nObstruction response not recorded:", missing_obstruction)
    print("Assessment basis not recorded:", missing_assessment_basis)
    print(f"\nReports refreshed in: {OUTPUT}")
    print("The review CSV, source labels and videos were not changed.")
    print("No exclusions were applied.")


if __name__ == "__main__":
    main()