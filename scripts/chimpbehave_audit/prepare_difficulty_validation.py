import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from prepare_difficulty_videos import load_splits


REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = REPO_ROOT / "audit_work/chimpbehave_difficulty"
OUTPUT = AUDIT_DIR / "validation_round1"

SEED = 42
PER_GROUP = 10


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order_key(text):
    return hashlib.sha256(f"{SEED}:{text}".encode("utf-8")).hexdigest()


def parse_boolean(value):
    value = value.strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"Unexpected boolean value: {value!r}")
    return value == "true"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()

    if OUTPUT.exists():
        raise FileExistsError(
            f"Validation output already exists: {OUTPUT}\n"
            "Preserve it so any review decisions are not overwritten."
        )

    measurements_path = AUDIT_DIR / "all_clip_measurements.csv"
    first_review_path = AUDIT_DIR / "difficulty_review_with_splits.csv"

    measurements = read_csv(measurements_path)
    previous_reviews = read_csv(first_review_path)

    excluded_sources = {
        row["source_recording"] for row in previous_reviews
    }

    pools = {
        "flagged": defaultdict(list),
        "unflagged": defaultdict(list),
    }

    for row in measurements:
        if row["source_recording"] in excluded_sources:
            continue
        if parse_boolean(row["technical_issue"]):
            continue

        group = (
            "flagged"
            if parse_boolean(row["manual_review_candidate"])
            else "unflagged"
        )
        pools[group][row["source_recording"]].append(row)

    chosen_sources = set()
    selected = []

    # Select source recordings first, then one clip per recording.
    # This is a source-diverse pilot, not a random sample of all clips.
    for group in ("flagged", "unflagged"):
        available_sources = sorted(
            (
                source
                for source in pools[group]
                if source not in chosen_sources
            ),
            key=lambda source: (
                order_key(f"source:{group}:{source}"),
                source,
            ),
        )

        if len(available_sources) < PER_GROUP:
            raise ValueError(
                f"Not enough unused source recordings for {group}. "
                "No files were written."
            )

        for source in available_sources[:PER_GROUP]:
            chosen_sources.add(source)

            chosen = min(
                pools[group][source],
                key=lambda row: (
                    order_key(f"clip:{group}:{row['clip_name']}"),
                    row["clip_name"],
                ),
            )

            selected.append({
                "group": group,
                "measurement": chosen,
            })

    # Mix the presentation order so group membership is not apparent.
    selected.sort(key=lambda item: (
        order_key(f"presentation:{item['measurement']['clip_name']}"),
        item["measurement"]["clip_name"],
    ))

    if len(selected) != 20 or len(chosen_sources) != 20:
        raise ValueError("Expected 20 clips from 20 distinct recordings.")

    if chosen_sources & excluded_sources:
        raise ValueError("Previously reviewed sources were selected.")

    with zipfile.ZipFile(args.zip, "r") as archive:
        splits = load_splits(archive)

        checklist = []
        comparison_records = []

        for number, item in enumerate(selected, start=1):
            original = item["measurement"]
            filename = original["clip_name"]

            if archive.getinfo(original["zip_member"]).is_dir():
                raise ValueError("Expected a video ZIP member.")

            row = {
                "review_number": number,
                "clip_name": filename,
                "zip_member": original["zip_member"],
                "original_segment": original["original_segment"],
                "source_recording": original["source_recording"],
                "existing_label": original["existing_label"],
                "clip_start_frame": original["clip_start_frame"],
                "clip_end_frame": original["clip_end_frame"],
            }

            for fold in range(1, 6):
                row[f"fold_{fold}_split"] = splits[fold].get(
                    filename, "not_listed"
                )

            row.update({
                "validation_split_status": (
                    "not_provided_in_supplied_official_fold_files"
                ),
                "view_obstructed": "",
                "visibility_difficulty": "",
                "label_action_evidence": "",
                "visible_actions": "",
                "problem_types": "",
                "observations": "",
                "review_basis": "",
                "notes": "",
            })
            checklist.append(row)

            # Keep automated findings out of the reviewer-facing CSV.
            comparison_records.append({
                "review_number": number,
                "clip_name": filename,
                "screening_group": item["group"],
                "automatic_review_reasons": json.loads(
                    original["review_reasons"]
                ),
                "content_sha256": original["content_sha256"],
            })

    source_record = {
        "purpose": (
            "Fresh review of flagged and unflagged clips to assess "
            "screening usefulness and identify missed difficulties."
        ),
        "seed": SEED,
        "selection_method": (
            "Deterministic hash ordering: choose 10 flagged sources, "
            "then 10 unused unflagged sources; choose one clip per "
            "source and mix presentation order."
        ),
        "group_counts": dict(Counter(
            item["group"] for item in selected
        )),
        "excluded_source_recordings": sorted(excluded_sources),
        "selected_source_recordings": sorted(chosen_sources),
        "measurements_sha256": file_hash(measurements_path),
        "first_review_sha256": file_hash(first_review_path),
        "script_sha256": file_hash(Path(__file__).resolve()),
        "comparisons_for_after_review": comparison_records,
        "limitations": [
            "A small source-diverse pilot, not a dataset prevalence estimate.",
            "Flagged and unflagged groups may have different action mixes.",
            "Unflagged means no screening warning, not proven easy.",
            "This does not measure actual classifier performance.",
            "Official fold assignments are recorded, not changed.",
        ],
    }

    OUTPUT.mkdir(parents=True)

    checklist_path = OUTPUT / "review_20.csv"
    with checklist_path.open(
        "x", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(checklist[0])
        )
        writer.writeheader()
        writer.writerows(checklist)

    record_path = OUTPUT / "selection_record.json"
    with record_path.open("x", encoding="utf-8") as handle:
        json.dump(source_record, handle, indent=2)

    print("Selected 20 fresh clips from 20 distinct source recordings.")
    print("Screening groups: 10 flagged, 10 unflagged.")
    print("Previously reviewed source recordings selected: 0")

    print("\nExisting action labels represented:")
    for label, count in sorted(Counter(
        row["existing_label"] for row in checklist
    ).items()):
        print(f"  {label}: {count}")

    print(f"\nReviewer checklist: {checklist_path}")
    print(f"Comparison record: {record_path}")
    print("Keep the comparison record unopened until review is complete.")
    print("No source videos, labels or previous reviews were changed.")


if __name__ == "__main__":
    main()