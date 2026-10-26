"""Read-only export verification; no training, flag inspection or review parsing."""
import csv
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    classes = [r["action"] for r in read("class_prevalence.csv")]
    count = read("cooccurrence_counts_23x23.csv")
    conditional = read("conditional_percent_23x23.csv")
    sessions = read("cooccurrence_sessions_23x23.csv")
    long = read("all_pairs_long.csv")
    summary = read("pair_summary.csv")
    grouped = read("pair_by_parent_session.csv")
    assert len(classes) == len(count) == len(conditional) == len(sessions) == 23
    assert len(long) == 529 and len(summary) == 10 and len(grouped) == 190
    assert [r["action"] for r in count] == classes
    assert list(count[0]) == ["action", *classes]
    for row in long:
        a, b = int(row["first_raw_id"]), int(row["second_raw_id"])
        both = int(row["both_count"])
        first = int(row["first_total"])
        assert both == int(count[a][classes[b]]) == int(count[b][classes[a]])
        assert int(row["parent_sessions_both"]) == int(sessions[a][classes[b]])
        assert sum(int(row[k]) for k in ("both_count", "first_without_second_count", "second_without_first_count", "neither_count")) == 44668
        assert both + int(row["first_without_second_count"]) == first
        if first:
            assert math.isclose(float(conditional[a][classes[b]]), 100*both/first, abs_tol=1e-12)
        else:
            assert conditional[a][classes[b]] == row["conditional_second_given_first_percent"] == ""
    for row in summary:
        parts = [r for r in grouped if (r["first_action"],r["second_action"]) == (row["first_action"],row["second_action"])]
        assert len(parts) == len({p["session_id"] for p in parts}) == 19
        for field in ("both_count", "first_total", "second_total", "first_without_second_count"):
            assert int(row[field]) == sum(int(p[field]) for p in parts)
        assert int(row["parent_sessions_both"]) == sum(int(p["both_count"]) > 0 for p in parts)
        assert int(row["parent_sessions_first"]) == sum(int(p["first_total"]) > 0 for p in parts)
    assert sum(int(r["sample_count"]) for r in read("label_cardinality.csv")) == 44668
    provenance = json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))
    assert hashlib.file_digest((OUT / "analyse_cooccurrence.py").open("rb"), "sha256").hexdigest() == provenance["analysis_script_sha256"]
    for name, digest in provenance["protected_sha256"].items():
        with (PROJECT / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
    print(f"PASS: saved CSV round trips; 529 cells; 10 pairs; 190 session rows; {len(provenance['protected_sha256'])} protected hashes unchanged.")


if __name__ == "__main__":
    main()
