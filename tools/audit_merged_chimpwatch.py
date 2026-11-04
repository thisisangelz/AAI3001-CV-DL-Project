"""Read-only audit of the merged ChimpWatch export (Python standard library only).

Run from the repository root. Original CSVs, JSONs and SQLite are never written.
The optional local ChimpACT annotations are checked against the export as well.
"""

import argparse
import collections
import csv
import functools
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sqlite3


@functools.lru_cache(maxsize=512)
def parse_json(value):
    return json.loads(value)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(
        "merged_chimpwatch_seed42_v1/merged_chimpwatch_seed42_v1"))
    parser.add_argument("--output", type=Path, default=Path("docs/merged_chimpwatch_audit"))
    parser.add_argument("--chimpact", type=Path, default=Path("data/ChimpACT_release_v1"))
    args = parser.parse_args()
    p = args.dataset.resolve()
    output = args.output.resolve()
    if output == p or p in output.parents:
        raise ValueError("Audit outputs must be outside the input dataset directory")
    output.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect((p / "dataset.sqlite").as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    labels = json.loads((p / "label_mapping.json").read_text())["target_labels"]
    record = json.loads((p / "build_record.json").read_text())
    checksums = json.loads((p / "output_checksums.json").read_text())
    videos = {r["video_key"]: dict(r) for r in conn.execute("SELECT * FROM videos")}
    summary = {
        "scope": "Export metadata and annotations; no video decoding or training-code audit",
        "video_count": len(videos),
        "output_checksums": {name: digest(p / name) == expected
                             for name, expected in checksums.items()},
        "sqlite_integrity": [r[0] for r in conn.execute("PRAGMA integrity_check")],
        "sqlite_foreign_key_violations": [list(r) for r in conn.execute("PRAGMA foreign_key_check")],
    }
    overlaps = []
    for unit in ("source_group", "split_unit", "sha256"):
        grouped = collections.defaultdict(list)
        for v in videos.values():
            grouped[v[unit]].append(v)
        crossing = [
            {"unit": unit, "value": k,
             "splits": sorted({v["split"] for v in members}),
             "videos": [v["video_key"] for v in members]}
            for k, members in grouped.items()
            if len({v["split"] for v in members}) > 1
        ]
        summary[unit + "_crossing_splits"] = len(crossing)
        overlaps.extend(crossing)
    summary["overlap_details"] = overlaps
    summary["independent_group_name_mismatches"] = []
    group_members = collections.defaultdict(list)
    for v in videos.values():
        expected = v["video_key"]
        if v["dataset"] == "chimpact":
            expected = re.sub(r"_clip_\d+_\d+$", "", expected)
        elif v["dataset"] == "chimpbehave":
            expected = re.sub(r"_\d+_\d+$", "", expected)
        if expected != v["source_group"]:
            summary["independent_group_name_mismatches"].append(v["video_key"])
        group_members[v["source_group"]].append(v)
    write_csv(output / "recording_groups.csv", [
        {"dataset": members[0]["dataset"], "source_group": group,
         "split": ";".join(sorted({v["split"] for v in members})),
         "videos": len(members)}
        for group, members in sorted(group_members.items())])

    split_stats = collections.defaultdict(collections.Counter)
    support = collections.defaultdict(collections.Counter)
    positive_groups = collections.defaultdict(set)
    positive_videos = collections.defaultdict(set)
    identity_splits = collections.defaultdict(collections.Counter)
    native_support = collections.Counter()
    issues = collections.Counter()
    examples = collections.defaultdict(list)
    chimpact_samples = collections.defaultdict(dict)
    for v in videos.values():
        stats = split_stats[v["dataset"], v["split"]]
        stats["videos"] += 1
        stats["shorter_than_20_frames"] += v["frame_count"] < 20
        stats["video_frames"] += v["frame_count"]
    def issue(name, sample_id):
        issues[name] += 1
        if len(examples[name]) < 5:
            examples[name].append(sample_id)

    for row in conn.execute("SELECT * FROM samples"):
        s = dict(row)
        v = videos.get(s["video_key"])
        if v is None:
            issue("missing_video", s["sample_id"])
            continue
        dataset, split = v["dataset"], v["split"]
        stats = split_stats[dataset, split]
        stats["annotation_records"] += 1
        eligible = bool(s["eligible_for_shared_training"])
        stats["eligible_records"] += eligible
        targets = parse_json(s["targets_json"])
        if len(targets) != len(labels) or any(t not in (-1, 0, 1) for t in targets):
            issue("invalid_targets", s["sample_id"])
            continue
        if not 0 <= s["frame_index"] < v["frame_count"]:
            issue("frame_out_of_range", s["sample_id"])
        box = parse_json(s["bbox_json"])
        valid = len(box) == 4 and all(math.isfinite(x) for x in box)
        valid = valid and box[2] > box[0] and box[3] > box[1]
        outside = valid and (box[0] < 0 or box[1] < 0 or box[2] > v["width"] or box[3] > v["height"])
        if not valid:
            issue("invalid_box", s["sample_id"])
        if outside:
            issue("box_outside_image", s["sample_id"])
        if valid and (min(box[2], v["width"]) <= max(box[0], 0)
                      or min(box[3], v["height"]) <= max(box[1], 0)):
            issue("empty_after_clipping", s["sample_id"])
        if bool(s["box_outside_image"]) != bool(outside) or bool(s["box_usable"]) != valid:
            issue("box_flag_disagreement", s["sample_id"])
        if s["duplicate_track_frame"]:
            issue("duplicate_track_frame_flag", s["sample_id"])
        if all(t == -1 for t in targets):
            stats["all_unknown_records"] += 1
        if eligible and (all(t == -1 for t in targets) or not valid or s["duplicate_track_frame"]):
            issue("eligibility_disagreement", s["sample_id"])
        positives = [labels[i] for i, t in enumerate(targets) if t == 1]
        if set(positives) != set(parse_json(s["shared_positive_labels_json"])):
            issue("positive_label_disagreement", s["sample_id"])
        for native in parse_json(s["native_labels_json"]):
            native_support[dataset, split, native, int(eligible)] += 1
        if dataset == "chimpact":
            identity_splits[dataset, s["native_track_id"]][split] += 1
            chimpact_samples[s["video_key"]][s["source_record_key"]] = s
        for i, t in enumerate(targets):
            support[dataset, split, labels[i]]["positive_all"] += t == 1
            if eligible:
                key = (dataset, split, labels[i])
                support[key][{-1: "unknown", 0: "negative", 1: "positive"}[t]] += 1
                if t == 1:
                    positive_groups[key].add(v["source_group"])
                    positive_videos[key].add(v["video_key"])
    for v in videos.values():
        if v["dataset"] == "chimpbehave":
            identity = re.sub(r"\d+$", "", v["source_group"].split(":", 1)[1])
            identity_splits["chimpbehave_filename_proxy", identity][v["split"]] += 1

    summary["quality_counts"] = dict(issues)
    summary["quality_examples"] = dict(examples)
    summary["split_summary"] = [
        {"dataset": d, "split": split, **dict(stats),
         "source_groups": sum(m[0]["dataset"] == d and m[0]["split"] == split
                              for m in group_members.values())}
        for (d, split), stats in sorted(split_stats.items())]
    summary["sample_count"] = sum(x["annotation_records"] for x in summary["split_summary"])
    write_csv(output / "split_summary.csv", summary["split_summary"],
              ["dataset", "split", "videos", "source_groups", "video_frames",
               "shorter_than_20_frames", "annotation_records", "eligible_records", "all_unknown_records"])
    rows = []
    for (d, split, label), counts in sorted(support.items()):
        rows.append({"dataset": d, "split": split, "label": label,
                     **{name: counts[name] for name in ("positive", "negative", "unknown", "positive_all")},
                     "positive_source_groups": len(positive_groups[d, split, label]),
                     "positive_videos": len(positive_videos[d, split, label])})
    write_csv(output / "class_support.csv", rows)
    # Oracle dataset-membership baseline, not an image classifier: assign a high
    # score to the two partially annotated sources and a low score to ChimpACT.
    # AP is computed after removing unknown targets, with tied scores grouped.
    shortcut_rows = []
    for split in ("validation", "test"):
        for label in labels[:3]:
            cp = support["chimpact", split, label]["positive"]
            cn = support["chimpact", split, label]["negative"]
            ep = sum(support[d, split, label]["positive"]
                     for d in ("chimpbehave", "panaf500_chimp"))
            en = sum(support[d, split, label]["negative"]
                     for d in ("chimpbehave", "panaf500_chimp"))
            total_positive, total_known = cp + ep, cp + cn + ep + en
            ap = ((ep / total_positive) * (ep / (ep + en))
                  + (cp / total_positive) * (total_positive / total_known))
            shortcut_rows.append({"split": split, "label": label,
                                  "dataset_only_masked_average_precision": ap,
                                  "chimpact_positive": cp, "chimpact_negative": cn,
                                  "other_positive": ep, "other_negative": en})
    write_csv(output / "dataset_shortcut_baseline.csv", shortcut_rows)
    summary["dataset_shortcut_baseline"] = shortcut_rows
    write_csv(output / "native_label_support.csv", [
        {"dataset": d, "split": split, "native_label": label, "eligible": eligible, "records": n}
        for (d, split, label, eligible), n in sorted(native_support.items())])
    write_csv(output / "identity_overlap.csv", [
        {"dataset_or_proxy": d, "identity": identity,
         **{split: counts[split] for split in ("train", "validation", "test")},
         "split_count": len(counts)}
        for (d, identity), counts in sorted(identity_splits.items())])
    summary["missing_positive_classes"] = {
        split: [label for label in labels if sum(support[d, split, label]["positive"]
                 for d in {v["dataset"] for v in videos.values()}) == 0]
        for split in ("train", "validation", "test")}
    summary["build_annotation_count_agrees"] = record["annotation_counts"] == {
        d: sum(stats["annotation_records"] for (dd, _), stats in split_stats.items() if dd == d)
        for d in {v["dataset"] for v in videos.values()}}
    summary["build_positive_coverage_agrees"] = all(
        record["positive_class_coverage"][split].get(label, 0)
        == sum(support[d, split, label]["positive"] for d in {v["dataset"] for v in videos.values()})
        for split in ("train", "validation", "test") for label in labels)

    duplicates = [dict(r) for r in conn.execute("""
        SELECT video_key, frame_index, native_track_id, COUNT(*) AS records,
               SUM(duplicate_track_frame) AS flagged,
               COUNT(DISTINCT bbox_json) AS distinct_boxes
        FROM samples GROUP BY video_key, frame_index, native_track_id HAVING COUNT(*) > 1
    """)]
    summary["duplicate_track_frame_groups"] = duplicates
    summary["csv_comparison"] = {}
    for name in ("videos", "train", "validation", "test"):
        with (p / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            select = ",".join("s." + f for f in fields) if name != "videos" else "*"
            query = "SELECT * FROM videos ORDER BY video_key" if name == "videos" else (
                "SELECT " + select + " FROM samples s JOIN videos v USING(video_key) "
                "WHERE v.split = ? ORDER BY s.sample_id")
            actual = conn.execute(query, () if name == "videos" else (name,))
            mismatch, n = 0, 0
            for csv_row, db_row in itertools.zip_longest(reader, actual):
                n += 1
                if csv_row is None or db_row is None:
                    mismatch += 1
                elif any(csv_row[f] != ("" if db_row[f] is None else str(db_row[f])) for f in fields):
                    mismatch += 1
            summary["csv_comparison"][name] = {"rows": n, "mismatches": mismatch}
    with (p / "mapping_review.csv").open(newline="", encoding="utf-8") as stream:
        actual = {r["sample_id"] for r in csv.DictReader(stream)}
    expected = {r[0] for r in conn.execute("SELECT sample_id FROM samples WHERE mapping_status='needs_mapping_review'")}
    summary["mapping_review"] = {"records": len(actual), "missing": len(expected - actual), "extra": len(actual - expected)}
    transitions = collections.Counter((v["original_split"], v["split"]) for v in videos.values()
                                      if v["dataset"] == "panaf500_chimp")
    summary["panaf_original_to_merged_split"] = [
        {"original": a, "merged": b, "videos": n} for (a, b), n in sorted(transitions.items())]

    if args.chimpact.is_dir():
        fingerprints = json.loads((p / "annotation_fingerprints.json").read_text())
        local = {"hash_mismatches": [], "missing_files": [], "annotation_mismatch_counts": {},
                 "annotation_mismatch_examples": {},
                 "annotations_checked": 0, "annotations_absent_from_export": 0}
        for name, expected in fingerprints.items():
            path = args.chimpact / ("action_list.txt" if name.endswith("action_list.txt") else "labels/" + Path(name).name)
            if not path.is_file():
                local["missing_files"].append(str(path))
            elif digest(path) != expected:
                local["hash_mismatches"].append(str(path))
        for path in sorted((args.chimpact / "labels").glob("*.json")):
            source = json.loads(path.read_text())
            annotations = source["annotations"]
            # COCO image IDs can continue across files; filenames number each
            # clip's annotated images locally, at a stride of ten video frames.
            frames = {image["id"]: int(Path(image["file_name"]).stem) * 10
                      for image in source["images"]}
            for ann in annotations:
                local["annotations_checked"] += 1
                s = chimpact_samples["chimpact:" + path.stem].get(str(ann["id"]))
                if s is None:
                    local["annotations_absent_from_export"] += 1
                    continue
                native = [labels[i] for i in ann.get("behaviors", [])]
                x, y, w, h = ann["bbox"]
                matching = {
                    "native_labels": set(native) == set(parse_json(s["native_labels_json"])),
                    "track_id": s["native_track_id"] == str(ann["bbox_id"]),
                    "frame_index": s["frame_index"] == frames[ann["image_id"]],
                    "box": all(math.isclose(a, b, abs_tol=1e-7)
                               for a, b in zip([x, y, x+w, y+h], parse_json(s["bbox_json"]))),
                }
                for field, agrees in matching.items():
                    if not agrees:
                        counts = local["annotation_mismatch_counts"]
                        counts[field] = counts.get(field, 0) + 1
                        sample_ids = local["annotation_mismatch_examples"].setdefault(field, [])
                        if len(sample_ids) < 5:
                            sample_ids.append(s["sample_id"])
        old_splits = {}
        for name in ("train", "val", "test"):
            path = args.chimpact / "splits" / (name + ".csv")
            if path.is_file():
                for video in path.read_text().splitlines():
                    old_splits["chimpact:" + video] = name
        local["local_original_to_merged_split"] = [
            {"local_original": a, "merged": b, "videos": n}
            for (a, b), n in sorted(collections.Counter(
                (old_splits[k], v["split"]) for k, v in videos.items() if k in old_splits).items())]
        summary["local_chimpact_verification"] = local
    conn.close()
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in (
        "video_count", "sample_count", "output_checksums", "source_group_crossing_splits",
        "split_unit_crossing_splits", "sha256_crossing_splits", "quality_counts",
        "missing_positive_classes", "csv_comparison", "build_positive_coverage_agrees")}, indent=2))
    print("Audit written to", output)


if __name__ == "__main__":
    main()
