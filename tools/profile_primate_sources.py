"""Profile the extracted native sources for a new merge design.

Does not read the old merged dataset or merger notebook, change source files,
create new splits, or manufacture labels. MP4 timing is container metadata;
decoding/visual alignment is a separate quality gate.
"""

import argparse
import collections
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zipfile


def children(data):
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = len(data) - offset
        if size < header or offset + size > len(data):
            raise ValueError("Invalid MP4 atom size")
        yield kind, data[offset + header:offset + size]
        offset += size


def mp4_metadata(path):
    movie = None
    with path.open("rb") as stream:
        end = path.stat().st_size
        while stream.tell() + 8 <= end:
            start = stream.tell()
            size, kind = struct.unpack(">I4s", stream.read(8))
            header = 8
            if size == 1:
                size = struct.unpack(">Q", stream.read(8))[0]
                header = 16
            elif size == 0:
                size = end - start
            if size < header or start + size > end:
                raise ValueError(f"Invalid MP4 atom in {path}")
            if kind == b"moov":
                movie = stream.read(size - header)
                break
            stream.seek(start + size)
    if movie is None:
        raise ValueError(f"No MP4 movie metadata: {path}")
    streams = []
    for kind, track in children(movie):
        if kind != b"trak":
            continue
        track_atoms = dict(children(track))
        media = dict(children(track_atoms[b"mdia"]))
        if media[b"hdlr"][8:12] != b"vide":
            continue
        mdhd = media[b"mdhd"]
        timescale = struct.unpack_from(">I", mdhd, 20 if mdhd[0] == 1 else 12)[0]
        table = dict(children(dict(children(media[b"minf"]))[b"stbl"]))
        timing = table[b"stts"]
        entries = struct.unpack_from(">I", timing, 4)[0]
        pairs = [struct.unpack_from(">II", timing, 8 + i * 8) for i in range(entries)]
        count = sum(n for n, _ in pairs)
        ticks = sum(n * delta for n, delta in pairs)
        if b"stsz" in table and struct.unpack_from(">I", table[b"stsz"], 8)[0] != count:
            raise ValueError(f"MP4 sample-count disagreement: {path}")
        width, height = struct.unpack(">II", track_atoms[b"tkhd"][-8:])
        rate = Fraction(count * timescale, ticks)
        streams.append({"width": width // 65536, "height": height // 65536,
                        "frame_count": count, "fps_num": rate.numerator,
                        "fps_den": rate.denominator, "duration_seconds": ticks / timescale,
                        "variable_frame_durations": len({d for _, d in pairs}) > 1})
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    return streams[0]


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("docs/primate_merge_design"))
    parser.add_argument("--hash-videos", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts = collections.defaultdict(collections.Counter)
    support = collections.Counter()
    label_groups = collections.defaultdict(set)
    group_labels = collections.defaultdict(collections.Counter)
    video_rows, conflict_rows, quality_examples = [], [], []
    ca_root = args.data / "ChimpACT_release_v1"
    blocks = re.findall(r"item\s*\{(.*?)\}", (ca_root / "action_list.txt").read_text(), re.S)
    labels = dict(sorted((int(re.search(r"id:\s*(\d+)", b).group(1))-1,
                          re.search(r'name:\s*"([^"]+)"', b).group(1)) for b in blocks))
    native_splits = {}
    for split, name in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        for row in csv.reader((ca_root / "splits" / name).open()):
            if row:
                native_splits[Path(row[0]).stem] = split
    broad_map = {"moving": "horizontal_movement", "walking": "horizontal_movement",
                 "running": "horizontal_movement", "climbing": "climbing",
                 "climbing_up": "climbing", "climbing_down": "climbing",
                 "resting": "stationary", "sleeping": "stationary",
                 "sitting": "stationary", "standing": "stationary"}
    uuid_collisions, numeric_collisions = collections.Counter(), collections.Counter()
    uuid_identities = collections.defaultdict(set)
    numeric_uuids = collections.defaultdict(set)
    cb_intervals = collections.defaultdict(list)

    def add_video(dataset, video_id, path, group, split, frames):
        meta = mp4_metadata(path)
        row = {"dataset": dataset, "video_id": video_id, "path": path.as_posix(),
               "parent_recording": group, "native_split": split, **meta,
               "explicit_annotation_frames": len(frames), "box_records": 0,
               "empty_annotation_frames": 0}
        if args.hash_videos:
            with path.open("rb") as stream:
                row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            row["sha256"] = ""
        counts[dataset]["videos"] += 1
        counts[dataset]["declared_video_frames"] += meta["frame_count"]
        counts[dataset]["explicit_annotation_frames"] += len(frames)
        frame_ids = set()
        for index, boxes, image in frames:
            if index in frame_ids:
                counts[dataset]["duplicate_frame_records"] += 1
            frame_ids.add(index)
            if index < 0 or index >= meta["frame_count"]:
                counts[dataset]["annotation_frames_outside_video"] += 1
                continue
            if not boxes:
                counts[dataset]["explicit_empty_frames"] += 1
                row["empty_annotation_frames"] += 1
            if image:
                source_dimensions = []
                for field in ("width", "height"):
                    value = image[field]
                    if isinstance(value, list) and len(value) == 1:
                        counts[dataset]["singleton_list_dimension_fields"] += 1
                        value = value[0]
                    source_dimensions.append(value)
                if tuple(source_dimensions) != (meta["width"], meta["height"]):
                    counts[dataset]["image_video_dimension_disagreement"] += 1
            if image and image.get("box_cnt", len(boxes)) != len(boxes):
                counts[dataset]["declared_box_count_disagreement"] += 1
            counts[dataset]["frames_with_multiple_boxes"] += len(boxes) > 1
            for box, native, identity, track in boxes:
                counts[dataset]["box_records"] += 1
                row["box_records"] += 1
                key = (dataset, video_id, index, str(track))
                uuid_collisions[key] += 1
                numeric_collisions[dataset, video_id, index, str(identity)] += 1
                uuid_identities[dataset, video_id, str(track)].add(str(identity))
                numeric_uuids[dataset, video_id, str(identity)].add(str(track))
                if not native:
                    counts[dataset]["boxes_without_native_behavior"] += 1
                for label in set(native):
                    support[dataset, split, "native", label] += 1
                    label_groups[dataset, split, "native", label].add(group)
                    group_labels[dataset, group, split][label] += 1
                broad = {broad_map[label] for label in native if label in broad_map}
                counts[dataset]["coarse_unknown_boxes"] += len(broad) == 0
                counts[dataset]["coarse_conflicting_boxes"] += len(broad) > 1
                if len(broad) == 1:
                    label = next(iter(broad))
                    support[dataset, split, "broad", label] += 1
                    label_groups[dataset, split, "broad", label].add(group)
                elif len(broad) > 1:
                    conflict_rows.append({"dataset": dataset, "video_id": video_id,
                                          "frame_index": index, "identity": identity,
                                          "track": track, "native_labels": json.dumps(native)})
                x1, y1, x2, y2 = box
                outside = x1 < 0 or y1 < 0 or x2 > meta["width"] or y2 > meta["height"]
                invalid = not all(math.isfinite(v) for v in box) or x2 <= x1 or y2 <= y1
                invalid = invalid or min(x2, meta["width"]) <= max(x1, 0) or min(y2, meta["height"]) <= max(y1, 0)
                counts[dataset]["out_of_bounds_boxes"] += outside
                counts[dataset]["unusable_clipped_boxes"] += invalid
                if (outside or invalid) and len(quality_examples) < 12:
                    quality_examples.append({"dataset": dataset, "video_id": video_id,
                                             "frame_index": index, "raw_xyxy": box})
        video_rows.append(row)

    for path in sorted((ca_root / "labels").glob("*.json")):
        doc = json.loads(path.read_text())
        by_image = collections.defaultdict(list)
        for a in doc["annotations"]:
            x, y, w, h = a["bbox"]
            by_image[a["image_id"]].append(([x, y, x+w, y+h],
                                           [labels[i] for i in a["behaviors"]],
                                           a["bbox_id"], a["bbox_id_ori"]))
        frames = [(int(Path(i["file_name"]).stem) * 10, by_image[i["id"]], i) for i in doc["images"]]
        add_video("chimpact", path.stem, ca_root / "videos_full" / (path.stem + ".mp4"),
                  path.stem.rsplit("_clip_", 1)[0], native_splits[path.stem], frames)
    print("ChimpACT native profiling complete", flush=True)
    cb = args.data / "chimpbehave"
    with (cb / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    cb_labels = {}
    for row in raw_rows:
        key = row["new_filename_with_ext"]
        value = (row["class"], int(row["class_id"]))
        if key in cb_labels and cb_labels[key] != value:
            raise ValueError("Conflicting ChimpBehave labels")
        cb_labels[key] = value
    counts["chimpbehave"]["duplicate_identical_label_rows"] = len(raw_rows) - len(cb_labels)
    for name, (label, _) in sorted(cb_labels.items()):
        stem = Path(name).stem
        group, first, last = stem.rsplit("_", 2)
        cb_intervals[group].append((int(first), int(last), label, stem))
        ann = json.loads((cb / "bboxes" / (stem + "_bboxes.json")).read_text())
        frames = []
        for frame in ann:
            boxes = [(b[1:5], [label], 0, 0) for b in frame["track_bboxes"][0] if b[0] == 0]
            if len(boxes) != 1:
                counts["chimpbehave"]["nonunique_focal_track_frames"] += 1
            frames.append((int(frame["frame_id"]), boxes, None))
        add_video("chimpbehave", stem, cb / "original" / name, group, "unassigned", frames)
    print("ChimpBehave native profiling complete", flush=True)
    pa = args.data / "PanAf500_chimp"
    for path in sorted((pa / "annotations").rglob("*.json")):
        doc = json.loads(path.read_text())
        frames = []
        for frame in doc["annotations"]:
            boxes = []
            for d in frame["detections"]:
                if d["species"].lower() != "chimpanzee":
                    counts["panaf500_chimp"]["non_chimp_detections"] += 1
                boxes.append((d["bbox"], [d["behaviour"]], d["ape_id"], d["ape_id"]))
            frames.append((int(frame["frame_id"])-1, boxes, None))
        add_video("panaf500_chimp", doc["video"], pa / "videos" / (doc["video"] + ".mp4"),
                  doc["video"], path.parent.name, frames)
    print("PanAf native profiling complete", flush=True)

    parent_splits = collections.defaultdict(set)
    fps_counts = collections.Counter()
    short_counts = collections.defaultdict(collections.Counter)
    hash_members = collections.defaultdict(list)
    for v in video_rows:
        parent_splits[v["dataset"], v["parent_recording"]].add(v["native_split"])
        fps_counts[v["dataset"], v["fps_num"], v["fps_den"]] += 1
        for seconds in (0.8, 1.0, 2.5):
            short_counts[v["dataset"]][str(seconds)] += v["duration_seconds"] < seconds
        if v["sha256"]:
            hash_members[v["sha256"]].append(v["dataset"] + ":" + v["video_id"])
    interval_overlaps = []
    for group, intervals in cb_intervals.items():
        intervals.sort()
        for i, left in enumerate(intervals):
            for right in intervals[i+1:]:
                if right[0] > left[1]:
                    break
                interval_overlaps.append({"recording": group, "left_video": left[3],
                                          "right_video": right[3],
                                          "overlap_parent_frames": min(left[1], right[1])-right[0]+1,
                                          "left_label": left[2], "right_label": right[2]})
    summary = {
        "scope": "Extracted native files only; old merged files/notebook are not read",
        "media_metadata_scope": "MP4 sample tables and headers; no decoded pixel verification",
        "counts": {k: dict(v) for k, v in counts.items()},
        "parent_recordings": dict(collections.Counter(d for d, _ in parent_splits)),
        "native_parent_groups_crossing_splits": [{"dataset": d, "recording": g, "splits": sorted(s)}
                                                for (d, g), s in parent_splits.items() if len(s) > 1],
        "video_frame_rates": [{"dataset": d, "fps_num": n, "fps_den": den, "videos": count}
                              for (d, n, den), count in sorted(fps_counts.items())],
        "videos_shorter_than_seconds": {d: dict(c) for d, c in short_counts.items()},
        "original_track_frame_collision_keys": sum(n > 1 for n in uuid_collisions.values()),
        "numeric_identity_frame_collision_keys": sum(n > 1 for n in numeric_collisions.values()),
        "numeric_id_video_pairs_with_multiple_tracks": sum(len(ids) > 1 for ids in numeric_uuids.values()),
        "original_tracks_with_multiple_numeric_ids": sum(len(ids) > 1 for ids in uuid_identities.values()),
        "native_tracks_by_dataset": dict(collections.Counter(d for d, _, _ in uuid_identities)),
        "exact_duplicate_video_components": [ids for ids in hash_members.values() if len(ids) > 1],
        "cb_candidate_parent_interval_overlaps": len(interval_overlaps),
        "quality_examples": quality_examples,
        "missing_chimpbehave_reference_files": [name for name in
            ("official_metadata", "acquisition_validation.json", "source_file_fingerprints.csv")
            if not (cb / name).exists()],
        "reference_zip_available": (args.data / "chimpbehave.zip").is_file(),
    }
    write_csv(args.output / "native_video_inventory.csv", video_rows, list(video_rows[0]))
    write_csv(args.output / "class_support.csv", [
        {"dataset": d, "native_split": split, "task": task, "class": label,
         "positive_boxes": n, "positive_parent_recordings": len(label_groups[d, split, task, label])}
        for (d, split, task, label), n in sorted(support.items())],
        ["dataset", "native_split", "task", "class", "positive_boxes", "positive_parent_recordings"])
    write_csv(args.output / "recording_native_class_support.csv", [
        {"dataset": d, "recording": group, "native_split": split, "class": label, "positive_boxes": n}
        for (d, group, split), counter in sorted(group_labels.items()) for label, n in sorted(counter.items())],
        ["dataset", "recording", "native_split", "class", "positive_boxes"])
    write_csv(args.output / "coarse_label_conflicts.csv", conflict_rows,
              ["dataset", "video_id", "frame_index", "identity", "track", "native_labels"])
    write_csv(args.output / "chimpbehave_interval_overlaps.csv", interval_overlaps,
              ["recording", "left_video", "right_video", "overlap_parent_frames", "left_label", "right_label"])
    (args.output / "source_profile.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "quality_examples"}, indent=2))


if __name__ == "__main__":
    main()
