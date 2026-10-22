"""Create a separate chimp-only PanAf500 derivative without copying video files.

No downloads, action remapping, geometry cleaning, or model training. Original
files are opened read-only and SHA256/size/mtime snapshots must agree afterwards.
Outputs must not already exist; use different output directories for a new run.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
VIDEO_FIELDS = ["original_video", "split", "contains_chimp", "contains_gorilla", "chimp_only",
                "gorilla_only", "mixed_species", "number_chimp_annotations", "number_gorilla_annotations",
                "keep_for_chimp_dataset", "source_video_path", "video_id", "has_unknown_species",
                "number_unknown_annotations", "annotation_source_file", "derived_annotation_file"]
CANONICAL_FIELDS = ["dataset", "split", "video_id", "source_video_path", "frame_index", "timestamp",
                    "track_id", "species", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "original_action",
                    "original_action_id", "annotation_source_file", "frame_contains_gorilla", "video_contains_gorilla",
                    "source_frame_id", "source_instance_index", "video_fps", "timestamp_source"]
FRAME_FIELDS = ["dataset", "split", "video_id", "source_video_path", "frame_index", "source_frame_id",
                "timestamp", "number_chimp_annotations", "number_gorilla_annotations", "number_unknown_annotations",
                "chimp_track_ids", "gorilla_track_ids", "gorilla_bboxes", "frame_contains_gorilla",
                "video_contains_gorilla", "keep_for_chimp_dataset", "annotation_source_file"]


def species_of(instance):
    # Exact publisher strings only; do not infer a missing label from appearance
    # or propagate a neighbouring track label onto an unknown instance.
    value = instance.get("species")
    return value if value in ("chimpanzee", "gorilla") else "unknown"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns, "sha256": sha256(p)}
            for p in sorted(root.rglob("*")) if p.is_file()}


def reference(path, project):
    try:
        return path.resolve().relative_to(project.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def bool_csv(value):
    return str(value).lower() if isinstance(value, bool) else value


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: bool_csv(value) for key, value in row.items()})


def load(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def inspect_species(document):
    counts, raw_values, tracks = Counter(), Counter(), defaultdict(set)
    for frame in document["annotations"]:
        if type(frame["frame_id"]) is not int or frame["frame_id"] < 1:
            raise ValueError("Expected original one-based integer frame IDs")
        for instance in frame["detections"]:
            species = species_of(instance)
            counts[species] += 1
            raw_values[json.dumps(instance.get("species"), ensure_ascii=False)] += 1
            tracks[instance["ape_id"]].add(species)
    c, g, u = (counts[s] for s in ("chimpanzee", "gorilla", "unknown"))
    return dict(counts=counts, raw_values=raw_values, tracks=tracks, contains_chimp=c > 0,
                contains_gorilla=g > 0, has_unknown_species=u > 0,
                chimp_only=c > 0 and g == 0 and u == 0, gorilla_only=g > 0 and c == 0 and u == 0,
                mixed_species=c > 0 and g > 0, keep_for_chimp_dataset=c > 0)


def filter_document(document, info, source_file, video_path):
    """Keep all source frames, with chimp detections only and explicit exclusions."""
    if not info["keep_for_chimp_dataset"]:
        return None
    result = deepcopy(document)
    result["source_video_path"] = video_path
    result["video_contains_gorilla"] = info["contains_gorilla"]
    result["filter_metadata"] = dict(source_dataset="PanAf500", annotation_source_file=source_file,
                                    species_rule="exact instance species == chimpanzee",
                                    video_contains_unknown_species=info["has_unknown_species"],
                                    number_excluded_gorilla_instances=info["counts"]["gorilla"],
                                    number_excluded_unknown_instances=info["counts"]["unknown"],
                                    actions_remapped=False, boxes_cleaned=False)
    for original, filtered in zip(document["annotations"], result["annotations"]):
        counts = Counter(species_of(instance) for instance in original["detections"])
        filtered["detections"] = [deepcopy(instance) for instance in original["detections"]
                                  if species_of(instance) == "chimpanzee"]
        filtered.update(frame_contains_gorilla=counts["gorilla"] > 0,
                        frame_contains_unknown_species=counts["unknown"] > 0,
                        excluded_gorilla_instances=counts["gorilla"],
                        excluded_unknown_species_instances=counts["unknown"])
    return result


def video_metadata(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot read video metadata: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fps if math.isfinite(fps) and fps > 0 else None, count
    finally:
        cap.release()


def timestamp(frame_id, fps):
    return round((frame_id - 1) / fps, 9) if fps else ""


def original_action_id(instance):
    for key in ("behaviour_id", "action_id"):
        if key in instance and instance[key] is not None:
            return instance[key]  # An actual ID 0 must survive.
    return ""  # No synthetic action IDs or label mappings.


def canonical_rows(document, split, video_id, video_path, source_file, fps, info):
    for frame in document["annotations"]:
        frame_id = frame["frame_id"]
        frame_gorilla = any(species_of(a) == "gorilla" for a in frame["detections"])
        for index, instance in enumerate(frame["detections"]):
            if species_of(instance) != "chimpanzee":
                continue
            box = instance["bbox"]
            yield dict(dataset="PanAf500", split=split, video_id=video_id, source_video_path=video_path,
                       frame_index=frame_id - 1, timestamp=timestamp(frame_id, fps), track_id=instance["ape_id"],
                       species=instance["species"], bbox_x1=box[0], bbox_y1=box[1], bbox_x2=box[2], bbox_y2=box[3],
                       original_action=instance["behaviour"], original_action_id=original_action_id(instance),
                       annotation_source_file=source_file, frame_contains_gorilla=frame_gorilla,
                       video_contains_gorilla=info["contains_gorilla"], source_frame_id=frame_id,
                       source_instance_index=index, video_fps=fps if fps else "",
                       timestamp_source="derived_from_frame_index_and_video_fps" if fps else "unavailable")


def gorilla_frame_rows(document, split, video_id, video_path, source_file, fps, info):
    for frame in document["annotations"]:
        chimp = [a for a in frame["detections"] if species_of(a) == "chimpanzee"]
        gorilla = [a for a in frame["detections"] if species_of(a) == "gorilla"]
        if not gorilla:
            continue
        yield dict(dataset="PanAf500", split=split, video_id=video_id, source_video_path=video_path,
                   frame_index=frame["frame_id"] - 1, source_frame_id=frame["frame_id"],
                   timestamp=timestamp(frame["frame_id"], fps), number_chimp_annotations=len(chimp),
                   number_gorilla_annotations=len(gorilla),
                   number_unknown_annotations=sum(species_of(a) == "unknown" for a in frame["detections"]),
                   chimp_track_ids=json.dumps([a["ape_id"] for a in chimp]),
                   gorilla_track_ids=json.dumps([a["ape_id"] for a in gorilla]),
                   gorilla_bboxes=json.dumps([a["bbox"] for a in gorilla]), frame_contains_gorilla=True,
                   video_contains_gorilla=info["contains_gorilla"], keep_for_chimp_dataset=info["keep_for_chimp_dataset"],
                   annotation_source_file=source_file)


def validate_outputs(table, records, derivative, project, expected_count):
    counts, actions, seen = Counter(), Counter(), set()
    by_id = {record["video_id"]: record for record in records}
    current_id, document, frames = None, None, {}
    with table.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CANONICAL_FIELDS:
            raise AssertionError("Canonical table headers differ from declared schema")
        for row in reader:
            if row["species"] != "chimpanzee":
                raise AssertionError("Non-chimp instance in canonical table")
            record = by_id[row["video_id"]]
            if current_id != row["video_id"]:
                current_id = row["video_id"]
                document = load(record["source"])
                frames = {f["frame_id"]: f for f in document["annotations"]}
            frame_id, index = int(row["source_frame_id"]), int(row["source_instance_index"])
            original = frames[frame_id]["detections"][index]
            key = (row["split"], current_id, frame_id, index)
            if key in seen:
                raise AssertionError(f"Duplicated canonical instance: {key}")
            seen.add(key)
            assert row["split"] == record["split"]
            assert (project / row["source_video_path"]).resolve() == record["video"]
            assert record["video"].is_file()
            assert row["annotation_source_file"] == reference(record["source"], project)
            assert original["species"] == row["species"]
            assert int(row["frame_index"]) == frame_id - 1
            assert int(row["track_id"]) == original["ape_id"]
            assert row["original_action"] == original["behaviour"]
            assert row["original_action_id"] == str(original_action_id(original))
            assert [float(row[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")] == original["bbox"]
            assert row["video_contains_gorilla"] == str(record["info"]["contains_gorilla"]).lower()
            assert row["frame_contains_gorilla"] == str(any(species_of(a) == "gorilla" for a in frames[frame_id]["detections"])).lower()
            if record["fps"]:
                assert math.isclose(float(row["timestamp"]), (frame_id - 1) / record["fps"], abs_tol=1e-8)
            else:
                assert row["timestamp"] == ""
            counts[row["split"]] += 1
            actions[row["original_action"]] += 1
    assert sum(counts.values()) == expected_count
    derived_count = 0
    for record in records:
        path = derivative / "annotations" / record["split"] / record["source"].name
        if not record["info"]["keep_for_chimp_dataset"]:
            assert not path.exists()
            continue
        raw, filtered = load(record["source"]), load(path)
        assert len(raw["annotations"]) == len(filtered["annotations"])
        for source_frame, frame in zip(raw["annotations"], filtered["annotations"]):
            assert source_frame["frame_id"] == frame["frame_id"]
            assert frame["detections"] == [a for a in source_frame["detections"] if species_of(a) == "chimpanzee"]
            assert frame["frame_contains_gorilla"] == any(species_of(a) == "gorilla" for a in source_frame["detections"])
            derived_count += len(frame["detections"])
    assert derived_count == expected_count
    return dict(canonical_rows=sum(counts.values()), chimp_rows_by_split=dict(counts),
                behaviour_distribution=dict(actions), duplicate_canonical_instances=0,
                non_chimp_canonical_instances=0, missing_video_references=0,
                original_values_checked_against_source=True, derived_json_instances=derived_count)


def build(source_root, derivative, harmonisation, project=PROJECT, metadata=video_metadata):
    source_root, derivative, harmonisation, project = (Path(p).resolve() for p in (source_root, derivative, harmonisation, project))
    for output in (derivative, harmonisation):
        if output == source_root or output.is_relative_to(source_root) or source_root.is_relative_to(output):
            raise ValueError("Outputs must be separate from, and not contain, the original dataset")
    if derivative == harmonisation or derivative.is_relative_to(harmonisation) or harmonisation.is_relative_to(derivative):
        raise ValueError("Use separate derivative and table/report directories")
    targets = [harmonisation / name for name in ("panaf500_chimp_annotations.csv", "panaf500_mixed_species_frames.csv", "PANAF500_CHIMP_FILTER_REPORT.md")]
    if derivative.exists() and any(derivative.iterdir()):
        raise ValueError("Derivative already contains files; refusing to overwrite it")
    if any(p.exists() for p in targets):
        raise ValueError("Requested tables/report already exist; refusing to overwrite them")
    print("Fingerprinting all original files before filtering...", flush=True)
    before = snapshot(source_root)
    records, all_counts, raw_species = [], Counter(), Counter()
    classes, split_summary, track_conflicts = Counter(), {}, []
    all_tracks, known_tracks = 0, Counter()
    video_ids = set()
    for split in SPLITS:
        for source in sorted((source_root / "annotations" / split).glob("*.json")):
            document = load(source)
            video_id = document["video"]
            if video_id != source.stem or video_id in video_ids:
                raise ValueError(f"Video identifier mismatch or duplicate video: {source}")
            video_ids.add(video_id)
            video = source_root / "videos" / (video_id + ".mp4")
            if not video.is_file():
                raise ValueError(f"Annotation has no local video: {source}")
            info = inspect_species(document)
            fps, video_frames = metadata(video)
            if video_frames and any(f["frame_id"] > video_frames for f in document["annotations"]):
                raise ValueError(f"Annotation frame exceeds video frame count: {source}")
            records.append(dict(split=split, source=source, video_id=video_id, video=video, info=info, fps=fps))
            all_counts.update(info["counts"])
            raw_species.update(info["raw_values"])
            for kind in ("chimp_only", "gorilla_only", "mixed_species", "has_unknown_species", "keep_for_chimp_dataset"):
                classes[kind] += info[kind]
            for track, values in info["tracks"].items():
                all_tracks += 1
                if len(values) != 1:
                    track_conflicts.append(dict(video_id=video_id, track_id=track, species=sorted(values)))
                else:
                    known_tracks[next(iter(values))] += 1
        subset = [r for r in records if r["split"] == split]
        split_summary[split] = dict(original_videos=len(subset), retained_videos=sum(r["info"]["keep_for_chimp_dataset"] for r in subset),
                                   chimp_instances=sum(r["info"]["counts"]["chimpanzee"] for r in subset),
                                   gorilla_instances=sum(r["info"]["counts"]["gorilla"] for r in subset),
                                   unknown_instances=sum(r["info"]["counts"]["unknown"] for r in subset))
    if not records:
        raise ValueError("No original annotation files found")
    print("Species inspection:", json.dumps(dict(instances=dict(all_counts), video_classes=dict(classes), track_conflicts=len(track_conflicts))), flush=True)
    # Inspect every source before creating any derivative. No appearance-based
    # classification is attempted, including unknown/missing metadata cases.
    manifests = derivative / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    harmonisation.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (derivative / "annotations" / split).mkdir(parents=True, exist_ok=True)
    table = harmonisation / "panaf500_chimp_annotations.csv"
    mixed_path = harmonisation / "panaf500_mixed_species_frames.csv"
    gorilla_path = manifests / "gorilla_presence_frames.csv"
    video_manifest, mixed_count, gorilla_frame_count = [], 0, 0
    with table.open("w", newline="", encoding="utf-8") as canonical_stream, mixed_path.open("w", newline="", encoding="utf-8") as mixed_stream, gorilla_path.open("w", newline="", encoding="utf-8") as gorilla_stream:
        canonical_writer = csv.DictWriter(canonical_stream, fieldnames=CANONICAL_FIELDS)
        mixed_writer = csv.DictWriter(mixed_stream, fieldnames=FRAME_FIELDS)
        gorilla_writer = csv.DictWriter(gorilla_stream, fieldnames=FRAME_FIELDS)
        for writer in (canonical_writer, mixed_writer, gorilla_writer):
            writer.writeheader()
        for record in records:
            info, source = record["info"], record["source"]
            document = load(source)
            source_ref, video_ref = reference(source, project), reference(record["video"], project)
            derived = filter_document(document, info, source_ref, video_ref)
            destination = derivative / "annotations" / record["split"] / source.name
            if derived is not None:
                with destination.open("w", encoding="utf-8") as stream:
                    json.dump(derived, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    stream.write("\n")
            video_manifest.append(dict(original_video=record["video"].name, split=record["split"],
                contains_chimp=info["contains_chimp"], contains_gorilla=info["contains_gorilla"], chimp_only=info["chimp_only"],
                gorilla_only=info["gorilla_only"], mixed_species=info["mixed_species"],
                number_chimp_annotations=info["counts"]["chimpanzee"], number_gorilla_annotations=info["counts"]["gorilla"],
                keep_for_chimp_dataset=info["keep_for_chimp_dataset"], source_video_path=video_ref, video_id=record["video_id"],
                has_unknown_species=info["has_unknown_species"], number_unknown_annotations=info["counts"]["unknown"],
                annotation_source_file=source_ref, derived_annotation_file=reference(destination, project) if derived else ""))
            args = (document, record["split"], record["video_id"], video_ref, source_ref, record["fps"], info)
            for row in canonical_rows(*args):
                canonical_writer.writerow({k: bool_csv(v) for k, v in row.items()})
            for row in gorilla_frame_rows(*args):
                gorilla_writer.writerow({k: bool_csv(v) for k, v in row.items()})
                gorilla_frame_count += 1
                if row["number_chimp_annotations"] > 0:
                    mixed_writer.writerow({k: bool_csv(v) for k, v in row.items()})
                    mixed_count += 1
    write_csv(manifests / "chimp_video_manifest.csv", VIDEO_FIELDS, video_manifest)
    print("Validating every canonical row and derivative JSON against originals...", flush=True)
    validation = validate_outputs(table, records, derivative, project, all_counts["chimpanzee"])
    assert not list(derivative.rglob("*.mp4")), "Videos must be referenced, not copied"
    assert len(list((derivative / "annotations").rglob("*.json"))) == classes["keep_for_chimp_dataset"]
    with mixed_path.open(newline="", encoding="utf-8") as stream:
        mixed_rows = list(csv.DictReader(stream))
    assert len(mixed_rows) == mixed_count
    assert all(int(row["number_chimp_annotations"]) > 0 and int(row["number_gorilla_annotations"]) > 0 for row in mixed_rows)
    print("Re-fingerprinting original files to confirm preservation...", flush=True)
    after = snapshot(source_root)
    integrity_ok = before == after
    integrity_rows = []
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name, {}), after.get(name, {})
        integrity_rows.append(dict(source_file=reference(source_root / name, project), bytes_before=old.get("bytes", ""),
                                   bytes_after=new.get("bytes", ""), sha256_before=old.get("sha256", ""),
                                   sha256_after=new.get("sha256", ""), mtime_ns_before=old.get("mtime_ns", ""),
                                   mtime_ns_after=new.get("mtime_ns", ""), unchanged=old == new))
    write_csv(manifests / "source_integrity_manifest.csv", list(integrity_rows[0]), integrity_rows)
    if not integrity_ok:
        raise AssertionError("Original dataset changed during this run; inspect integrity manifest")
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), source_root=reference(source_root, project),
                   derivative_root=reference(derivative, project), original_videos=len(list((source_root / "videos").glob("*.mp4"))),
                   original_annotated_videos=len(records), retained_videos=classes["keep_for_chimp_dataset"],
                   excluded_gorilla_only_videos=classes["gorilla_only"], retained_chimp_only_videos=classes["chimp_only"],
                   retained_mixed_species_videos=classes["mixed_species"], videos_with_unknown_species=classes["has_unknown_species"],
                   original_annotation_instances=sum(all_counts.values()), retained_chimp_instances=all_counts["chimpanzee"],
                   excluded_gorilla_instances=all_counts["gorilla"], unknown_species_instances=all_counts["unknown"],
                   raw_species_values=dict(raw_species), split_counts=split_summary, total_video_local_tracks=all_tracks,
                   video_local_tracks_by_species=dict(known_tracks), inconsistent_track_species=track_conflicts,
                   mixed_species_frames=mixed_count, gorilla_presence_frames=gorilla_frame_count,
                   original_files_fingerprinted=len(before), original_files_unchanged=integrity_ok,
                   video_files_copied=0, actions_remapped=False, coordinates_cleaned=False, **validation)
    with (manifests / "filter_validation.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    write_report(harmonisation / "PANAF500_CHIMP_FILTER_REPORT.md", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def write_report(path, s):
    observed_species = "; ".join(f"`{json.loads(raw)}`: {count:,} instances"
                                 for raw, count in s["raw_species_values"].items())
    lines = ["# PanAf500 chimpanzee-only derivative", "", f"Created: {s['created_at_utc']}", "",
        "## Species method", "",
        "Species comes from each raw `annotations[].detections[].species` string. Only the exact value `chimpanzee` is retained. `gorilla` is excluded. Missing, null, or unrecognised species is counted as unknown and excluded, never guessed from appearance or neighbouring track labels.", "",
        "The raw `ape_id` is video-local and is preserved unchanged, including valid ID 0. Species was also checked for consistency within each `(video_id, ape_id)` track. No species class IDs or action ID mappings were invented.", "",
        f"Observed species values: {observed_species}.",
        f"Video-local tracks: {s['total_video_local_tracks']:,}. Conflicting track species: {len(s['inconsistent_track_species'])}.", "",
        "## Retained size and exclusions", "", "| Metric | Count |", "|---|---:|"]
    for key, label in [("original_videos", "Original videos"), ("retained_videos", "Retained video references"),
        ("excluded_gorilla_only_videos", "Excluded gorilla-only videos"), ("retained_chimp_only_videos", "Retained chimp-only videos"),
        ("retained_mixed_species_videos", "Retained mixed chimp/gorilla videos"), ("videos_with_unknown_species", "Videos with unknown species"),
        ("original_annotation_instances", "Original instance annotations"), ("retained_chimp_instances", "Retained chimp instances"),
        ("excluded_gorilla_instances", "Excluded gorilla instances"), ("unknown_species_instances", "Unknown/missing species instances"),
        ("mixed_species_frames", "Frames containing both species")]:
        lines.append(f"| {label} | {s[key]:,} |")
    lines += ["", "## Original splits preserved", "", "| Split | Original videos | Retained videos | Chimp instances | Excluded gorilla instances | Unknown instances |", "|---|---:|---:|---:|---:|---:|"]
    for split, c in s["split_counts"].items():
        lines.append(f"| {split} | {c['original_videos']:,} | {c['retained_videos']:,} | {c['chimp_instances']:,} | {c['gorilla_instances']:,} | {c['unknown_instances']:,} |")
    lines += ["", "These are instance-at-frame counts, not unique animals, events, or durations. No frames were resampled and no split membership changed. The official validation split already contains no gorilla videos.", "",
        "## Raw chimp behaviour distribution", "", "| Original action string | Chimp instance annotations |", "|---|---:|"]
    for action, count in sorted(s["behaviour_distribution"].items(), key=lambda pair: (-pair[1], pair[0])):
        lines.append(f"| `{action}` | {count:,} |")
    lines += ["", "All strings above are copied verbatim from `behaviour`. No actions were mapped to ChimpACT. `original_action_id` is blank when no numeric action ID exists in the source, not zero/background.", "",
        "## Derivative layout and provenance", "",
        "- `data/PanAf500_chimp/annotations/{train,validation,test}/`: one separate JSON for each retained video. Original frame order and IDs, empty frames, chimp detections, track IDs, behaviour strings, and box values are preserved. Additional frame flags/counts explicitly record gorilla/unknown exclusions.",
        "- `data/PanAf500_chimp/manifests/chimp_video_manifest.csv`: includes every original video, even excluded ones. Use `keep_for_chimp_dataset == true` when selecting training videos. `original_video` is the original filename; `source_video_path` resolves relative to the project root.",
        "- `dataset_harmonisation/panaf500_chimp_annotations.csv`: one chimp instance per frame per row. `source_instance_index` points to the original detection position, not the filtered position.",
        "- `dataset_harmonisation/panaf500_mixed_species_frames.csv`: both-species frames, with original video/annotation references, counts, track IDs, and excluded gorilla boxes. A header-only file means zero cases were observed, not an omitted check.",
        "- `data/PanAf500_chimp/manifests/gorilla_presence_frames.csv`: all original frames containing gorillas, including excluded videos and gorilla-only frames in a retained mixed video. This preserves evidence of excluded gorillas outside the chimp training annotations.",
        "- `data/PanAf500_chimp/manifests/source_integrity_manifest.csv`: original file bytes, modification times, and SHA256 before/after.",
        "- `data/PanAf500_chimp/manifests/filter_validation.json`: machine-readable counts and validation results.", "",
        "No MP4s were copied, renamed, linked, or modified. The separate derivative contains video references only. A physical video folder is not required for these outputs; any future consumer requiring one should be discussed first.", "",
        "## Frame/time conventions", "",
        "Canonical `frame_index` is zero-based: `source_frame_id - 1`. `source_frame_id` preserves the raw one-based value. `timestamp` is elapsed seconds derived as `frame_index / video_fps`, not a raw timestamp or capture time. `timestamp_source` records this derivation. If FPS is unavailable, timestamp is blank, never silently set to zero.", "",
        "The source `ape_id` is stored as `track_id`. Track IDs must be combined with `video_id` to obtain a dataset-wide key. Numeric zero is a valid ID. Bounding boxes remain raw image-pixel XYXY values, including fractional, negative, or out-of-image coordinates. No box cleaning was performed.", "",
        "## Mixed-species handling", "",
        "A video containing annotated chimps and gorillas is retained, even when they appear at different times. Every source frame is retained in its derivative JSON. Only chimp detections enter `detections`; excluded gorillas remain explicitly indicated by `video_contains_gorilla`, `frame_contains_gorilla`, exclusion counts, and the separate presence manifest. A frame with only gorillas becomes an empty chimp detection list with `frame_contains_gorilla = true`, not an unqualified empty frame.", "",
        f"Current result: **{s['retained_mixed_species_videos']} mixed-species videos and {s['mixed_species_frames']} both-species frames**. The branch is exercised by synthetic tests even when the downloaded dataset contains no mixed cases.", "",
        "Mixed frames may need special handling later for chimp-detector training: visually similar gorillas would otherwise be unlabelled targets/background. Possible later policies include explicit ignore regions or a species-aware detector. No frames were removed and no training policy was applied now.", "",
        "## Validation and original preservation", "",
        f"Every one of {s['canonical_rows']:,} canonical rows was checked against its exact raw frame/detection for species, original action/ID, track ID, bbox values, source path, frame offset, timestamp, and gorilla flags. All retained JSON detections were also compared to the exact source chimp subset. Non-chimp canonical rows: {s['non_chimp_canonical_instances']}. Missing video references: {s['missing_video_references']}. Duplicate source-instance keys: {s['duplicate_canonical_instances']}.", "",
        f"All {s['original_files_fingerprinted']:,} original PanAf500 files were fingerprinted before and after generation. File set, byte sizes, SHA256 values, and modification times were unchanged: **{s['original_files_unchanged']}**. All original gorilla data remains intact under `data/PanAf500/`.", "",
        f"Unknown/missing instance labels: {s['unknown_species_instances']}. Conflicting track species: {len(s['inconsistent_track_species'])}. No manual appearance-based species classification was used. The method depends on the publisher's species metadata; it does not independently establish biological identity from images.", "",
        "No ChimpACT label harmonisation or model training was performed.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=PROJECT / "data" / "PanAf500")
    parser.add_argument("--derivative-root", type=Path, default=PROJECT / "data" / "PanAf500_chimp")
    parser.add_argument("--table-root", type=Path, default=PROJECT / "dataset_harmonisation")
    args = parser.parse_args(argv)
    build(args.source_root, args.derivative_root, args.table_root)


if __name__ == "__main__":
    main()
