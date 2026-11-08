"""Native adapters and task rules for Chimp Merge v3 (standard library only).

All source access is read-only. Files are written by merge_build.py under the
merge workspace. Importing this module performs no dataset I/O.
"""
from __future__ import annotations

import bisect
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from fractions import Fraction


CA_LABELS = [
    "moving", "climbing", "resting", "sleeping", "solitary object playing",
    "eating", "manipulating object", "grooming", "being groomed", "aggressing",
    "embracing", "begging", "being begged from", "taking object", "losing object",
    "carrying", "being carried", "nursing", "being nursed", "playing", "touching",
    "erection", "displaying",
]
CA_TAIL = {"aggressing", "begging", "being begged from", "taking object",
           "losing object", "erection", "displaying"}
CA_TRAIN = [label for label in CA_LABELS if label not in CA_TAIL]
CB_LABELS = ["sitting", "standing", "walking", "running", "climbing_up",
             "climbing_down", "hanging"]
PA_LABELS = CB_LABELS + ["sitting_on_back", "camera_interaction"]
VOCABS = {"chimpact": CA_LABELS, "chimpbehave": CB_LABELS,
          "panaf500_chimp": PA_LABELS}
MOTION_LABELS = ["horizontal_movement", "climbing", "stationary"]
MOTION_MAP = {
    "moving": "horizontal_movement", "walking": "horizontal_movement",
    "running": "horizontal_movement", "climbing": "climbing",
    "climbing_up": "climbing", "climbing_down": "climbing",
    "resting": "stationary", "sleeping": "stationary",
    "sitting": "stationary", "standing": "stationary",
}
SOURCE_DIRS = {"chimpact": "ChimpACT_release_v1", "chimpbehave": "chimpbehave",
               "panaf500_chimp": "PanAf500_chimp"}


def json_text(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atoms(data):
    """Iterate ordinary ISO-BMFF atoms, including extended-size atoms."""
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = len(data) - offset
        require(size >= header and offset + size <= len(data), "Invalid MP4 atom")
        yield kind, data[offset + header:offset + size]
        offset += size
    require(offset == len(data), "Unparsed bytes in MP4 atom")


def video_timing(path):
    """Read presentation order, not just average FPS or decoder sample order.

    Handles stts, signed/unsigned ctts, and one continuous media edit optionally
    preceded by empty lead-in edits. Unsupported edit/rotation schemes fail.
    Header-derived presentation timestamps still need decoded alignment review.
    """
    with Path(path).open("rb") as stream:
        length = Path(path).stat().st_size
        movie = None
        while stream.tell() + 8 <= length:
            start = stream.tell()
            size, kind = struct.unpack(">I4s", stream.read(8))
            header = 8
            if size == 1:
                size = struct.unpack(">Q", stream.read(8))[0]
                header = 16
            elif size == 0:
                size = length - start
            require(size >= header and start + size <= length, f"Invalid MP4: {path.name}")
            if kind == b"moov":
                movie = stream.read(size - header)
                break
            stream.seek(start + size)
    require(movie is not None, f"Missing MP4 sample tables: {path.name}")
    movies = dict(atoms(movie))
    mvhd = movies[b"mvhd"]
    movie_scale = struct.unpack_from(">I", mvhd, 20 if mvhd[0] else 12)[0]
    streams = []
    for kind, track in atoms(movie):
        if kind != b"trak":
            continue
        track_atoms = dict(atoms(track))
        media = dict(atoms(track_atoms[b"mdia"]))
        if media[b"hdlr"][8:12] != b"vide":
            continue
        mdhd = media[b"mdhd"]
        scale = struct.unpack_from(">I", mdhd, 20 if mdhd[0] else 12)[0]
        table = dict(atoms(dict(atoms(media[b"minf"]))[b"stbl"]))
        timing = table[b"stts"]
        n = struct.unpack_from(">I", timing, 4)[0]
        durations = []
        for i in range(n):
            count, delta = struct.unpack_from(">II", timing, 8 + 8 * i)
            require(delta > 0, "Nonpositive sample duration")
            durations.extend([delta] * count)
        require(durations, "Empty video")
        require(struct.unpack_from(">I", table[b"stsz"], 8)[0] == len(durations),
                "MP4 sample count disagreement")
        offsets = [0] * len(durations)
        if b"ctts" in table:
            ctts = table[b"ctts"]
            offsets = []
            for i in range(struct.unpack_from(">I", ctts, 4)[0]):
                count, delta = struct.unpack_from(">Ii" if ctts[0] == 1 else ">II", ctts, 8 + i * 8)
                offsets.extend([delta] * count)
            require(len(offsets) == len(durations), "MP4 ctts length disagreement")
        dts, presentation = 0, []
        for duration, offset in zip(durations, offsets):
            presentation.append(dts + offset)
            dts += duration
        presentation.sort()
        require(len(set(presentation)) == len(presentation), "Duplicate presentation timestamps")
        leading_empty = Fraction(0)
        if b"edts" in track_atoms:
            elst = dict(atoms(track_atoms[b"edts"]))[b"elst"]
            edits = [struct.unpack_from(">Qqhh" if elst[0] == 1 else ">Iihh", elst,
                                        8 + i * (20 if elst[0] == 1 else 12))
                     for i in range(struct.unpack_from(">I", elst, 4)[0])]
            media_edits = []
            for edit_duration, media_start, rate_i, rate_f in edits:
                require((rate_i, rate_f) == (1, 0), "Unsupported MP4 edit rate")
                if media_start == -1:
                    require(not media_edits, "Empty edit inside media requires a verified adapter")
                    leading_empty += Fraction(edit_duration, movie_scale)
                else:
                    media_edits.append((edit_duration, media_start))
            require(len(media_edits) == 1, "Multiple/discontinuous media edits require a verified adapter")
            edit_duration, media_start = media_edits[0]
            require(media_start >= 0, "Unsupported negative media edit")
            end = Fraction(media_start) + Fraction(edit_duration * scale, movie_scale)
            retained = [p for p in presentation if media_start <= p < end]
            require(retained == presentation,
                    "MP4 edit trims samples; verify annotation frame indexing before use")
        origin = presentation[0]
        pts = [p - origin for p in presentation]
        width, height = struct.unpack(">II", track_atoms[b"tkhd"][-8:])
        require(width % 65536 == height % 65536 == 0, "Noninteger display dimensions")
        # Rotated display matrices would need a coordinate transform.
        tkhd = track_atoms[b"tkhd"]
        matrix = struct.unpack_from(">9i", tkhd, len(tkhd) - 44)
        require(matrix == (65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824),
                "Rotated/transformed video needs an explicit box-coordinate adapter")
        rate = Fraction(len(durations) * scale, sum(durations))
        streams.append({"width": width // 65536, "height": height // 65536,
                        "frame_count": len(pts), "fps_num": rate.numerator,
                        "fps_den": rate.denominator, "timescale": scale,
                        "pts": pts, "pts_origin": origin,
                        "duration_seconds": float(Fraction(sum(durations), scale)),
                        "leading_empty_edit_seconds": float(leading_empty),
                        "uniform_presentation_step": len(set(b - a for a, b in zip(pts, pts[1:]))) <= 1,
                        "timing_source": "MP4_stts_ctts_presentation_order_not_decoded_review"})
    require(len(streams) == 1, "Expected exactly one video stream")
    return streams[0]


def discover(data_root):
    """Discover only primary native inputs, never the previous merged folder."""
    data_root = Path(data_root)
    ca = data_root / SOURCE_DIRS["chimpact"]
    blocks = re.findall(r"item\s*\{(.*?)\}", (ca / "action_list.txt").read_text(), re.S)
    parsed = {int(re.search(r"id:\s*(\d+)", b).group(1)) - 1:
              re.search(r'name:\s*"([^"]+)"', b).group(1) for b in blocks}
    require(parsed == dict(enumerate(CA_LABELS)), "ChimpACT vocabulary changed: update/version configuration")
    ca_splits = {}
    for split, filename in [("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")]:
        with (ca / "splits" / filename).open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if row:
                    name = Path(row[0]).stem
                    require(name not in ca_splits, f"Repeated ChimpACT split entry: {name}")
                    ca_splits[name] = split
    specs, extra_inputs = [], [ca / "action_list.txt"] + sorted((ca / "splits").glob("*.csv"))
    for ann in sorted((ca / "labels").glob("*.json")):
        require(ann.stem in ca_splits, f"Unassigned ChimpACT video: {ann.stem}")
        specs.append({"source": "chimpact", "video_id": ann.stem,
                      "media": ca / "videos_full" / (ann.stem + ".mp4"), "annotation": ann,
                      "group": "chimpact/" + ann.stem.rsplit("_clip_", 1)[0],
                      "native_split": ca_splits[ann.stem]})
    require({s["video_id"] for s in specs} == set(ca_splits), "ChimpACT split/annotation inventory disagreement")
    cb = data_root / SOURCE_DIRS["chimpbehave"]
    extra_inputs.append(cb / "labels.csv")
    labels, duplicate_rows, class_ids = {}, 0, {}
    with (cb / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name, label = row["new_filename_with_ext"], row["class"]
            require(Path(name).name == name and name.endswith(".mp4"), "Unsafe ChimpBehave filename")
            require(label in CB_LABELS, f"Unknown ChimpBehave class: {label}")
            value = (label, int(row["class_id"]))
            if name in labels:
                require(labels[name] == value, f"Conflicting ChimpBehave labels: {name}")
                duplicate_rows += 1
            labels[name] = value
            class_ids.setdefault(value[1], label)
            require(class_ids[value[1]] == label, "ChimpBehave numeric vocabulary conflict")
    for name, (label, class_id) in sorted(labels.items()):
        parent, first, last = Path(name).stem.rsplit("_", 2)
        specs.append({"source": "chimpbehave", "video_id": Path(name).stem,
                      "media": cb / "original" / name,
                      "annotation": cb / "bboxes" / (Path(name).stem + "_bboxes.json"),
                      "group": "chimpbehave/" + parent, "native_split": None,
                      "segment_label": label, "native_class_id": class_id,
                      "parent_first": int(first), "parent_last": int(last),
                      "animal_name_hint": re.sub(r"\d+$", "", parent)})
    pa = data_root / SOURCE_DIRS["panaf500_chimp"]
    extra_inputs.extend(sorted((pa / "manifests").glob("*")))
    for ann in sorted((pa / "annotations").rglob("*.json")):
        if ".ipynb_checkpoints" in ann.parts:
            continue
        split = {"val": "validation", "validation": "validation", "train": "train", "test": "test"}.get(ann.parent.name)
        require(split is not None, f"Unknown PanAf partition: {ann.parent.name}")
        specs.append({"source": "panaf500_chimp", "video_id": ann.stem,
                      "media": pa / "videos" / (ann.stem + ".mp4"), "annotation": ann,
                      "group": "panaf500_chimp/" + ann.stem, "native_split": split})
    for source, folder in SOURCE_DIRS.items():
        selected = [s for s in specs if s["source"] == source]
        require(selected, f"No source videos found: {source}")
        media_folder = "videos_full" if source == "chimpact" else "original" if source == "chimpbehave" else "videos"
        actual = set((data_root / folder / media_folder).glob("*.mp4"))
        require(actual == {s["media"] for s in selected}, f"Unlabelled/missing video inventory: {source}")
    for spec in specs:
        spec["video_uid"] = spec["source"] + "/" + spec["video_id"]
        for field in ("media", "annotation"):
            require(spec[field].is_file(), f"Missing input: {spec[field]}")
    return sorted(specs, key=lambda s: s["video_uid"]), sorted(set(extra_inputs)), duplicate_rows


def cb_boundary_conflicts(specs):
    """Find parent-frame overlaps; preserve originals and flag conflicting pixels."""
    by_group, conflicts, blocked = collections.defaultdict(list), [], collections.defaultdict(set)
    for s in specs:
        if s["source"] == "chimpbehave":
            by_group[s["group"]].append(s)
    for group, segments in sorted(by_group.items()):
        segments.sort(key=lambda s: (s["parent_first"], s["video_uid"]))
        for i, left in enumerate(segments):
            for right in segments[i + 1:]:
                if right["parent_first"] > left["parent_last"]:
                    break
                first = max(left["parent_first"], right["parent_first"])
                last = min(left["parent_last"], right["parent_last"])
                different = left["segment_label"] != right["segment_label"]
                conflicts.append({"recording": group, "left": left["video_uid"], "right": right["video_uid"],
                                  "parent_first": first, "parent_last": last, "conflicting_labels": different})
                if different:
                    for item in (left, right):
                        blocked[item["video_uid"]].update(range(first - item["parent_first"], last - item["parent_first"] + 1))
    return conflicts, blocked


def frame_uid(video_uid, index):
    return f"{video_uid}/f{index:07d}"


def native_records(spec, metadata):
    """Return explicit frames and raw instances without inventing missing GT."""
    doc, frames, instances, notes = read_json(spec["annotation"]), {}, [], []
    source, video = spec["source"], spec["video_uid"]

    def add_frame(index, raw, scope):
        require(0 <= index < metadata["frame_count"], f"Annotation outside video: {video}/{index}")
        require(index not in frames, f"Duplicate explicit frame: {video}/{index}")
        frames[index] = {"frame_index": index, "scope": scope, "raw": raw,
                         "flags": [], "coverage_quarantined": False, "manual_empty": None}

    def add(index, key, track, identity, box, fmt, labels, raw, ref, **extras):
        require(len(labels) == len(set(labels)), f"Duplicate behavior label: {video}/{index}")
        require(set(labels) <= set(VOCABS[source]), f"Unknown native labels: {video}/{index}: {labels}")
        instances.append({"instance_uid": f"{frame_uid(video, index)}/i:{key}", "frame_index": index,
                          "track_local_id": None if track is None else str(track),
                          "native_identity": identity, "raw_bbox": box, "raw_format": fmt,
                          "bbox_xyxy": [box[0], box[1], box[0] + box[2], box[1] + box[3]] if fmt == "xywh" else list(box),
                          "native_labels": sorted(labels, key=VOCABS[source].index), "raw": raw,
                          "source_ref": ref, "origin": "native", "deleted": False, **extras})

    if source == "chimpact":
        images = {}
        for image in doc["images"]:
            require(image["id"] not in images, "Duplicate native ChimpACT image ID")
            index = int(Path(image["file_name"]).stem) * 10
            images[image["id"]] = index
            add_frame(index, image, "full_scene_candidate")
            dims = []
            for name in ("width", "height"):
                value = image[name]
                if isinstance(value, list):
                    require(len(value) == 1, "Unsupported source dimension list")
                    value = value[0]
                    frames[index]["flags"].append("singleton_dimension_normalized")
                dims.append(value)
            require(dims == [metadata["width"], metadata["height"]], f"Image/media geometry disagreement: {video}")
        seen_ids = set()
        for pos, ann in enumerate(doc["annotations"]):
            require(ann["id"] not in seen_ids, f"Duplicate annotation ID: {video}")
            seen_ids.add(ann["id"])
            require(ann["image_id"] in images, "Dangling source image reference")
            require(ann.get("bbox_id_ori"), "Missing ChimpACT appearance UUID; review instead of merging by numeric ID")
            require(all(isinstance(i, int) and 0 <= i < len(CA_LABELS) for i in ann["behaviors"]),
                    "ChimpACT behavior ID outside its zero-based vocabulary")
            labels = [CA_LABELS[i] for i in ann["behaviors"]]
            add(images[ann["image_id"]], ann["id"], ann["bbox_id_ori"], ann["bbox_id"],
                ann["bbox"], "xywh", labels, ann, f"annotations/{pos}",
                keypoints=ann.get("keypoints"), visibility=ann.get("bbox_vis"), confidence=None)
        counts = collections.Counter(a["frame_index"] for a in instances)
        for index, frame in frames.items():
            if frame["raw"].get("box_cnt") != counts[index]:
                frame["flags"].append("stale_declared_box_count")
            if not counts[index] and frame["raw"].get("box_cnt") != 0:
                frame["coverage_quarantined"] = True
                frame["flags"].append("empty_not_confirmed_by_source")
        missing = sorted(set(range(0, metadata["frame_count"], 10)) - set(frames))
        if missing:
            notes.append(("missing_expected_keyframes", {"frames": missing}))
    elif source == "chimpbehave":
        require(metadata["frame_count"] == spec["parent_last"] - spec["parent_first"] + 1,
                f"ChimpBehave parent interval length disagreement: {video}")
        for pos, row in enumerate(doc):
            index = int(row["frame_id"])
            add_frame(index, row, "focal_only")
            require(len(row["track_bboxes"]) == 1, "Unexpected ChimpBehave box category layout")
            boxes = row["track_bboxes"][0]
            require(len(boxes) == 1 and boxes[0][0] == 0, "ChimpBehave focal ID/schema changed")
            box = boxes[0]
            add(index, "0", "0", None, box[1:5], "xyxy", [spec["segment_label"]], row,
                f"{pos}/track_bboxes/0/0", keypoints=None, visibility=None,
                confidence=box[5] if len(box) > 5 else None)
        require(set(frames) == set(range(metadata["frame_count"])), "ChimpBehave dense coverage has gaps")
    else:
        require(doc["video"] == spec["video_id"], "PanAf filename/video ID disagreement")
        require(not doc.get("video_contains_gorilla", False), "Unexpected gorilla-containing derivative")
        for pos, row in enumerate(doc["annotations"]):
            index = int(row["frame_id"]) - 1
            add_frame(index, row, "full_scene_candidate")
            for j, box in enumerate(row["detections"]):
                require(box["species"].lower() == "chimpanzee", "Non-chimp annotation in chimp-only source")
                add(index, str(box["ape_id"]), box["ape_id"], None, box["bbox"], "xyxy",
                    [box["behaviour"]], box, f"annotations/{pos}/detections/{j}",
                    keypoints=None, visibility=None, confidence=None)
        require(set(frames) == set(range(metadata["frame_count"])), "PanAf dense coverage has gaps")
    return frames, instances, notes


def apply_corrections(spec, metadata, frames, instances, patches):
    """Apply reviewed, preconditioned edits to effective records only."""
    by_id = {a["instance_uid"]: a for a in instances}
    allowed = {"bbox_xyxy", "native_labels", "track_local_id", "native_identity", "keypoints", "visibility"}
    applied = []
    for patch in patches:
        require(patch.get("status") == "approved", "Corrections must be approved; keep draft edits outside the active file")
        require(patch.get("author") and patch.get("reason"), "Correction author/reason required")
        require(patch.get("base_annotation_sha256") == spec["annotation_sha256"],
                f"Stale annotation correction: {patch.get('patch_id')}")
        op = patch["operation"]
        if op in ("update_instance", "delete_instance"):
            key = patch["instance_uid"]
            require(key in by_id and not by_id[key]["deleted"], f"Missing/deleted correction target: {key}")
            target = by_id[key]
            expected = patch.get("expected")
            require(isinstance(expected, dict) and expected, "Instance edits require expected old field values")
            for field, value in expected.items():
                require(field in allowed and target.get(field) == value, f"Stale/conflicting edit: {key}/{field}")
            if op == "delete_instance":
                target["deleted"] = True
                if not patch.get("frame_complete_after_edit", False):
                    frames[target["frame_index"]]["coverage_quarantined"] = True
            else:
                changes = patch["changes"]
                require(changes and set(changes) <= allowed and set(changes) <= set(expected),
                        "Each edited instance field needs an expected previous value")
                target.update(changes)
            target["origin"] = "native_with_reviewed_correction"
        elif op == "add_instance":
            index = int(patch["frame_index"])
            require(0 <= index < metadata["frame_count"], "Added instance outside video")
            key = f"{frame_uid(spec['video_uid'], index)}/i:manual:{patch['instance_key']}"
            require(key not in by_id, "Duplicate manual instance key")
            if index not in frames:
                frames[index] = {"frame_index": index, "scope": "unknown", "raw": {}, "flags": [],
                                 "coverage_quarantined": True, "manual_empty": None}
            target = {"instance_uid": key, "frame_index": index, "track_local_id": patch.get("track_local_id"),
                      "native_identity": patch.get("native_identity"), "raw_bbox": None, "raw_format": None,
                      "bbox_xyxy": patch["bbox_xyxy"], "native_labels": patch.get("native_labels", []),
                      "raw": {}, "source_ref": "correction:" + patch["patch_id"],
                      "origin": "reviewed_manual_addition", "deleted": False, "keypoints": patch.get("keypoints"),
                      "visibility": patch.get("visibility"), "confidence": None}
            instances.append(target)
            by_id[key] = target
        elif op == "set_frame_coverage":
            index = int(patch["frame_index"])
            require(0 <= index < metadata["frame_count"], "Coverage edit outside video")
            if index not in frames:
                frames[index] = {"frame_index": index, "scope": "unknown", "raw": {}, "flags": [],
                                 "coverage_quarantined": True, "manual_empty": None}
            target = frames[index]
            require(patch.get("expected_scope") == target["scope"], "Stale frame scope edit")
            scope = patch["scope"]
            require(scope in ("full_scene_reviewed", "focal_only", "unknown"), "Invalid frame scope")
            target["scope"] = scope
            target["coverage_quarantined"] = scope == "unknown"
            target["manual_empty"] = patch.get("explicit_empty")
            target["flags"].append("reviewed_coverage_correction")
        else:
            raise ValueError(f"Unknown correction operation: {op}")
        applied.append(patch)
    for a in instances:
        require(set(a["native_labels"]) <= set(VOCABS[spec["source"]]), "Correction uses an unversioned native label")
        require(len(a["native_labels"]) == len(set(a["native_labels"])), "Duplicate corrected labels")
        a["native_labels"] = sorted(a["native_labels"], key=VOCABS[spec["source"]].index)
        if a["track_local_id"] is not None:
            a["track_local_id"] = str(a["track_local_id"])
    return applied


def clipped_box(box, width, height):
    require(len(box) == 4, "Expected four bbox coordinates")
    raw = [float(v) for v in box]
    if not all(math.isfinite(v) for v in raw) or raw[2] <= raw[0] or raw[3] <= raw[1]:
        return None, 1.0
    x1, y1, x2, y2 = raw
    clipped = [max(0.0, min(float(width), x1)), max(0.0, min(float(height), y1)),
               max(0.0, min(float(width), x2)), max(0.0, min(float(height), y2))]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None, 1.0
    retained = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1]) / ((x2 - x1) * (y2 - y1))
    return clipped, max(0.0, 1.0 - retained)


def behavior_targets(source, labels, ca_negative_policy="native_closed_world_nonempty"):
    """Native CE/BCE tasks and a separately masked categorical motion task."""
    mapped = sorted({MOTION_MAP[label] for label in labels if label in MOTION_MAP})
    common = MOTION_LABELS.index(mapped[0]) if len(mapped) == 1 else None
    if source == "chimpact":
        require(ca_negative_policy in ("native_closed_world_nonempty", "positive_only"), "Unknown native negative policy")
        known = [int(bool(labels) and (ca_negative_policy == "native_closed_world_nonempty" or name in labels))
                 for name in CA_TRAIN]
        native = [int(name in labels) for name in CA_TRAIN]
        task, eligible = "chimpact_native16", bool(any(known))
    else:
        require(len(labels) <= 1, "Single-label source has multiple effective labels: review its task definition")
        native = VOCABS[source].index(labels[0]) if labels else None
        known, task, eligible = [int(bool(labels))], source + "_native", bool(labels)
    return {"native_task": task, "native_target": native, "native_known_mask": known,
            "native_eligible": int(eligible), "motion_target": common,
            "motion_eligible": int(common is not None),
            "motion_reason": "supported" if common is not None else "conflicting_motion_labels" if len(mapped) > 1 else "no_explicit_motion_label"}


def nearest_index(pts, wanted):
    pos = bisect.bisect_left(pts, wanted)
    if pos == 0:
        return 0
    if pos == len(pts):
        return len(pts) - 1
    # Exact ties choose the earlier frame; Python's round() is not used.
    return pos - 1 if wanted - pts[pos - 1] <= pts[pos] - wanted else pos


def sampled_window(metadata, anchor, config):
    """Half-open nominal duration, uniform timestamps, exact anchor in slot N/2.

    16 samples / 0.8 s => offsets -0.40, -0.35, ..., 0, ..., +0.35 s.
    The requested interval is [t-0.4,t+0.4); first-to-last sample span is 0.75 s.
    This explicit convention avoids an impossible exact midpoint in 16 samples.
    """
    n = config["sample_count"]
    duration = Fraction(str(config["duration_seconds"]))
    require(n >= 2 and n % 2 == 0, "Use an even temporal sample count >=2")
    pts, scale = metadata["pts"], metadata["timescale"]
    offsets = [Fraction(i - n // 2, n) * duration for i in range(n)]
    wanted = [Fraction(pts[anchor]) + offset * scale for offset in offsets]
    if wanted[0] < pts[0] or wanted[-1] > pts[-1]:
        return None, "video_boundary"
    indices = [nearest_index(pts, value) for value in wanted]
    if len(set(indices)) != n:
        return None, "insufficient_distinct_frames"
    require(indices[n // 2] == anchor, "Labelled target not in its declared sample slot")
    return {"indices": indices, "pts": [pts[i] for i in indices],
            "requested_start": float(Fraction(pts[anchor], scale) - duration / 2),
            "requested_end": float(Fraction(pts[anchor], scale) + duration / 2)}, None


def supported_crop(observations, indices, metadata, max_gap, margin):
    """Union observed/bracketing same-track boxes; no extrapolation or long gaps."""
    frames = [a["frame_index"] for a in observations]
    boxes, interpolation_count = [], 0
    for index in indices:
        pos = bisect.bisect_left(frames, index)
        if pos < len(frames) and frames[pos] == index:
            box = observations[pos].get("clipped_bbox")
            if box is None:
                return None, "invalid_track_box"
            boxes.append(box)
        else:
            if pos == 0 or pos == len(frames):
                return None, "track_boundary"
            left, right = observations[pos - 1], observations[pos]
            if right["frame_index"] - left["frame_index"] > max_gap:
                return None, "unsupported_track_gap"
            if left.get("clipped_bbox") is None or right.get("clipped_bbox") is None:
                return None, "invalid_track_box"
            # A union of bracketing boxes contains every linear interpolation.
            boxes.extend([left["clipped_bbox"], right["clipped_bbox"]])
            interpolation_count += 1
    # Also check unsampled intervening observations/gaps. Sparse sampling must
    # not silently jump over an occlusion or an explicit invalid observation.
    first = max(0, bisect.bisect_right(frames, indices[0]) - 1)
    last = min(len(frames) - 1, bisect.bisect_left(frames, indices[-1]))
    for pos in range(first, last + 1):
        if observations[pos].get("clipped_bbox") is None:
            return None, "invalid_track_box"
        boxes.append(observations[pos]["clipped_bbox"])
        if pos > first and frames[pos] - frames[pos - 1] > max_gap:
            return None, "unsupported_track_gap"
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    # Square contextual crop, clipped to actual media. No synthetic pixels.
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = [max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2)),
            min(metadata["width"], math.ceil(cx + side / 2)),
            min(metadata["height"], math.ceil(cy + side / 2))]
    require(crop[2] > crop[0] and crop[3] > crop[1], "Empty supported crop")
    return {"bbox": crop, "interpolated_sample_count": interpolation_count}, None


def track_windows(spec, metadata, instances, config, blocked_frames):
    """One candidate per time bin per track, preserving exclusion reasons."""
    tracks = collections.defaultdict(list)
    for instance in instances:
        if not instance["deleted"]:
            tracks[instance["track_local_id"]].append(instance)
    stride = Fraction(str(config["anchor_stride_seconds"])) * metadata["timescale"]
    require(stride > 0, "Anchor stride must be positive")
    for track, observations in sorted(tracks.items(), key=lambda pair: str(pair[0])):
        observations.sort(key=lambda a: (a["frame_index"], a["instance_uid"]))
        if track is not None:
            require(len({a["frame_index"] for a in observations}) == len(observations),
                    f"Same-frame track collision after corrections: {spec['video_uid']}/{track}")
        previous_bin = None
        for anchor in observations:
            index = anchor["frame_index"]
            bin_id = metadata["pts"][index] // stride
            if bin_id == previous_bin:
                continue
            previous_bin = bin_id
            row = {"instance_uid": anchor["instance_uid"], "anchor_frame": index,
                   "sample_indices": [], "sample_pts": [], "crop": None,
                   "requested_start": None, "requested_end": None,
                   "interpolated_sample_count": 0, "reason": "eligible"}
            if track is None:
                row["reason"] = "unknown_track"
            else:
                sampled, reason = sampled_window(metadata, index, config)
                if reason:
                    row["reason"] = reason
                else:
                    row.update(sample_indices=sampled["indices"], sample_pts=sampled["pts"],
                               requested_start=sampled["requested_start"], requested_end=sampled["requested_end"])
                    if any(sampled["indices"][0] <= i <= sampled["indices"][-1] for i in blocked_frames):
                        row["reason"] = "conflicting_segment_boundary"
                    else:
                        gap = config["chimpact_max_gap_frames"] if spec["source"] == "chimpact" else 1
                        crop, reason = supported_crop(observations, sampled["indices"], metadata, gap, config["crop_margin"])
                        if reason:
                            row["reason"] = reason
                        else:
                            row.update(crop=crop["bbox"], interpolated_sample_count=crop["interpolated_sample_count"])
            yield row


# Detect edits to a loaded module: a notebook must reload edited code rather
# than claim its old in-memory functions were built by a newer on-disk source.
LOADED_CODE_SHA256 = sha_file(Path(__file__))
