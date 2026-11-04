"""Deterministic orchestration, frozen splits and exports for Chimp Merge v2.

The notebook is the readable entry point. This module keeps the full build in
one fresh transaction instead of depending on partially executed notebook cells.
No third-party package is required for the canonical build.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import zipfile
import merge_core

from merge_core import (
    CA_LABELS, CA_TAIL, CA_TRAIN, CB_LABELS, PA_LABELS, VOCABS, MOTION_LABELS, MOTION_MAP,
    SOURCE_DIRS, apply_corrections, behavior_targets, cb_boundary_conflicts,
    clipped_box, discover, frame_uid, json_text, native_records, read_json,
    require, sha_bytes, sha_file, track_windows, video_timing,
)


DEFAULT_CONFIG = {
    "schema_version": 2,
    "protocol_name": "chimp_merge_v2_recording_holdout_v1",
    "seed": 42,
    "duration_seconds": 0.8,
    "sample_count": 16,
    "anchor_stride_seconds": 0.4,
    "crop_margin": 0.15,
    "chimpact_max_gap_frames": 10,
    "ca_negative_policy": "native_closed_world_nonempty",
    "chimpbehave_group_counts": {"train": 40, "validation": 5, "test": 5},
    "split_search_candidates": 2500,
    "large_clipping_fraction": 0.25,
    "source_manifest_drift_allowed": False,
}
SPLITS = ["train", "validation", "test"]
INPUT_DEFAULTS = {
    "corrections.json": {"schema_version": 1, "patches": []},
    "related_videos.json": {"schema_version": 1, "links": [],
                            "panaf_event_screening_complete": False},
    "reviews.json": {
        "schema_version": 1,
        "sources": {s: {"alignment_approved": False, "full_scene_approved": False}
                    for s in SOURCE_DIRS},
        "videos": {}, "frames": {},
        "note": "Set approvals only after reviewing decoded media. ChimpBehave additionally needs reviewed full-scene frame coverage before detector/MOT admission.",
    },
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    require(path != root and path.is_relative_to(root), f"Output must stay below merge workspace: {path}")
    return path


def prepare_workspace(data_root, workspace):
    """Create editable inputs once; selectively copy small ZIP references here."""
    data_root, workspace = Path(data_root).resolve(), Path(workspace).resolve()
    for folder in SOURCE_DIRS.values():
        source = (data_root / folder).resolve()
        require(not workspace.is_relative_to(source), "Merge workspace is inside a protected source folder")
    workspace.mkdir(parents=True, exist_ok=True)
    for name, value in INPUT_DEFAULTS.items():
        target = within(workspace / "inputs" / name, workspace)
        if not target.exists():
            write_json(target, value)
    archive = data_root / "chimpbehave.zip"
    references = workspace / "references" / "chimpbehave"
    if archive.exists():
        with zipfile.ZipFile(archive) as zipped:
            names = [n for n in zipped.namelist() if not n.endswith("/") and
                     (n.startswith("chimpbehave/official_metadata/") or n in {
                         "chimpbehave/acquisition_validation.json",
                         "chimpbehave/source_file_fingerprints.csv",
                         "chimpbehave/bbox_schema_validation.json",
                         "chimpbehave/original_video_verification.csv"})]
            for member in sorted(names):
                relative = Path(member).relative_to("chimpbehave")
                target = within(references / relative, workspace)
                payload = zipped.read(member)
                if target.exists():
                    require(sha_file(target) == sha_bytes(payload), f"Reference copy differs from ZIP: {relative}")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
    require((references / "source_file_fingerprints.csv").is_file(),
            "Need retained chimpbehave.zip or its reference copy under this merge workspace")
    return {name: workspace / "inputs" / name for name in INPUT_DEFAULTS}


SCHEMA = """
PRAGMA page_size=4096;
PRAGMA journal_mode=DELETE;
PRAGMA foreign_keys=ON;
PRAGMA user_version=2;
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sources (source_id TEXT PRIMARY KEY, root_relative TEXT NOT NULL,
 vocabulary_json TEXT NOT NULL, annotation_policy TEXT NOT NULL);
CREATE TABLE videos (video_uid TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources,
 native_video_id TEXT NOT NULL, relative_path TEXT NOT NULL, source_group TEXT NOT NULL,
 native_split TEXT, split TEXT, width INTEGER NOT NULL, height INTEGER NOT NULL,
 frame_count INTEGER NOT NULL, fps_num INTEGER NOT NULL, fps_den INTEGER NOT NULL,
 timescale INTEGER NOT NULL, pts_origin INTEGER NOT NULL, pts_json TEXT NOT NULL,
 duration_seconds REAL NOT NULL, timing_source TEXT NOT NULL, video_sha256 TEXT NOT NULL,
 annotation_path TEXT NOT NULL, annotation_sha256 TEXT NOT NULL, extra_json TEXT NOT NULL);
CREATE TABLE frames (frame_uid TEXT PRIMARY KEY, video_uid TEXT NOT NULL REFERENCES videos,
 frame_index INTEGER NOT NULL, pts_ticks INTEGER NOT NULL, timestamp_seconds REAL NOT NULL,
 annotation_scope TEXT NOT NULL, explicit_empty INTEGER NOT NULL, coverage_quarantined INTEGER NOT NULL,
 alignment_approved INTEGER NOT NULL, full_scene_approved INTEGER NOT NULL,
 detector_eligible INTEGER NOT NULL, detector_approved INTEGER NOT NULL,
 raw_json TEXT NOT NULL, qa_flags_json TEXT NOT NULL, UNIQUE(video_uid,frame_index));
CREATE TABLE tracklets (track_uid TEXT PRIMARY KEY, video_uid TEXT NOT NULL REFERENCES videos,
 native_track_id TEXT NOT NULL, identity_uid TEXT, identity_status TEXT NOT NULL,
 observation_count INTEGER NOT NULL, first_frame INTEGER NOT NULL, last_frame INTEGER NOT NULL);
CREATE TABLE instances (instance_uid TEXT PRIMARY KEY, frame_uid TEXT NOT NULL REFERENCES frames,
 track_uid TEXT REFERENCES tracklets, native_identity_json TEXT NOT NULL, identity_uid TEXT,
 raw_bbox_json TEXT NOT NULL, raw_bbox_format TEXT, effective_unclipped_bbox_json TEXT NOT NULL,
 bbox_xyxy_json TEXT NOT NULL,
 clipping_fraction REAL NOT NULL, bbox_valid INTEGER NOT NULL, native_labels_json TEXT NOT NULL,
 keypoints_json TEXT NOT NULL, visibility_json TEXT NOT NULL, confidence REAL,
 raw_json TEXT NOT NULL, source_record_ref TEXT NOT NULL, annotation_origin TEXT NOT NULL,
 deleted INTEGER NOT NULL, qa_flags_json TEXT NOT NULL);
CREATE TABLE targets (instance_uid TEXT PRIMARY KEY REFERENCES instances,
 native_task TEXT NOT NULL, native_target_json TEXT NOT NULL, native_known_mask_json TEXT NOT NULL,
 native_eligible INTEGER NOT NULL, motion_target INTEGER, motion_eligible INTEGER NOT NULL,
 motion_reason TEXT NOT NULL);
CREATE TABLE windows (window_uid TEXT PRIMARY KEY, instance_uid TEXT NOT NULL REFERENCES instances,
 video_uid TEXT NOT NULL REFERENCES videos, track_uid TEXT REFERENCES tracklets,
 anchor_frame INTEGER NOT NULL, sample_indices_json TEXT NOT NULL, sample_pts_json TEXT NOT NULL,
 crop_xyxy_json TEXT NOT NULL, requested_start REAL, requested_end REAL,
 interpolated_sample_count INTEGER NOT NULL, geometry_eligible INTEGER NOT NULL,
 native_eligible INTEGER NOT NULL, motion_eligible INTEGER NOT NULL,
 training_approved INTEGER NOT NULL, reason TEXT NOT NULL);
CREATE TABLE issues (issue_uid TEXT PRIMARY KEY, source_id TEXT NOT NULL, video_uid TEXT,
 frame_index INTEGER, instance_uid TEXT, code TEXT NOT NULL, details_json TEXT NOT NULL);
CREATE TABLE annotation_revisions (patch_id TEXT PRIMARY KEY, video_uid TEXT NOT NULL REFERENCES videos,
 patch_json TEXT NOT NULL);
CREATE TABLE split_assignments (source_group TEXT PRIMARY KEY, component_uid TEXT NOT NULL,
 split TEXT NOT NULL, basis TEXT NOT NULL);
CREATE INDEX instances_frame ON instances(frame_uid);
CREATE INDEX instances_track ON instances(track_uid);
CREATE INDEX frames_video ON frames(video_uid,frame_index);
CREATE INDEX windows_video ON windows(video_uid,anchor_frame);
CREATE INDEX videos_group ON videos(source_group);
"""


def insert_dict(db, table, row):
    names = list(row)
    db.execute(f"INSERT INTO {table} ({','.join(names)}) VALUES ({','.join('?' for _ in names)})",
               [row[n] for n in names])


def issue(db, source, video, code, details, frame=None, instance=None):
    key = sha_bytes(json_text([source, video, frame, instance, code, details]).encode())[:32]
    db.execute("INSERT OR IGNORE INTO issues VALUES(?,?,?,?,?,?,?)",
               (key, source, video, frame, instance, code, json_text(details)))


def approval(reviews, source, video, frame):
    value = {"alignment_approved": False, "full_scene_approved": False}
    for item in (reviews.get("sources", {}).get(source, {}),
                 reviews.get("videos", {}).get(video, {}),
                 reviews.get("frames", {}).get(frame, {})):
        for key in value:
            if key in item:
                require(isinstance(item[key], bool), "Review approvals must be JSON booleans")
                value[key] = item[key]
    return value


def ingest_video(db, data_root, spec, config, patches, reviews, blocked):
    meta = video_timing(spec["media"])
    frames, instances, notes = native_records(spec, meta)
    source, video = spec["source"], spec["video_uid"]
    source_doc = read_json(spec["annotation"]) if source != "chimpbehave" else {}
    source_header = {k: v for k, v in source_doc.items() if k not in ("images", "annotations")}
    applied = apply_corrections(spec, meta, frames, instances, patches)
    alive = [a for a in instances if not a["deleted"]]
    by_frame, by_track = collections.defaultdict(list), collections.defaultdict(list)
    for a in alive:
        by_frame[a["frame_index"]].append(a)
        if a["track_local_id"] is not None:
            by_track[a["track_local_id"]].append(a)
    ambiguous = {23} if source == "chimpact" else set()
    for index, annotations in sorted(by_frame.items()):
        ids = collections.Counter(a["track_local_id"] for a in annotations if a["track_local_id"] is not None)
        require(max(ids.values(), default=0) <= 1, f"Same-frame appearance-track collision: {video}/{index}")
        numeric = collections.Counter(a["native_identity"] for a in annotations if a["native_identity"] is not None)
        ambiguous.update(k for k, n in numeric.items() if n > 1)
        if any(n > 1 for n in numeric.values()):
            issue(db, source, video, "ambiguous_numeric_identity", dict(sorted(numeric.items())), index)
    insert_dict(db, "videos", {
        "video_uid": video, "source_id": source, "native_video_id": spec["video_id"],
        "relative_path": spec["media"].relative_to(data_root).as_posix(), "source_group": spec["group"],
        "native_split": spec["native_split"], "split": None,
        **{k: meta[k] for k in ("width", "height", "frame_count", "fps_num", "fps_den", "timescale", "pts_origin")},
        "pts_json": json_text(meta["pts"]), "duration_seconds": meta["duration_seconds"],
        "timing_source": meta["timing_source"], "video_sha256": spec["video_sha256"],
        "annotation_path": spec["annotation"].relative_to(data_root).as_posix(),
        "annotation_sha256": spec["annotation_sha256"],
        "extra_json": json_text({"native_video_header": source_header,
                                  "leading_empty_edit_seconds": meta["leading_empty_edit_seconds"],
                                  **{k: v for k, v in spec.items() if k in
                                     ("parent_first", "parent_last", "animal_name_hint", "segment_label", "native_class_id")}}),
    })
    for code, detail in notes:
        issue(db, source, video, code, detail)
    for a in instances:
        box, fraction = clipped_box(a["bbox_xyxy"], meta["width"], meta["height"])
        a["clipped_bbox"], a["clipping_fraction"] = box, fraction
        a["flags"] = []
        if box is None:
            a["flags"].append("invalid_bbox")
        elif fraction > 0:
            a["flags"].append("bbox_clipped")
        if fraction > config["large_clipping_fraction"]:
            a["flags"].append("large_clipping_review_required")
        if not a["native_labels"]:
            a["flags"].append("missing_behavior")
    for index, f in sorted(frames.items()):
        annotations = by_frame[index]
        uid = frame_uid(video, index)
        review = approval(reviews, source, video, uid)
        full_scope = f["scope"] in ("full_scene_candidate", "full_scene_reviewed")
        quarantined = f["coverage_quarantined"] or any(a["clipped_bbox"] is None for a in annotations)
        # Never drop a bad animal box and leave the image as ordinary background.
        if any(a["clipping_fraction"] > config["large_clipping_fraction"] for a in annotations):
            if not review["full_scene_approved"]:
                quarantined = True
                f["flags"].append("large_clipping_frame_quarantined")
        empty = not annotations and not quarantined
        if f["manual_empty"] is not None:
            require(bool(f["manual_empty"]) == (not annotations), "Explicit empty correction contradicts boxes")
        eligible = full_scope and not quarantined
        insert_dict(db, "frames", {
            "frame_uid": uid, "video_uid": video, "frame_index": index,
            "pts_ticks": meta["pts"][index], "timestamp_seconds": meta["pts"][index] / meta["timescale"],
            "annotation_scope": f["scope"], "explicit_empty": int(empty),
            "coverage_quarantined": int(quarantined), **{k: int(v) for k, v in review.items()},
            "detector_eligible": int(eligible),
            "detector_approved": int(eligible and all(review.values())),
            "raw_json": json_text(f["raw"]), "qa_flags_json": json_text(sorted(set(f["flags"]))),
        })
        for flag in sorted(set(f["flags"])):
            issue(db, source, video, flag, {}, index)
    for local, observations in sorted(by_track.items()):
        identities = {a["native_identity"] for a in observations}
        require(len(identities) <= 1, f"One appearance track has conflicting identity fields: {video}/{local}")
        identity = next(iter(identities))
        trusted = source == "chimpact" and identity is not None and identity not in ambiguous
        insert_dict(db, "tracklets", {
            "track_uid": video + "/t:" + local, "video_uid": video, "native_track_id": local,
            "identity_uid": f"chimpact/identity:{identity}" if trusted else None,
            "identity_status": "source_numeric_trusted" if trusted else "ambiguous_numeric_identity" if identity in ambiguous else "video_local_only",
            "observation_count": len(observations), "first_frame": min(a["frame_index"] for a in observations),
            "last_frame": max(a["frame_index"] for a in observations),
        })
    for a in sorted(instances, key=lambda a: a["instance_uid"]):
        local, identity = a["track_local_id"], a["native_identity"]
        trusted = source == "chimpact" and identity is not None and identity not in ambiguous
        track = video + "/t:" + local if local is not None and not a["deleted"] else None
        insert_dict(db, "instances", {
            "instance_uid": a["instance_uid"], "frame_uid": frame_uid(video, a["frame_index"]),
            "track_uid": track, "native_identity_json": json_text(identity),
            "identity_uid": f"chimpact/identity:{identity}" if trusted else None,
            "raw_bbox_json": json_text(a["raw_bbox"]), "raw_bbox_format": a["raw_format"],
            "effective_unclipped_bbox_json": json_text(a["bbox_xyxy"]),
            "bbox_xyxy_json": json_text(a["clipped_bbox"]), "clipping_fraction": a["clipping_fraction"],
            "bbox_valid": int(a["clipped_bbox"] is not None), "native_labels_json": json_text(a["native_labels"]),
            "keypoints_json": json_text(a.get("keypoints")), "visibility_json": json_text(a.get("visibility")),
            "confidence": a.get("confidence"), "raw_json": json_text(a["raw"]),
            "source_record_ref": spec["annotation"].relative_to(data_root).as_posix() + "#/" + a["source_ref"],
            "annotation_origin": a["origin"], "deleted": int(a["deleted"]),
            "qa_flags_json": json_text(a["flags"]),
        })
        target = behavior_targets(source, a["native_labels"], config["ca_negative_policy"])
        target["native_target_json"] = json_text(target.pop("native_target"))
        target["native_known_mask_json"] = json_text(target.pop("native_known_mask"))
        if a["deleted"]:
            target.update(native_eligible=0, motion_eligible=0)
        insert_dict(db, "targets", {"instance_uid": a["instance_uid"], **target})
        for flag in a["flags"]:
            issue(db, source, video, flag, {"clipping_fraction": a["clipping_fraction"]}, a["frame_index"], a["instance_uid"])
        if target["motion_reason"] == "conflicting_motion_labels":
            issue(db, source, video, "conflicting_motion_labels", a["native_labels"], a["frame_index"], a["instance_uid"])
        a["target"] = target
    index_instances = {a["instance_uid"]: a for a in instances}
    for w in track_windows(spec, meta, instances, config, blocked):
        a = index_instances[w["instance_uid"]]
        valid = w["reason"] == "eligible"
        # Decoded alignment review gates admission of behavior crop sequences.
        uid = frame_uid(video, w["anchor_frame"])
        align = approval(reviews, source, video, uid)["alignment_approved"]
        native, motion = int(valid and a["target"]["native_eligible"]), int(valid and a["target"]["motion_eligible"])
        key = sha_bytes(json_text(["window-v2", a["instance_uid"],
                                  {k: config[k] for k in ("duration_seconds", "sample_count", "anchor_stride_seconds", "crop_margin", "chimpact_max_gap_frames")}]).encode())[:32]
        insert_dict(db, "windows", {
            "window_uid": key, "instance_uid": a["instance_uid"], "video_uid": video,
            "track_uid": video + "/t:" + a["track_local_id"] if a["track_local_id"] is not None else None,
            "anchor_frame": w["anchor_frame"], "sample_indices_json": json_text(w["sample_indices"]),
            "sample_pts_json": json_text(w["sample_pts"]), "crop_xyxy_json": json_text(w["crop"]),
            "requested_start": w["requested_start"], "requested_end": w["requested_end"],
            "interpolated_sample_count": w["interpolated_sample_count"], "geometry_eligible": int(valid),
            "native_eligible": native, "motion_eligible": motion,
            "training_approved": int(valid and align), "reason": w["reason"],
        })
    for patch in applied:
        db.execute("INSERT INTO annotation_revisions VALUES(?,?,?)", (patch["patch_id"], video, json_text(patch)))


class Components:
    def __init__(self, names):
        self.parent = {name: name for name in sorted(names)}

    def find(self, name):
        require(name in self.parent, f"Unknown group: {name}")
        while self.parent[name] != name:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def union(self, left, right):
        a, b = sorted((self.find(left), self.find(right)))
        self.parent[b] = a


def select_subset(items, weights, needed):
    """Deterministic subset sum for small validation/test recording counts."""
    possible = {0: []}
    for item in items:
        for total in sorted(list(possible), reverse=True):
            new = total + weights[item]
            if new <= needed and new not in possible:
                possible[new] = possible[total] + [item]
        if needed in possible:
            return possible[needed]
    return possible.get(needed)


def solve_cb_split(component_groups, forced, support, durations, config):
    groups = sorted({g for members in component_groups.values() for g in members if g.startswith("chimpbehave/")})
    counts = config["chimpbehave_group_counts"]
    require(sum(counts.values()) == len(groups),
            "ChimpBehave recording inventory changed: explicitly review group counts/protocol before creating its first split")
    members = {c: [g for g in gs if g.startswith("chimpbehave/")] for c, gs in component_groups.items()}
    members = {c: gs for c, gs in members.items() if gs}
    weights = {c: len(gs) for c, gs in members.items()}
    remaining = sorted(c for c in members if c not in forced)
    fixed_counts = collections.Counter()
    for c, split in forced.items():
        fixed_counts[split] += weights.get(c, 0)
    require(all(fixed_counts[s] <= counts[s] for s in SPLITS), "Protected linked recordings exceed requested split size")
    totals = {label: sum(support.get((g, label), 0) for g in groups) for label in CB_LABELS}
    require(all(totals.values()), "A ChimpBehave class has no supported initial behavior windows")
    total_time = sum(durations[g] for g in groups)
    best = None
    for attempt in range(config["split_search_candidates"]):
        ordered = sorted(remaining, key=lambda c: sha_bytes(f"{config['seed']}|{attempt}|{c}".encode()))
        val = select_subset(ordered, weights, counts["validation"] - fixed_counts["validation"])
        if val is None:
            continue
        test = select_subset([c for c in ordered if c not in val], weights, counts["test"] - fixed_counts["test"])
        if test is None:
            continue
        assignment = {c: forced.get(c, "validation" if c in val else "test" if c in test else "train") for c in members}
        split_support = collections.Counter()
        split_time = collections.Counter()
        for c, gs in sorted(members.items()):
            split = assignment[c]
            for group in gs:
                split_time[split] += durations[group]
                for label in CB_LABELS:
                    split_support[split, label] += support.get((group, label), 0)
        if not all(split_support[s, label] for s in SPLITS for label in CB_LABELS):
            continue
        score = sum(abs(split_support[s, label] / totals[label] - counts[s] / len(groups))
                    for s in SPLITS for label in CB_LABELS)
        score += sum(abs(split_time[s] / total_time - counts[s] / len(groups)) for s in SPLITS)
        tie = tuple(assignment[c] for c in sorted(assignment))
        candidate = (round(score, 12), tie, assignment)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    require(best is not None, "No recording-safe ChimpBehave split meets all native class constraints; review constraints, never split a recording")
    return best[2], best[0]


def freeze_splits(db, workspace, specs, related, config):
    by_video = {s["video_uid"]: s for s in specs}
    groups = sorted({s["group"] for s in specs})
    components = Components(groups)
    hashes = collections.defaultdict(list)
    for s in specs:
        hashes[s["video_sha256"]].append(s["group"])
    for gs in hashes.values():
        for group in gs[1:]:
            components.union(gs[0], group)
    for link in related["links"]:
        require(link.get("reason") and link.get("reviewer"), "Related-video links need reason/reviewer")
        videos = link["videos"]
        require(len(videos) >= 2 and all(v in by_video for v in videos), "Invalid related-video link")
        for video in videos[1:]:
            components.union(by_video[videos[0]]["group"], by_video[video]["group"])
    members = collections.defaultdict(list)
    protected = collections.defaultdict(set)
    for group in groups:
        members[components.find(group)].append(group)
    for spec in specs:
        if spec["native_split"]:
            protected[components.find(spec["group"])].add(spec["native_split"])
    for component, splits in protected.items():
        require(len(splits) == 1, f"Related/exact-duplicate component crosses protected splits: {component}. Quarantine/review protocol; do not move test into training.")
    forced = {c: next(iter(s)) for c, s in protected.items()}
    lock_path = workspace / "inputs" / "split_manifest.json"
    score = None
    if lock_path.exists():
        lock = read_json(lock_path)
        require(lock["protocol_name"] == config["protocol_name"], "Frozen split protocol name changed; review/create a separately named protocol")
        assignments = lock["assignments"]
        require(set(assignments) == set(groups), "Recording inventory changed: explicitly review frozen split manifest before adding/removing groups")
        require(all(s in SPLITS for s in assignments.values()), "Invalid frozen split value")
        for c, gs in members.items():
            values = {assignments[g] for g in gs}
            require(len(values) == 1, f"New related component crosses frozen splits: {c}")
            if c in forced:
                require(values == {forced[c]}, f"Frozen manifest changes protected native partition: {c}")
        expected_counts = collections.Counter(assignments[g] for g in groups if g.startswith("chimpbehave/"))
        require(dict(expected_counts) == config["chimpbehave_group_counts"], "Frozen ChimpBehave group counts differ from configuration")
    else:
        support = {(r[0], r[1]): r[2] for r in db.execute("""
          SELECT v.source_group,i.native_labels_json,COUNT(*) FROM windows w
          JOIN videos v USING(video_uid) JOIN instances i USING(instance_uid)
          WHERE v.source_id='chimpbehave' AND w.native_eligible=1
          GROUP BY v.source_group,i.native_labels_json ORDER BY v.source_group,i.native_labels_json""")}
        support = {(group, json.loads(label)[0]): count for (group, label), count in support.items()}
        durations = {r[0]: r[1] for r in db.execute("SELECT source_group,SUM(duration_seconds) FROM videos GROUP BY source_group ORDER BY source_group")}
        cb_assignment, score = solve_cb_split(members, forced, support, durations, config)
        assignments = {g: forced.get(c, cb_assignment.get(c)) for c, gs in sorted(members.items()) for g in gs}
        require(all(assignments.values()), "Unassigned group")
        lock = {"schema_version": 1, "protocol_name": config["protocol_name"], "seed": config["seed"],
                "assignment_basis": "Protected native CA/Pan partitions; deterministic constrained CB recording split using supported windows; frozen thereafter",
                "initial_search_score": score, "assignments": dict(sorted(assignments.items()))}
        write_json(lock_path, lock)
    for group, split in sorted(assignments.items()):
        db.execute("INSERT INTO split_assignments VALUES(?,?,?,?)",
                   (group, components.find(group), split,
                    "protected_native" if not group.startswith("chimpbehave/") else "frozen_recording_assignment"))
        db.execute("UPDATE videos SET split=? WHERE source_group=?", (split, group))
    return lock


def export_query(db, path, sql, params=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    cursor = db.execute(sql, params)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([d[0] for d in cursor.description])
        for row in cursor:
            writer.writerow(row)


def table_rows(db, sql, params=()):
    cursor = db.execute(sql, params)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def support_report(db):
    counts, windows, candidates = collections.Counter(), collections.Counter(), collections.Counter()
    groups, wgroups = collections.defaultdict(set), collections.defaultdict(set)
    for row in db.execute("""SELECT v.source_id,v.split,v.source_group,i.native_labels_json
      FROM instances i JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
      WHERE i.deleted=0 ORDER BY i.instance_uid"""):
        source, split, group, labels = row
        for label in json.loads(labels):
            counts[source, split, label] += 1
            groups[source, split, label].add(group)
    for row in db.execute("""SELECT v.source_id,v.split,v.source_group,i.native_labels_json,w.geometry_eligible
      FROM windows w JOIN videos v USING(video_uid) JOIN instances i USING(instance_uid)
      ORDER BY w.window_uid"""):
        source, split, group, labels, geometry_eligible = row
        for label in json.loads(labels):
            candidates[source, split, label] += 1
            if geometry_eligible:
                windows[source, split, label] += 1
                wgroups[source, split, label].add(group)
    report = []
    for source in sorted(VOCABS):
        for label in VOCABS[source]:
            trained = not (source == "chimpact" and label in CA_TAIL)
            core = trained and all(windows[source, split, label] > 0 for split in SPLITS)
            for split in SPLITS:
                key = source, split, label
                report.append({"source": source, "class": label, "split": split,
                               "positive_boxes": counts[key], "positive_recordings": len(groups[key]),
                               "candidate_positive_windows": candidates[key],
                               "excluded_positive_windows": candidates[key] - windows[key],
                               "supported_positive_windows": windows[key], "window_recordings": len(wgroups[key]),
                               "trained_output": trained, "positive_support_in_all_splits": core,
                               "evaluation_status": "positive_support_available" if windows[key] else "unsupported_no_positive_windows"})
    return report


def validation_baseline(db):
    counts = collections.Counter()
    for source, split, label, count in db.execute("""
      SELECT v.source_id,v.split,t.motion_target,COUNT(*) FROM windows w
      JOIN videos v USING(video_uid) JOIN targets t USING(instance_uid)
      WHERE w.motion_eligible=1 GROUP BY v.source_id,v.split,t.motion_target
      ORDER BY v.source_id,v.split,t.motion_target"""):
        counts[source, split, label] = count
    result = {}
    for source in sorted(VOCABS):
        predicted = max(range(3), key=lambda c: (counts[source, "train", c], -c))
        truth = [counts[source, "validation", c] for c in range(3)]
        total = sum(truth)
        recalls = [float(c == predicted) for c in range(3) if truth[c]]
        f1 = [2 * truth[c] / (total + truth[c]) if c == predicted and truth[c] else 0.0 for c in range(3)]
        result[source] = {"train_majority_prediction": MOTION_LABELS[predicted],
                          "validation_windows": total, "validation_class_counts": dict(zip(MOTION_LABELS, truth)),
                          "accuracy": truth[predicted] / total if total else None,
                          "balanced_accuracy": sum(recalls) / len(recalls) if recalls else None,
                          "macro_f1": sum(f1) / 3 if total else None}
    return {"scope": "Train-derived source-only majority baseline on validation candidates, not a trained model; no test inference", "sources": result}


def validate_database(db, config):
    require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "SQLite integrity failure")
    require(not list(db.execute("PRAGMA foreign_key_check")), "Dangling canonical reference")
    require(db.execute("SELECT COUNT(*) FROM videos WHERE split IS NULL").fetchone()[0] == 0, "Missing split")
    require(not list(db.execute("SELECT component_uid FROM split_assignments GROUP BY component_uid HAVING COUNT(DISTINCT split)>1")), "Related component split leakage")
    require(not list(db.execute("SELECT f.frame_uid,i.track_uid FROM instances i JOIN frames f USING(frame_uid) WHERE i.deleted=0 AND i.track_uid IS NOT NULL GROUP BY f.frame_uid,i.track_uid HAVING COUNT(*)>1")), "Same-frame appearance ID collision")
    for row in db.execute("SELECT anchor_frame,sample_indices_json,sample_pts_json,crop_xyxy_json FROM windows WHERE geometry_eligible=1 ORDER BY window_uid"):
        anchor, indices, pts, crop = row[0], json.loads(row[1]), json.loads(row[2]), json.loads(row[3])
        require(len(indices) == len(set(indices)) == config["sample_count"], "Bad temporal sample count")
        require(indices[config["sample_count"] // 2] == anchor, "Target slot changed")
        require(all(b > a for a, b in zip(pts, pts[1:])), "Non-monotonic sampled timestamps")
        require(crop and crop[2] > crop[0] and crop[3] > crop[1], "Invalid crop")
    # The constrained CB split must remain meaningful after revisions/windows.
    support = support_report(db)
    for row in support:
        if row["source"] == "chimpbehave":
            require(row["supported_positive_windows"] > 0,
                    f"Frozen split lost ChimpBehave support: {row['split']}/{row['class']}; review explicitly, never silently reshuffle")
    return support


def export_all(db, output, config, fingerprints, lock, related, provenance):
    for table in ("sources", "videos", "frames", "tracklets", "instances", "targets", "windows", "issues", "annotation_revisions", "split_assignments"):
        # These tables all have an explicitly declared first-column primary key.
        export_query(db, output / "tables" / (table + ".csv"), f"SELECT * FROM {table} ORDER BY 1")
    export_query(db, output / "views" / "detection_frames.csv", """
      SELECT f.frame_uid,v.source_id,v.native_video_id,v.relative_path,v.source_group,v.split,
             f.frame_index,f.timestamp_seconds,v.width,v.height,f.explicit_empty,
             f.detector_approved AS training_approved,f.annotation_scope
      FROM frames f JOIN videos v USING(video_uid) WHERE f.detector_eligible=1
      ORDER BY v.video_uid,f.frame_index""")
    export_query(db, output / "views" / "detection_boxes.csv", """
      SELECT i.instance_uid,i.frame_uid,i.bbox_xyxy_json,i.track_uid,i.identity_uid
      FROM instances i JOIN frames f USING(frame_uid)
      WHERE f.detector_eligible=1 AND i.deleted=0 AND i.bbox_valid=1 ORDER BY i.instance_uid""")
    export_query(db, output / "views" / "tracking_observations.csv", """
      SELECT v.source_id,v.native_video_id,v.relative_path,v.source_group,v.split,
             f.frame_uid,f.frame_index,f.timestamp_seconds,i.instance_uid,i.track_uid,
             i.identity_uid,i.bbox_xyxy_json,f.detector_approved AS full_scene_training_approved,
             CASE WHEN v.source_id='chimpbehave' THEN 'focal_only'
                  WHEN v.source_id='chimpact' THEN 'sparse_observed' ELSE 'dense_observed' END AS tracking_scope
      FROM instances i JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
      WHERE i.deleted=0 AND i.bbox_valid=1 AND i.track_uid IS NOT NULL
      ORDER BY v.video_uid,f.frame_index,i.track_uid""")
    base = """SELECT w.window_uid,v.video_uid,v.source_id,v.relative_path,v.source_group,v.split,
      w.instance_uid,w.track_uid,w.anchor_frame,w.sample_indices_json,w.sample_pts_json,v.timescale,
      w.crop_xyxy_json,w.interpolated_sample_count,w.training_approved,
      t.native_task,t.native_target_json,t.native_known_mask_json,t.motion_target,
      1.0/COUNT(*) OVER(PARTITION BY v.source_id,v.source_group) AS recording_normalized_weight
      FROM windows w JOIN videos v USING(video_uid) JOIN targets t USING(instance_uid) """
    for name, condition in [("behavior_native", "w.native_eligible=1"), ("behavior_motion", "w.motion_eligible=1")]:
        export_query(db, output / "views" / (name + ".csv"),
                     base + "WHERE " + condition + " ORDER BY v.video_uid,w.anchor_frame,w.window_uid")
    support = validate_database(db, config)
    support_path = output / "reports" / "class_support.csv"
    support_path.parent.mkdir(parents=True, exist_ok=True)
    with support_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(support[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(support)
    summary = {
        "release_status": "provisional_until_declared_media_and_event_reviews_complete",
        "source_counts": table_rows(db, """SELECT source_id,COUNT(*) AS videos,SUM(frame_count) AS video_frames
          FROM videos GROUP BY source_id ORDER BY source_id"""),
        "split_counts": table_rows(db, """SELECT source_id,split,COUNT(*) AS videos,COUNT(DISTINCT source_group) AS recordings
          FROM videos GROUP BY source_id,split ORDER BY source_id,split"""),
        "instance_counts": table_rows(db, """SELECT v.source_id,COUNT(*) AS original_and_added_boxes,
          SUM(i.deleted) AS tombstones,SUM(CASE WHEN i.deleted=0 THEN 1 ELSE 0 END) AS active_boxes
          FROM instances i JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
          GROUP BY v.source_id ORDER BY v.source_id"""),
        "window_counts": table_rows(db, """SELECT v.source_id,v.split,COUNT(*) AS candidates,
          SUM(w.geometry_eligible) AS supported_geometry,SUM(w.native_eligible) AS native_windows,
          SUM(w.motion_eligible) AS motion_windows,SUM(w.training_approved) AS reviewed_geometry_windows
          FROM windows w JOIN videos v USING(video_uid) GROUP BY v.source_id,v.split ORDER BY v.source_id,v.split"""),
        "window_exclusions": table_rows(db, """SELECT v.source_id,w.reason,COUNT(*) AS windows
          FROM windows w JOIN videos v USING(video_uid) WHERE w.geometry_eligible=0
          GROUP BY v.source_id,w.reason ORDER BY v.source_id,w.reason"""),
        "issue_counts": table_rows(db, "SELECT source_id,code,COUNT(*) AS records FROM issues GROUP BY source_id,code ORDER BY source_id,code"),
        "detector_counts": table_rows(db, """SELECT v.source_id,COUNT(*) AS candidates,SUM(f.detector_approved) AS approved
          FROM frames f JOIN videos v USING(video_uid) WHERE f.detector_eligible=1
          GROUP BY v.source_id ORDER BY v.source_id"""),
        "panaf_event_screening_complete": related["panaf_event_screening_complete"],
        "checks": {"sqlite_integrity": "passed", "foreign_keys": "passed", "same_frame_track_uniqueness": "passed",
                   "recording_and_known_related_component_split_overlap": 0, "distinct_sample_frames_and_target_slot": "passed",
                   "chimpbehave_native_class_coverage_after_windows": "passed",
                   "pixel_alignment": "review_status_in_inputs_and_exports_not_inferred_from_metadata",
                   "unknown_related_events": "not_ruled_out_by_exact_hashes"},
    }
    write_json(output / "reports" / "summary.json", summary)
    write_json(output / "reports" / "validation_source_baseline.json", validation_baseline(db))
    export_query(db, output / "reports" / "review_queue.csv", """
      SELECT v.source_id,v.native_video_id,v.relative_path,v.width,v.height,v.fps_num,v.fps_den,
             f.frame_uid,f.frame_index,f.annotation_scope,f.explicit_empty,f.qa_flags_json,
             f.alignment_approved,f.full_scene_approved
      FROM frames f JOIN videos v USING(video_uid)
      WHERE f.frame_uid IN (
        SELECT MIN(frame_uid) FROM frames GROUP BY video_uid
        UNION SELECT MAX(frame_uid) FROM frames GROUP BY video_uid
        UNION SELECT frame_uid FROM frames WHERE qa_flags_json!='[]'
        UNION SELECT MIN(frame_uid) FROM frames WHERE explicit_empty=1 GROUP BY video_uid)
      ORDER BY v.video_uid,f.frame_index""")
    write_json(output / "config.json", config)
    write_json(output / "input_fingerprints.json", fingerprints)
    write_json(output / "split_manifest.json", lock)
    write_json(output / "provenance.json", provenance)
    write_json(output / "schema.json", {"version": 2, "coordinate_space": "original media pixels; canonical boxes clipped xyxy",
                                        "tables": {name: table_rows(db, f"PRAGMA table_info({name})")
                                                   for name in ("sources", "videos", "frames", "tracklets", "instances", "targets", "windows", "issues", "annotation_revisions", "split_assignments")}})
    write_json(output / "tasks.json", {
        "native_vocabularies": VOCABS, "chimpact_initial_training_labels": CA_TRAIN,
        "chimpact_preserved_excluded_labels": sorted(CA_TAIL), "motion_labels": MOTION_LABELS,
        "motion_positive_mapping": MOTION_MAP,
        "motion_target_null": "Unknown/unsupported; not a fourth learned class and not three negatives",
        "native_negative_policy": config["ca_negative_policy"],
        "unknown_native_entries": "Use native_known_mask_json; never infer external social/object negatives",
        "temporal_convention": "Half-open nominal duration with uniform D/N spacing; anchor is sample N//2. 0.8s/16 => [-0.40,+0.35] sample offsets; requested interval [-0.40,+0.40).",
        "ground_truth_crop_protocol": "GT-assisted crop construction; end-to-end detector/tracker crops need separate evaluation",
        "weights": "Exported recording weights sum to one within each source/task/recording; training must combine explicit source/task weights and normalize valid losses. No hidden count-of-known-label weighting.",
    })
    with (output / "README.md").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Chimp Merge v2 build\n\n"
                     "This is a versioned index, not a copy of the videos. Resolve relative_path against the data directory.\n\n"
                     "manifest.sqlite is the complete master index. tables/ contains deterministic CSV mirrors; raw_json and source references preserve original information. JSON-valued CSV columns must be parsed with json.loads.\n\n"
                     "views/ contains structurally eligible candidates. training_approved is separate and initially false until decoded alignment/full-scene reviews are recorded in inputs/reviews.json. Never discard that field. Tracking observations declare focal/sparse/dense scope; they are not a ready-made universal MOT benchmark.\n\n"
                     "All 23 ChimpACT labels are preserved; the initial native target has 16 slots in tasks.json order. Common motion has a separate categorical target; null is unknown.\n\n"
                     "The frozen split manifest is reused on annotation revisions. Correction/approval input changes require a rebuild, not edits to these generated CSVs. Reused learned artifacts must respect the selected holdouts.\n\n"
                     "Perceptual/event screening and decoded pixel review are not established by structural checks. See reports/summary.json, reports/review_queue.csv, provenance.json and the notebook.\n\n"
                     "Canonical CSV/JSON bytes are stable for unchanged data, configuration, correction/review inputs and builder code. SQLite bytes are additionally tied to the SQLite implementation. No build timestamps, absolute host paths or filesystem mtimes are recorded.\n")
    return summary


def validate_source_fingerprints(data_root, workspace, fingerprints, config):
    current = {r["path"]: r["sha256"] for r in fingerprints if r["kind"] == "native"}
    comparisons, mismatches = 0, []
    ref = workspace / "references" / "chimpbehave" / "source_file_fingerprints.csv"
    with ref.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = row["path"].replace("\\", "/")
            path = path.removeprefix("data/")
            if path in current:
                comparisons += 1
                if current[path] != row["sha256"]:
                    mismatches.append(path)
    ref = data_root / "PanAf500_chimp" / "manifests" / "source_integrity_manifest.csv"
    with ref.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = row["source_file"].replace("\\", "/").replace("data/PanAf500/videos/", "PanAf500_chimp/videos/")
            if path in current:
                comparisons += 1
                if current[path] != row["sha256_after"]:
                    mismatches.append(path)
    require(not mismatches or config["source_manifest_drift_allowed"],
            f"Native payload differs from retained provenance: {mismatches[:5]}. Prefer correction overlays; explicitly version intentional source-release changes.")
    return {"comparisons": comparisons, "mismatches": sorted(mismatches)}


def build_dataset(data_root, workspace, config=None, verbose=True):
    """Always rebuild from disk; compare rather than overwrite an existing release.

    Same inputs produce the same build ID. An existing ID with different bytes
    fails loudly. The only persistent build input created on first run is the
    frozen split manifest; subsequent annotation changes reuse its assignments.
    """
    data_root, workspace = Path(data_root).resolve(), Path(workspace).resolve()
    config = json.loads(json_text(DEFAULT_CONFIG if config is None else config))
    require(set(config) == set(DEFAULT_CONFIG), "Unknown/missing configuration fields")
    require(config["sample_count"] % 2 == 0 and config["crop_margin"] >= 0, "Invalid window configuration")
    prepare_workspace(data_root, workspace)
    code = {name: sha_file(Path(__file__).parent / name) for name in ("merge_core.py", "merge_build.py")}
    require(code["merge_core.py"] == merge_core.LOADED_CODE_SHA256 and
            code["merge_build.py"] == LOADED_CODE_SHA256,
            "Builder source changed after import: reload merge_core and merge_build before rebuilding")
    input_snapshots = {name: sha_file(workspace / "inputs" / name) for name in INPUT_DEFAULTS}
    specs, extras, duplicates = discover(data_root)
    if verbose:
        print(f"Fingerprinting {len(specs)} native videos and their annotations (read-only).")
    fingerprints, snapshots = [], {}
    paths = sorted(set(extras + [s[k] for s in specs for k in ("media", "annotation")]))
    for path in paths:
        stat = path.stat()
        snapshots[path] = (stat.st_size, stat.st_mtime_ns)
        fingerprints.append({"kind": "native", "path": path.relative_to(data_root).as_posix(),
                             "bytes": stat.st_size, "sha256": sha_file(path)})
    hashes = {r["path"]: r["sha256"] for r in fingerprints}
    for spec in specs:
        spec["video_sha256"] = hashes[spec["media"].relative_to(data_root).as_posix()]
        spec["annotation_sha256"] = hashes[spec["annotation"].relative_to(data_root).as_posix()]
    for path in sorted((workspace / "references").rglob("*")):
        if path.is_file():
            fingerprints.append({"kind": "reference", "path": path.relative_to(workspace).as_posix(),
                                 "bytes": path.stat().st_size, "sha256": sha_file(path)})
    source_match = validate_source_fingerprints(data_root, workspace, fingerprints, config)
    corrections = read_json(workspace / "inputs" / "corrections.json")
    reviews = read_json(workspace / "inputs" / "reviews.json")
    related = read_json(workspace / "inputs" / "related_videos.json")
    require(corrections.get("schema_version") == reviews.get("schema_version") == related.get("schema_version") == 1,
            "Unsupported correction/review/relationship input schema")
    patches_by_video, patch_ids = collections.defaultdict(list), set()
    video_ids = {s["video_uid"] for s in specs}
    for patch in corrections["patches"]:
        require(patch["patch_id"] not in patch_ids, "Duplicate correction patch ID")
        patch_ids.add(patch["patch_id"])
        require(patch["video_uid"] in video_ids, "Correction refers to missing video")
        patches_by_video[patch["video_uid"]].append(patch)
    overlaps, blocked = cb_boundary_conflicts(specs)
    temp_parent = within(workspace / "_work", workspace)
    temp_parent.mkdir(parents=True, exist_ok=True)
    # The resolved temporary directory is checked before its context manager can
    # recursively clean it up. It can never be a source directory.
    with tempfile.TemporaryDirectory(prefix="build-", dir=temp_parent) as temp:
        stage = within(temp, temp_parent)
        db_path = stage / "manifest.sqlite"
        db = sqlite3.connect(db_path)
        try:
            db.executescript(SCHEMA)
            for source in sorted(SOURCE_DIRS):
                policy = "sparse_full_scene_candidate" if source == "chimpact" else "focal_only" if source == "chimpbehave" else "dense_full_scene_candidate"
                db.execute("INSERT INTO sources VALUES(?,?,?,?)", (source, SOURCE_DIRS[source], json_text(VOCABS[source]), policy))
            previous = None
            for spec in specs:
                if spec["source"] != previous and verbose:
                    print("Importing native annotations and deriving supported windows:", spec["source"])
                    previous = spec["source"]
                ingest_video(db, data_root, spec, config, patches_by_video[spec["video_uid"]], reviews, blocked[spec["video_uid"]])
            require(set(reviews.get("sources", {})) <= set(SOURCE_DIRS), "Review refers to unknown source")
            require(set(reviews.get("videos", {})) <= video_ids, "Review refers to unknown video")
            known_frames = {row[0] for row in db.execute("SELECT frame_uid FROM frames")}
            require(set(reviews.get("frames", {})) <= known_frames, "Review refers to unknown explicit frame")
            if duplicates:
                issue(db, "chimpbehave", None, "identical_label_rows_deduplicated", {"rows": duplicates})
            lock = freeze_splits(db, workspace, specs, related, config)
            # Capture input snapshots, including the now-frozen split manifest.
            for path in sorted((workspace / "inputs").glob("*.json")):
                fingerprints.append({"kind": "build_input", "path": path.relative_to(workspace).as_posix(),
                                     "bytes": path.stat().st_size, "sha256": sha_file(path)})
            require(all(sha_file(workspace / "inputs" / name) == value for name, value in input_snapshots.items()),
                    "Correction/review inputs changed during build; rerun from a stable input snapshot")
            require(all(sha_file(Path(__file__).parent / name) == value for name, value in code.items()),
                    "Builder code changed during build; reload and rerun")
            fingerprints.sort(key=lambda r: (r["kind"], r["path"]))
            identity = {"config": config, "inputs": fingerprints, "builder_code": code,
                        "sqlite_version": sqlite3.sqlite_version}
            build_id = sha_bytes(json_text(identity).encode())
            provenance = {"build_id": build_id, **identity,
                          "source_manifest_checks": source_match,
                          "source_files_written": 0,
                          "certification": "provisional; read review flags and event-screening status"}
            for key, value in sorted({"build_id": build_id, "config": config, "builder_code": code}.items()):
                db.execute("INSERT INTO metadata VALUES(?,?)", (key, json_text(value)))
            db.commit()
            if verbose:
                print("Checking references, split components, target slots and post-window class coverage.")
            summary = export_all(db, stage, config, fingerprints, lock, related, provenance)
            write_json(stage / "reports" / "chimpbehave_parent_overlaps.json", overlaps)
            db.commit()
            db.execute("VACUUM")
        finally:
            db.close()
        # Detect concurrent source edits without allowing mtimes into canonical output.
        for path, snapshot in snapshots.items():
            stat = path.stat()
            require((stat.st_size, stat.st_mtime_ns) == snapshot, f"Input changed during build: {path.name}")
        payload = {p.relative_to(stage).as_posix(): sha_file(p)
                   for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json(stage / "checksums.json", payload)
        output = within(workspace / "builds" / build_id, workspace)
        output.parent.mkdir(parents=True, exist_ok=True)
        identical = output.exists()
        if identical:
            actual = {p.relative_to(output).as_posix(): sha_file(p)
                      for p in sorted(output.rglob("*")) if p.is_file()}
            expected = {**payload, "checksums.json": sha_file(stage / "checksums.json")}
            require(actual == expected, "Same build ID produced different output bytes; existing release preserved")
        else:
            # Same-volume directory move publishes the complete release atomically.
            stage.rename(output)
        write_json(workspace / "CURRENT.json", {"build_id": build_id,
                                               "relative_build_path": output.relative_to(workspace).as_posix()})
    if verbose:
        print("Verified identical existing release." if identical else "Published a complete new versioned release.")
        print("Build ID:", build_id)
    return {"build_id": build_id, "output_dir": output, "summary": summary,
            "identical_to_existing": identical}


def read_build_table(result, sql, params=()):
    """Inspect a saved release independently of the notebook's previous kernel."""
    path = Path(result["output_dir"]) / "manifest.sqlite"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        return table_rows(db, sql, params)


def verify_release(result):
    output = Path(result["output_dir"])
    expected = read_json(output / "checksums.json")
    actual = {p.relative_to(output).as_posix(): sha_file(p)
              for p in sorted(output.rglob("*")) if p.is_file() and p.name != "checksums.json"}
    require(actual == expected, "Saved release checksum failure")
    return {"build_id": result["build_id"], "verified_files": len(actual), "all_match": True}


def load_behavior_rows(result, task="motion", split="train", require_review=True):
    """Small example consumer; stream CSV rows instead of loading video tensors."""
    require(task in ("motion", "native") and split in SPLITS, "Unknown task/split")
    with (Path(result["output_dir"]) / "views" / f"behavior_{task}.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split or (require_review and row["training_approved"] != "1"):
                continue
            for name in ("sample_indices_json", "sample_pts_json", "crop_xyxy_json", "native_target_json", "native_known_mask_json"):
                row[name.removesuffix("_json")] = json.loads(row.pop(name))
            row["motion_target"] = int(row["motion_target"]) if row["motion_target"] else None
            yield row


LOADED_CODE_SHA256 = sha_file(Path(__file__))
