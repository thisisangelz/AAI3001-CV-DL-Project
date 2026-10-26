"""Independent, read-only ChimpBehave audit. No other project dataset is imported.

Stages: --phase snapshot, media, analysis, finalize. Default 'all' performs the
computational stages but leaves visual review explicitly pending. Source native
classes/folds are never changed. Only this audit directory is writable here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import textwrap
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/chimpbehave"
OUTPUT = ROOT / "data_audit/chimpbehave_individual"
FOLD_ROOT = SOURCE / "official_metadata/cross_validation_annotations/chimpbehave"
SEED = 42
RADIUS = 6
NEIGHBOURS_PER_FRAME_FOLD = 2
NATIVE_EXPECTED = {"sitting", "standing", "walking", "hanging", "climbing_up", "climbing_down", "running"}
SEGMENT = re.compile(r"^(?P<parent>.+)_(?P<start>\d+)_(?P<end>\d+)$")
FOLD_NAME = re.compile(r"^CB_(train|test)_cv([1-5])(_head_cls_balanced)?\.txt$")
ISSUE_COLUMNS = ["issue_type", "severity", "status", "source_file", "sample", "frame", "evidence"]


def source_files():
    """Prune bundled foreign fold metadata without traversing/opening it."""
    files = []
    for directory, dirs, names in os.walk(SOURCE, followlinks=False):
        relative = Path(directory).relative_to(SOURCE).as_posix()
        if relative == "official_metadata/cross_validation_annotations":
            dirs[:] = [d for d in dirs if d == "chimpbehave"]
        for name in names:
            p = Path(directory) / name
            if p.relative_to(SOURCE).as_posix() == "official_metadata/protected_inputs_before.json":
                continue  # unrelated historical protection snapshot, not native data
            if SOURCE.resolve() not in p.resolve().parents:
                raise ValueError(f"Refusing to read external source link: {p.name}")
            files.append(p)
    return sorted(files)


def safe_output(path):
    resolved = Path(path).resolve()
    if resolved != OUTPUT.resolve() and OUTPUT.resolve() not in resolved.parents:
        raise ValueError("Output must remain inside the new audit directory")
    if SOURCE.resolve() == resolved or SOURCE.resolve() in resolved.parents:
        raise ValueError("Output overlaps raw source")
    return resolved


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint():
    files = source_files()
    def one(p):
        stat = p.stat()
        return p.relative_to(SOURCE).as_posix(), {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256(p)}
    result = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (name, entry) in enumerate(pool.map(one, files), 1):
            result[name] = entry
            if i % 3000 == 0 or i == len(files):
                print(f"Integrity fingerprint {i}/{len(files)} files", flush=True)
    return result


def snapshot():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise ValueError("Refusing to overwrite an earlier ChimpBehave audit")
    if not (SOURCE / "labels.csv").is_file() or not FOLD_ROOT.is_dir():
        raise ValueError("Native labels or ChimpBehave-only fold directory missing")
    before = fingerprint()
    safe_output(OUTPUT).mkdir(parents=True, exist_ok=True)
    write_json("SOURCE_INTEGRITY.json", {"status": "IN_PROGRESS", "before": before,
          "source_root": str(SOURCE), "created_utc": datetime.now(timezone.utc).isoformat(),
          "excluded_unrelated_metadata": ["official_metadata/cross_validation_annotations/<non-chimpbehave directories>/", "official_metadata/protected_inputs_before.json"],
          "scope": "all native ChimpBehave media, labels, bbox JSONs, supplied archives, ChimpBehave fold files and local acquisition metadata"})


def verify_sources():
    state = json.loads((OUTPUT / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    after = fingerprint()
    before = state["before"]
    changed = [p for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]
    state.update(after=after, changed_files=changed, status="PASS" if not changed else "FAIL", verified_utc=datetime.now(timezone.utc).isoformat())
    write_json("SOURCE_INTEGRITY.json", state)
    if changed:
        raise ValueError(f"Protected native sources changed: {changed}")
    return len(before)


def write_json(name, data):
    safe_output(OUTPUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def read_csv(path):
    csv.field_size_limit(100000000)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, fields):
    with safe_output(OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def issue(kind, source, sample="", frame="", evidence="", severity="MEDIUM", status="CONFIRMED"):
    return dict(issue_type=kind, severity=severity, status=status, source_file=str(source), sample=sample, frame=frame, evidence=str(evidence))


def parse_original(filename):
    match = SEGMENT.fullmatch(Path(filename).stem)
    if not match or int(match["end"]) < int(match["start"]):
        raise ValueError(f"Unrecognised original segment name: {filename}")
    parent = match["parent"]
    token = re.fullmatch(r"([A-Za-z]+)(\d+)", parent)
    return {"parent_sequence": parent, "source_start": int(match["start"]), "source_end": int(match["end"]),
            "subject_token": token[1] if token else "", "sequence_number": int(token[2]) if token else ""}


def parse_miniclip(filename, labels):
    names = "|".join(re.escape(n) for n in sorted(labels, key=len, reverse=True))
    match = re.fullmatch(rf"(?P<original>.+_\d+_\d+)_(?P<label>{names})_clip_(?P<start>\d+)_(?P<end>\d+)", Path(filename).stem)
    if match is None or int(match["end"]) < int(match["start"]):
        raise ValueError(f"Unrecognised miniclip name: {filename}")
    parsed = parse_original(match["original"])
    start, end = int(match["start"]), int(match["end"])
    return {**parsed, "parent_original": match["original"] + ".mp4", "label": match["label"], "local_start": start, "local_end": end,
            "absolute_start": parsed["source_start"] + start, "absolute_end": parsed["source_start"] + end}


def interval_relation(a, b, c, d):
    """Native extraction filenames use INCLUSIVE endpoints (0..19 is 20 frames)."""
    overlap = min(b, d) - max(a, c) + 1
    if overlap > 0:
        return "overlap", overlap, 0
    gap = max(a, c) - min(b, d) - 1
    return ("adjacent" if gap == 0 else "separate"), 0, gap


def duplicate_label_records(rows):
    first, duplicates, by_sample = {}, [], defaultdict(set)
    for line, row in enumerate(rows, 2):
        key = (row.get("new_filename_with_ext"), row.get("class"), row.get("class_id"))
        by_sample[key[0]].add(key[1:])
        if key in first:
            duplicates.append({"filename": key[0], "class": key[1], "class_id": key[2], "first_line": first[key], "duplicate_line": line,
                               "type": "exact_duplicate_row"})
        else:
            first[key] = line
    conflicts = {sample: sorted(values) for sample, values in by_sample.items() if len(values) > 1}
    return duplicates, conflicts


def load_labels():
    rows = read_csv(SOURCE / "labels.csv")
    if not rows or set(rows[0]) != {"new_filename_with_ext", "class", "class_id"}:
        raise ValueError("Critical prerequisite: unexpected native labels.csv schema")
    duplicates, conflicts = duplicate_label_records(rows)
    problems, mapping, by_file = [], defaultdict(set), defaultdict(list)
    for line, row in enumerate(rows, 2):
        name = row.get("new_filename_with_ext")
        label = row.get("class")
        try:
            class_id = int(row.get("class_id", ""))
            if not name or not label or None in row:
                raise ValueError("missing fields")
        except (TypeError, ValueError) as exc:
            problems.append(issue("malformed_label_row", "labels.csv", name or "", evidence=f"line {line}: {row!r}; {exc}", severity="HIGH"))
            continue
        mapping[class_id].add(label)
        by_file[name].append({"label": label, "class_id": class_id, "line": line})
        if label not in NATIVE_EXPECTED or class_id not in range(7):
            problems.append(issue("unexpected_native_class", "labels.csv", name, evidence=f"line={line}, ID={class_id}, label={label}", severity="HIGH"))
        if not (SOURCE / "original" / name).is_file():
            problems.append(issue("missing_referenced_original", "labels.csv", name, evidence=f"line={line}", severity="HIGH"))
    if any(len(v) != 1 for v in mapping.values()) or len({next(iter(v)) for v in mapping.values()}) != len(mapping):
        raise ValueError("Critical prerequisite: native class-ID/name mapping is ambiguous")
    taxonomy = {i: next(iter(values)) for i, values in sorted(mapping.items())}
    if set(taxonomy) != set(range(7)) or set(taxonomy.values()) != NATIVE_EXPECTED:
        raise ValueError(f"Critical prerequisite: observed native taxonomy needs review: {taxonomy}")
    for row in duplicates:
        problems.append(issue("exact_duplicate_label_row", "labels.csv", row["filename"], evidence=row, severity="LOW"))
    for name, labels in conflicts.items():
        problems.append(issue("conflicting_labels_for_sample", "labels.csv", name, evidence=labels, severity="HIGH"))
    return rows, taxonomy, by_file, duplicates, conflicts, problems


def parse_fold_line(text):
    path, label = text.strip().rsplit(maxsplit=1)
    return Path(path.replace("\\", "/")).name, int(label)


def load_folds(taxonomy):
    memberships = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    records, issues, auxiliary = [], [], defaultdict(set)
    files = sorted(FOLD_ROOT.glob("CB_*.txt"))
    for path in files:
        match = FOLD_NAME.fullmatch(path.name)
        protocol = "head_cls_balanced" if match and match[3] else "native_full"
        split, fold = (match[1], int(match[2])) if match else ("auxiliary", 0)
        seen = set()
        for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not text.strip():
                continue
            try:
                filename, label = parse_fold_line(text)
                if label not in taxonomy:
                    raise ValueError(f"unexpected class ID {label}")
            except ValueError as exc:
                issues.append(issue("malformed_fold_row", path.relative_to(SOURCE), evidence=f"line={line}: {text}; {exc}", severity="HIGH"))
                continue
            if filename in seen:
                issues.append(issue("duplicate_sample_in_fold_file", path.relative_to(SOURCE), filename, evidence=f"line={line}", severity="LOW"))
            seen.add(filename)
            if not (SOURCE / "miniclips" / filename).is_file():
                issues.append(issue("missing_fold_video_reference", path.relative_to(SOURCE), filename, evidence=f"line={line}", severity="HIGH"))
            if match:
                memberships[filename][protocol][fold].add(split)
            else:
                auxiliary[path.name].add(filename)
            records.append({"definition_file": path.relative_to(SOURCE).as_posix(), "line": line, "protocol": protocol if match else path.stem,
                            "fold": fold, "split": split, "filename": filename, "class_id": label, "label": taxonomy[label]})
    expected = {f"CB_{s}_cv{f}{suffix}.txt" for s in ("train", "test") for f in range(1, 6) for suffix in ("", "_head_cls_balanced")}
    if not expected.issubset({p.name for p in files}):
        raise ValueError("Critical prerequisite: incomplete native CV definition files")
    for name, protocols in memberships.items():
        for protocol, folds in protocols.items():
            for fold, splits in folds.items():
                if len(splits) > 1:
                    issues.append(issue("same_miniclip_train_test_within_fold", "native fold files", name, evidence=f"{protocol} fold {fold}: {sorted(splits)}", severity="HIGH"))
    return memberships, records, issues, auxiliary


def container_tags(path):
    """Limited native ISO BMFF equivalent: no media payload, no unknown-tag absence claim."""
    tags, handlers, brands, errors = {}, [], [], []
    def atoms(f, start, stop, parents=()):
        pos = start
        while pos + 8 <= stop:
            f.seek(pos)
            length, kind = struct.unpack(">I4s", f.read(8))
            header = 8
            if length == 1:
                length = struct.unpack(">Q", f.read(8))[0]
                header = 16
            elif length == 0:
                length = stop - pos
            if length < header or pos + length > stop:
                errors.append(f"bad atom boundary at {pos}")
                return
            payload, end = pos + header, pos + length
            f.seek(payload)
            key = kind.decode("latin1")
            chain = parents + (key,)
            if kind == b"ftyp":
                b = f.read(min(length - header, 256))
                brands.append(b[:4].decode("latin1"))
            elif kind == b"hdlr":
                b = f.read(min(length - header, 100))
                if len(b) >= 12:
                    handlers.append(b[8:12].decode("latin1"))
            elif kind == b"mvhd":
                b = f.read(min(length - header, 32))
                created = struct.unpack(">Q" if b[0] else ">I", b[4:12] if b[0] else b[4:8])[0]
                tags["movie_creation_time"] = (datetime(1904, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=created)).isoformat() if created else "unspecified (zero)"
            if kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"ilst"):
                atoms(f, payload, end, chain)
            elif kind == b"meta":
                atoms(f, payload + 4, end, chain)
            elif "ilst" in parents:
                if kind == b"data":
                    b = f.read(min(length - header, 65536))
                    tags["/".join(chain[:-1])] = b[8:].decode("utf-8", errors="replace").rstrip("\x00")
                else:
                    atoms(f, payload, end, chain)
            elif "udta" in parents and kind not in (b"meta", b"hdlr"):
                f.seek(payload)
                tags["/".join(chain)] = f.read(min(length - header, 4096)).decode("utf-8", errors="replace").rstrip("\x00")
            pos = end
    with path.open("rb") as f:
        atoms(f, 0, path.stat().st_size)
    return {"container": "ISO BMFF/MP4" if brands else "unknown", "brands": ";".join(brands),
            "audio_presence": "yes" if "soun" in handlers else ("no" if "vide" in handlers and not errors else "unknown"),
            "tags_json": json.dumps(tags, ensure_ascii=True), "probe_errors": ";".join(errors),
            "method": "native ISO BMFF atom reader; limited custom/camera/GPS coverage"}


def phash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    bits = low > np.median(low[1:])
    bits[0] = False
    return sum(int(bit) << i for i, bit in enumerate(bits))


def probe_video(job):
    kind, path = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    opened = cap.isOpened()
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    duration = n / fps if fps else None
    meta = {"kind": kind, "filename": path.name, "source": path.relative_to(SOURCE).as_posix(), "frame_count": n, "fps": fps,
            "duration_seconds": duration, "width": w, "height": h, "aspect_ratio": w / h if h else None,
            "codec": "".join(chr(code >> (8 * i) & 255) for i in range(4)), "file_size": path.stat().st_size,
            "bitrate_bps": round(path.stat().st_size * 8 / duration) if duration else None}
    try:
        container = container_tags(path)
    except (OSError, ValueError, struct.error, OverflowError, IndexError) as exc:
        container = {"container": "unknown", "brands": "", "audio_presence": "unknown", "tags_json": "{}", "probe_errors": repr(exc), "method": "native ISO BMFF atom reader (failed)"}
    meta.update(audio_presence=container["audio_presence"], container=container["container"])
    wanted = set(int(f) for f in np.linspace(0, max(n - 1, 0), 10)) if kind == "original" else {n // 2}
    frames, decoded = [], 0
    while opened:
        ok, bgr = cap.read()
        if not ok:
            break
        if decoded in wanted:
            # Exact hash is full decoded RGB BEFORE lossy review thumbnail export.
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            exact = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            thumb = bgr
            if bgr.shape[1] > 640:
                thumb = cv2.resize(bgr, (640, round(bgr.shape[0] * 640 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
            relative = f"sampled_frames/{kind}/{path.stem}__f{decoded:06d}.jpg"
            if not cv2.imwrite(str(safe_output(OUTPUT / relative)), thumb, [cv2.IMWRITE_JPEG_QUALITY, 89]):
                raise OSError(f"Cannot write audit review image {relative}")
            frames.append({"kind": kind, "source": path.relative_to(SOURCE).as_posix(), "filename": path.name, "frame": decoded,
                           "timestamp_seconds": decoded / fps if fps else None, "rgb_sha256": exact, "phash": phash(bgr), "review_image": relative})
        decoded += 1
    cap.release()
    meta.update(decoded_frames=decoded, decode_ok=opened and decoded == n and n > 0)
    return meta, {"source": path.relative_to(SOURCE).as_posix(), **container}, frames


def media(workers=4):
    if not (OUTPUT / "SOURCE_INTEGRITY.json").exists():
        raise ValueError("Take source snapshot first")
    if (OUTPUT / "media_metadata.csv").exists():
        raise ValueError("Media audit already exists; refusing silent overwrite")
    for folder in ("sampled_frames/original", "sampled_frames/miniclip", "visual_review/near_duplicates"):
        safe_output(OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    jobs = [(kind, p) for kind, folder in (("original", "original"), ("miniclip", "miniclips")) for p in sorted((SOURCE / folder).glob("*.mp4"))]
    meta, containers, frames = [], [], []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (m, c, ff) in enumerate(pool.map(probe_video, jobs), 1):
            meta.append(m)
            containers.append(c)
            frames.extend(ff)
            if i % 100 == 0 or i == len(jobs):
                print(f"Full sequential decode: {i}/{len(jobs)} videos ({m['kind']})", flush=True)
    write_csv("media_metadata.csv", meta, list(meta[0]))
    write_csv("container_metadata.csv", containers, list(containers[0]))
    write_csv("sampled_frame_hashes.csv", frames, list(frames[0]))


def bbox_geometry(record, width, height):
    """Measure raw XYXY; intersection is a measurement, never a correction."""
    result = {"flags": [], "oob": False}
    if not isinstance(record, (list, tuple)) or len(record) != 6:
        result["flags"] = ["missing_or_extra_coordinates"]
        return result
    try:
        track, x1, y1, x2, y2, confidence = map(float, record)
    except (ValueError, TypeError):
        result["flags"] = ["nonnumeric_record"]
        return result
    if not all(math.isfinite(x) for x in (track, x1, y1, x2, y2, confidence)):
        result["flags"] = ["nonfinite_record"]
        return result
    w, h = x2 - x1, y2 - y1
    result.update(track_id=track, x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence, box_width=w, box_height=h)
    if w < 0 or h < 0:
        result["flags"].append("negative_extent")
    if w == 0 or h == 0:
        result["flags"].append("zero_area")
    if w <= 0 or h <= 0:
        return result
    if w < 4 or h < 4 or w * h < 16:
        result["flags"].append("tiny_box")
    if w * h > .9 * width * height:
        result["flags"].append("huge_box")
    outside = [max(0., -x1), max(0., -y1), max(0., x2 - width), max(0., y2 - height)]
    visible = max(0., min(x2, width) - max(x1, 0)) * max(0., min(y2, height) - max(y1, 0)) / (w * h)
    if any(outside):
        result.update(oob=True, outside_left=outside[0], outside_top=outside[1], outside_right=outside[2], outside_bottom=outside[3],
                      visible_fraction=visible, outside_fraction=1-visible, oob_type="fully_outside" if visible == 0 else "partially_outside",
                      magnitude="mild_<=2px" if max(outside) <= 2 else "serious_>2px")
        result["flags"].append(result["oob_type"])
    return result


def flatten_boxes(value):
    if not isinstance(value, list):
        yield value
    elif not value:
        return
    elif all(not isinstance(x, (list, dict)) for x in value):
        yield value
    else:
        for item in value:
            yield from flatten_boxes(item)


def fold_crossings(a, b):
    """Only opposite roles in the SAME fold; normal cross-fold rotation is not leakage."""
    return [f for f in range(1, 6) if ("train" in a.get(f, set()) and "test" in b.get(f, set()))
            or ("test" in a.get(f, set()) and "train" in b.get(f, set()))]


def shared_groups(items, membership, field, protocol="native_full", only_shared=True):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for name, info in items.items():
        for fold, roles in membership.get(name, {}).get(protocol, {}).items():
            for role in roles:
                groups[fold][info[field]][role].append(name)
    rows = []
    for fold, parents in sorted(groups.items()):
        for parent, roles in sorted(parents.items()):
            shared = bool(roles.get("train") and roles.get("test"))
            if shared or not only_shared:
                rows.append({"protocol": protocol, "fold": fold, "group_level": field, "parent_sequence": parent,
                             "train_count": len(roles.get("train", [])), "test_count": len(roles.get("test", [])),
                             "train_clips": json.dumps(sorted(roles.get("train", []))), "test_clips": json.dumps(sorted(roles.get("test", []))),
                             "labels": ";".join(sorted({items[n]["label"] for role in roles.values() for n in role})),
                             "finding": "STRUCTURAL_DEPENDENCE" if shared else "GROUP_MEMBERSHIP", "severity": "HIGH" if shared else "INFORMATIONAL", "status": "CONFIRMED"})
    return rows


def memberships_text(name, membership):
    return json.dumps({p: {f: sorted(r) for f, r in ff.items()} for p, ff in membership.get(name, {}).items()}, sort_keys=True)


def check_bboxes(originals, label_by_file, membership, mini_info):
    problems, oobs, counts = [], [], {"primary": Counter(), "auxiliary_checkpoint": Counter()}
    children = defaultdict(list)
    for name, info in mini_info.items():
        children[info["parent_original"]].append(name)
    for path in sorted((SOURCE / "bboxes").rglob("*.json")):
        role = "auxiliary_checkpoint" if ".ipynb_checkpoints" in path.parts else "primary"
        count = counts[role]
        count["json_files"] += 1
        rel = path.relative_to(SOURCE).as_posix()
        original = re.sub(r"_bboxes(?:-checkpoint)?$", "", path.stem) + ".mp4"
        meta = originals.get(original)
        labels = label_by_file.get(original, [])
        label = labels[0]["label"] if labels and len({r["label"] for r in labels}) == 1 else "AMBIGUOUS_OR_MISSING"
        if meta is None:
            problems.append(issue("bbox_missing_video", rel, original, severity="HIGH"))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("root is not a list")
        except (ValueError, OSError) as exc:
            count["malformed_json"] += 1
            problems.append(issue("malformed_bbox_json", rel, original, evidence=exc, severity="HIGH"))
            continue
        seen_frames = set()
        for index, item in enumerate(data):
            count["frame_records"] += 1
            if not isinstance(item, dict) or "frame_id" not in item or "track_bboxes" not in item:
                problems.append(issue("malformed_frame_record", rel, original, index, item, "HIGH"))
                count["malformed_frames"] += 1
                continue
            frame = item["frame_id"]
            if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0 or (meta and frame >= int(meta["frame_count"])):
                problems.append(issue("invalid_frame_id", rel, original, frame, f"array_index={index}", "HIGH"))
                count["invalid_frame_ids"] += 1
            if frame != index:
                problems.append(issue("frame_id_array_index_mismatch", rel, original, frame, f"array_index={index}", "HIGH"))
                count["frame_index_mismatch"] += 1
            if str(frame) in seen_frames:
                problems.append(issue("duplicate_frame_id", rel, original, frame, severity="HIGH"))
                count["duplicate_frame_ids"] += 1
            seen_frames.add(str(frame))
            boxes, ids = set(), set()
            for record in flatten_boxes(item["track_bboxes"]):
                count["boxes"] += 1
                geometry = bbox_geometry(record if isinstance(record, list) else [], float(meta["width"]) if meta else 0, float(meta["height"]) if meta else 0)
                flags = geometry["flags"]
                for flag in flags:
                    count[flag] += 1
                if "track_id" in geometry:
                    count["track_0_boxes" if geometry["track_id"] == 0 else "other_track_boxes"] += 1
                    key = tuple(geometry[k] for k in ("track_id", "x1", "y1", "x2", "y2"))
                    if key in boxes:
                        flags.append("duplicate_box_same_frame")
                        count["duplicate_box_same_frame"] += 1
                    if geometry["track_id"] in ids:
                        flags.append("duplicate_track_id_same_frame")
                        count["duplicate_track_id_same_frame"] += 1
                    boxes.add(key)
                    ids.add(geometry["track_id"])
                if not flags:
                    count["valid_strict"] += 1
                if flags:
                    problems.append(issue(";".join(flags), rel, original, frame, json.dumps({"role": role, "raw": record, "label_scope": "segment focal track 0 only"}),
                                          "HIGH" if any(f in flags for f in ("fully_outside", "negative_extent", "nonfinite_record", "zero_area")) else "MEDIUM"))
                if geometry["oob"]:
                    count[geometry["magnitude"]] += 1
                    count["outside_majority"] += geometry["outside_fraction"] > .5
                    roles = defaultdict(set)
                    if isinstance(frame, int):
                        for child in children[original]:
                            ci = mini_info[child]
                            if ci["local_start"] <= frame <= ci["local_end"]:
                                for f, rr in membership.get(child, {}).get("native_full", {}).items():
                                    roles[f].update(rr)
                    oobs.append({"source_file": rel, "source_video": original, "json_role": role, "frame": frame,
                                 **{k: v for k, v in geometry.items() if k not in ("flags", "oob")},
                                 "image_width": meta["width"] if meta else "", "image_height": meta["height"] if meta else "",
                                 "segment_label": label, "label_scope": "focal track 0; other tracks have no inferred behaviour label",
                                 "fold_membership": json.dumps({f: sorted(v) for f, v in roles.items()})})
        if meta and len(seen_frames) != int(meta["frame_count"]):
            count["frame_coverage_mismatch_files"] += 1
            problems.append(issue("bbox_video_frame_count_mismatch", rel, original, evidence=f"distinct bbox frames={len(seen_frames)}; video frames={meta['frame_count']}", severity="HIGH"))
    for name in originals:
        if not (SOURCE / "bboxes" / (Path(name).stem + "_bboxes.json")).is_file():
            problems.append(issue("missing_primary_bbox_json", "bboxes", name, severity="HIGH"))
    write_csv("bbox_integrity_issues.csv", problems, ISSUE_COLUMNS)
    fields = ["source_file", "source_video", "json_role", "frame", "track_id", "x1", "y1", "x2", "y2", "confidence", "box_width", "box_height", "outside_left", "outside_top", "outside_right", "outside_bottom", "visible_fraction", "outside_fraction", "oob_type", "magnitude", "image_width", "image_height", "segment_label", "label_scope", "fold_membership"]
    write_csv("out_of_bounds_boxes.csv", oobs, fields)
    return {k: dict(v) for k, v in counts.items()}, oobs


def interval_audit(items, membership):
    groups = defaultdict(list)
    for name, info in items.items():
        groups[info["parent_sequence"]].append((info["absolute_start"], info["absolute_end"], name))
    rows, counts = [], Counter()
    for parent, entries in sorted(groups.items()):
        entries.sort()
        counts["all_within_parent_pairs"] += len(entries) * (len(entries)-1) // 2
        for i, (start, end, name) in enumerate(entries):
            # All overlap/adjacent pairs are included; only one nearest separate
            # neighbour per left endpoint, rather than millions of redundant gaps.
            separate_written = False
            for ss, ee, nn in entries[i+1:]:
                relation, overlap, gap = interval_relation(start, end, ss, ee)
                if relation == "separate":
                    if separate_written:
                        break
                    separate_written = True
                else:
                    counts[relation] += 1
                crossing = fold_crossings(membership.get(name, {}).get("native_full", {}), membership.get(nn, {}).get("native_full", {}))
                if relation != "separate" and crossing:
                    counts[relation + "_cross_train_test_pairs"] += 1
                rows.append({"parent_sequence": parent, "miniclip_a": name, "start_a_inclusive": start, "end_a_inclusive": end,
                             "miniclip_b": nn, "start_b_inclusive": ss, "end_b_inclusive": ee, "relationship": relation,
                             "overlap_frames": overlap, "gap_frames": gap, "same_original_segment": items[name]["parent_original"] == items[nn]["parent_original"],
                             "cross_train_test_folds": ";".join(map(str, crossing))})
    counts["separate"] = counts["all_within_parent_pairs"] - counts["overlap"] - counts["adjacent"]
    write_csv("miniclip_interval_relationships.csv", rows, ["parent_sequence", "miniclip_a", "start_a_inclusive", "end_a_inclusive", "miniclip_b", "start_b_inclusive", "end_b_inclusive", "relationship", "overlap_frames", "gap_frames", "same_original_segment", "cross_train_test_folds"])
    return dict(counts)


def technical_bias(train, test, numeric=True):
    if not train or not test:
        return {"effect": "", "measure": "unavailable", "interpretation": "missing split"}
    if not numeric:
        a, b = Counter(train), Counter(test)
        effect = .5 * sum(abs(a[v]/len(train)-b[v]/len(test)) for v in a.keys() | b.keys())
        return {"effect": effect, "measure": "categorical total variation", "interpretation": "strong signature candidate" if effect >= .5 else "limited gross categorical signature"}
    a, b = np.array(train, dtype=float), np.array(test, dtype=float)
    sd = math.sqrt((float(np.var(a))+float(np.var(b)))/2)
    delta = abs(float(np.mean(a))-float(np.mean(b)))
    effect = delta/sd if sd else (0. if delta < 1e-9 else float("inf"))
    return {"effect": effect, "measure": "absolute standardized mean difference", "interpretation": "strong mean-shift candidate" if effect >= .8 else "moderate mean-shift candidate" if effect >= .5 else "small mean difference (<0.5 SD)"}


def class_and_technical(taxonomy, raw_labels, by_file, items, membership, records, meta):
    class_rows, by_parent, temporal = [], [], []
    for cid, label in taxonomy.items():
        originals = {n for n, rr in by_file.items() if any(r["label"] == label for r in rr)}
        clips = {n for n, info in items.items() if info["label"] == label}
        parents = {items[n]["parent_sequence"] for n in clips}
        pc = Counter(items[n]["parent_sequence"] for n in sorted(clips))
        sc = Counter(items[n]["subject_token"] for n in sorted(clips))
        class_rows.append({"class_id": cid, "label": label, "raw_label_rows": sum(r["class"] == label for r in raw_labels),
                           "original_videos": len(originals), "original_parent_sequences": len({parse_original(n)["parent_sequence"] for n in originals}),
                           "miniclips": len(clips), "miniclip_parent_sequences": len(parents), "subject_tokens": len(sc),
                           "largest_parent": pc.most_common(1)[0][0] if pc else "", "largest_parent_miniclips": max(pc.values(), default=0),
                           "largest_parent_share": max(pc.values(), default=0)/len(clips) if clips else 0,
                           "largest_subject_token": sc.most_common(1)[0][0] if sc else "", "largest_subject_share": max(sc.values(), default=0)/len(clips) if clips else 0})
        for group_field in ("parent_sequence", "subject_token"):
            for group in sorted({items[n][group_field] for n in clips}):
                subset = {n for n in clips if items[n][group_field] == group}
                by_parent.append({"group_level": group_field, "group": group, "class_id": cid, "label": label,
                                  "miniclips": len(subset), "original_segments": len({items[n]["parent_original"] for n in subset}),
                                  "class_share": len(subset)/len(clips)})
    write_csv("class_distribution.csv", class_rows, list(class_rows[0]))
    write_csv("class_distribution_by_parent.csv", by_parent, list(by_parent[0]))
    foldclass, technical, foldsummary, split_values = [], [], [], {}
    for protocol in ("native_full", "head_cls_balanced"):
        for fold in range(1, 6):
            summary = {"protocol": protocol, "fold": fold}
            for split in ("train", "test", "validation"):
                names = {n for n in items if split in membership.get(n, {}).get(protocol, {}).get(fold, set())}
                summary[split+"_count"] = len(names)
                for cid, label in taxonomy.items():
                    subset = [n for n in names if items[n]["label"] == label]
                    foldclass.append({"protocol": protocol, "fold": fold, "split": split, "class_id": cid, "label": label, "miniclips": len(subset),
                                      "original_segments": len({items[n]["parent_original"] for n in subset}),
                                      "parent_sequences": len({items[n]["parent_sequence"] for n in subset}),
                                      "interpretation": "no native validation definition" if split == "validation" else "intentional head-only exclusion" if protocol == "head_cls_balanced" and cid > 2 else "native membership"})
                for prop in ("width", "height", "fps", "aspect_ratio", "duration_seconds", "codec", "bitrate_bps", "frame_count"):
                    values = [meta[("miniclip", n)][prop] for n in sorted(names)]
                    split_values[(protocol, fold, split, prop)] = values
                    if prop != "codec":
                        values = [float(v) for v in values if v not in ("", None)]
                        technical.append({"protocol": protocol, "fold": fold, "split": split, "property": prop, "n": len(values),
                                          "distinct": len(set(values)), "min": min(values) if values else "", "median": float(np.median(values)) if values else "",
                                          "max": max(values) if values else "", "mean": float(np.mean(values)) if values else "",
                                          "distribution": json.dumps(Counter(values).most_common(15))})
                    else:
                        technical.append({"protocol": protocol, "fold": fold, "split": split, "property": prop, "n": len(values), "distinct": len(set(values)),
                                          "min": "", "median": "", "max": "", "mean": "", "distribution": json.dumps(Counter(values))})
            foldsummary.append(summary)
    write_csv("class_distribution_by_fold.csv", foldclass, list(foldclass[0]))
    write_csv("technical_properties_by_fold.csv", technical, list(technical[0]))
    write_csv("fold_summary.csv", foldsummary, list(foldsummary[0]))
    biases = [{"protocol": protocol, "fold": fold, "property": prop, **technical_bias(split_values[(protocol,fold,'train',prop)], split_values[(protocol,fold,'test',prop)], prop != 'codec')}
              for protocol in ("native_full", "head_cls_balanced") for fold in range(1,6) for prop in ("width", "height", "fps", "aspect_ratio", "duration_seconds", "codec", "bitrate_bps", "frame_count")]
    write_csv("technical_split_bias_assessment.csv", biases, ["protocol", "fold", "property", "effect", "measure", "interpretation"])
    for parent in sorted({i["parent_sequence"] for i in items.values()}):
        entries = sorted((i["absolute_start"], i["absolute_end"], i["label"], n) for n, i in items.items() if i["parent_sequence"] == parent)
        # Connected same-label covered intervals; descriptive clusters, NOT events.
        runs = 0
        endpoints = {}
        for start, end, label, name in entries:
            if label not in endpoints or start > endpoints[label] + 1:
                runs += 1
            endpoints[label] = max(end, endpoints.get(label, end))
        temporal.append({"parent_sequence": parent, "subject_token": parse_original(items[entries[0][3]]["parent_original"])["subject_token"],
                         "miniclips": len(entries), "original_segments": len({items[n]["parent_original"] for _, _, _, n in entries}),
                         "native_labels": ";".join(sorted({l for _, _, l, _ in entries})), "connected_same_label_interval_clusters": runs,
                         "first_frame": min(a for a, _, _, _ in entries), "last_frame": max(b for _, b, _, _ in entries)})
    write_csv("temporal_parent_summary.csv", temporal, list(temporal[0]))
    return class_rows, foldsummary, temporal


def analyse():
    if not (OUTPUT / "media_metadata.csv").exists():
        raise ValueError("Complete media stage first; do not infer unreadable files from stale checks")
    raw, taxonomy, by_file, duplicates, conflicts, issues = load_labels()
    membership, fold_records, fold_issues, auxiliary = load_folds(taxonomy)
    fold_rows_by_name = defaultdict(list)
    for r in fold_records:
        fold_rows_by_name[r["filename"]].append(r)
    issues.extend(fold_issues)
    metas = read_csv(OUTPUT / "media_metadata.csv")
    meta = {(m["kind"], m["filename"]): m for m in metas}
    originals = {m["filename"]: m for m in metas if m["kind"] == "original"}
    items, mapping, holdout = {}, [], []
    original_rows, inventory, coverage = [], [], Counter()
    for name, m in originals.items():
        info = parse_original(name)
        labels = by_file.get(name, [])
        original_rows.append({**m, **info, "native_labels": ";".join(sorted({r["label"] for r in labels})), "label_rows": len(labels)})
        if not labels:
            issues.append(issue("unlabelled_extra_original", m["source"], name, severity="HIGH"))
        if int(m["frame_count"]) != info["source_end"]-info["source_start"]+1:
            issues.append(issue("original_filename_frame_span_mismatch", m["source"], name, evidence=f"filename inclusive span={info['source_end']-info['source_start']+1}; video={m['frame_count']}", severity="HIGH"))
    for m in metas:
        if m["decode_ok"] != "True":
            issues.append(issue("video_decode_failure", m["source"], m["filename"], evidence=f"decoded={m['decoded_frames']}; header={m['frame_count']}", severity="HIGH"))
        if m["kind"] != "miniclip":
            continue
        name = m["filename"]
        try:
            info = parse_miniclip(name, taxonomy.values())
        except ValueError as exc:
            issues.append(issue("unresolvable_miniclip_parent", m["source"], name, evidence=exc, severity="HIGH"))
            continue
        items[name] = info
        parent = originals.get(info["parent_original"])
        parentlabels = by_file.get(info["parent_original"], [])
        if not parent or not parentlabels:
            issues.append(issue("missing_miniclip_parent_or_label", m["source"], name, evidence=info["parent_original"], severity="HIGH"))
        elif {r["label"] for r in parentlabels} != {info["label"]}:
            issues.append(issue("miniclip_parent_label_mismatch", m["source"], name, evidence=f"{info['label']}; {parentlabels}", severity="HIGH"))
        if info["local_end"]-info["local_start"]+1 != int(m["frame_count"]) or (parent and info["local_end"] >= int(parent["frame_count"])):
            issues.append(issue("miniclip_frame_span_mismatch", m["source"], name, evidence=info, severity="HIGH"))
        if int(m["frame_count"]) != 20 or info["local_start"] % 20 or info["local_end"] != info["local_start"]+19:
            issues.append(issue("miniclip_extraction_pattern_mismatch", m["source"], name, evidence=info, severity="HIGH"))
        for frow in fold_rows_by_name[name]:
            if frow["label"] != info["label"]:
                issues.append(issue("native_fold_label_mismatch", frow["definition_file"], name, evidence=frow, severity="HIGH"))
        native = membership.get(name, {}).get("native_full", {})
        trains = [f for f in range(1, 6) if "train" in native.get(f, set())]
        tests = [f for f in range(1, 6) if "test" in native.get(f, set())]
        missing = [f for f in range(1, 6) if not native.get(f)]
        holdout.append({"filename": name, "parent_sequence": info["parent_sequence"], "parent_original": info["parent_original"], "label": info["label"],
                        "train_folds": ";".join(map(str, trains)), "test_folds": ";".join(map(str, tests)), "validation_folds": "", "train_fold_count": len(trains),
                        "test_fold_count": len(tests), "never_held_out": not tests, "always_training": len(trains) == 5 and not tests,
                        "missing_folds": ";".join(map(str, missing)), "unexpected_test_count": len(tests) != 1,
                        "auxiliary_lists": ";".join(k for k, v in auxiliary.items() if name in v), "all_protocol_membership": memberships_text(name, membership)})
        fps = float(parent["fps"]) if parent else 0
        mapping.append({"filename": name, **info, "source_video": f"original/{info['parent_original']}",
                        "source_start_seconds": info["local_start"]/fps if fps else "", "source_end_seconds_inclusive_frame": info["local_end"]/fps if fps else "",
                        "parent_resolved": parent is not None, "fold_membership": memberships_text(name, membership), **{k: m[k] for k in ("frame_count", "fps", "width", "height", "codec", "decode_ok")}})
    expected, absent = 0, []
    for name, m in originals.items():
        labels = {r["label"] for r in by_file.get(name, [])}
        if len(labels) != 1:
            continue
        label = next(iter(labels))
        n = int(m["frame_count"])
        coverage["originals_shorter_than_20_frames"] += n < 20
        coverage["discarded_tail_frames_by_design"] += n % 20
        for start in range(0, n-19, 20):
            expected += 1
            mini = f"{Path(name).stem}_{label}_clip_{start}_{start+19}.mp4"
            if mini not in items:
                absent.append(mini)
                issues.append(issue("missing_expected_miniclip", "official extraction pattern", mini, severity="HIGH"))
    state = json.loads((OUTPUT / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    files = state["before"]
    basename_counts = Counter(Path(p).name for p in files)
    for p, st in files.items():
        top = p.split("/")[0]
        expected_ext = ".mp4" if top in ("original", "miniclips") else ".json" if top == "bboxes" else None
        inventory.append({"source": p, "category": top, "extension": Path(p).suffix.lower(), "size_bytes": st["size"], "sha256": st["sha256"],
                          "zero_byte": st["size"] == 0, "same_basename_count": basename_counts[Path(p).name],
                          "unexpected_extension_in_media_or_bbox": expected_ext is not None and Path(p).suffix.lower() != expected_ext,
                          "role": "auxiliary_checkpoint" if ".ipynb_checkpoints" in p else "native_or_acquisition"})
    write_csv("dataset_inventory.csv", inventory, list(inventory[0]))
    write_csv("original_video_metadata.csv", original_rows, list(original_rows[0]))
    write_csv("miniclip_parent_mapping.csv", mapping, list(mapping[0]))
    write_csv("miniclip_inventory.csv", [{**m, "source": "miniclips/"+m["filename"], "used_in_train": any("train" in rr for ff in membership.get(m["filename"], {}).values() for rr in ff.values()), "used_in_test": any("test" in rr for ff in membership.get(m["filename"], {}).values() for rr in ff.values()), "used_in_validation": False} for m in mapping], list(mapping[0])+["source", "used_in_train", "used_in_test", "used_in_validation"])
    write_csv("fold_holdout_coverage.csv", holdout, list(holdout[0]))
    write_csv("fold_membership_rows.csv", fold_records, list(fold_records[0]))
    write_csv("label_integrity_issues.csv", issues, ISSUE_COLUMNS)
    write_csv("duplicate_label_rows.csv", duplicates, ["filename", "class", "class_id", "first_line", "duplicate_line", "type"])
    overlaps = [r for protocol in ("native_full", "head_cls_balanced") for field in ("parent_sequence", "parent_original", "subject_token") for r in shared_groups(items, membership, field, protocol)]
    write_csv("fold_parent_sequence_overlap.csv", overlaps, ["protocol", "fold", "group_level", "parent_sequence", "train_count", "test_count", "train_clips", "test_clips", "labels", "finding", "severity", "status"])
    group_inventory = [r for protocol in ("native_full", "head_cls_balanced") for field in ("parent_sequence", "parent_original", "subject_token") for r in shared_groups(items, membership, field, protocol, only_shared=False)]
    write_csv("fold_group_inventory.csv", group_inventory, ["protocol", "fold", "group_level", "parent_sequence", "train_count", "test_count", "train_clips", "test_clips", "labels", "finding", "severity", "status"])
    test_seen = [{"protocol": protocol, "fold": fold, "group_level": level,
                  "train_groups": sum(r['train_count'] > 0 for r in group_inventory if r['protocol']==protocol and r['fold']==fold and r['group_level']==level),
                  "test_groups": sum(r['test_count'] > 0 for r in group_inventory if r['protocol']==protocol and r['fold']==fold and r['group_level']==level),
                  "test_clips_with_group_in_training": sum(r['test_count'] for r in group_inventory if r['protocol']==protocol and r['fold']==fold and r['group_level']==level and r['train_count'] > 0),
                  "test_clip_count": sum(r['test_count'] for r in group_inventory if r['protocol']==protocol and r['fold']==fold and r['group_level']==level)}
                 for protocol in ('native_full','head_cls_balanced') for fold in range(1,6) for level in ('parent_sequence','parent_original','subject_token')]
    for r in test_seen:
        r['fraction_test_clips_group_seen_in_training'] = r['test_clips_with_group_in_training']/r['test_clip_count'] if r['test_clip_count'] else 0
    write_csv("fold_test_group_exposure.csv", test_seen, list(test_seen[0]))
    intervals = interval_audit(items, membership)
    classes, foldsummary, temporal = class_and_technical(taxonomy, raw, by_file, items, membership, fold_records, meta)
    bbox, oobs = check_bboxes(originals, by_file, membership, items)
    summary = {"seed": SEED, "taxonomy": taxonomy, "originals": len(originals), "miniclips": sum(m['kind']=='miniclip' for m in metas), "resolved_miniclips": len(items),
               "label_rows": len(raw), "unique_label_samples": len(by_file), "duplicate_label_extra_rows": len(duplicates), "conflicting_label_samples": len(conflicts),
               "decode_failures": sum(m["decode_ok"] != "True" for m in metas), "zero_byte_files": sum(i["zero_byte"] for i in inventory),
               "unexpected_extensions": sum(i["unexpected_extension_in_media_or_bbox"] for i in inventory), "duplicate_basenames": {k: v for k, v in basename_counts.items() if v > 1},
               "expected_miniclips": expected, "missing_expected_miniclips": len(absent), "provenance_coverage": dict(coverage), "label_issue_types": dict(Counter(i["issue_type"] for i in issues)),
               "bbox": bbox, "intervals": intervals, "classes": classes, "fold_summary": foldsummary,
               "native_full_shared_groups": {field: {str(f): sum(r['protocol']=='native_full' and r['group_level']==field and r['fold']==f for r in overlaps) for f in range(1, 6)} for field in ("parent_sequence", "parent_original", "subject_token")},
               "never_held_out": sum(r["never_held_out"] for r in holdout), "always_training": sum(r["always_training"] for r in holdout),
               "never_held_out_parents": sorted({i['parent_sequence'] for i in items.values()} - {items[r['filename']]['parent_sequence'] for r in holdout if r['test_fold_count']}),
               "missing_fold_memberships": sum(bool(r["missing_folds"]) for r in holdout), "auxiliary_list_counts": {k: len(v) for k, v in auxiliary.items()},
               "source_parent_sequences": len({r["parent_sequence"] for r in original_rows}), "miniclip_parent_sequences": len({i["parent_sequence"] for i in items.values()}),
               "subject_tokens": len({i["subject_token"] for i in items.values()}), "temporal_clusters": sum(t["connected_same_label_interval_clusters"] for t in temporal),
               "original_geometry": dict(Counter(f"{m['width']}x{m['height']}" for m in originals.values())), "miniclip_geometry": dict(Counter(f"{m['width']}x{m['height']}" for m in metas if m['kind']=='miniclip')),
               "fps_mismatches_parent_child": sum(float(meta[("miniclip", n)]["fps"]) != float(originals[i['parent_original']]['fps']) for n, i in items.items() if i['parent_original'] in originals)}
    write_json("audit_summary.json", summary)
    duplicate_analysis(summary, items, membership, files)
    make_visuals(items, membership, overlaps, oobs, duplicates)
    write_report()


PAIR_FIELDS = ["fold", "kind", "source_a", "parent_a", "original_a", "frame_a", "split_a", "source_b", "parent_b", "original_b", "frame_b", "split_b", "phash_distance", "exact_rgb_equality", "same_parent_sequence", "same_original_segment", "status", "review_image_a", "review_image_b"]


def pair_record(a, b, fold, distance):
    return {"fold": fold, "kind": a["kind"], "source_a": a["source"], "parent_a": a["parent_sequence"], "original_a": a["parent_original"], "frame_a": a["frame"],
            "split_a": ";".join(sorted(a["roles"].get(fold, set()))), "source_b": b["source"], "parent_b": b["parent_sequence"], "original_b": b["parent_original"], "frame_b": b["frame"],
            "split_b": ";".join(sorted(b["roles"].get(fold, set()))), "phash_distance": distance, "exact_rgb_equality": a["rgb_sha256"] == b["rgb_sha256"],
            "same_parent_sequence": a["parent_sequence"] == b["parent_sequence"], "same_original_segment": a["parent_original"] == b["parent_original"],
            "status": "CANDIDATE", "review_image_a": a["review_image"], "review_image_b": b["review_image"]}


def hash_blocks(value):
    # Seven disjoint blocks: <=6 differing bits guarantees one identical block.
    return [(value >> (9*k)) & (1023 if k == 6 else 511) for k in range(7)]


def duplicate_analysis(summary, items, membership, files):
    children = defaultdict(list)
    for name, info in items.items():
        children[info["parent_original"]].append((name, info))
    dup_counts = {}
    for kind, directory in (("original", "original"), ("miniclip", "miniclips")):
        groups = defaultdict(list)
        for path, info in files.items():
            if path.startswith(directory+"/") and path.endswith(".mp4"):
                groups[info["sha256"]].append(path)
        rows = []
        for digest, names in sorted(groups.items()):
            for a, b in combinations(sorted(names), 2):
                def roles(path):
                    if kind == "miniclip":
                        return membership.get(Path(path).name, {}).get("native_full", {})
                    out = defaultdict(set)
                    for child, _ in children[Path(path).name]:
                        for f, rr in membership.get(child, {}).get("native_full", {}).items():
                            out[f].update(rr)
                    return out
                cross = fold_crossings(roles(a), roles(b))
                rows.append({"source_a": a, "source_b": b, "sha256": digest, "size_bytes": files[a]["size"], "cross_train_test_folds": ";".join(map(str, cross)), "status": "CONFIRMED", "equivalence": "byte-identical files; original file role unions are NOT proof of matching cropped inputs"})
        name = "exact_duplicate_original_videos.csv" if kind == "original" else "exact_duplicate_miniclips.csv"
        write_csv(name, rows, ["source_a", "source_b", "sha256", "size_bytes", "cross_train_test_folds", "status", "equivalence"])
        dup_counts[kind+"_pairs"] = len(rows)
        dup_counts[kind+"_groups"] = sum(len(v) > 1 for v in groups.values())
        dup_counts[kind+"_extra_files"] = sum(len(v)-1 for v in groups.values() if len(v) > 1)
    frames = read_csv(OUTPUT / "sampled_frame_hashes.csv")
    for frame in frames:
        frame["frame"] = int(frame["frame"])
        frame["phash"] = int(frame["phash"])
        roles = defaultdict(set)
        if frame["kind"] == "miniclip":
            info = items[frame["filename"]]
            for f, rr in membership.get(frame["filename"], {}).get("native_full", {}).items():
                roles[f].update(rr)
        else:
            info = {**parse_original(frame["filename"]), "parent_original": frame["filename"]}
            for child, ci in children[frame["filename"]]:
                if ci["local_start"] <= frame["frame"] <= ci["local_end"]:
                    for f, rr in membership.get(child, {}).get("native_full", {}).items():
                        roles[f].update(rr)
        frame.update(parent_sequence=info["parent_sequence"], parent_original=info["parent_original"], roles=dict(roles),
                     train_mask=sum(1 << (f-1) for f, rr in roles.items() if "train" in rr), test_mask=sum(1 << (f-1) for f, rr in roles.items() if "test" in rr))
    exact_groups = defaultdict(list)
    for i, frame in enumerate(frames):
        exact_groups[(frame["kind"], frame["rgb_sha256"])].append(i)
    exact = []
    total_exact_pairs = 0
    for indices in exact_groups.values():
        for i, j in combinations(indices, 2):
            total_exact_pairs += 1
            for fold in fold_crossings(frames[i]["roles"], frames[j]["roles"]):
                row = pair_record(frames[i], frames[j], fold, 0)
                row["status"] = "CONFIRMED sampled RGB equality (input-equivalence unproven)"
                exact.append(row)
    write_csv("exact_duplicate_frames.csv", exact, PAIR_FIELDS)
    best, compared, qualified, qualified_fold_pairs = {}, 0, 0, 0
    for kind in ("original", "miniclip"):
        index = [defaultdict(list) for _ in range(7)]
        relevant = [(i, f) for i, f in enumerate(frames) if f["kind"] == kind]
        for n, (i, a) in enumerate(relevant):
            blocks = hash_blocks(a["phash"])
            candidates = set()
            if a["train_mask"] or a["test_mask"]:
                for k, block in enumerate(blocks):
                    candidates.update(index[k].get(block, []))
            for j in candidates:
                b = frames[j]
                cross = (a["train_mask"] & b["test_mask"]) | (a["test_mask"] & b["train_mask"])
                if not cross:
                    continue
                compared += 1
                distance = (a["phash"] ^ b["phash"]).bit_count()
                if distance > RADIUS:
                    continue
                qualified += 1
                for fold in range(1, 6):
                    if not cross & (1 << (fold-1)):
                        continue
                    qualified_fold_pairs += 1
                    candidate = (distance, j, i)
                    for endpoint in (i, j):
                        key = (endpoint, fold)
                        top = best.setdefault(key, [])
                        if len(top) < NEIGHBOURS_PER_FRAME_FOLD or candidate < top[-1]:
                            top.append(candidate)
                            top.sort()
                            del top[NEIGHBOURS_PER_FRAME_FOLD:]
            for k, block in enumerate(blocks):
                index[k][block].append(i)
            if (n+1) % 2000 == 0:
                print(f"pHash {kind}: {n+1}/{len(relevant)} frames; qualifying pairs={qualified}", flush=True)
    selected = sorted({(fold, d, i, j) for (_, fold), top in best.items() for d, i, j in top})
    near = [pair_record(frames[i], frames[j], fold, d) for fold, d, i, j in selected]
    write_csv("near_duplicate_frame_candidates.csv", near, PAIR_FIELDS)
    summary["duplicates"] = {**dup_counts, "sampled_frames": len(frames), "sampled_original_frames": sum(f["kind"]=="original" for f in frames),
                             "sampled_miniclip_frames": sum(f["kind"]=="miniclip" for f in frames), "all_exact_sample_pairs": total_exact_pairs,
                             "exact_cross_boundary_pair_fold_records": len(exact), "exact_cross_boundary_unique_pairs": len({(r['source_a'], r['frame_a'], r['source_b'], r['frame_b']) for r in exact}),
                             "phash_radius": RADIUS, "phash_index_comparisons_opposite_role": compared, "phash_qualifying_unique_pairs": qualified,
                             "phash_qualifying_pair_fold_records": qualified_fold_pairs, "phash_retained_pair_fold_records": len(near),
                             "retention_policy": f"nearest {NEIGHBOURS_PER_FRAME_FOLD} qualifying neighbours per sampled frame per native-full fold, union of both endpoints; all qualified pairs counted; tie by stable input order",
                             "comparison_policy": "kind-separated; original frame role induced ONLY by covering miniclip interval; within-fold opposite roles; seven-block radius-complete pHash index"}
    write_json("audit_summary.json", summary)


def image_tile(relative, caption, size=(280, 220), corners=False):
    im = Image.open(OUTPUT / relative).convert("RGB")
    if corners:
        w, h = im.size
        cropw, croph = max(1, w//4), max(1, h//4)
        crops = [im.crop(box) for box in ((0,0,cropw,croph), (w-cropw,0,w,croph), (0,h-croph,cropw,h), (w-cropw,h-croph,w,h))]
        im = Image.new("RGB", (cropw*2, croph*2), "white")
        for i, crop in enumerate(crops):
            im.paste(crop, ((i%2)*cropw, (i//2)*croph))
    tile = Image.new("RGB", size, "#e5e5e5")
    fitted = ImageOps.contain(im, (size[0], size[1]-65))
    tile.paste(fitted, ((size[0]-fitted.width)//2, 0))
    draw = ImageDraw.Draw(tile)
    draw.multiline_text((4, size[1]-63), "\n".join(textwrap.wrap(caption, max(20, size[0]//6))[:5]), fill="black", spacing=1)
    return tile


def contact_sheet(tiles, relative, columns=4):
    if not tiles:
        tiles = [Image.new("RGB", (280, 220), "white")]
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w*columns, h*math.ceil(len(tiles)/columns)), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%columns)*w, (i//columns)*h))
    sheet.save(safe_output(OUTPUT / relative), quality=91)


def make_visuals(items, membership, overlaps, oobs, duplicates):
    frames = read_csv(OUTPUT / "sampled_frame_hashes.csv")
    minis = {r["filename"]: r for r in frames if r["kind"] == "miniclip"}
    originals = defaultdict(list)
    for r in frames:
        if r["kind"] == "original":
            originals[parse_original(r["filename"])["parent_sequence"]].append(r)
    rng = random.Random(SEED)
    parents = sorted(originals)
    rng.shuffle(parents)
    chosen = [rng.choice(originals[p]) for p in parents[:20]]
    contact_sheet([image_tile(r["review_image"], f"AUDIT ORIGINAL {r['filename']} f{r['frame']}") for r in chosen], "visual_review/original_contact_sheet.jpg")
    contact_sheet([image_tile(r["review_image"], f"AUDIT TL/TR/BL/BR corners {r['filename']} f{r['frame']}", corners=True) for r in chosen], "visual_review/corners_contact_sheet.jpg")
    selection = []
    for role in ("train", "test"):
        tiles = []
        for fold in range(1, 6):
            for label in sorted(NATIVE_EXPECTED):
                names = sorted(n for n in minis if items[n]["label"] == label and role in membership.get(n, {}).get("native_full", {}).get(fold, set()))
                if not names:
                    continue
                name = rng.choice(names)
                r = minis[name]
                selection.append({"sheet": f"fold_{role}_contact_sheet.jpg", "fold": fold, "split": role, "label": label, "source": r["source"], "frame": r["frame"], "review_image": r["review_image"]})
                tiles.append(image_tile(r["review_image"], f"AUDIT F{fold} {role} {label} {name} f{r['frame']}"))
        contact_sheet(tiles, f"visual_review/fold_{role}_contact_sheet.jpg", columns=7)
    write_csv("visual_contact_sample_index.csv", selection + [{"sheet": "original_contact_sheet.jpg;corners_contact_sheet.jpg", "fold": "", "split": "", "label": "", "source": r["source"], "frame": r["frame"], "review_image": r["review_image"]} for r in chosen], ["sheet", "fold", "split", "label", "source", "frame", "review_image"])
    candidates = read_csv(OUTPUT / "near_duplicate_frame_candidates.csv")
    candidates.sort(key=lambda r: (int(r["phash_distance"]), r["same_parent_sequence"] == "True", r["source_a"], r["source_b"], r["fold"]))
    pairs, seen, counts = [], set(), Counter()
    # Keep strongest, but spread across kind/parent pairing and avoid showing
    # the exact same pixel pair again just because it crosses several folds.
    for r in candidates:
        key = (r["source_a"], r["frame_a"], r["source_b"], r["frame_b"])
        group = (r["kind"], r["parent_a"], r["parent_b"])
        if key in seen or counts[group] >= 2:
            continue
        seen.add(key)
        counts[group] += 1
        relative = f"visual_review/near_duplicates/pair_{len(pairs)+1:03d}.jpg"
        tiles = [image_tile(r[f"review_image_{side}"], f"AUDIT fold {r['fold']} {r[f'split_{side}']} pHash distance {r['phash_distance']} {r[f'source_{side}']} parent {r[f'parent_{side}']} frame {r[f'frame_{side}']}", (560, 410)) for side in ("a", "b")]
        contact_sheet(tiles, relative, columns=2)
        pairs.append({"pair_image": relative, **r})
        if len(pairs) == 32:
            break
    write_csv("visual_review_pair_index.csv", pairs, ["pair_image"]+PAIR_FIELDS)
    for start in range(0, len(pairs), 8):
        contact_sheet([Image.open(OUTPUT / r["pair_image"]).copy() for r in pairs[start:start+8]], f"visual_review/near_duplicate_overview_{start//8+1:02d}.jpg", columns=2)
    shortlist = []
    def review(kind, severity, fold, a, fa, b, fb, evidence, why):
        shortlist.append(dict(issue_type=kind, severity=severity, fold=fold, source_a=a, frame_a=fa, source_b=b, frame_b=fb, evidence=evidence, why_flagged=why, manual_decision="", manual_notes=""))
    for r in overlaps:
        if r["protocol"] == "native_full" and r["group_level"] == "parent_sequence" and not any(x['issue_type']=='parent_sequence_dependence' and x['fold']==r['fold'] for x in shortlist):
            review("parent_sequence_dependence", "HIGH", r["fold"], json.loads(r["train_clips"])[0], "", json.loads(r["test_clips"])[0], "", r["parent_sequence"], "same recording-sequence prefix in train/test; structural dependence, not exact-file proof")
    for r in pairs:
        review("near_duplicate_candidate", "MEDIUM", r["fold"], r["source_a"], r["frame_a"], r["source_b"], r["frame_b"], r["pair_image"]+f"; distance={r['phash_distance']}", "perceptual similarity needs review; not established leakage")
    seen_oob = set()
    for r in sorted((r for r in oobs if r['json_role']=='primary'), key=lambda r: (-float(r["outside_fraction"]), -max(float(r[k]) for k in ("outside_left", "outside_top", "outside_right", "outside_bottom")))):
        if r["source_video"] in seen_oob:
            continue
        seen_oob.add(r["source_video"])
        review("out_of_bounds_box", "HIGH" if float(r["outside_fraction"]) > .5 else "MEDIUM", r["fold_membership"], r["source_video"], r["frame"], "", "", f"{r['source_file']}; raw XYXY={[r[k] for k in ('x1','y1','x2','y2')]}; outside_fraction={r['outside_fraction']}", "raw-coordinate geometry; no clipping performed")
        if len(seen_oob) == 10:
            break
    for r in duplicates:
        review("exact_duplicate_label_row", "LOW", "", r["filename"], "", "", "", f"labels.csv lines {r['first_line']} and {r['duplicate_line']}", "identical record, not a conflicting label")
    notes_path = OUTPUT / "visual_review_notes.json"
    if notes_path.exists():
        for r in json.loads(notes_path.read_text(encoding="utf-8")).get("manual_quality_candidates", []):
            review("visual_quality_candidate", "MEDIUM", r["fold"], r["source"], r["frame"], "", "", r["finding"], "CANDIDATE from visual review; no automatic deinterlacing or source change")
    write_csv("MANUAL_REVIEW_SHORTLIST.csv", shortlist, ["issue_type", "severity", "fold", "source_a", "frame_a", "source_b", "frame_b", "evidence", "why_flagged", "manual_decision", "manual_notes"])


def markdown_table(rows, fields):
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "| " + " | ".join(fields) + " |\n|" + "|".join("---" for _ in fields) + "|\n" + "\n".join("| " + " | ".join(cell(r.get(f, "")) for f in fields) + " |" for r in rows)


def write_report():
    s = json.loads((OUTPUT / "audit_summary.json").read_text(encoding="utf-8"))
    integrity = json.loads((OUTPUT / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    notes_path = OUTPUT / "visual_review_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {"summary": "Visual review pending; contact sheets generated, not yet interpreted.", "status": "PENDING"}
    b = s["bbox"]["primary"]
    d = s["duplicates"]
    oob = [r for r in read_csv(OUTPUT / "out_of_bounds_boxes.csv") if r['json_role']=='primary']
    oob_video_count = len({r['source_video'] for r in oob})
    oob_max_fraction = max((float(r['outside_fraction']) for r in oob), default=0)
    oob_median_fraction = float(np.median([float(r['outside_fraction']) for r in oob])) if oob else 0
    oob_max_edge = max((float(r[k]) for r in oob for k in ('outside_left','outside_top','outside_right','outside_bottom')), default=0)
    oob_summary = [{"label": label, "primary_oob_boxes": len(rr), "original_videos": len({r['source_video'] for r in rr}),
                    "mild_le_2px": sum(r['magnitude']=='mild_<=2px' for r in rr), "serious_gt_2px": sum(r['magnitude']=='serious_>2px' for r in rr),
                    "max_outside_fraction": max((float(r['outside_fraction']) for r in rr), default=0)}
                   for label in s['taxonomy'].values() for rr in [[r for r in oob if r['segment_label']==label]]]
    write_csv("bbox_oob_by_label.csv", oob_summary, ['label','primary_oob_boxes','original_videos','mild_le_2px','serious_gt_2px','max_outside_fraction'])
    holds = read_csv(OUTPUT / "fold_holdout_coverage.csv")
    never = [r for r in holds if r["never_held_out"] == "True"]
    all_issues = read_csv(OUTPUT / "label_integrity_issues.csv")
    bboxissues = read_csv(OUTPUT / "bbox_integrity_issues.csv")
    containers = read_csv(OUTPUT / "container_metadata.csv")
    metadata_summary = {k: dict(Counter(r[k] for r in containers)) for k in ("audio_presence", "brands", "probe_errors")}
    tag_patterns = Counter(r["tags_json"] for r in containers)
    unique_tags = sorted({k for r in containers for k in json.loads(r["tags_json"])})
    bias_rows = read_csv(OUTPUT / "technical_split_bias_assessment.csv")
    bitrate_effects = [float(r['effect']) for r in bias_rows if r['property']=='bitrate_bps' and r['protocol']=='native_full']
    exposure = [r for r in read_csv(OUTPUT / "fold_test_group_exposure.csv") if r['protocol']=='native_full' and r['group_level']=='parent_sequence']
    tech = read_csv(OUTPUT / "technical_properties_by_fold.csv")
    differences = []
    for protocol in ("native_full", "head_cls_balanced"):
        for fold in range(1, 6):
            for prop in ("width", "height", "fps", "aspect_ratio", "duration_seconds", "frame_count", "bitrate_bps"):
                rr = {r["split"]: r for r in tech if r["protocol"] == protocol and r["fold"] == str(fold) and r["property"] == prop and r["split"] in ("train", "test")}
                if len(rr) == 2:
                    differences.append({"protocol": protocol, "fold": fold, "property": prop, "train_mean": rr["train"]["mean"], "test_mean": rr["test"]["mean"],
                                        "absolute_mean_difference": abs(float(rr['train']['mean'])-float(rr['test']['mean']))})
    write_csv("technical_split_mean_differences.csv", differences, ["protocol", "fold", "property", "train_mean", "test_mean", "absolute_mean_difference"])
    current = "PASS" if integrity["status"] == "PASS" else "PENDING post-audit verification"
    finding_rows = [
        {"Issue": "Recording sequence shared within train/test", "Severity": "HIGH", "Status": "CONFIRMED" if any(s['native_full_shared_groups']['parent_sequence'].values()) else "NO EVIDENCE FOUND", "Evidence": str(s['native_full_shared_groups']['parent_sequence']), "Why it matters": "STRUCTURAL_DEPENDENCE: shared appearance/background/temporal context, not automatically exact input leakage", "Recommended next action": "Retain native benchmark; design separately labelled parent-grouped evaluation before training"},
        {"Issue": "Miniclips never CV-held-out", "Severity": "MEDIUM", "Status": "CONFIRMED" if s['never_held_out'] else "NO EVIDENCE FOUND", "Evidence": f"{s['never_held_out']} miniclips; {len(s['never_held_out_parents'])} entire represented parents never tested", "Why it matters": "Incomplete sample-level OOF coverage; auxiliary lists do not repair CV", "Recommended next action": "Decide OOF coverage policy later; no folds changed"},
        {"Issue": "Duplicate native label rows", "Severity": "LOW", "Status": "CONFIRMED" if s['duplicate_label_extra_rows'] else "NO EVIDENCE FOUND", "Evidence": f"{s['duplicate_label_extra_rows']} extra rows; {s['conflicting_label_samples']} conflicting sample IDs", "Why it matters": "Row counts are not unique segment counts; possible repeated weighting in row-based extraction", "Recommended next action": "Review listed rows; do not equate exact repeats with conflicting labels"},
        {"Issue": "Out-of-bounds raw boxes", "Severity": "MEDIUM", "Status": "CONFIRMED" if b.get('partially_outside',0)+b.get('fully_outside',0) else "NO EVIDENCE FOUND", "Evidence": f"partial={b.get('partially_outside',0)}, full={b.get('fully_outside',0)}; mild <=2px={b.get('mild_<=2px',0)}", "Why it matters": "Severity varies; slight edge overshoot is not necessarily unusable", "Recommended next action": "Inspect largest outside fractions and focal track before choosing any policy"},
        {"Issue": "Exact file duplicates", "Severity": "MEDIUM", "Status": "CONFIRMED" if d['original_pairs']+d['miniclip_pairs'] else "NO EVIDENCE FOUND", "Evidence": f"{d['original_pairs']} original pairs; {d['miniclip_pairs']} miniclip pairs", "Why it matters": "Full SHA-256 equality is independent of filenames", "Recommended next action": "Keep separate from similarity and parent overlap"},
        {"Issue": "Similar sampled frames across train/test", "Severity": "MEDIUM", "Status": "CANDIDATE" if d['phash_retained_pair_fold_records'] else "NO EVIDENCE FOUND", "Evidence": f"{d['phash_qualifying_unique_pairs']} qualified pairs; {d['phash_retained_pair_fold_records']} retained pair-fold records", "Why it matters": "pHash is not a label/duplicate/leakage verdict", "Recommended next action": "Review side-by-side images; sampled search cannot certify whole-video uniqueness"},
        {"Issue": "Native class / parent imbalance", "Severity": "HIGH", "Status": "CONFIRMED", "Evidence": "; ".join(f"{r['label']}={r['miniclips']} clips/{r['miniclip_parent_sequences']} parents" for r in s['classes']), "Why it matters": "Rare clips can be highly concentrated and temporally correlated", "Recommended next action": "Report per-class support and uncertainty; do not remove rare classes"},
        {"Issue": "Source integrity", "Severity": "INFORMATIONAL", "Status": "CONFIRMED" if current == "PASS" else "CANDIDATE", "Evidence": current, "Why it matters": "All protected files compared by content, size, mtime and membership", "Recommended next action": "Preserve sources; review audit artifacts only"},
        {"Issue": "Burned-in text/overlays", "Severity": "INFORMATIONAL", "Status": notes.get('status','PENDING'), "Evidence": notes['summary'], "Why it matters": "Sampled review cannot establish dataset-wide absence", "Recommended next action": "Broaden review if new evidence appears"},
    ]
    fold_rows = [{"Fold": f, "Shared recording prefixes": s['native_full_shared_groups']['parent_sequence'][str(f)], "Shared original segments": s['native_full_shared_groups']['parent_original'][str(f)], "Shared subject tokens": s['native_full_shared_groups']['subject_token'][str(f)]} for f in range(1, 6)]
    taxonomy = [{"ID": k, "Native label": v} for k, v in s["taxonomy"].items()]
    bbox_rows = [{"Measure": key, "Primary only": b.get(key, 0), "Auxiliary checkpoint": s['bbox']['auxiliary_checkpoint'].get(key,0)} for key in ("json_files", "frame_records", "boxes", "valid_strict", "partially_outside", "fully_outside", "mild_<=2px", "serious_>2px", "outside_majority", "zero_area", "negative_extent", "tiny_box", "huge_box", "nonfinite_record", "duplicate_box_same_frame", "duplicate_track_id_same_frame", "track_0_boxes", "other_track_boxes", "malformed_json", "frame_index_mismatch", "frame_coverage_mismatch_files")]
    structure = f"""# Original videos versus miniclips: ChimpBehave only

## Evidence and units

Inspected `data/chimpbehave/official_metadata/tools/chimpbehave_extract_miniclips.py`, native `labels.csv`, bbox JSONs, filenames, and freshly decoded media. No extractor was executed. Original labelled segments: {s['originals']}; miniclips: {s['miniclips']}; inferred recording-sequence prefixes: {s['source_parent_sequences']}. These original files are already labelled source segments, not the full long recordings denoted by their prefixes.

`Benga1_1189_1371.mp4` encodes parent `Benga1`, inclusive recording-relative source frames 1189..1371, observed 183 frames. `Benga1_1189_1371_sitting_clip_0_19.mp4` encodes local frames 0..19: 20 frames, mapping to recording-relative 1189..1208. Endpoints are **inclusive**, not half-open. A recording-relative second is not asserted without a full recording timebase; reported source times use segment-local frame/FPS.

## Actual transformation

The extraction code reads `labels.csv` (one segment-level action), loops nonoverlapping windows of 20 original-local frames at stride 20, unions track-0 XYXY pixel boxes across the window, forms a square crop of side at least 224, bounds the crop to the image, resizes when required to 224x224, and re-encodes with OpenCV `mp4v` at source FPS. It skips already-existing miniclips. That skip explains why duplicate label rows do not necessarily produce extra physical files; it does not make the duplicate rows correct.

Miniclips are therefore **not literal unchanged trimmed video files**. They share source intervals but have a different crop/resize/encoding domain. Fresh measured original geometries: {json.dumps(s['original_geometry'])}; miniclip geometries: {json.dumps(s['miniclip_geometry'])}; measured parent/child FPS mismatches: {s['fps_mismatches_parent_child']}. Consistency with the extractor is not proof of pixel-for-pixel reproduction or historical extraction parameters.

Expected complete windows from current source frame counts and unique native segment labels: {s['expected_miniclips']}; missing expected filenames: {s['missing_expected_miniclips']}. Source segments shorter than 20 frames: {s['provenance_coverage'].get('originals_shorter_than_20_frames',0)}. Trailing frames not covered by a complete window: {s['provenance_coverage'].get('discarded_tail_frames_by_design',0)}. These are transform exclusions, not automatically missing downloads.

## Annotation and provenance scope

Bbox `frame_id` and list indices refer to **original-segment-local frames**, not absolute long-recording coordinates or resized miniclip coordinates. Native records contain `[track_id,x1,y1,x2,y2,confidence]`, nested under `track_bboxes`; XYXY are float original-image pixels. Track IDs are local; reuse across frames is expected. The extractor targets track ID 0. Segment action labels must not be assigned to every other tracked ape.

The native action is inherited as a single label for the entire derived 20-frame miniclip; this does not establish frame-perfect onset/offset annotations. No biology, exact identity, date, or independent-event claim follows solely from a filename prefix.

## Implications

Use the recording-sequence prefix as the highest locally defensible grouping, and retain original-segment IDs as a second level. Exact raw original-frame equality is not proof that cropped model inputs are identical. For original sampled-frame fold comparisons, this audit uses only the miniclip interval covering that precise frame; discarded tail frames have no invented CV role. Miniclip samples use their own native fold memberships. Future split decisions must separate native benchmark reporting from unseen-recording evaluation.
"""
    safe_output(OUTPUT / "ORIGINAL_VS_MINICLIP_STRUCTURE.md").write_text(structure, encoding="utf-8")
    report = f"""# ChimpBehave individual data audit

Scope: **ChimpBehave only**. Generated {datetime.now(timezone.utc).isoformat()}. Seed **{SEED}**. No cleaning, correction, deduplication, fold changes, model training, embeddings, downloads or Cleanlab. Existing sources read-only. CSV counts always identify their unit (rows, unique segments, miniclips, boxes, pairs or pair-fold records).

## 1. Executive Summary

{markdown_table(finding_rows, ['Issue','Severity','Status','Evidence','Why it matters','Recommended next action'])}

## 2. Dataset Inventory

Source root: `{SOURCE}`. Actual media directories: `original/` and `miniclips/`; native labels: `labels.csv`; primary boxes: top-level `bboxes/*_bboxes.json`; auxiliary copy: `bboxes/.ipynb_checkpoints/`; definitions: `official_metadata/cross_validation_annotations/chimpbehave/CB_*.txt`. Local extraction code and README were used to interpret native semantics, not as a substitute for checks. `downloads/` contains supplied archives and acquisition sidecars; root download/extraction/verification files are inventoried and protected, not treated as current validation results. No harmonised table or another dataset was used.

Bundled **non-ChimpBehave fold subdirectories** and an unrelated historical protection snapshot were excluded before traversal; no contents from those directories were read or analysed. The integrity scope includes all {len(integrity['before'])} discovered ChimpBehave files, including archives and acquisition metadata. `dataset_inventory.csv` lists every protected file. This is intentionally not a claim about excluded unrelated metadata.

- Original videos: **{s['originals']}**; miniclips: **{s['miniclips']}**.
- Label data rows: **{s['label_rows']}**; distinct labelled original sample paths: **{s['unique_label_samples']}**.
- Bbox JSON: **{b.get('json_files',0)} primary + {s['bbox']['auxiliary_checkpoint'].get('json_files',0)} auxiliary checkpoint**; the auxiliary is audited separately, not counted as additional independent examples.
- Native CV: **5 folds**, each with train/test; **5 additional head-class-balanced variants**, not five extra independent folds. Two `CB_OOD_*` lists are auxiliary definitions; no native validation file exists.
- Full sequential video decoding, not only first-frame opening: **{s['decode_failures']} failures** out of {s['originals']+s['miniclips']} files.
- Protected zero-byte files: **{s['zero_byte_files']}**; unexpected media/bbox extensions: **{s['unexpected_extensions']}**; duplicate basenames: `{json.dumps(s['duplicate_basenames'])}`.
- Fresh reference/label/provenance issues: `{json.dumps(s['label_issue_types'])}`. Exact extra label rows are documented, not deleted.

`original_video_metadata.csv` includes parent/subject token, full-decoded frame count, FPS, duration, geometry, codec, whole-file estimated bitrate, size and audio presence. Bitrate includes container/audio overhead and is not an isolated stream bitrate. `miniclip_inventory.csv` and `miniclip_parent_mapping.csv` record source intervals, labels and all protocol memberships.

## 3. Native Label Integrity

{markdown_table(taxonomy, ['ID','Native label'])}

Seven native **single-label** classes verified directly from current labels and fold definitions. Zero is a valid class (`sitting`). No mapping to a common taxonomy was performed. Raw row counts differ from unique segments because **{s['duplicate_label_extra_rows']} extra exact label rows** were independently found. Conflicting label sample IDs: **{s['conflicting_label_samples']}**. See `duplicate_label_rows.csv` for source CSV line numbers, `label_integrity_issues.csv` for unknown/missing/malformed labels, missing references, fold-label disagreements and provenance failures. Same-path repeats and conflicting assignments are explicitly separate checks.

## 4. Bounding-Box Integrity

All supplied primary and checkpoint JSONs parsed independently. Geometry uses raw XYXY floats against the corresponding original video's measured dimensions; no source boxes were clipped or changed. `bbox_integrity_issues.csv` records missing/nonnumeric/nonfinite coordinates, negative or zero extent, duplicate frame/track/box records and frame coverage/index problems. IDs repeated across different frames are normal track continuity, not duplicate-ID errors.

{markdown_table(bbox_rows, ['Measure','Primary only','Auxiliary checkpoint'])}

Strict valid means finite six-field record, positive extents, in bounds, not tiny/huge and no same-frame duplicate. Categories can overlap and do not sum to total boxes. Tiny heuristic: width or height <4 pixels, or area <16 px². Huge heuristic: raw area >90% of original image; these are review cues, not usability verdicts. Mild OOB is maximum edge overshoot <=2 pixels; serious means >2 pixels, **not automatically unusable**. `out_of_bounds_boxes.csv` reports all edges, visible/outside area fraction, partial/full status, focal-label scope and frame-local native fold roles. Fully outside means positive-area box with zero visible intersection. Track 0 is the focal extraction target; other tracks do not inherit its segment behaviour. Primary malformed JSON count: {b.get('malformed_json',0)}; primary recorded issues: {sum(not '.ipynb_checkpoints' in r['source_file'] for r in bboxissues)} issue rows (not unique boxes).

Primary OOB affects {oob_video_count} original segments and {100*len(oob)/b['boxes']:.3f}% of supplied primary boxes. Median outside fraction among OOB boxes: {100*oob_median_fraction:.2f}%; maximum: {100*oob_max_fraction:.2f}%; largest edge overshoot: {oob_max_edge:.2f}px. None has a majority of its area outside. See `bbox_oob_by_label.csv` for class-level concentrations. Counts across adjacent frames are correlated, not independent defects.

## 5. Original/Miniclip Provenance

**{s['resolved_miniclips']} miniclips resolved** to an original segment, native label, inclusive interval and fold membership. Expected complete 20-frame windows: {s['expected_miniclips']}; missing expected filenames: {s['missing_expected_miniclips']}. All mappings are deterministic from actual native names and cross-checked against media/labels/folds, not a many-parent guess.

Highest local recording grouping is a filename prefix such as `Benga1`; an original action segment is e.g. `Benga1_1189_1371.mp4`. Apparent subject `Benga` is a **filename-derived subject identifier**, not verified biological identity. Original-segment source endpoints and miniclip endpoints are inclusive. See `ORIGINAL_VS_MINICLIP_STRUCTURE.md` for crop/re-encode evidence, annotation coordinate domain and tail-frame handling.

## 6. Fold Leakage / Parent-Sequence Dependence

**HIGH / CONFIRMED — STRUCTURAL_DEPENDENCE**, where shown below. Five folds analysed independently; normal rotation of a sample between different folds is NOT called leakage. Shared prefixes/original segments create opportunity for appearance, background and temporal shortcuts but are not proof of exact duplicate input leakage.

{markdown_table(fold_rows, ['Fold','Shared recording prefixes','Shared original segments','Shared subject tokens'])}

`fold_parent_sequence_overlap.csv` includes actual train/test clip lists and labels at recording-prefix, original-segment and subject-token levels, separately for full and head-balanced protocols. `fold_group_inventory.csv` also lists all nonshared groups; `fold_test_group_exposure.csv` quantifies the fraction of test clips whose group occurs in training. Source parent prefixes: {s['source_parent_sequences']}; represented by miniclips: {s['miniclip_parent_sequences']}; apparent subject tokens among miniclips: {s['subject_tokens']}. There is no native validation definition, so train/validation or validation/test leakage cannot be evaluated as if one existed.

{markdown_table(exposure, ['fold','train_groups','test_groups','test_clips_with_group_in_training','test_clip_count','fraction_test_clips_group_seen_in_training'])}

{markdown_table(s['fold_summary'], ['protocol','fold','train_count','test_count','validation_count'])}

Head-balanced variants deliberately cover classes 0,1,2 only. Missing rare-class support there is intentional protocol design, not an accidental seven-class label failure. Parent overlap has been checked on those actual subsets as well. No native split was changed.

## 7. Hold-Out Coverage

Native-full **never held out: {s['never_held_out']} miniclips**, of which **{s['always_training']} are always training**. Missing a full-fold assignment: {s['missing_fold_memberships']}. Entire represented recording prefixes never tested: {len(s['never_held_out_parents'])} (`{';'.join(s['never_held_out_parents'])}`). Short originals without complete miniclips are not silently treated as CV samples. `fold_holdout_coverage.csv` contains train/test fold lists, counts, missing folds, unexpected test counts and auxiliary membership per physical miniclip.

Never-held-out native labels: `{json.dumps(dict(Counter(r['label'] for r in never)))}`. These checks are set-based; they do not infer coverage from nominal fold sizes. Auxiliary counts: `{json.dumps(s['auxiliary_list_counts'])}`. Those lists are not additional independent CV-held-out predictions and do not repair per-sample OOF coverage.

## 8. Exact Duplicates

Full-file SHA-256, reused from this run's pre-audit snapshot: original groups={d['original_groups']}, extra files={d['original_extra_files']}, pairs={d['original_pairs']}; miniclip groups={d['miniclip_groups']}, extra files={d['miniclip_extra_files']}, pairs={d['miniclip_pairs']}. Empty findings still have headered CSVs. Cross-boundary filenames/folds are provided in both exact-file tables.

Exact decoded **full-resolution RGB + shape** hashes were computed **before** lossy thumbnail JPEG export, for {d['sampled_original_frames']} original frames (up to 10 deterministic uniform positions per original) and {d['sampled_miniclip_frames']} middle miniclip frames. Original and resized crop domains are compared separately. Exact equal sampled pairs overall: {d['all_exact_sample_pairs']}; within-fold opposite-role equal pairs: **{d['exact_cross_boundary_unique_pairs']} unique pairs / {d['exact_cross_boundary_pair_fold_records']} pair-fold records**. See `exact_duplicate_frames.csv`.

An original frame's role is induced only by its covering child's actual interval, not the union of every child of that original. Uncovered trailing frames receive no fictional CV role. Identical original pixels do not establish identical cropped network inputs. Sampling cannot establish whole-video/frame uniqueness.

## 9. Near-Duplicate Candidates

**MEDIUM / CANDIDATE**. 32x32 grayscale DCT pHash, low 8x8 coefficients, DC bit suppressed, radius **Hamming <={RADIUS}**. Compared only opposite roles in the same native-full fold and within the same domain (original vs original, miniclip vs miniclip). Seven disjoint hash blocks guarantee index coverage at this radius; true distances are checked afterward. Opposite-role indexed comparisons: {d['phash_index_comparisons_opposite_role']}; radius-qualified **unique pairs={d['phash_qualifying_unique_pairs']}**, qualified **pair-fold records={d['phash_qualifying_pair_fold_records']}**.

Candidate CSV is deliberately bounded: {d['retention_policy']}. **Retained {d['phash_retained_pair_fold_records']} pair-fold records are not the exhaustive qualified-pair count.** Exact-equality flag is independent of pHash. No similarity candidate is automatically called confirmed duplicate leakage or a label error. Strongest diverse pairs are in `visual_review_pair_index.csv` and `visual_review/near_duplicates/`; repeated presentation of the same pixel pair for different folds is avoided. No embeddings/models downloaded.

## 10. Visual Leakage / Shortcut Cues

{notes['summary']}

{notes.get('detail','Contact sheets await explicit visual inspection.')}

20 original samples span distinct recording prefixes where available; train and test sheets each select one middle miniclip frame per class per fold (35 tiles each). Seed {SEED}. Corners are TL/TR/BL/BR from review thumbnails; original review images are resized to at most 640px width, so small text may be missed. Pair sheets show actual source, parent, frame, fold, role and distance. `visual_contact_sample_index.csv` makes the sample reproducible. Grey/white margins and all captions marked AUDIT are audit presentation, not source burned-in content. Crop borders/padding and shared backgrounds must not be conflated with text leakage. No OCR was required. No dataset-wide watermark-absence claim is made.

## 11. Technical / Metadata Bias

`technical_properties_by_fold.csv` reports actual **model-facing miniclips**, not original resolution assigned to every crop: sample counts, distinct values, range, median, mean and frequent values for resolution, FPS, aspect, duration, codec, whole-file bitrate and frames, separately by native-full/head-balanced fold. `technical_split_mean_differences.csv` records train/test numeric differences; absence of a gross geometry signature is not proof against subtler background/domain cues. Original geometries: `{json.dumps(s['original_geometry'])}`; miniclip geometries: `{json.dumps(s['miniclip_geometry'])}`. Parent/child FPS differences: {s['fps_mismatches_parent_child']}.

All model-facing miniclips have observed 224x224 geometry, 25 FPS, 20 frames / 0.8 seconds and OpenCV codec identifier FMP4. **INFORMATIONAL / NO EVIDENCE FOUND** for a split signature from those constant properties. Native-full bitrate standardized mean differences range **{min(bitrate_effects):.3f}..{max(bitrate_effects):.3f}**; none reaches the exploratory moderate threshold 0.5 SD (strong threshold 0.8). `technical_split_bias_assessment.csv` uses pooled population SD for mean differences and total variation for categorical codec; these are descriptive heuristics, not significance tests or proof of no domain shift. Quality/combing and background dependence remain separate visual candidates. No technical feature has been established as directly fed to a model.

All containers inspected using a lightweight native ISO BMFF atom reader because ffprobe was unavailable. It skips media payload, reads brands/handlers/movie creation fields and accessible udta/meta/ilst tags. Audio/brands/parser errors: `{json.dumps(metadata_summary)}`. Observed tag keys: `{json.dumps(unique_tags)}`. Limited parser coverage means no certification that camera/GPS/custom metadata is absent. `container_metadata.csv` provides tags per file; values are container data, **not burned-in pixels**.

Observed accessible tag-value patterns: `{json.dumps(dict(tag_patterns))}`. The zero movie-creation value is unspecified, not a claimed recording date. The Lavf encoder tag identifies software metadata, not a verified camera or biological identity.

Metadata existing does not mean a neural network sees it. The local extraction script reads frames, FPS and bounding boxes and writes cropped video; it does not demonstrate a full downstream training loader. No unrelated training pipeline was inspected. Filename metadata are audit grouping cues, not established model features. Technical property shifts would be **technical split bias/domain shift**, not automatic direct leakage. Review bitrate/content and subject/background dependence before stronger claims.

## 12. Class Distribution

{markdown_table(s['classes'], ['class_id','label','raw_label_rows','original_videos','original_parent_sequences','miniclips','miniclip_parent_sequences','subject_tokens','largest_parent','largest_parent_share','largest_subject_token','largest_subject_share'])}

Raw label rows, unique original segments and derived miniclips are different units. Native-fold support and absent classes are explicit in `class_distribution_by_fold.csv` (validation rows are zero because no such definition exists; head-only tail exclusions marked intentional). Parent/subject-token concentration is in `class_distribution_by_parent.csv`. Single-label clip multiplication does not provide independent examples. High class imbalance plus very few parents for rare actions limits generalisation and trustworthy grouped validation; report both class support and recording support rather than aggregate accuracy alone.

## 13. Temporal Dependence

Recording-relative inclusive miniclip pair relationships: `{json.dumps(s['intervals'])}`. Overlap/adjacent counts cover all within-parent pairs; `miniclip_interval_relationships.csv` retains **all overlap and adjacent pairs**, plus only the nearest separate neighbour for each left endpoint. Total separate pairs are counted analytically and not all exported. Opposite-role adjacency/overlap is counted per unique pair having at least one native-full crossing, not summed over folds. Cross-fold numbers in CSV identify exactly which within-fold boundaries are involved.

The 11 observed overlap pairs are one-frame overlaps at differently labelled original-segment boundaries under the native inclusive filename convention. Five of these pairs cross train/test in at least one fold. This is confirmed interval arithmetic but only a **MEDIUM / CANDIDATE** annotation-boundary inconsistency: whole-miniclip labels and independently encoded boundary frames do not establish a wrong action target without reviewing the transition. No labels were changed.

`temporal_parent_summary.csv` gives clips per prefix, source segments, label sets and connected same-label interval clusters: {s['temporal_clusters']} such clusters. Those clusters are descriptive source-interval runs, **not independently verified behavioural events**. Adjacent windows, source overlap and many samples from one action segment mean many clips do not equal many independent actions. No effective-sample-size estimate is invented.

## 14. Cleanlab Readiness

Not run. A later seven-class single-label workflow requires stable unique miniclip IDs, explicitly reviewed target policy (not automatic source rewriting), fixed native order 0..6 above, and an N x 7 probability matrix from genuinely out-of-sample predictions. Prefer **recording-parent-grouped OOF** predictions and document native-fold results separately; do not call predictions on a training sample OOS. Native never-held-out examples require an explicit later coverage decision; rare-parent support can make group splits infeasible and needs transparent reporting. Exact label duplicates affect row weighting, not class names.

Later Cleanlab can flag suspicious labels, outliers and difficult examples; embedding-assisted duplicate-like review is a separate deferred extension. It cannot itself resolve source-parent dependence, fold design, box geometry, biological identity or absence of watermarks. No in-sample confidence should be presented as an independent label audit.

## 15. Prioritised Recommendations

1. **HIGH:** Review `fold_parent_sequence_overlap.csv` and decide what question evaluation answers: native benchmark vs unseen-recording generalisation. Keep those protocols distinct; no split redesign has been performed.
2. **HIGH:** Review rare-action source support and the severe/focal bbox cases before any training. Do not remove rare labels or declare all edge-OOB boxes unusable.
3. **MEDIUM:** Resolve a documented policy for never-held-out samples before later OOF/Cleanlab work; auxiliary membership is not independent hold-out evidence.
4. **MEDIUM:** Inspect candidate pair images and the manual shortlist; validate input-domain equivalence before asserting duplicate leakage. Expand sampled visual coverage if a cue is suspected.
5. **LOW:** Review exact duplicate label rows separately from conflicts; only then propose any downstream row-weighting or derivative-table policy.
6. Preserve all originals and native definitions. Any future cleaning/grouped split should be a separately authorised derivative, with tests and lineage. **This audit made no such changes.**

### Reproduction, safety and limitations

Code: `scripts/audit_chimpbehave_individual.py`; tests: `tests/test_audit_chimpbehave_individual.py`. Run in a fresh audit destination (the snapshot stage refuses an existing nonempty result folder): `python scripts/audit_chimpbehave_individual.py --phase all`. Independent phases are snapshot, media, analysis; finalize requires explicit saved visual-review notes. Stdlib + NumPy/OpenCV/Pillow only; fixed seed; native label/fold ordering retained. Full source hash/size/mtime/membership comparison: **{current}**. Source files {len(integrity['before'])}; changed files recorded in `SOURCE_INTEGRITY.json`. Integrity scope includes every native media/annotation/fold file, both archives and ChimpBehave acquisition sidecars, excluding only explicitly unrelated bundled metadata.

Full file hashes and sequential decoding are exhaustive for discovered native media. Frame similarity/visual inspection are sampled. Highest recording identity and subject tokens are filename-derived; biological identity and a complete real-world session timebase are not verified. Original/miniclip pixel domains differ. Container/custom-tag coverage is limited. No other dataset was analysed, compared, imported or combined.
"""
    safe_output(OUTPUT / "CHIMPBEHAVE_AUDIT_REPORT.md").write_text(report, encoding="utf-8")


def finalize():
    csv.field_size_limit(100000000)
    notes = OUTPUT / "visual_review_notes.json"
    if not notes.exists() or json.loads(notes.read_text(encoding="utf-8")).get("status") == "PENDING":
        raise ValueError("Visual interpretation must be explicitly recorded before finalisation")
    required = ["dataset_inventory", "original_video_metadata", "miniclip_inventory", "miniclip_parent_mapping", "miniclip_interval_relationships", "label_integrity_issues", "duplicate_label_rows", "bbox_integrity_issues", "out_of_bounds_boxes", "fold_parent_sequence_overlap", "fold_holdout_coverage", "exact_duplicate_original_videos", "exact_duplicate_miniclips", "exact_duplicate_frames", "near_duplicate_frame_candidates", "technical_properties_by_fold", "container_metadata", "class_distribution", "class_distribution_by_fold", "class_distribution_by_parent", "MANUAL_REVIEW_SHORTLIST", "visual_review_pair_index"]
    for name in required:
        path = OUTPUT / (name+".csv")
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"Missing CSV headers: {path}")
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"Malformed generated CSV: {path}")
    images = list((OUTPUT / "visual_review").rglob("*.jpg"))
    for path in images:
        with Image.open(path) as im:
            im.verify()
    count = verify_sources()
    write_report()
    s = json.loads((OUTPUT / "audit_summary.json").read_text(encoding="utf-8"))
    bbox = s["bbox"]["primary"]
    dup = s["duplicates"]
    print("ChimpBehave individual audit complete.\n")
    for label, value in [("Original videos audited", s['originals']), ("Miniclips audited", s['miniclips']), ("BBox JSON files audited", sum(v['json_files'] for v in s['bbox'].values())), ("Official folds audited", 5), ("Native classes", len(s['taxonomy'])), ("Duplicate label extra rows", s['duplicate_label_extra_rows']), ("Conflicting label samples", s['conflicting_label_samples']), ("Out-of-bounds primary boxes", bbox.get('partially_outside',0)+bbox.get('fully_outside',0)), ("Fully outside primary boxes", bbox.get('fully_outside',0))]:
        print(f"{label}: {value}")
    print("\nParent sequences shared across train/test:")
    for fold, n in s['native_full_shared_groups']['parent_sequence'].items():
        print(f"Fold {fold}: {n}")
    for label, value in [("Miniclips never held out", s['never_held_out']), ("Exact duplicate original video pairs", dup['original_pairs']), ("Exact duplicate miniclip pairs", dup['miniclip_pairs']), ("Exact cross-boundary sampled unique frame pairs", dup['exact_cross_boundary_unique_pairs']), ("Near-duplicate retained pair-fold candidates", dup['phash_retained_pair_fold_records'])]:
        print(f"{label}: {value}")
    print("Visual watermark/text leakage:\n"+json.loads(notes.read_text(encoding='utf-8'))['summary'])
    print(f"\nIntegrity verified: {count} files")
    for label in ("Source files modified", "Labels modified", "Bounding boxes modified", "Folds changed", "Cleanlab run", "Model trained", "Other datasets used"):
        print(label+": NO")
    print("\nMain report:\n"+str(OUTPUT / "CHIMPBEHAVE_AUDIT_REPORT.md"))
    print("\nManual review shortlist:\n"+str(OUTPUT / "MANUAL_REVIEW_SHORTLIST.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "snapshot", "media", "analysis", "finalize"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.phase in ("all", "snapshot"):
        snapshot()
    if args.phase in ("all", "media"):
        media(max(1, args.workers))
    if args.phase in ("all", "analysis"):
        analyse()
    if args.phase == "finalize":
        finalize()


if __name__ == "__main__":
    main()
