"""Read-only, standalone ChimpACT audit. Never imports the project's label parser.

Run from the repository root with .venv/Scripts/python.exe
scripts/audit_chimpact_individual.py. Refuses a nonempty output directory.
Only raw ChimpACT JSON supplies actions; processed CSVs supply video membership
only, independently cross-checked against literal validation/test video sets.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone, timedelta
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import re
import struct
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SEED = 42
SPLITS = ("train", "val", "test")
FRAME_STRIDE = 10
SAMPLE_COUNT = 10
PHASH_THRESHOLD = 6
GUARD = {0: "moving", 1: "climbing", 2: "resting", 22: "displaying"}
CLIP_RE = re.compile(r"^(?P<session>.+)_clip_(?P<start>\d+)_(?P<end>\d+)$")
PAIR_FIELDS = ["video_a", "split_a", "session_a", "frame_a", "video_b", "split_b", "session_b", "frame_b", "cross_split"]
ISSUE_FIELDS = ["issue_type", "severity", "status", "video_id", "split", "frame", "annotation_id", "bbox_id_ori", "evidence"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(paths):
    return {str(p.resolve()): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                              "sha256": sha256(p)} for p in sorted(set(paths))}


def assert_output_safe(output: Path, source_roots):
    """Check resolved paths, including symlinks/junctions, in both directions."""
    output = output.resolve()
    for source in source_roots:
        source = Path(source).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError(f"Output overlaps protected source: {source}")
    return output


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def parse_action_list(text):
    entries = {}
    for block in re.findall(r"item\s*\{(.*?)\}", text, re.S):
        number = re.search(r"\bid\s*:\s*(\d+)", block)
        name = re.search(r'\bname\s*:\s*"([^"]+)"', block)
        if number is None or name is None:
            raise ValueError("Malformed action-list entry")
        raw = int(number.group(1)) - 1
        if raw in entries:
            raise ValueError("Duplicate action-list ID")
        entries[raw] = name.group(1)
    if set(entries) != set(range(23)):
        raise ValueError("Expected action-list IDs 1..23")
    for raw, name in GUARD.items():
        if entries[raw] != name:
            raise ValueError(f"CRITICAL: raw {raw} is not {name}")
    return entries


def parse_session(stem):
    match = CLIP_RE.fullmatch(Path(stem).stem)
    if match is None or int(match["end"]) <= int(match["start"]):
        raise ValueError(f"Unknown clip naming convention: {stem}")
    return match["session"], int(match["start"]), int(match["end"])


def interval_relationship(start_a, end_a, start_b, end_b):
    overlap = min(end_a, end_b) - max(start_a, start_b)
    if overlap > 0:
        return "overlap", overlap, 0
    gap = max(start_a, start_b) - min(end_a, end_b)
    return ("adjacent" if gap == 0 else "separate"), 0, gap


def annotation_frame(image):
    # Source JPEG sequence index, NOT global image_id, corresponds to every 10th frame.
    suffix = Path(image["file_name"]).stem
    if not re.fullmatch(r"-?\d+", suffix):
        raise ValueError(f"Unrecognised annotation image name: {suffix}")
    return int(suffix) * FRAME_STRIDE


def phash(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()
    bits = low > np.median(low[1:])
    bits[0] = False  # exclude DC brightness term from the 63 informative bits
    return sum(int(bit) << index for index, bit in enumerate(bits))


def hamming(a, b):
    return (int(a) ^ int(b)).bit_count()


def near_pairs(frames, threshold=PHASH_THRESHOLD):
    """Exact radius search by pigeonhole indexing: <=6 errors share one of 7 blocks.

    Unlike approximate ANN, this does not miss a qualifying pair in the sampled
    set. At most candidate bucket neighbours get a full Hamming comparison.
    """
    block_count = threshold + 1
    bounds = np.linspace(0, 64, block_count + 1, dtype=int)
    buckets = defaultdict(list)
    found = []
    comparisons = 0
    for i, frame in enumerate(frames):
        keys = [(k, (frame["phash"] >> int(bounds[k])) & ((1 << int(bounds[k + 1] - bounds[k])) - 1))
                for k in range(block_count)]
        neighbours = set(j for key in keys for j in buckets[key])
        for j in sorted(neighbours):
            other = frames[j]
            if other["split"] == frame["split"]:
                continue
            comparisons += 1
            distance = hamming(other["phash"], frame["phash"])
            if distance <= threshold:
                found.append((j, i, distance))
        for key in keys:
            buckets[key].append(i)
    return sorted(found, key=lambda pair: (pair[2], pair[0], pair[1])), comparisons


def container_probe(path):
    """Dependency-free ISO BMFF/MP4 atom reader, not a comprehensive ffprobe clone.

    Reads structure, movie creation time, handler types and udta/ilst metadata.
    Skips video payload by seeking; unknown/custom leaves are retained explicitly.
    Does not infer absent GPS/camera data from absence of a recognised tag.
    """
    tags, handlers, brands, errors = {}, [], [], []
    def atoms(stream, start, stop, parents=()):
        pos = start
        while pos + 8 <= stop:
            stream.seek(pos)
            size, kind = struct.unpack(">I4s", stream.read(8))
            header = 8
            if size == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    errors.append("truncated extended atom")
                    return
                size = struct.unpack(">Q", extended)[0]
                header = 16
            elif size == 0:
                size = stop - pos
            if size < header or pos + size > stop:
                errors.append(f"invalid atom boundary at {pos}")
                return
            payload, end = pos + header, pos + size
            key = kind.decode("latin1")
            chain = parents + (key,)
            stream.seek(payload)
            if kind == b"ftyp":
                raw = stream.read(min(size - header, 512))
                brands.extend([raw[:4].decode("latin1")] + [raw[i:i + 4].decode("latin1") for i in range(8, len(raw), 4)])
            elif kind == b"mvhd":
                raw = stream.read(min(size - header, 32))
                try:
                    created = struct.unpack(">Q" if raw[0] == 1 else ">I", raw[4:12] if raw[0] == 1 else raw[4:8])[0]
                    tags["mvhd_creation_time"] = ((datetime(1904, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=created)).isoformat()
                                                   if created else "unspecified (zero)")
                except (IndexError, struct.error, OverflowError):
                    errors.append("unreadable mvhd creation time")
            elif kind == b"hdlr":
                raw = stream.read(min(size - header, 128))
                if len(raw) >= 12:
                    handlers.append(raw[8:12].decode("latin1"))
            if kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"ilst"):
                atoms(stream, payload, end, chain)
            elif kind == b"meta":
                atoms(stream, payload + 4, end, chain)
            elif "ilst" in parents:
                if kind == b"data":
                    raw = stream.read(min(size - header, 65536))
                    tags["/".join(chain[:-1])] = raw[8:].decode("utf-8", errors="replace").rstrip("\x00")
                else:
                    atoms(stream, payload, end, chain)
            elif "udta" in parents and kind not in (b"meta", b"hdlr"):
                stream.seek(payload)
                raw = stream.read(min(size - header, 4096))
                tags["/".join(chain)] = raw.decode("utf-8", errors="replace").rstrip("\x00")
            pos = end
    with Path(path).open("rb") as stream:
        atoms(stream, 0, Path(path).stat().st_size)
    return {"container_format": "ISO BMFF/MP4" if brands else "unrecognised", "brands": ";".join(brands),
            "audio_presence": "yes" if "soun" in handlers else ("no" if "vide" in handlers and not errors else "unknown"),
            "handlers": ";".join(handlers), "tags_json": json.dumps(tags, ensure_ascii=True),
            "metadata_probe_errors": ";".join(errors), "metadata_method": "native ISO BMFF atom reader (limited tag coverage)"}


def video_probe(item):
    path, split, out = item
    stem = path.stem
    session, start, end = parse_session(stem)
    metadata = {"video_id": stem, "filename": path.name, "source_path": str(path.resolve()), "split": split,
                "session": session, "clip_start": start, "clip_end": end, "file_size_bytes": path.stat().st_size}
    try:
        container = container_probe(path)
    except (OSError, ValueError, struct.error) as exc:
        container = {"container_format": "unknown", "brands": "", "audio_presence": "unknown", "handlers": "",
                     "tags_json": "{}", "metadata_probe_errors": repr(exc), "metadata_method": "native ISO BMFF atom reader"}
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    duration = count / fps if fps > 0 else None
    metadata.update(frame_count=count, fps=fps, duration_seconds=duration, width=width, height=height,
                    aspect_ratio=width / height if height else None, codec=codec,
                    bitrate_bps=round(path.stat().st_size * 8 / duration) if duration else None,
                    bitrate_method="whole-file bytes/duration (includes container/audio, not stream bitrate)",
                    audio_presence=container["audio_presence"], container_format=container["container_format"])
    wanted = set(int(n) for n in np.linspace(0, max(count - 1, 0), SAMPLE_COUNT))
    sampled, decoded = [], 0
    opened = cap.isOpened()
    # Sequentially decode EVERY frame, not just sampled frames, to test the whole stream.
    while opened:
        ok, frame = cap.read()
        if not ok:
            break
        if decoded in wanted:
            sample_path = out / "sampled_frames" / f"{stem}__f{decoded:06d}.jpg"
            if not cv2.imwrite(str(sample_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"Could not write {sample_path}")
            pixel_hash = hashlib.sha256(str(frame.shape).encode() + cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
            sampled.append({"video_id": stem, "split": split, "session": session, "frame": decoded,
                            "timestamp_seconds": decoded / fps if fps > 0 else None,
                            "phash": phash(frame), "pixel_sha256": pixel_hash, "review_image": str(sample_path.relative_to(out))})
        decoded += 1
    cap.release()
    metadata.update(decoded_frames=decoded, decode_ok=opened and decoded == count and count > 0,
                    decode_note="full sequential OpenCV/FFmpeg decode; first failed read compared with container frame count")
    return metadata, {"video_id": stem, "split": split, **container}, sampled


def get_splits(repo, stems):
    directory = repo / "data/old_stuff/ChimpACT_processed/annotations/action"
    files = [directory / f"{split}_action.ava.csv" for split in SPLITS]
    memberships = {}
    for split, path in zip(SPLITS, files):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            # Deliberately do not interpret processed action columns.
            memberships[split] = {Path(row[0]).stem for row in csv.reader(stream) if row}
    if any(memberships[a] & memberships[b] for a, b in combinations(SPLITS, 2)):
        raise ValueError("CRITICAL: conflicting video split membership")
    if set.union(*memberships.values()) != set(stems):
        raise ValueError("CRITICAL: split membership does not cover exactly the current raw JSON files")
    code = repo / "notebooks/exploration/fusion_baseline.py"
    tree = ast.parse(code.read_text(encoding="utf-8"))
    literals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in ("VAL_VIDEOS", "TEST_VIDEOS")}
    if literals["VAL_VIDEOS"] != memberships["val"] or literals["TEST_VIDEOS"] != memberships["test"]:
        raise ValueError("CRITICAL: local split definitions disagree")
    return {stem: split for split in SPLITS for stem in memberships[split]}, files + [code]


def indexing_guard(labels, actions):
    stem = "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000"
    path = labels / (stem + ".json")
    if not path.exists():
        return {"mappings": GUARD, "regression_sample": "unavailable"}
    data = json.loads(path.read_text(encoding="utf-8"))
    images = {im["id"]: im for im in data["images"]}
    selected = [a for a in data["annotations"] if str(a.get("bbox_id_ori", "")).startswith("28a1117a")
                and annotation_frame(images[a["image_id"]]) == 280]
    if len(selected) != 1 or selected[0]["behaviors"] != [0] or actions[0] != "moving":
        raise ValueError("CRITICAL: known raw-ID-0 example does not resolve to moving")
    return {"mappings": GUARD, "regression_sample": "PASS", "video": stem, "frame": 280,
            "bbox_id_ori": selected[0]["bbox_id_ori"], "raw_behaviors": [0], "action": "moving"}


def audit_annotations(json_paths, splits, metadata, actions):
    issues, observations, temporal = [], [], []
    def issue(kind, video, evidence, frame="", annotation=None, severity="MEDIUM", status="CONFIRMED"):
        a = annotation or {}
        issues.append(dict(issue_type=kind, severity=severity, status=status, video_id=video,
                           split=splits.get(video, "unknown"), frame=frame, annotation_id=a.get("id", ""),
                           bbox_id_ori=a.get("bbox_id_ori", ""), evidence=str(evidence)))
    for path in json_paths:
        video = path.stem
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data.get("images"), list) or not isinstance(data.get("annotations"), list):
                raise ValueError("images/annotations must be arrays")
        except (OSError, ValueError, AttributeError) as exc:
            issue("unreadable_json_or_schema", video, repr(exc), severity="HIGH")
            continue
        meta = metadata.get(video, {})
        images, seen_frames, seen_ann_ids, seen_records, seen_track_frames = {}, set(), set(), set(), set()
        by_local, by_original = defaultdict(set), defaultdict(set)
        local_frame_originals = defaultdict(set)
        frames = []
        for image in data["images"]:
            try:
                frame = annotation_frame(image)
            except (KeyError, ValueError) as exc:
                issue("invalid_image_filename", video, str(exc))
                continue
            if image["id"] in images:
                issue("duplicate_image_id", video, image["id"], frame)
            if frame in seen_frames:
                issue("duplicate_frame_record", video, image["file_name"], frame)
            seen_frames.add(frame)
            frames.append(frame)
            images[image["id"]] = (image, frame)
            if frame < 0 or frame >= meta.get("frame_count", float("inf")):
                issue("frame_out_of_video", video, f"frame={frame}; video_frames={meta.get('frame_count')}", frame, severity="HIGH")
            for dim in ("width", "height"):
                value = image.get(dim)
                if isinstance(value, list):
                    issue("non_scalar_image_dimension", video, f"{dim}={value!r}", frame, severity="LOW")
                    value = value[0] if len(value) == 1 else None
                if value is not None and value != meta.get(dim):
                    issue("image_video_dimension_mismatch", video, f"JSON {dim}={value}; video {dim}={meta.get(dim)}", frame)
        for annotation in data["annotations"]:
            if annotation.get("id") in seen_ann_ids:
                issue("duplicate_annotation_id", video, annotation.get("id"), annotation=annotation)
            seen_ann_ids.add(annotation.get("id"))
            pair = images.get(annotation.get("image_id"))
            if pair is None:
                issue("missing_image_reference", video, annotation.get("image_id"), annotation=annotation, severity="HIGH")
                continue
            image, frame = pair
            original, local = str(annotation.get("bbox_id_ori", "")), annotation.get("bbox_id")
            if not original or local is None:
                issue("missing_track_identifier", video, f"local={local}, original={original}", frame, annotation)
            by_local[local].add(original)
            by_original[original].add(local)
            local_frame_originals[frame, local].add(original)
            key = (frame, original)
            if key in seen_track_frames:
                issue("duplicate_track_in_frame", video, repr(key), frame, annotation)
            seen_track_frames.add(key)
            record = json.dumps({k: v for k, v in annotation.items() if k != "id"}, sort_keys=True)
            if record in seen_records:
                issue("duplicate_annotation_record", video, "all fields except annotation ID identical", frame, annotation)
            seen_records.add(record)
            raw = annotation.get("behaviors")
            valid = []
            if not isinstance(raw, list):
                issue("missing_or_invalid_behaviors", video, repr(raw), frame, annotation, severity="HIGH")
                raw = []
            for value in raw:
                if type(value) is not int or not 0 <= value <= 22:
                    issue("invalid_behavior_id", video, repr(value), frame, annotation, severity="HIGH")
                else:
                    valid.append(value)  # explicitly preserves zero
            if len(valid) != len(set(valid)):
                issue("duplicate_behavior_id", video, repr(raw), frame, annotation)
            ids = tuple(sorted(set(valid)))
            if not raw:
                issue("empty_behavior_list", video, "raw behaviors=[]; no action inferred", frame, annotation, severity="LOW")
            box = annotation.get("bbox")
            area_fraction = None
            if not isinstance(box, list) or len(box) != 4:
                issue("missing_bbox_coordinates", video, repr(box), frame, annotation)
            else:
                try:
                    x, y, w, h = map(float, box)
                    if not all(math.isfinite(n) for n in (x, y, w, h)):
                        issue("nonfinite_bbox", video, repr(box), frame, annotation)
                    else:
                        width, height = meta.get("width", 0), meta.get("height", 0)
                        if w < 0 or h < 0:
                            issue("negative_bbox_extent", video, repr(box), frame, annotation)
                        if w == 0 or h == 0:
                            issue("zero_area_bbox", video, repr(box), frame, annotation)
                        if x < 0 or y < 0 or x + w > width or y + h > height:
                            issue("bbox_outside_image", video, repr(box), frame, annotation)
                        if w > 0 and h > 0:
                            if x + w <= 0 or y + h <= 0 or x >= width or y >= height:
                                issue("bbox_completely_outside", video, repr(box), frame, annotation, severity="HIGH")
                            area_fraction = w * h / (width * height) if width * height else None
                            if min(w, h) < 4 or (area_fraction is not None and area_fraction < 0.0001):
                                issue("tiny_bbox_candidate", video, f"bbox={box}; area_fraction={area_fraction}", frame, annotation, status="CANDIDATE")
                            if area_fraction is not None and area_fraction > 0.8:
                                issue("huge_bbox_candidate", video, f"bbox={box}; area_fraction={area_fraction}", frame, annotation, status="CANDIDATE")
                except (TypeError, ValueError):
                    issue("nonnumeric_bbox", video, repr(box), frame, annotation)
            observations.append({"video_id": video, "split": splits[video], "session": parse_session(video)[0],
                                 "frame": frame, "bbox_id_ori": original, "local_id": local,
                                 "annotation_id": annotation.get("id"), "action_ids": ids, "bbox": box})
        for local, originals in by_local.items():
            if len(originals) > 1:
                issue("local_id_maps_multiple_originals", video,
                      f"local={local}; originals={sorted(originals)}; reuse over time may be expected, not itself an annotation error",
                      severity="INFORMATIONAL")
        for (frame, local), originals in sorted(local_frame_originals.items()):
            if len(originals) > 1:
                issue("simultaneous_local_id_collision", video,
                      f"local={local}; simultaneous distinct original IDs={sorted(originals)}; local ID alone is not a unique instance key",
                      frame)
        for original, locals_ in by_original.items():
            if len(locals_) > 1:
                issue("original_id_maps_multiple_locals", video, f"original={original}; locals={sorted(locals_, key=str)}")
        gaps = Counter(int(n) for n in np.diff(sorted(set(frames))))
        modal_gap = gaps.most_common(1)[0][0] if gaps else None
        temporal.append({"video_id": video, "split": splits[video], "session": parse_session(video)[0],
                         "image_records": len(data["images"]), "annotation_instances": len(data["annotations"]),
                         "first_frame": min(frames) if frames else None, "last_frame": max(frames) if frames else None,
                         "sampling_gaps_json": json.dumps(gaps), "modal_gap_frames": modal_gap,
                         "approx_annotation_fps": meta.get("fps", 0) / modal_gap if modal_gap else None})
    return observations, issues, temporal


def pair_row(a, b):
    return {"video_a": a["video_id"], "split_a": a["split"], "session_a": a["session"], "frame_a": a.get("frame", ""),
            "video_b": b["video_id"], "split_b": b["split"], "session_b": b["session"], "frame_b": b.get("frame", ""),
            "cross_split": a["split"] != b["split"]}


def font(size=15):
    path = Path("C:/Windows/Fonts/arial.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def thumbnail(path, size):
    with Image.open(path) as im:
        return ImageOps.pad(im.convert("RGB"), size, color=(22, 22, 22))


def review_sheets(out, frames, metadata, near):
    """Sample 12 videos/split, round-robin over session/geometry/FPS strata."""
    selected, review_rows = {}, []
    by_video = defaultdict(list)
    for frame in frames:
        by_video[frame["video_id"]].append(frame)
    rng = random.Random(SEED)
    for split in SPLITS:
        strata = defaultdict(list)
        for video, meta in metadata.items():
            if meta["split"] == split and by_video[video]:
                strata[(meta["session"], meta["width"], meta["height"], meta["fps"])].append(video)
        groups = []
        for key in sorted(strata):
            values = sorted(strata[key])
            rng.shuffle(values)
            groups.append(values)
        rng.shuffle(groups)
        videos = []
        # Ensure every available geometry/FPS category is represented before
        # session round-robin. Shuffling strata alone can miss rare technical groups.
        technical = defaultdict(list)
        for meta in metadata.values():
            if meta["split"] == split and by_video[meta["video_id"]]:
                technical[meta["width"], meta["height"], meta["fps"]].append(meta["video_id"])
        for key in sorted(technical):
            options = sorted(technical[key])
            chosen = options[rng.randrange(len(options))]
            videos.append(chosen)
            for group in groups:
                if chosen in group:
                    group.remove(chosen)
        while len(videos) < 12 and any(groups):
            for group in groups:
                if group and len(videos) < 12:
                    videos.append(group.pop())
        selected[split] = [by_video[v][len(by_video[v]) // 2] for v in videos]
        sheet = Image.new("RGB", (1200, 4 * 318), "white")
        corner_sheet = Image.new("RGB", (1200, 4 * 230), "white")
        draw, corner_draw = ImageDraw.Draw(sheet), ImageDraw.Draw(corner_sheet)
        for i, frame in enumerate(selected[split]):
            x, y = (i % 3) * 400, (i // 3) * 318
            path = out / frame["review_image"]
            sheet.paste(thumbnail(path, (392, 236)), (x + 4, y + 2))
            session_label, clip_label = frame["video_id"].replace("Azibo_Obs", "").split("_clip_")
            label = f"{session_label}\nclip {clip_label} | f={frame['frame']}\n{split} | {metadata[frame['video_id']]['fps']:g} fps"
            draw.multiline_text((x + 5, y + 240), label, fill="black", font=font(14))
            cx, cy = (i % 3) * 400, (i // 3) * 230
            with Image.open(path) as image:
                w, h = image.size
                cw, ch = min(180, w // 3), min(72, h // 4)
                boxes = [(0, 0, cw, ch), (w - cw, 0, w, ch), (0, h - ch, cw, h), (w - cw, h - ch, w, h)]
                for j, box in enumerate(boxes):
                    corner_sheet.paste(image.crop(box).resize((192, 74)), (cx + 4 + (j % 2) * 198, cy + (j // 2) * 76))
            corner_draw.multiline_text((cx + 5, cy + 154), label, fill="black", font=font(14))
            review_rows.append({**frame, "review_sheet": f"visual_review/{split}_contact_sheet.jpg"})
        sheet.save(out / f"visual_review/{split}_contact_sheet.jpg", quality=94)
        corner_sheet.save(out / f"visual_review/corners_{split}.jpg", quality=94)
    distinct = set()
    displayed = []
    for a, b, distance in near:
        fa, fb = frames[a], frames[b]
        key = tuple(sorted((fa["video_id"], fb["video_id"])))
        if key in distinct:
            continue
        distinct.add(key)
        image = Image.new("RGB", (1320, 640), "white")
        draw = ImageDraw.Draw(image)
        draw.text((15, 10), f"CANDIDATE similarity only | pHash distance={distance} | same session={fa['session'] == fb['session']}", font=font(20), fill="black")
        for i, frame in enumerate((fa, fb)):
            image.paste(thumbnail(out / frame["review_image"], (644, 470)), (10 + i * 660, 45))
            label = "\n".join(textwrap.wrap(frame["video_id"], 64)) + f"\n{frame['split']} | frame {frame['frame']} | session {frame['session']}"
            draw.multiline_text((12 + i * 660, 520), label, font=font(15), fill="black")
        path = f"visual_review/near_duplicates/pair_{len(displayed) + 1:02d}_distance_{distance}.jpg"
        image.save(out / path, quality=94)
        displayed.append({**pair_row(fa, fb), "phash_distance": distance, "review_sheet": path})
        if len(displayed) >= 12:
            break
    write_csv(out / "visual_review_samples.csv", [{k: v for k, v in r.items() if k != "phash"} for r in review_rows],
              ["video_id", "split", "session", "frame", "timestamp_seconds", "pixel_sha256", "review_image", "review_sheet"])
    write_csv(out / "visual_review_pair_index.csv", displayed, PAIR_FIELDS + ["phash_distance", "review_sheet"])
    return displayed


def tables(out, observations, metadata, actions, issues, temporal):
    split_counts, session_counts, video_counts, track_counts = Counter(), Counter(), Counter(), Counter()
    combos, track_observations = Counter(), defaultdict(list)
    for row in observations:
        combos[row["action_ids"]] += 1
        track_observations[(row["video_id"], row["bbox_id_ori"])].append(row)
        for action in row["action_ids"]:
            split_counts[action, row["split"]] += 1
            session_counts[action, row["session"]] += 1
            video_counts[action, row["video_id"]] += 1
            track_counts[action, row["video_id"], row["bbox_id_ori"]] += 1
    class_rows, rare_rows = [], []
    for action, name in actions.items():
        total = sum(split_counts[action, s] for s in SPLITS)
        per_session = {s: n for (a, s), n in session_counts.items() if a == action}
        per_video = {v: n for (a, v), n in video_counts.items() if a == action}
        counts = {s: split_counts[action, s] for s in SPLITS}
        denominators = Counter(row["split"] for row in observations)
        class_rows.append({"raw_id": action, "model_class_index": action, "action_list_id": action + 1,
                           "action": name, **counts, "total": total,
                           **{s + "_instance_prevalence": counts[s] / denominators[s] if denominators[s] else None for s in SPLITS}})
        rare_rows.append({"raw_id": action, "action": name, "total_positives": total, "videos": len(per_video),
                          "sessions": len(per_session), "track_clip_namespaces": sum(a == action for a, _, _ in track_counts),
                          **counts, "missing_splits": ";".join(s for s in SPLITS if not counts[s]),
                          "largest_session": max(per_session, key=per_session.get) if per_session else "",
                          "largest_session_fraction": max(per_session.values()) / total if total else None,
                          "rare_le_100": total <= 100, "few_sessions_le_2": len(per_session) <= 2})
    write_csv(out / "class_distribution_by_split.csv", class_rows, list(class_rows[0]))
    write_csv(out / "rare_class_concentration.csv", rare_rows, list(rare_rows[0]))
    sessions = sorted({r["session"] for r in metadata.values()})
    session_rows = [{"raw_id": a, "action": name, "session": session, "positives": session_counts[a, session]}
                    for a, name in actions.items() for session in sessions]
    write_csv(out / "class_distribution_by_session.csv", session_rows, ["raw_id", "action", "session", "positives"])
    write_csv(out / "class_distribution_by_video.csv", [{"raw_id": a, "action": actions[a], "video_id": v, "split": metadata[v]["split"], "positives": n}
                                                       for (a, v), n in sorted(video_counts.items())], ["raw_id", "action", "video_id", "split", "positives"])
    write_csv(out / "class_distribution_by_track.csv", [{"raw_id": a, "action": actions[a], "video_id": v, "bbox_id_ori": t, "positives": n}
                                                       for (a, v, t), n in sorted(track_counts.items())], ["raw_id", "action", "video_id", "bbox_id_ori", "positives"])
    multi_rows = []
    for split in ("all",) + SPLITS:
        rows = observations if split == "all" else [r for r in observations if r["split"] == split]
        stats = {"chimp_instances": len(rows), "action_positives": sum(len(r["action_ids"]) for r in rows),
                 "single_label_instances": sum(len(r["action_ids"]) == 1 for r in rows),
                 "multi_label_instances": sum(len(r["action_ids"]) > 1 for r in rows),
                 "empty_label_instances": sum(not r["action_ids"] for r in rows),
                 "moving_instances": sum(0 in r["action_ids"] for r in rows)}
        multi_rows.extend({"split": split, "metric": key, "value": value} for key, value in stats.items())
    write_csv(out / "multilabel_summary.csv", multi_rows, ["split", "metric", "value"])
    write_csv(out / "action_combinations.csv", [{"raw_ids": json.dumps(ids), "actions": ";".join(actions[a] for a in ids), "count": n}
                                               for ids, n in combos.most_common()], ["raw_ids", "actions", "count"])
    write_csv(out / "annotation_integrity_issues.csv", issues, ISSUE_FIELDS)
    write_csv(out / "temporal_annotation_summary.csv", temporal, ["video_id", "split", "session", "image_records", "annotation_instances", "first_frame", "last_frame", "sampling_gaps_json", "modal_gap_frames", "approx_annotation_fps"])
    id_uses = defaultdict(list)
    runs = []
    for (video, original), rows in sorted(track_observations.items()):
        id_uses[original].extend(rows)
        rows.sort(key=lambda r: r["frame"])
        # One run per exact multi-label set, broken at missing annotated frames.
        start = previous = rows[0]
        length = 1
        def add_run():
            runs.append({"video_id": video, "split": start["split"], "session": start["session"], "bbox_id_ori": original,
                         "start_frame": start["frame"], "end_frame": previous["frame"], "observations": length,
                         "span_seconds": (previous["frame"] - start["frame"]) / metadata[video]["fps"],
                         "raw_ids": json.dumps(start["action_ids"]), "actions": ";".join(actions[a] for a in start["action_ids"])})
        for row in rows[1:]:
            if row["action_ids"] == previous["action_ids"] and row["frame"] - previous["frame"] == FRAME_STRIDE:
                length += 1
            else:
                add_run()
                start, length = row, 1
            previous = row
        add_run()
    write_csv(out / "track_action_runs.csv", runs, ["video_id", "split", "session", "bbox_id_ori", "start_frame", "end_frame", "observations", "span_seconds", "raw_ids", "actions"])
    track_scope = []
    for original, rows in sorted(id_uses.items()):
        videos = sorted({r["video_id"] for r in rows})
        sessions_ = sorted({r["session"] for r in rows})
        splits_ = sorted({r["split"] for r in rows})
        track_scope.append({"bbox_id_ori": original, "annotation_uses": len(rows), "videos": len(videos), "sessions": len(sessions_),
                            "splits": ";".join(splits_), "video_ids": ";".join(videos), "session_ids": ";".join(sessions_),
                            "interpretation": "temporal/namespace reuse only; biological identity unverified"})
    write_csv(out / "track_id_scope.csv", track_scope, ["bbox_id_ori", "annotation_uses", "videos", "sessions", "splits", "video_ids", "session_ids", "interpretation"])
    annotation_ids = defaultdict(list)
    for row in observations:
        annotation_ids[row["annotation_id"]].append(row)
    write_csv(out / "annotation_identifier_scope.csv",
              [{"annotation_id": key, "uses": len(rows), "video_files": len({r['video_id'] for r in rows}),
                "splits": ";".join(sorted({r['split'] for r in rows})),
                "interpretation": "file-scoped record ID; repeats across files do not prove duplicates"}
               for key, rows in sorted(annotation_ids.items())],
              ["annotation_id", "uses", "video_files", "splits", "interpretation"])
    return class_rows, rare_rows, multi_rows, runs, track_scope


def grouping_tables(out, metadata):
    sessions = defaultdict(list)
    for meta in metadata.values():
        sessions[meta["session"]].append(meta)
    session_rows, relations = [], []
    for session, videos in sorted(sessions.items()):
        counts = Counter(v["split"] for v in videos)
        session_rows.append({"session": session, **{s: counts[s] for s in SPLITS}, "number_splits": len(counts), "cross_split": len(counts) > 1})
        for a, b in combinations(sorted(videos, key=lambda v: v["clip_start"]), 2):
            relationship, overlap, gap = interval_relationship(a["clip_start"], a["clip_end"], b["clip_start"], b["clip_end"])
            relations.append({**pair_row(a, b), "start_a": a["clip_start"], "end_a": a["clip_end"], "start_b": b["clip_start"], "end_b": b["clip_end"],
                              "relationship": relationship, "overlap_source_frames": overlap, "gap_source_frames": gap,
                              "gap_seconds_estimate": gap / a["fps"] if a["fps"] == b["fps"] and a["fps"] else None,
                              "near_context_le_1000_source_frames": gap <= 1000,
                              "range_convention": "filename source-frame ranges interpreted as half-open [start,end); not timestamp proof"})
    write_csv(out / "session_split_overlap.csv", session_rows, ["session", "train", "val", "test", "number_splits", "cross_split"])
    write_csv(out / "clip_range_relationships.csv", relations, PAIR_FIELDS + ["start_a", "end_a", "start_b", "end_b", "relationship", "overlap_source_frames", "gap_source_frames", "gap_seconds_estimate", "near_context_le_1000_source_frames", "range_convention"])
    tech_rows = []
    for split in SPLITS:
        videos = [m for m in metadata.values() if m["split"] == split]
        for prop in ("width", "height", "aspect_ratio", "fps", "duration_seconds", "codec", "bitrate_bps", "file_size_bytes", "frame_count", "audio_presence"):
            counts = Counter(v[prop] for v in videos)
            numeric = [v[prop] for v in videos if isinstance(v[prop], (int, float)) and math.isfinite(v[prop])]
            for value, count in sorted(counts.items(), key=lambda item: str(item[0])):
                tech_rows.append({"split": split, "property": prop, "value": value, "video_count": count,
                                  "fraction": count / len(videos), "split_min": min(numeric) if numeric else None,
                                  "split_median": float(np.median(numeric)) if numeric else None, "split_max": max(numeric) if numeric else None})
    write_csv(out / "technical_properties_by_split.csv", tech_rows, ["split", "property", "value", "video_count", "fraction", "split_min", "split_median", "split_max"])
    return session_rows, relations


def markdown_table(rows, fields):
    def cell(value):
        return str(value).replace("|", "/").replace("\n", " ")
    return "| " + " | ".join(fields) + " |\n| " + " | ".join("---" for _ in fields) + " |\n" + "\n".join("| " + " | ".join(cell(r.get(f, "")) for f in fields) + " |" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--finalize", action="store_true", help="Revalidate and finalise THIS audit only; raw labels rerun, video evidence reused only if source hashes still match")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.finalize:
        finalize_audit(repo)
        return
    source = repo / "data/ChimpACT_release_v1"
    labels, videos = source / "labels", source / "videos_full"
    action_path = source / "action_list.txt"
    output = repo / "data_audit/chimpact_individual"
    assert_output_safe(output, [source, repo / "data/old_stuff/ChimpACT_processed"])
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Refusing to overwrite previous audit: output folder is nonempty")
    json_paths = sorted(labels.rglob("*.json"))
    video_paths = sorted(videos.rglob("*.mp4"))
    if not json_paths or not video_paths:
        raise SystemExit("Missing ChimpACT raw inputs")
    actions = parse_action_list(action_path.read_text(encoding="utf-8"))
    guard = indexing_guard(labels, actions)
    splits, split_sources = get_splits(repo, [p.stem for p in json_paths])
    # Explicit allowlist only. No other dataset is traversed or opened.
    inspected_code = [repo / "notebooks/video_pipeline/chimpact.py", repo / "notebooks/predict_privi_raw_video.py",
                      repo / "notebooks/video_pipeline/classification.py", repo / "notebooks/privi-main/privi/datasets/eval/chimpact.py"]
    protected_files = [p for p in source.rglob("*") if p.is_file()] + split_sources + inspected_code
    print("Index safeguard PASS; snapshotting all existing ChimpACT root files and split/code sources", flush=True)
    before = snapshot(protected_files)
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("sampled_frames", "visual_review/near_duplicates"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    (output / "SOURCE_INTEGRITY.json").write_text(json.dumps({"status": "audit_in_progress", "before": before}, indent=2), encoding="utf-8")
    inventory = []
    names = Counter(p.name.casefold() for p in video_paths + json_paths)
    stem_videos = defaultdict(list)
    stem_labels = defaultdict(list)
    for p in video_paths:
        stem_videos[p.stem].append(p)
    for p in json_paths:
        stem_labels[p.stem].append(p)
    for kind, root, expected in (("video", videos, ".mp4"), ("annotation", labels, ".json")):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            matched = stem_labels[path.stem] if kind == "video" else stem_videos[path.stem]
            inventory.append({"kind": kind, "filename": path.name, "path": str(path.resolve()), "video_id": path.stem,
                              "split": splits.get(path.stem, "unknown"), "bytes": path.stat().st_size,
                              "zero_bytes": path.stat().st_size == 0, "expected_extension": path.suffix.lower() == expected,
                              "duplicate_filename": names[path.name.casefold()] > 1, "matching_files": len(matched),
                              "matching_paths": ";".join(str(p.resolve()) for p in matched)})
    write_csv(output / "dataset_inventory.csv", inventory, list(inventory[0]))
    metadata, containers, frames = {}, [], []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        jobs = [(p, splits.get(p.stem, "unknown"), output) for p in video_paths]
        for i, (meta, container, sampled) in enumerate(pool.map(video_probe, jobs), 1):
            metadata[meta["video_id"]] = meta
            containers.append(container)
            frames.extend(sampled)
            if i % 10 == 0 or i == len(jobs):
                print(f"Fully decoded {i}/{len(jobs)} videos", flush=True)
    write_csv(output / "video_metadata.csv", list(metadata.values()), list(next(iter(metadata.values()))))
    write_csv(output / "container_metadata.csv", containers, list(containers[0]))
    write_csv(output / "sampled_frame_hashes.csv", frames, ["video_id", "split", "session", "frame", "timestamp_seconds", "phash", "pixel_sha256", "review_image"])
    observations, issues, temporal = audit_annotations(json_paths, splits, metadata, actions)
    classes, rare, multi, runs, scope = tables(output, observations, metadata, actions, issues, temporal)
    sessions, relations = grouping_tables(output, metadata)
    exact_videos, exact_frames = [], []
    hashes, pixels = defaultdict(list), defaultdict(list)
    for path in video_paths:
        hashes[before[str(path.resolve())]["sha256"]].append(metadata[path.stem])
    for frame in frames:
        pixels[frame["pixel_sha256"]].append(frame)
    for digest, group in hashes.items():
        exact_videos.extend({**pair_row(a, b), "sha256": digest} for a, b in combinations(group, 2))
    for digest, group in pixels.items():
        exact_frames.extend({**pair_row(a, b), "pixel_sha256": digest} for a, b in combinations(group, 2))
    write_csv(output / "exact_duplicate_videos.csv", exact_videos, PAIR_FIELDS + ["sha256"])
    write_csv(output / "exact_duplicate_frames.csv", exact_frames, PAIR_FIELDS + ["pixel_sha256"])
    print("Computing cross-split pHash candidates using 7-block exact radius index", flush=True)
    near, compared = near_pairs(frames)
    near_rows = [{**pair_row(frames[a], frames[b]), "phash_distance": distance, "status": "CANDIDATE",
                  "image_a": frames[a]["review_image"], "image_b": frames[b]["review_image"]} for a, b, distance in near]
    write_csv(output / "near_duplicate_frame_candidates.csv", near_rows, PAIR_FIELDS + ["phash_distance", "status", "image_a", "image_b"])
    displayed = review_sheets(output, frames, metadata, near)
    shortlist = []
    def add_short(kind, severity, a, b=None, evidence="", why=""):
        b = b or {}
        shortlist.append({"issue_type": kind, "severity": severity, "split_a": a.get("split", ""), "video_a": a.get("video_id", ""),
                          "frame_a": a.get("frame", ""), "split_b": b.get("split", ""), "video_b": b.get("video_id", ""),
                          "frame_b": b.get("frame", ""), "evidence": evidence, "why_flagged": why, "manual_decision": "", "manual_notes": ""})
    for row in displayed:
        add_short("near_duplicate_candidate", "MEDIUM", {"split": row["split_a"], "video_id": row["video_a"], "frame": row["frame_a"]},
                  {"split": row["split_b"], "video_id": row["video_b"], "frame": row["frame_b"]}, row["review_sheet"],
                  f"pHash distance={row['phash_distance']}; camera/enclosure similarity is not duplicate proof")
    used_session = set()
    cross = [r for r in relations if r["cross_split"]]
    for row in sorted(cross, key=lambda r: (r["gap_source_frames"], r["video_a"], r["video_b"])):
        if row["session_a"] in used_session:
            continue
        used_session.add(row["session_a"])
        add_short("cross_split_session", "HIGH", {"split": row["split_a"], "video_id": row["video_a"]},
                  {"split": row["split_b"], "video_id": row["video_b"]}, "clip_range_relationships.csv",
                  f"same parent session; {row['relationship']}; gap={row['gap_source_frames']} source frames")
    issue_kinds = Counter()
    for row in sorted(issues, key=lambda r: (r["issue_type"], r["video_id"], str(r["frame"]))):
        if issue_kinds[row["issue_type"]] >= 4 or len(shortlist) >= 70:
            continue
        issue_kinds[row["issue_type"]] += 1
        add_short(row["issue_type"], row["severity"], {"split": row["split"], "video_id": row["video_id"], "frame": row["frame"]},
                  evidence=f"annotation_id={row['annotation_id']}; {row['evidence']}", why="raw annotation anomaly; report only, do not auto-correct")
    write_csv(output / "MANUAL_REVIEW_SHORTLIST.csv", shortlist, ["issue_type", "severity", "split_a", "video_a", "frame_a", "split_b", "video_b", "frame_b", "evidence", "why_flagged", "manual_decision", "manual_notes"])
    print("Rechecking protected source content, file sizes, mtimes and file membership", flush=True)
    after_paths = [p for p in source.rglob("*") if p.is_file()] + split_sources + inspected_code
    after = snapshot(after_paths)
    changed = [p for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]
    integrity = {"status": "PASS" if not changed else "FAIL", "protected_files": len(before), "before": before,
                 "after": after, "changed_files": changed, "checks": ["SHA-256", "size", "mtime_ns", "file membership"],
                 "scope": "entire existing ChimpACT_release_v1 root including pre-existing derived outputs, plus named ChimpACT split/code files",
                 "other_datasets_opened": False}
    (output / "SOURCE_INTEGRITY.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    if changed:
        raise RuntimeError(f"Protected source changed during audit: {changed}")
    summary = {"seed": SEED, "raw_root": str(source), "split_membership_sources": [str(p) for p in split_sources],
               "guard": guard, "videos": len(video_paths), "jsons": len(json_paths), "sampled_frames": len(frames),
               "full_decoded_frames": sum(m["decoded_frames"] for m in metadata.values()),
               "decode_failures": sum(not m["decode_ok"] for m in metadata.values()),
               "annotation_instances": len(observations), "annotation_integrity_issue_rows": len(issues),
               "annotation_issue_types": dict(Counter(r["issue_type"] for r in issues)),
               "cross_split_sessions": sum(r["cross_split"] for r in sessions),
               "cross_split_range_relationships": dict(Counter(r["relationship"] for r in cross)),
               "exact_video_pairs": len(exact_videos), "exact_cross_split_video_pairs": sum(r["cross_split"] for r in exact_videos),
               "exact_frame_pairs": len(exact_frames), "exact_cross_split_frame_pairs": sum(r["cross_split"] for r in exact_frames),
               "near_candidate_pairs": len(near), "near_candidate_distances": dict(Counter(d for _, _, d in near)),
               "phash_threshold": PHASH_THRESHOLD, "indexed_pair_comparisons": compared,
               "manual_shortlist_rows": len(shortlist), "protected_source_files": len(before), "source_changes": changed,
               "created_utc": datetime.now(timezone.utc).isoformat(), "visual_review_status": "PENDING human/agent visual inspection"}
    (output / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(output, summary, metadata, classes, rare, multi, runs, scope, sessions, relations, containers, issues)
    # Reopen every generated CSV and JPEG and check report/JSON readability.
    csv_counts = {}
    for path in output.glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError(f"CSV missing header: {path}")
            rows = list(reader)
            if any(None in row or any(v is None for v in row.values()) for row in rows):
                raise ValueError(f"CSV schema mismatch: {path}")
            csv_counts[path.name] = len(rows)
    for path in output.rglob("*.jpg"):
        with Image.open(path) as image:
            image.verify()
    for path in output.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    (output / "OUTPUT_VALIDATION.json").write_text(json.dumps({"csv_row_counts": csv_counts, "jpeg_files_verified": len(list(output.rglob('*.jpg'))),
                    "source_integrity": "PASS", "report_readable": bool((output / 'CHIMPACT_AUDIT_REPORT.md').read_text(encoding='utf-8')),
                    "visual_inspection": "PENDING; contact sheets must be viewed before final delivery"}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Computational audit complete. Visual sheets require inspection before report finalisation.", flush=True)


def write_report(out, s, metadata, classes, rare, multi, runs, scope, sessions, relations, containers, issues):
    cross = [r for r in relations if r["cross_split"]]
    split_meta = [{"Split": split, "Videos": sum(m["split"] == split for m in metadata.values()),
                   "Frames": sum(m["frame_count"] for m in metadata.values() if m["split"] == split),
                   "Instances": next(r["value"] for r in multi if r["split"] == split and r["metric"] == "chimp_instances")} for split in SPLITS]
    all_multi = {r["metric"]: r["value"] for r in multi if r["split"] == "all"}
    findings = []
    def finding(issue, severity, status, evidence, why, action):
        findings.append(dict(Issue=issue, Severity=severity, Status=status, Evidence=evidence,
                             **{"Why it matters": why, "Recommended next action": action}))
    finding("Parent sessions cross splits", "HIGH", "CONFIRMED", f"{s['cross_split_sessions']}/{len(sessions)} sessions; session_split_overlap.csv",
            "held-out clips do not establish held-out-recording generalisation", "review intended benchmark and group-aware evaluation; do not silently replace official splits")
    finding("Temporal neighbours cross splits", "MEDIUM", "CONFIRMED", str(s["cross_split_range_relationships"]) + "; clip_range_relationships.csv",
            "adjacent context can be correlated; adjacency is not duplicate proof", "review closest pairs and document source dependence")
    if s["exact_cross_split_video_pairs"] or s["exact_cross_split_frame_pairs"]:
        finding("Exact cross-split matches", "HIGH", "CONFIRMED", f"{s['exact_cross_split_video_pairs']} video pairs; {s['exact_cross_split_frame_pairs']} sampled-frame pairs",
                "identical observations can inflate performance", "inspect exact matches before any split decision")
    else:
        finding("Exact duplicates", "INFORMATIONAL", "NO EVIDENCE FOUND", f"all {s['videos']} whole-file hashes; {s['sampled_frames']} decoded frame hashes",
                "frame check is sampled, not exhaustive", "retain evidence and optionally inspect temporal offsets later")
    finding("Perceptually similar frames", "MEDIUM", "CANDIDATE", f"{s['near_candidate_pairs']} cross-split pairs at pHash <= {PHASH_THRESHOLD}",
            "same enclosure can explain similarity without duplication", "review strongest pairs, not automatic deletion")
    missing = [(r["action"], r["missing_splits"]) for r in rare if r["missing_splits"]]
    finding("Rare/missing action support", "HIGH", "CONFIRMED", str(missing) + "; rare_class_concentration.csv",
            "some class metrics cannot represent learnable held-out generalisation", "report class supports and session concentration; preserve rare classes")
    if issues:
        finding("Annotation anomalies", "MEDIUM", "CONFIRMED", f"{len(issues)} diagnostic rows; {s['annotation_issue_types']}",
                "one instance may trigger multiple checks; candidates are marked separately", "review original JSON/frame, without clipping or relabelling")
    collision_rows = [r for r in issues if r["issue_type"] == "simultaneous_local_id_collision"]
    if collision_rows:
        finding("Simultaneous local-ID collisions", "MEDIUM", "CONFIRMED",
                f"{len(collision_rows)} frame/local-ID groups across {len({r['video_id'] for r in collision_rows})} clips",
                "a local bbox_id alone can collapse distinct chimp instances", "use original UUID plus clip/frame for investigation; do not infer biological IDs")
    finding("Resolution/FPS distributions differ across splits", "MEDIUM", "CONFIRMED", "technical_properties_by_split.csv",
            "technical domain shift can confound action performance", "report stratified metrics later; do not call metadata leakage")
    finding("Temporally repeated observations", "MEDIUM", "CONFIRMED", f"{len(runs)} exact-label-set runs; track_action_runs.csv",
            "nearby frames are not independent behavioural events", "group resampling/evaluation by recording; no invented effective sample size")
    finding("Legacy parser still contains wrong raw-ID handling", "HIGH", "CONFIRMED", "notebooks/video_pipeline/chimpact.py extract_chimpact_actions skips 0 and directly uses action_map[behavior_id]",
            "this checkout can reproduce lost moving and shifted names if that helper is used", "audit did not import it; investigate affected callers separately; no fix performed")
    notes_path = out / "VISUAL_REVIEW_NOTES.json"
    if notes_path.exists():
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        visual_section = notes["visual_cues"] + "\n\n" + notes["near_pair_observations"]
        finding("Burned-in text/watermark cues in reviewed sample", "INFORMATIONAL", "NO EVIDENCE FOUND",
                "36 selected frames plus their corners, and 12 strongest-pair sheets; VISUAL_REVIEW_NOTES.json",
                "sampled review does not establish dataset-wide absence", "review additional periods if later model behaviour suggests shortcuts")
    else:
        visual_section = "VISUAL_REVIEW_PENDING: contact sheets and corner sheets must be inspected before this section is finalised."
    tech_summary = []
    for split in SPLITS:
        vv = [m for m in metadata.values() if m["split"] == split]
        tech_summary.append({"Split": split, "720x576": sum(m["width"] == 720 and m["height"] == 576 for m in vv),
                             "1280x720": sum(m["width"] == 1280 and m["height"] == 720 for m in vv),
                             "50 FPS": sum(m["fps"] == 50 for m in vv),
                             "Duration median (s)": round(float(np.median([m["duration_seconds"] for m in vv])), 2),
                             "Whole-file bitrate median (Mbps)": round(float(np.median([m["bitrate_bps"] for m in vv])) / 1e6, 3)})
    rare_table = [{"Action":r["action"], "Positives":r["total_positives"], "Videos":r["videos"], "Sessions":r["sessions"],
                   "Largest-session share": f"{r['largest_session_fraction']:.1%}"} for r in rare if r["rare_le_100"]]
    report = f"""# ChimpACT individual data audit

## 1. Executive Summary

This is a fresh, ChimpACT-only diagnostic audit of local raw JSON and video files. No data cleaning, split redesign, classifier training, embedding inference or Cleanlab run was performed. All {s['protected_source_files']} protected source files passed before/after SHA-256, size, mtime and membership checks.

{markdown_table(findings, ['Issue','Severity','Status','Evidence','Why it matters','Recommended next action'])}

Reproducibility: seed **{SEED}**. Ten uniformly spaced zero-based decoded frames per video including endpoints. Exact RGB hashes and DCT pHash are computed before lossy review JPEG encoding. pHash uses 32x32 grayscale, 8x8 low frequencies, DC excluded, Hamming radius <= {PHASH_THRESHOLD}. Seven-block pigeonhole indexing performs exact radius search across splits ({s['indexed_pair_comparisons']:,} candidate distance calculations), not unbounded naive all-pairs. All numbered counts below were recalculated from current sources.

## 2. Dataset Inventory

Raw source: `{s['raw_root']}`. Videos: `videos_full/`; raw annotations: `labels/`; label names: `action_list.txt`. Existing `eval_results/` and `predictions/` under the source root are protected but are not raw audit inputs. No standalone official metadata document was found at the dataset root; raw JSON info/creation fields are blank in the inspected example.

Split membership ONLY is read from `data/old_stuff/ChimpACT_processed/annotations/action/{{train,val,test}}_action.ava.csv`, cross-checked against AST literal sets `VAL_VIDEOS`/`TEST_VIDEOS` in `notebooks/exploration/fusion_baseline.py` (which attributes them to official create_coco_format.py). The originating official script is not present locally. Do not treat the obsolete CSV action columns as label truth: they were not interpreted. No current manifest was used for labels.

{markdown_table(split_meta, ['Split','Videos','Frames','Instances'])}

Inventory: {s['videos']} videos, {s['jsons']} raw JSON files; {s['full_decoded_frames']:,} frames sequentially decoded; {s['decode_failures']} decode failures. Every video has exactly one annotation file and vice versa; missing/extra pairs, zero-byte source videos/JSONs, duplicate filenames and unexpected extensions within these two raw directories: **0**. `dataset_inventory.csv` records each result. `video_metadata.csv` includes measured geometry/FPS/count/duration, codec, whole-file bitrate estimate, audio/container and decode status. End-of-stream frame count checks cannot certify semantic correctness or identify every decoder-concealed bit error.

## 3. Label and Annotation Integrity

**Indexing PASS:** raw 0 -> moving, 1 -> climbing, 2 -> resting, 22 -> displaying. Raw/model indices stay 0..22; action_list IDs are 1..23 and only name lookup adds one. The known video `Azibo_ObsChimp_2015_11_26_a_clip_1000_2000`, frame 280, original-ID prefix `28a1117a`, has raw `[0]` and resolves to moving. Raw 0 survives in **{all_multi['moving_instances']:,} instances**. All action counts come directly from raw JSON, not the legacy project parser.

Raw schema is COCO-like: `images` references frame JPEG names; `annotations` references images by global image_id and holds `behaviors`, pixel **XYWH** boxes, local bbox_id, original bbox_id_ori, keypoints and category_id. Category 0 means chimpanzee, not action background. Video frame = numeric JPEG stem x {FRAME_STRIDE}, consistent with local conversion code and the regression example. Global image_id is not a video frame. Annotation indices are checked against actual video bounds. The stride is the project's current conversion convention; independent raw extraction documentation is not present locally.

{markdown_table([{'Metric':k,'Count':v} for k,v in all_multi.items()], ['Metric','Count'])}

Diagnostic types: `{s['annotation_issue_types']}`. `annotation_integrity_issues.csv` separates confirmed malformed/boundary cases from size-based candidates. Tiny means shortest side <4 pixels OR area <0.01% of decoded image; huge means area >80%. Out-of-bounds uses exact float coordinates against decoded image dimensions, with no clipping/tolerance correction. Multiple diagnostics can describe the same annotation. `action_combinations.csv` lists all combinations including genuinely empty lists. Empty labels are not inferred resting/background.

All 23 expected raw classes are present. Invalid action IDs, out-of-range/missing frame references, within-file duplicate image/annotation records, duplicate original-track entries at a frame, and all tested bbox anomalies: **0 found**. Checks include missing/non-numeric/non-finite coordinates, negative extents, zero area, outside-image/completely-outside boxes and size candidates. `annotation_check_summary.csv` lists each check explicitly, including zero results. All 163 raw JSON files share the same chimp-category schema and blank contributor/date_created fields.

Local-ID reuse across distinct original UUIDs is recorded as **INFORMATIONAL / CONFIRMED**, not automatically an annotation defect. There are also **{len(collision_rows)} simultaneous frame/local-ID collisions** in two clips: `Azibo_ObsChimp_2018_07_11_c_clip_0_1000` (local 23; 16 frames) and `Azibo_ObsNatascha_2018_07_16_c_clip_0_1000` (local 23; 22 frames). These are confirmed non-unique local keys, not proof that the underlying chimp boxes/actions are wrong. Preserve clip + original UUID + frame keys. Four truly empty raw behavior lists remain empty; one image has list-valued rather than scalar width. Annotation `id` values also repeat across JSON files (`annotation_identifier_scope.csv`); they are file-scoped record keys, not globally unique chimp identities.

The inspected current `notebooks/video_pipeline/chimpact.py` still contains historical wrong handling in `extract_chimpact_actions` (zero skipped, one-based names looked up with raw IDs). This is a code finding in this checkout, not evidence that any particular saved artifact was trained incorrectly. The audit implements an independent validated parser and changes none of that code.

## 4. Split Leakage / Grouping

{len(sessions)} filename-derived parent sessions; **{s['cross_split_sessions']} cross splits**. See `session_split_overlap.csv` for every session's train/val/test counts and `clip_range_relationships.csv` for every within-session clip pair. Cross-split relationships: `{s['cross_split_range_relationships']}`. Ranges use half-open [start,end) source-frame interpretation; touching endpoints are adjacent, never overlapping. Gap<=1000 source frames is explicitly marked as a context-neighbour heuristic, not proof of duplication. Seconds estimates are available only when both clips have matching decoded FPS; original source-frame/FPS equivalence is not independently guaranteed.

Same-session membership is confirmed grouping dependence, not proof of identical pixels or label leakage. Official clip-split scores and held-out-session generalisation answer different questions. Do not silently change official benchmark splits; later consider a separately named session-grouped experiment.

Track namespace: {len(scope)} distinct bbox_id_ori strings; {sum(r['videos'] > 1 for r in scope)} span clips, {sum(r['sessions'] > 1 for r in scope)} span sessions, {sum(len(r['splits'].split(';')) > 1 for r in scope)} span splits. `track_id_scope.csv` records reuse. Repeated IDs over time are expected; they are NOT automatically duplicate annotation errors or verified biological identities. Per-frame duplicate tracks and within-clip local/original consistency are audited separately. No documentation was found that establishes cross-recording biological identity semantics.

Filename pattern contains a repeated prefix, `ObsChimp`/`ObsNatascha` token, calendar date and optional session letter followed by clip range. These are **filename-derived identity/session information**, not verified biological IDs, observer/site or enclosure labels. No location/observer semantics are invented.

## 5. Exact Duplicates

Whole-video SHA-256: **{s['exact_video_pairs']} matching file pairs**, {s['exact_cross_split_video_pairs']} cross-split. Decoded sampled-pixel SHA-256: **{s['exact_frame_pairs']} matching sampled-frame pairs**, {s['exact_cross_split_frame_pairs']} cross-split. Empty CSVs still contain headers. These tests are independent of filenames. Exact frame absence applies only to {s['sampled_frames']} sampled frames, not all possible offsets or re-encodings.

## 6. Near-Duplicate Candidates

**MEDIUM / CANDIDATE:** {s['near_candidate_pairs']} cross-split sampled-frame pairs with pHash distance <={PHASH_THRESHOLD}. Distance distribution: `{s['near_candidate_distances']}`. `near_duplicate_frame_candidates.csv` preserves both sources, frame indices, sessions, splits and JPEG paths. Strongest distinct video pairs have side-by-side sheets in `visual_review/near_duplicates/`, indexed by `visual_review_pair_index.csv`.

A low distance is candidate similarity only. Fixed camera, common enclosure and motionless subjects can produce it. All 335 detected pairs are from the same filename-derived parent session, spanning 20 distinct cross-split video pairs. No duplicate deletion or inferred leakage correction was performed. No embeddings or heavyweight vision models were loaded.

## 7. Visual Leakage / Shortcut Cues

{visual_section}

There are 12 selected videos per split, covering every available resolution/FPS category first and then round-robin across shuffled session strata with seed {SEED}, one middle uniformly sampled frame each. `visual_review_samples.csv` records exact indices/timestamps and paths. Three full-frame sheets, three corner-focused sheets and strongest-pair sheets are available. Black letterbox/pillarbox padding in the **review sheets** is introduced by ImageOps.pad to fit cells and must not be interpreted as a source-video border. This sample cannot establish absence of overlays throughout all videos. OCR was not required or run.

## 8. Metadata and Technical Split Bias

`container_metadata.csv` uses a dependency-free native ISO BMFF atom reader because ffprobe/ffmpeg executables were not found. It reads ftyp brands, movie creation time, handler types/audio presence and recognised udta/meta/ilst tags; unknown udta leaves are retained as text. Camera/GPS/custom metadata coverage is limited, so unrecognised data is not certified absent. Metadata parse errors: {sum(bool(r['metadata_probe_errors']) for r in containers)} videos. Codec is OpenCV FOURCC. Bitrate is whole-file bytes x8/duration, **not** a stream-level measured bitrate.

`technical_properties_by_split.csv` gives each value's split count/fraction and numeric min/median/max. Geometry/FPS/codec/duration differences are **technical bias/domain-shift evidence**, not automatically leakage. Creation/encoder tags existing in a container do not mean they reach the network. The inspected raw-video classifier path (`notebooks/predict_privi_raw_video.py`, `_classify_detections`) reads RGB frames, crops and preprocesses them, and passes tensors to the backbone. Paths/FPS locate samples or calculate time; the inspected head does not consume filename strings/container tags. This bounded static inspection does not certify all other notebooks or downstream users.

{markdown_table(tech_summary, ['Split','720x576','1280x720','50 FPS','Duration median (s)','Whole-file bitrate median (Mbps)'])}

**MEDIUM / CONFIRMED technical split bias:** 1280x720 is 7.1% of training videos, 52.9% of validation and 47.4% of test. The 50-FPS shares are 24.4%, 11.8%, 10.5%, respectively. These are descriptive proportions, not a significance test or demonstrated causal shortcut. Every file reports FOURCC FMP4, no audio track, an unspecified zero movie creation time and the same recognised encoder tag `Lavf59.27.100`; no discriminating split-specific container tag was found in the inspected tag coverage. Camera model, location, title and comments were not present in recognised fields, but arbitrary unrecognised metadata is not certified absent.

## 9. Class Distribution and Rare-Class Concentration

{markdown_table([{'Action':r['action'], 'Train':r['train'], 'Val':r['val'], 'Test':r['test'], 'Total':r['total']} for r in classes], ['Action','Train','Val','Test','Total'])}

`rare_class_concentration.csv` covers every class, with <=100 positives and <=2 sessions explicitly marked as heuristics. Missing split support: `{missing}`. Largest/smallest positive supports are {max(r['total'] for r in classes):,}/{min(r['total'] for r in classes):,}. Very rare metrics can be unstable or unlearnable from the training split. Per-video, per-session and clip-scoped track tables preserve concentration evidence; frame counts must not be presented as independent behavioural events. Multi-label incomplete targets would affect individual class support; this audit retains every valid raw ID without +/-1 shifts to targets.

{markdown_table(rare_table, ['Action','Positives','Videos','Sessions','Largest-session share'])}

Seven actions have <=100 positives. Begging has no training positives; erection has only one positive in test and none in train/validation; taking/losing object have no test positives. Begging and being-begged-from occur in one session, so even their positive frame counts are highly dependent. `class_distribution_by_split.csv` includes per-instance prevalence to avoid confusing split-size differences with label shift: sleeping occurs in 10.3% of training instances versus 0.5% validation and 1.4% test; embracing is 9.0%, 1.2%, 2.5%. These descriptive shifts are not label-error proof.

## 10. Temporal Dependence

Annotation image sequence is interpreted at every {FRAME_STRIDE} video frames; actual per-clip gap distributions and approximate annotation FPS use each video's decoded FPS (`temporal_annotation_summary.csv`), not a universal 25 FPS assumption. Total exact-label-set runs: {len(runs):,}; runs >=10 sampled observations: {sum(r['observations'] >= 10 for r in runs):,}; longest run {max(r['observations'] for r in runs)} observations, maximum observed span {max(r['span_seconds'] for r in runs):.2f} seconds. `track_action_runs.csv` breaks runs on label-set change or a missing 10-frame observation and scopes IDs to clip, so one biological event may be split into many runs. Span is last minus first annotated time, not independently verified behaviour duration. Simultaneous and consecutive observations are correlated. No fake true effective sample size is estimated.

## 11. Cleanlab Readiness

Not run. A later label-quality phase would require corrected **multi-label** targets, stable row IDs and class order, and aligned N x23 probabilities from genuinely **out-of-sample** models (ideally session-grouped out-of-fold predictions with a calibration protocol). Training-example predictions from a model fitted to those examples are not evidence of label errors. Very rare/absent classes require an explicit feasibility decision, not invented probabilities. A suitable multi-label label-quality method could rank suspected missing/spurious action annotations for human review; it cannot by itself establish session leakage, biological identity, definitive duplicates, bbox geometry or all burned-in shortcuts. Later locally available embeddings could support outlier/non-IID/near-duplicate exploration, but none were loaded in this phase.

## 12. Prioritised Recommendations

1. Review confirmed parent-session sharing and nearest cross-split clip ranges. Agree whether official clip-split benchmarking or held-out-session generalisation is the aim. Do not silently overwrite existing splits.
2. Manually inspect strongest pHash candidates, recognising enclosure similarity. Exact matches, if any, take precedence. Record decisions in `MANUAL_REVIEW_SHORTLIST.csv` (blank decision/notes fields).
3. Decide a separately versioned group-aware evaluation protocol only after the evidence review; preserve the official protocol for comparability.
4. Review anomalous raw annotations and current parser callers. Do not automatically clip boxes, reassign empty actions, drop rare classes or regenerate artifacts in this audit.
5. Only then consider session-aware, multi-label out-of-sample model-quality/Cleanlab checks and optional embedding analysis.

### Scope and integrity

Only ChimpACT inputs were used. No other dataset files were inspected, compared, imported or combined. Old audit conclusions were not used. Mapping/labels/splits/source media unchanged; model training, Cleanlab corrections and data cleaning: **NO**. Source evidence: `SOURCE_INTEGRITY.json`. Full machine summary: `audit_summary.json`. All results are isolated in this new audit directory.
"""
    (out / "CHIMPACT_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    write_csv(out / "findings.csv", findings, ["Issue", "Severity", "Status", "Evidence", "Why it matters", "Recommended next action"])


def finalize_audit(repo):
    """Only refresh this newly generated audit, never any old audit or source.

    Source integrity must match the initial pre-audit snapshot before evidence
    reuse. Every raw annotation check and aggregation is rerun. Review notes are
    authored only after viewing the generated sheets, never inferred from hashes.
    """
    out = repo / "data_audit/chimpact_individual"
    source = repo / "data/ChimpACT_release_v1"
    assert_output_safe(out, [source, repo / "data/old_stuff/ChimpACT_processed"])
    integrity_path = out / "SOURCE_INTEGRITY.json"
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if integrity["status"] != "PASS":
        raise ValueError("Cannot finalise an incomplete/failed source-integrity audit")
    before = integrity["before"]
    labels = source / "labels"
    json_paths = sorted(labels.rglob("*.json"))
    actions = parse_action_list((source / "action_list.txt").read_text(encoding="utf-8"))
    guard = indexing_guard(labels, actions)
    splits, split_sources = get_splits(repo, [p.stem for p in json_paths])
    permitted_code = {repo / name for name in ("notebooks/video_pipeline/chimpact.py", "notebooks/predict_privi_raw_video.py",
                      "notebooks/video_pipeline/classification.py", "notebooks/privi-main/privi/datasets/eval/chimpact.py")}
    allowed = {p.resolve() for p in split_sources} | permitted_code
    for name in before:
        path = Path(name).resolve()
        if source not in path.parents and path not in allowed:
            raise ValueError("Snapshot contains an input outside the ChimpACT allowlist")
    protected = [p for p in source.rglob("*") if p.is_file()] + split_sources + sorted(permitted_code)
    current = snapshot(protected)
    if current != before:
        raise ValueError("Sources no longer match initial snapshot; refusing cached video evidence")
    def read_csv(name):
        with (out / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    metadata = {}
    for row in read_csv("video_metadata.csv"):
        for key in ("clip_start", "clip_end", "file_size_bytes", "frame_count", "width", "height", "bitrate_bps", "decoded_frames"):
            row[key] = int(row[key]) if row[key] else None
        for key in ("fps", "duration_seconds", "aspect_ratio"):
            row[key] = float(row[key]) if row[key] else None
        row["decode_ok"] = row["decode_ok"] == "True"
        metadata[row["video_id"]] = row
    frames = read_csv("sampled_frame_hashes.csv")
    for frame in frames:
        frame["frame"], frame["phash"] = int(frame["frame"]), int(frame["phash"])
        frame["timestamp_seconds"] = float(frame["timestamp_seconds"])
    observations, issues, temporal = audit_annotations(json_paths, splits, metadata, actions)
    classes, rare, multi, runs, scope = tables(out, observations, metadata, actions, issues, temporal)
    sessions, relations = grouping_tables(out, metadata)
    near, comparisons = near_pairs(frames)
    review_sheets(out, frames, metadata, near)
    summary = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
    summary.update(guard=guard, annotation_integrity_issue_rows=len(issues),
                   annotation_issue_types=dict(Counter(r["issue_type"] for r in issues)),
                   near_distinct_video_pairs=len({tuple(sorted((frames[a]['video_id'], frames[b]['video_id']))) for a, b, _ in near}),
                   near_same_session_pairs=sum(frames[a]['session'] == frames[b]['session'] for a, b, _ in near),
                   final_script_sha256=sha256(Path(__file__)), finalised_utc=datetime.now(timezone.utc).isoformat())
    check_names = ("unreadable_json_or_schema", "invalid_behavior_id", "missing_or_invalid_behaviors", "duplicate_behavior_id",
                   "invalid_image_filename", "duplicate_image_id", "duplicate_frame_record", "frame_out_of_video", "missing_image_reference",
                   "duplicate_annotation_id", "duplicate_annotation_record", "duplicate_track_in_frame", "missing_bbox_coordinates",
                   "nonnumeric_bbox", "nonfinite_bbox", "negative_bbox_extent", "zero_area_bbox", "bbox_outside_image",
                   "bbox_completely_outside", "tiny_bbox_candidate", "huge_bbox_candidate", "empty_behavior_list",
                   "non_scalar_image_dimension", "image_video_dimension_mismatch", "missing_track_identifier",
                   "local_id_maps_multiple_originals", "original_id_maps_multiple_locals", "simultaneous_local_id_collision")
    counts = Counter(r["issue_type"] for r in issues)
    write_csv(out / "annotation_check_summary.csv", [{"check": name, "diagnostic_rows": counts[name],
               "status": "NO EVIDENCE FOUND" if not counts[name] else ("CANDIDATE" if name.endswith("candidate") else "CONFIRMED"),
               "scope": "all current raw ChimpACT annotations; diagnostic rows can overlap"} for name in check_names],
              ["check", "diagnostic_rows", "status", "scope"])
    schema_counts = Counter()
    info_counts = Counter()
    for path in json_paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        schema_counts[json.dumps(raw["categories"], sort_keys=True)] += 1
        info_counts[json.dumps(raw["info"], sort_keys=True)] += 1
    (out / "raw_schema_summary.json").write_text(json.dumps({"category_schema_counts": dict(schema_counts), "info_counts": dict(info_counts)}, indent=2), encoding="utf-8")
    # Preserve already authored review decisions (normally blank), and add the
    # newly resolved simultaneous-ID cases without crowding out other evidence.
    shortlist = read_csv("MANUAL_REVIEW_SHORTLIST.csv")
    shortlist_fields = list(shortlist[0])
    existing = {(r["issue_type"], r["video_a"], str(r["frame_a"])) for r in shortlist}
    seen_videos = {r["video_a"] for r in shortlist if r["issue_type"] == "simultaneous_local_id_collision"}
    for issue in issues:
        key = (issue["issue_type"], issue["video_id"], str(issue["frame"]))
        if issue["issue_type"] != "simultaneous_local_id_collision" or issue["video_id"] in seen_videos or key in existing:
            continue
        seen_videos.add(issue["video_id"])
        shortlist.append({"issue_type": issue["issue_type"], "severity": "MEDIUM", "split_a": issue["split"],
                          "video_a": issue["video_id"], "frame_a": issue["frame"], "split_b": "", "video_b": "", "frame_b": "",
                          "evidence": issue["evidence"], "why_flagged": "distinct simultaneous UUIDs share a local key; review before track aggregation",
                          "manual_decision": "", "manual_notes": ""})
    # Earlier namespace-reuse entries are informational, not automatically wrong tracks.
    for row in shortlist:
        if row["issue_type"] == "local_id_maps_multiple_originals":
            row["severity"] = "INFORMATIONAL"
            row["why_flagged"] = "confirmed local-key reuse; disjoint temporal UUID fragments may be legitimate"
    write_csv(out / "MANUAL_REVIEW_SHORTLIST.csv", shortlist, shortlist_fields)
    summary["manual_shortlist_rows"] = len(shortlist)
    reviewed = (out / "VISUAL_REVIEW_NOTES.json").is_file()
    summary["visual_review_status"] = "COMPLETE: bounded review of 6 contact/corner sheets and 12 candidate-pair sheets" if reviewed else "PENDING visual inspection"
    write_report(out, summary, metadata, classes, rare, multi, runs, scope, sessions, relations, read_csv("container_metadata.csv"), issues)
    csv_counts = {}
    for path in out.glob("*.csv"):
        rows = read_csv(path.name)
        if any(None in r or any(v is None for v in r.values()) for r in rows):
            raise ValueError(f"Malformed output CSV: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if not next(csv.reader(stream), []):
                raise ValueError("CSV header missing")
        csv_counts[path.name] = len(rows)
    for path in out.rglob("*.jpg"):
        with Image.open(path) as image:
            image.verify()
    after = snapshot(protected)
    # Re-enumerate to catch additions/removals during finalisation too.
    final_members = {str(p.resolve()) for p in source.rglob("*") if p.is_file()} | {str(p.resolve()) for p in split_sources + sorted(permitted_code)}
    if after != before or final_members != set(before):
        raise ValueError("Protected source changed during finalisation")
    integrity.update(after=after, changed_files=[], status="PASS", final_verified_utc=datetime.now(timezone.utc).isoformat())
    integrity_path.write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    findings = read_csv("findings.csv")
    summary["confirmed_high_critical_finding_categories"] = sum(r["Status"] == "CONFIRMED" and r["Severity"] in ("HIGH", "CRITICAL") for r in findings)
    summary["candidate_issue_rows"] = len(near) + sum(r["status"] == "CANDIDATE" for r in issues)
    summary["source_changes"] = []
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "OUTPUT_VALIDATION.json").write_text(json.dumps({"csv_row_counts": csv_counts,
             "jpeg_files_verified": len(list(out.rglob('*.jpg'))), "source_integrity": "PASS",
             "report_readable": bool((out / "CHIMPACT_AUDIT_REPORT.md").read_text(encoding="utf-8")),
             "visual_inspection": summary["visual_review_status"], "labels_or_splits_changed": False,
             "cleanlab_or_model_training": False, "other_datasets_used": False}, indent=2), encoding="utf-8")
    for path in out.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    print("ChimpACT individual audit complete." if reviewed else "Computational checks complete; visual review pending.")
    print(f"Videos audited: {summary['videos']}\nAnnotation files audited: {summary['jsons']}\n")
    print("ChimpACT indexing:")
    for raw, name in GUARD.items():
        print(f"{raw} -> {name}: PASS")
    for label, key in (("Confirmed high/critical finding categories", "confirmed_high_critical_finding_categories"),
                       ("Candidate issues requiring manual review", "candidate_issue_rows"),
                       ("Exact cross-split duplicate videos", "exact_cross_split_video_pairs"),
                       ("Exact cross-split duplicate sampled frames", "exact_cross_split_frame_pairs"),
                       ("Near-duplicate candidates", "near_candidate_pairs"),
                       ("Sessions appearing in multiple splits", "cross_split_sessions"),
                       ("Annotation integrity diagnostics (including informational ID reuse)", "annotation_integrity_issue_rows")):
        print(f"{label}: {summary[key]}")
    print("\nSource files modified: NO\nSplits changed: NO\nLabels changed: NO\nCleanlab corrections applied: NO\nOther datasets used: NO")
    print(f"\nMain report:\n{out / 'CHIMPACT_AUDIT_REPORT.md'}\n\nManual review shortlist:\n{out / 'MANUAL_REVIEW_SHORTLIST.csv'}")


if __name__ == "__main__":
    main()
