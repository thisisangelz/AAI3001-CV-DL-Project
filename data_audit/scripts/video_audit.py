"""Read video metadata, sample unchanged pixels, and create inspection sheets."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import AUDIT, ROOT, clip_info, relative, write_csv, write_json


def sample_indices(frame_count: int, count: int = 10) -> list[int]:
    """Use equally spaced interior indices, avoiding endpoints when possible."""
    if frame_count <= 0:
        return []
    if frame_count <= 2:
        return list(range(frame_count))
    return sorted(set(int(round(x)) for x in np.linspace(0, frame_count - 1, count + 2)[1:-1]))


def pixel_hash(rgb: np.ndarray) -> str:
    prefix = struct.pack(">III", rgb.shape[0], rgb.shape[1], rgb.shape[2])
    return hashlib.sha256(prefix + np.ascontiguousarray(rgb).tobytes()).hexdigest()


def perceptual_hashes(rgb: np.ndarray) -> tuple[str, str]:
    """Hash copies only; saved sampled PNGs retain all original RGB pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    bits[0] = False  # Ignore the brightness/DC coefficient.
    phash = sum(int(bit) << i for i, bit in enumerate(bits))
    dh = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = sum(int(bit) << i for i, bit in enumerate((dh[:, 1:] > dh[:, :-1]).flatten()))
    return f"{phash:016x}", f"{dhash:016x}"


def _mp4_metadata(path: Path) -> dict:
    """Extract a limited set of MP4 atoms without downloading a metadata tool.

    Does not decode free-form metadata as instructions. Container timestamps
    are technical timestamps and are not assumed to be recording dates.
    """
    result = {"method": "limited_mp4_atom_reader", "available": False}
    size = path.stat().st_size
    containers = {b"moov", b"udta", b"meta", b"ilst", b"\xa9too", b"\xa9day"}
    def walk(handle, start, end, depth=0, parent=b""):
        if depth > 8:
            return
        cursor = start
        while cursor + 8 <= end:
            handle.seek(cursor)
            header = handle.read(8)
            if len(header) < 8:
                break
            atom_size, kind = struct.unpack(">I4s", header)
            head = 8
            if atom_size == 1:
                raw = handle.read(8)
                if len(raw) < 8:
                    break
                atom_size, head = struct.unpack(">Q", raw)[0], 16
            elif atom_size == 0:
                atom_size = end - cursor
            if atom_size < head or cursor + atom_size > end:
                break
            payload = cursor + head
            if kind == b"ftyp":
                result["major_brand"] = handle.read(4).decode("latin1")
                result["available"] = True
            elif kind == b"mvhd":
                handle.seek(payload)
                data = handle.read(min(40, atom_size - head))
                version = data[0] if data else -1
                if version == 0 and len(data) >= 20:
                    creation, modification, scale, duration = struct.unpack(">IIII", data[4:20])
                elif version == 1 and len(data) >= 32:
                    creation, modification, scale, duration = struct.unpack(">QQIQ", data[4:32])
                else:
                    cursor += atom_size
                    continue
                epoch = datetime(1904, 1, 1, tzinfo=timezone.utc)
                for name, value in (("creation_time", creation), ("modification_time", modification)):
                    try:
                        result[name] = (epoch + timedelta(seconds=value)).isoformat() if value else None
                    except OverflowError:
                        result[name] = f"unrepresentable:{value}"
                result["container_timescale"] = scale
                result["container_duration"] = duration / scale if scale else None
            elif kind in containers:
                walk(handle, payload + (4 if kind == b"meta" else 0), cursor + atom_size, depth + 1, kind)
            elif kind == b"data" and parent in {b"\xa9too", b"\xa9day"}:
                handle.seek(payload + 8)
                text = handle.read(min(atom_size - head - 8, 4096)).decode("utf-8", errors="replace").strip("\x00")
                result["encoder" if parent == b"\xa9too" else "date_tag"] = text
            cursor += atom_size
    try:
        with path.open("rb") as handle:
            walk(handle, 0, size)
    except (OSError, ValueError, struct.error) as exc:
        result["error"] = str(exc)
    return result


def inventory_videos(inputs: dict) -> tuple[list[dict], list[dict]]:
    rows, issues, metadata = [], [], {}
    ffprobe = shutil.which("ffprobe")
    for index, (stem, path) in enumerate(inputs["videos"].items(), 1):
        capture = cv2.VideoCapture(str(path))
        try:
            opened = capture.isOpened()
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            code = int(capture.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((code >> (8 * i)) & 255) for i in range(4)).strip("\x00")
        finally:
            capture.release()
        tags = _mp4_metadata(path)
        if ffprobe:
            try:
                probe = subprocess.run([ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=30)
                tags["ffprobe"] = json.loads(probe.stdout)
            except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
                tags["ffprobe_error"] = str(exc)
        metadata[stem] = tags
        session, start, end = clip_info(stem)
        row = {"video_id": stem, "filename": path.name, "relative_path": relative(path), "split": inputs["splits"][stem], "split_source": inputs["inventory"]["split_source"], "recording_session": session, "clip_start": start, "clip_end": end, "duration": count / fps if fps > 0 else None, "fps": fps, "frame_count": count, "width": width, "height": height, "resolution": f"{width}x{height}", "codec": codec, "file_size": path.stat().st_size, "container_brand": tags.get("major_brand"), "creation_time": tags.get("creation_time"), "encoder": tags.get("encoder"), "opened": opened}
        rows.append(row)
        if not opened or count <= 0 or fps <= 0 or width <= 0 or height <= 0:
            issues.append({"video_id": stem, "issue": "invalid_video_metadata", "details": row})
        if index % 25 == 0:
            print(f"metadata: {index}/{len(inputs['videos'])}", flush=True)
    write_csv(AUDIT / "manifests/video_manifest.csv", rows)
    write_json(AUDIT / "split_reports/container_metadata.json", {"ffprobe_available": bool(ffprobe), "scope": "Limited MP4 atoms plus OpenCV unless ffprobe is available; absent tags remain unknown.", "videos": metadata})
    return rows, issues


def sample_frames(videos: list[dict], *, count=10, phase="primary", selected_videos: set[str] | None = None, existing: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    rows, issues = [], []
    already = {(r["video_id"], int(r["frame_index"])): r for r in (existing or [])}
    work = [r for r in videos if selected_videos is None or r["video_id"] in selected_videos]
    for index, video in enumerate(work, 1):
        path = ROOT / video["relative_path"]
        capture = cv2.VideoCapture(str(path))
        try:
            for frame in sample_indices(video["frame_count"], count):
                if (video["video_id"], frame) in already:
                    rows.append({**already[video["video_id"], frame], "phase": phase})
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, bgr = capture.read()
                actual_after = capture.get(cv2.CAP_PROP_POS_FRAMES)
                if not ok:
                    issues.append({"video_id": video["video_id"], "frame": frame, "issue": "frame_decode_failed"})
                    continue
                if abs(actual_after - (frame + 1)) > 0.5:
                    issues.append({"video_id": video["video_id"], "frame": frame, "issue": "unexpected_decoder_frame_position", "actual_position": actual_after})
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                target = AUDIT / "sampled_frames" / video["split"] / video["recording_session"] / f"{video['video_id']}__f{frame:06d}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(target, compress_level=3)
                phash, dhash = perceptual_hashes(rgb)
                rows.append({"image_filename": relative(target), "source_video": path.name, "video_id": video["video_id"], "split": video["split"], "recording_session": video["recording_session"], "frame_index": frame, "timestamp": frame / video["fps"] if video["fps"] else None, "width": rgb.shape[1], "height": rgb.shape[0], "pixel_sha256": pixel_hash(rgb), "phash64": phash, "dhash64": dhash, "pixel_standard_deviation": float(rgb.std()), "phase": phase})
        finally:
            capture.release()
        if index % 10 == 0 or index == len(work):
            print(f"{phase} sampling: {index}/{len(work)} videos, {len(rows)} samples", flush=True)
    return rows, issues


def make_grid(rows: list[dict], path: Path, title: str, *, columns=3) -> None:
    if not rows:
        return
    tile_w, tile_h = 360, 340
    nrows = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, nrows * tile_h + 40), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), title, fill="black")
    for index, row in enumerate(rows):
        with Image.open(ROOT / row["image_filename"]) as original:
            preview = original.copy()
            preview.thumbnail((tile_w - 12, 265))
        x, y = (index % columns) * tile_w, (index // columns) * tile_h + 40
        sheet.paste(preview, (x + 6, y + 4))
        label = f"{row['split']} frame {row['frame_index']}\n{row['video_id']}"
        # Wrap filenames to keep them readable in exported contact sheets.
        wrapped = "\n".join(label[i:i + 48] for i in range(0, len(label), 48))
        draw.text((x + 6, y + 271), wrapped, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def inspection_grids(samples: list[dict], session_rows: list[dict], duplicate_pairs: list[dict]) -> None:
    folder = AUDIT / "sampled_frames/inspection_grids"
    for split in ("train", "val", "test"):
        candidates = [r for r in samples if r["split"] == split]
        grouped = {}
        for r in candidates:
            grouped.setdefault(r["video_id"], []).append(r)
        representatives = [items[len(items)//2] for items in grouped.values()]
        chosen = [representatives[i] for i in sample_indices(len(representatives), 12)]
        make_grid(chosen, folder / f"{split}_examples.png", f"{split}: representative original samples (thumbnails only here)")
    for session in session_rows:
        if session["split_count"] < 2:
            continue
        chosen = []
        for split in ("train", "val", "test"):
            part = [r for r in samples if r["recording_session"] == session["recording_session"] and r["split"] == split]
            if part:
                chosen.extend(part[i] for i in sample_indices(len(part), 3))
        make_grid(chosen, folder / f"session__{session['recording_session']}.png", f"Shared session: {session['recording_session']}")
    lookup = {r["image_filename"]: r for r in samples}
    for index, pair in enumerate(sorted(duplicate_pairs, key=lambda p: (not p["cross_split"], p["phash_distance"]))[:12], 1):
        chosen = [lookup[p] for p in (pair["frame_a"], pair["frame_b"]) if p in lookup]
        make_grid(chosen, folder / f"near_duplicate_{index:02d}.png", f"Near duplicate candidate: pHash distance {pair['phash_distance']}", columns=2)
