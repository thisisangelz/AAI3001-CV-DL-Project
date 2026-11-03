"""Optional decoded-media QA; outputs stay inside the merge workspace.

Requires PyAV and Pillow in the notebook kernel. Nothing here automatically
approves annotations, modifies sources, or changes split assignments.
"""
from __future__ import annotations

import collections
from fractions import Fraction
import json
from pathlib import Path
import sqlite3

from merge_core import require, sha_bytes
from merge_build import read_build_table, write_json, within


def decoded_images(path, metadata, indices):
    """Seek by timestamp, then verify the actual decoded presentation time.

    The sample-table timestamps are relative to the first presentation frame;
    PyAV may expose an edit-adjusted origin. Match relative times explicitly.
    This is a QA utility, not a recommended per-sample training hot loop.
    """
    try:
        import av
    except ImportError as exc:
        raise ImportError("Optional visual QA needs av and pillow in this kernel; the canonical build does not.") from exc
    pts = json.loads(metadata["pts_json"])
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        first = next(container.decode(video=0))
        require(first.pts is not None, "Decoder did not supply presentation timestamps")
        origin = first.pts * first.time_base
        require((first.width, first.height) == (metadata["width"], metadata["height"]), "Decoded dimensions disagree")
        for index in sorted(set(indices)):
            relative = Fraction(pts[index], metadata["timescale"])
            if index == 0:
                yield index, first.to_image()
                continue
            container.seek(int((origin + relative) / stream.time_base), stream=stream, backward=True)
            matched = False
            for frame in container.decode(video=0):
                require(frame.pts is not None, "Decoded frame without PTS")
                actual = frame.pts * frame.time_base - origin
                if actual == relative:
                    yield index, frame.to_image()
                    matched = True
                    break
                if actual > relative:
                    break
            require(matched, f"Decoded PTS mismatch at native frame {index}; do not approve alignment")


def render_frame(result, data_root, selected_frame_uid):
    """Render native/effective boxes and labels, including sparse empty frames."""
    from PIL import ImageDraw
    rows = read_build_table(result, """SELECT v.*,f.frame_index,f.frame_uid,f.annotation_scope
      FROM frames f JOIN videos v USING(video_uid) WHERE f.frame_uid=?""", (selected_frame_uid,))
    require(len(rows) == 1, "Choose an explicit frame_uid from the review queue")
    meta = rows[0]
    annotations = read_build_table(result, """SELECT instance_uid,track_uid,bbox_xyxy_json,native_labels_json
      FROM instances WHERE frame_uid=? AND deleted=0 ORDER BY instance_uid""", (selected_frame_uid,))
    _, image = next(decoded_images(Path(data_root) / meta["relative_path"], meta, [meta["frame_index"]]))
    draw = ImageDraw.Draw(image)
    for annotation in annotations:
        box = json.loads(annotation["bbox_xyxy_json"])
        if box is None:
            continue
        draw.rectangle(box, outline="#00ff66", width=3)
        label = ", ".join(json.loads(annotation["native_labels_json"])) or "behavior unannotated"
        local = (annotation["track_uid"] or "unknown").split("/t:")[-1]
        text = f"{local[:12]} | {label}"
        draw.text((box[0] + 2, max(0, box[1] - 12)), text, fill="#ffffff", stroke_width=1, stroke_fill="#000000")
    draw.text((8, 8), f"frame {meta['frame_index']} | {meta['annotation_scope']}", fill="#ffff00", stroke_width=1, stroke_fill="#000000")
    workspace = Path(result["output_dir"]).parent.parent
    target = within(workspace / "reviews" / result["build_id"] / (sha_bytes(selected_frame_uid.encode())[:24] + ".png"), workspace)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return target


def render_window(result, data_root, window_uid):
    """A contact sheet for checking that the target stays inside all 16 crops."""
    from PIL import Image, ImageDraw
    rows = read_build_table(result, """SELECT v.*,w.sample_indices_json,w.crop_xyxy_json,w.anchor_frame,w.instance_uid
      FROM windows w JOIN videos v USING(video_uid) WHERE w.window_uid=? AND w.geometry_eligible=1""", (window_uid,))
    require(len(rows) == 1, "Choose a geometry-eligible window UID")
    meta = rows[0]
    indices, crop = json.loads(meta["sample_indices_json"]), json.loads(meta["crop_xyxy_json"])
    images = dict(decoded_images(Path(data_root) / meta["relative_path"], meta, indices))
    tile, label_height, cols = 160, 22, 4
    sheet = Image.new("RGB", (cols * tile, ((len(indices) + cols - 1) // cols) * (tile + label_height)), "black")
    draw = ImageDraw.Draw(sheet)
    for i, index in enumerate(indices):
        image = images[index].crop(tuple(crop)).resize((tile, tile))
        x, y = i % cols * tile, i // cols * (tile + label_height)
        sheet.paste(image, (x, y))
        suffix = " TARGET" if index == meta["anchor_frame"] else ""
        draw.text((x + 3, y + tile + 3), f"{i}: frame {index}{suffix}", fill="white")
    workspace = Path(result["output_dir"]).parent.parent
    target = within(workspace / "reviews" / result["build_id"] / (window_uid + "_crop_strip.png"), workspace)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)
    return target


def perceptual_candidates(result, data_root, maximum_distance=6):
    """Five PTS-verified dHash thumbnails/video; candidates need human review.

    Similar backgrounds can trigger matches; brief overlaps can be missed.
    Never treat a zero-candidate result as proof of event independence.
    """
    require(0 <= maximum_distance <= 7, "8 hash bands support thresholds up to 7")
    videos = read_build_table(result, "SELECT * FROM videos ORDER BY video_uid")
    thumbnails = []
    for video in videos:
        count = video["frame_count"]
        indices = sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})
        for index, image in decoded_images(Path(data_root) / video["relative_path"], video, indices):
            pixels = list(image.convert("L").resize((9, 8)).getdata())
            value = 0
            for y in range(8):
                for x in range(8):
                    value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
            thumbnails.append({"video_uid": video["video_uid"], "split": video["split"], "frame": index, "hash": value})
    buckets, checked, matches = collections.defaultdict(list), set(), []
    for i, current in enumerate(thumbnails):
        candidates = set()
        for band in range(8):
            candidates.update(buckets[band, (current["hash"] >> (8 * band)) & 255])
        for j in sorted(candidates):
            previous = thumbnails[j]
            if previous["split"] == current["split"] or previous["video_uid"] == current["video_uid"]:
                continue
            pair = previous["video_uid"], current["video_uid"]
            distance = (previous["hash"] ^ current["hash"]).bit_count()
            if distance <= maximum_distance:
                matches.append({"left_video": previous["video_uid"], "left_frame": previous["frame"],
                                "right_video": current["video_uid"], "right_frame": current["frame"],
                                "distance": distance})
        for band in range(8):
            buckets[band, (current["hash"] >> (8 * band)) & 255].append(i)
    matches.sort(key=lambda row: (row["distance"], row["left_video"], row["right_video"], row["left_frame"], row["right_frame"]))
    workspace = Path(result["output_dir"]).parent.parent
    target = within(workspace / "reviews" / result["build_id"] / "perceptual_candidates.json", workspace)
    write_json(target, {"method": "5 presentation-timed 64-bit dHash thumbnails per video; cross-split only",
                        "distance_threshold": maximum_distance, "certifies_event_independence": False,
                        "requires_human_review": True, "matches": matches})
    return target
