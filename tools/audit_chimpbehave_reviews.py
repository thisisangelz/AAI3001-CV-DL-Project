"""Inspect submitted ChimpBehave reviews without modifying sources or splits.

Run with the existing cvdl Python and --previews for decoded overlay samples.
Dense Label Studio counts are provisional interpolation, not review approvals.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/chimp_merge_v3"))
from merge_core import apply_corrections, clipped_box, native_records  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def pixels(point, video):
    return [point["x"] * video["width"] / 100, point["y"] * video["height"] / 100,
            (point["x"] + point["width"]) * video["width"] / 100,
            (point["y"] + point["height"]) * video["height"] / 100]


def expand_region(region):
    """Provisional linear interpolation, with disabled keys ending visibility.

    LS frame positions in THESE exports are 1..N; output indices are 0..N-1.
    Last enabled key is held through framesCount. No approval is inferred.
    """
    value = region["value"]
    seq = value.get("sequence", [])
    result = {}
    for position, first in enumerate(seq):
        if not first.get("enabled", True):
            continue
        second = seq[position + 1] if position + 1 < len(seq) else None
        stop = second["frame"] if second else value["framesCount"] + 1
        for frame in range(first["frame"], stop):
            alpha = (frame - first["frame"]) / (second["frame"] - first["frame"]) if second else 0
            point = {name: first[name] + alpha * (second[name] - first[name]) if second else first[name]
                     for name in ("x", "y", "width", "height")}
            result[frame - 1] = point
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", action="store_true")
    parser.add_argument("--motion-checks", action="store_true")
    args = parser.parse_args()
    incoming = ROOT / "data/chimp_merge_v4"
    output = ROOT / "docs/chimpbehave_review_audit"
    output.mkdir(parents=True, exist_ok=True)
    base = ROOT / "data/chimp_merge_v3"
    build = base / read(base / "CURRENT.json")["relative_build_path"]
    db = sqlite3.connect((build / "manifest.sqlite").as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    videos = {row["video_uid"]: dict(row) for row in db.execute("SELECT * FROM videos")}
    summary = {"reference_build": build.name, "inputs": {p.name: digest(p) for p in sorted(incoming.glob("*.json"))},
               "scope": "Read-only audit; submissions not applied to frozen dataset; no splits changed."}
    summary["reference_sources"] = [dict(row) for row in db.execute("""
        SELECT source_id, count(*) videos, count(distinct source_group) recording_groups,
               sum(frame_count) video_frames, sum(duration_seconds) seconds
        FROM videos GROUP BY source_id""")]
    summary["reference_detector_frames"] = [dict(row) for row in db.execute("""
        SELECT source_id, split, count(*) annotated_frames, sum(detector_eligible) native_eligible_frames,
               sum(detector_approved) human_approved_frames, sum(explicit_empty) empty_frames
        FROM frames JOIN videos USING(video_uid) GROUP BY source_id, split""")]
    summary["reference_detector_instances"] = [dict(row) for row in db.execute("""
        SELECT source_id, count(*) valid_boxes FROM instances JOIN frames USING(frame_uid)
        JOIN videos USING(video_uid) WHERE detector_eligible=1 AND bbox_valid=1 AND deleted=0 GROUP BY source_id""")]

    patches = read(incoming / "friend1_corrections.json")["patches"]
    reviews = read(incoming / "friend1_reviews.json")
    by_video = collections.defaultdict(list)
    for patch in patches:
        by_video[patch["video_uid"]].append(patch)
    friend1 = {"patches": len(patches), "operations": dict(collections.Counter(p["operation"] for p in patches)),
               "videos_touched": len(by_video), "duplicate_patch_ids": len(patches) - len({p["patch_id"] for p in patches}),
               "review_frame_entries": len(reviews["frames"]), "apply_errors": [], "invalid_boxes": [],
               "track_collision_frames": [], "hash_mismatches": [], "review_approval_mismatches": [],
               "added_instances_without_track": sum(p["operation"] == "add_instance" and p.get("track_local_id") is None for p in patches),
               "added_instance_labels": dict(collections.Counter(str(p.get("native_labels")) for p in patches if p["operation"] == "add_instance")),
               "changed_fields": dict(collections.Counter(k for p in patches for k in p.get("changes", {})))}
    f1_rows, f1_states, overlaps = [], {}, []
    for uid, these in sorted(by_video.items()):
        video = videos[uid]
        extra = json.loads(video["extra_json"])
        annotation = ROOT / "data" / video["annotation_path"]
        if digest(annotation) != video["annotation_sha256"]:
            friend1["hash_mismatches"].append(uid)
        spec = {"source": "chimpbehave", "video_uid": uid, "annotation": annotation,
                "annotation_sha256": digest(annotation), **extra}
        frames, instances, _ = native_records(spec, video)
        try:
            apply_corrections(spec, video, frames, instances, these)
        except (ValueError, KeyError, AssertionError) as error:
            friend1["apply_errors"].append({"video_uid": uid, "error": str(error)})
            continue
        f1_states[uid] = (frames, instances)
        groups = collections.defaultdict(list)
        for item in instances:
            if item["deleted"]:
                continue
            groups[item["frame_index"]].append(item)
            box, fraction = clipped_box(item["bbox_xyxy"], video["width"], video["height"])
            if box is None:
                friend1["invalid_boxes"].append(item["instance_uid"])
        collisions = 0
        for index, items in groups.items():
            tracks = collections.Counter(x["track_local_id"] for x in items if x["track_local_id"] is not None)
            if max(tracks.values(), default=0) > 1:
                friend1["track_collision_frames"].append(f"{uid}/f{index:07d}")
                collisions += 1
            for i, first in enumerate(items):
                for second in items[i + 1:]:
                    score = iou(first["bbox_xyxy"], second["bbox_xyxy"])
                    if score >= 0.6:
                        overlaps.append({"friend": "friend1", "video_id": video["native_video_id"],
                                         "frame_index": index, "iou": round(score, 6),
                                         "first_id": first["instance_uid"], "second_id": second["instance_uid"]})
        covered = {i for i, f in frames.items() if f["scope"] == "full_scene_reviewed"}
        approved = set()
        for index in covered:
            frame_uid = f"{uid}/f{index:07d}"
            approval = reviews["frames"].get(frame_uid, {})
            if approval.get("alignment_approved") is True and approval.get("full_scene_approved") is True:
                approved.add(index)
            else:
                friend1["review_approval_mismatches"].append(frame_uid)
        affected = {p.get("frame_index", int(p["instance_uid"].split("/f")[1].split("/")[0]) if "instance_uid" in p else -1) for p in these}
        f1_rows.append({"video_id": video["native_video_id"], "parent_recording": video["source_group"].split("/")[-1],
                        "existing_split": video["split"], "total_video_frames": video["frame_count"],
                        "patches": len(these), "frames_with_any_patch": len(affected),
                        "add_boxes": sum(p["operation"] == "add_instance" for p in these),
                        "full_scene_coverage_frames": len(covered), "approved_full_scene_frames": len(approved),
                        "boxes_in_approved_frames": sum(len(groups[i]) for i in approved),
                        "track_collision_frames": collisions})
    friend1["totals"] = {field: sum(r[field] for r in f1_rows) for field in (
        "total_video_frames", "frames_with_any_patch", "add_boxes", "full_scene_coverage_frames",
        "approved_full_scene_frames", "boxes_in_approved_frames")}
    friend1["unique_parent_recordings"] = len({r["parent_recording"] for r in f1_rows})
    summary["friend1"] = friend1
    write_csv(output / "friend1_by_video.csv", f1_rows)

    # Prefer the later export per video, keeping duplicate detection explicit.
    unique, duplicates, exports = {}, [], []
    for path in sorted(incoming.glob("friend2*.json")):
        tasks = read(path)
        exports.append({"file": path.name, "tasks": len(tasks),
                        "submitted_non_cancelled": sum(any(not a.get("was_cancelled") for a in t.get("annotations", [])) for t in tasks)})
        for task in tasks:
            uid = "chimpbehave/" + task["data"]["original_video_id"]
            if uid in unique:
                previous = unique[uid][1]
                duplicates.append({"video_uid": uid, "annotation_results_identical":
                                   previous["annotations"] == task["annotations"],
                                   "result_content_identical": [a["result"] for a in previous["annotations"]] ==
                                   [a["result"] for a in task["annotations"]]})
            unique[uid] = (path.name, task)
    friend2 = {"exports": exports, "unique_videos": len(unique), "duplicates": duplicates,
               "issues": [], "action_values": {}, "notes": [], "action_label_count_histogram": {},
               "keyframe_geometry_flags": collections.Counter(), "result_origins": collections.Counter(),
               "alignment_ious": {}, "identical_region_pairs": [], "metadata_errors": []}
    actions, action_counts = collections.Counter(), collections.Counter()
    f2_rows, f2_states, alignment = [], {}, collections.defaultdict(list)
    for uid, (filename, task) in sorted(unique.items()):
        video = videos[uid]
        data = task["data"]
        if data["frame_count"] != video["frame_count"] or data["fps"] != video["fps_num"] / video["fps_den"]:
            friend2["metadata_errors"].append(uid)
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if len(annotations) != 1:
            friend2["issues"].append({"video_uid": uid, "noncancelled_annotations": len(annotations)})
            continue
        annotation = annotations[0]
        result = annotation["result"]
        regions = [r for r in result if r["type"] == "videorectangle"]
        choices = {r["id"]: r["value"].get("choices", []) for r in result if r["type"] == "choices" and r["from_name"] == "action"}
        frame_boxes = collections.defaultdict(list)
        keyframes, explicit_frames = 0, set()
        unknown, missing_action = 0, 0
        for r in result:
            friend2["result_origins"][r.get("origin", "missing")] += 1
            if r["type"] == "textarea":
                friend2["notes"].append({"video_id": video["native_video_id"], "region_id": r["id"],
                                         "text": r["value"].get("text", [])})
        native = read(ROOT / "data" / video["annotation_path"])
        native_boxes = {int(row["frame_id"]): row["track_bboxes"][0][0][1:5] for row in native}
        for i, region in enumerate(regions):
            value, rid = region["value"], region["id"]
            labels = choices.get(rid, [])
            actions.update(labels)
            action_counts[len(labels)] += 1
            unknown += labels == ["unknown"]
            missing_action += rid not in choices
            seq = value.get("sequence", [])
            keyframes += len(seq)
            explicit_frames.update(p["frame"] - 1 for p in seq)
            frames = [p["frame"] for p in seq]
            if frames != sorted(set(frames)):
                friend2["issues"].append({"video_uid": uid, "region_id": rid, "issue": "unsorted_or_duplicate_keys"})
            for point in seq:
                if not 1 <= point["frame"] <= data["frame_count"]:
                    friend2["keyframe_geometry_flags"]["frame_outside_1_to_N"] += 1
                if abs(point.get("time", point["frame"] / data["fps"]) - point["frame"] / data["fps"]) > 1e-5:
                    friend2["keyframe_geometry_flags"]["unexpected_time"] += 1
                if point.get("rotation", 0):
                    friend2["keyframe_geometry_flags"]["rotation"] += 1
                box = pixels(point, video)
                if not all(math.isfinite(x) for x in box) or point["width"] <= 0 or point["height"] <= 0:
                    friend2["keyframe_geometry_flags"]["invalid_size_or_nonfinite"] += 1
                if point["x"] < -1e-5 or point["y"] < -1e-5 or point["x"] + point["width"] > 100.00001 or point["y"] + point["height"] > 100.00001:
                    friend2["keyframe_geometry_flags"]["extends_outside_image"] += 1
            for other in regions[i + 1:]:
                if value == other["value"]:
                    friend2["identical_region_pairs"].append({"video_uid": uid, "ids": [rid, other["id"]]})
            for index, point in expand_region(region).items():
                frame_boxes[index].append({"box": pixels(point, video), "region_id": rid, "actions": labels})
        # The region closest to native focal boxes diagnoses numbering only;
        # this does not assign persistent biological identities.
        for region in regions:
            seq = region["value"].get("sequence", [])
            if not seq:
                continue
            candidates = []
            for offset in (0, -1):
                scores = [iou(pixels(p, video), native_boxes[p["frame"] + offset])
                          for p in seq if p.get("enabled", True) and p["frame"] + offset in native_boxes]
                candidates.append(sum(scores) / len(scores) if scores else 0)
            if max(candidates) > 0.8:
                alignment["export_frame_as_zero_based"].append(candidates[0])
                alignment["export_frame_minus_one"].append(candidates[1])
                break
        extra = json.loads(video["extra_json"])
        for index, items in frame_boxes.items():
            for i, first in enumerate(items):
                for second in items[i + 1:]:
                    score = iou(first["box"], second["box"])
                    if score >= 0.6:
                        overlaps.append({"friend": "friend2", "video_id": video["native_video_id"],
                                         "frame_index": index, "iou": round(score, 6),
                                         "first_id": first["region_id"], "second_id": second["region_id"]})
        f2_states[uid] = frame_boxes
        f2_rows.append({"video_id": video["native_video_id"], "parent_recording": data["parent_recording"],
                        "batch": data["batch_key"], "existing_split": video["split"], "frames": data["frame_count"],
                        "duration_seconds": data["frame_count"] / data["fps"], "region_tracks": len(regions),
                        "stored_region_keyframes": keyframes, "distinct_explicit_frame_positions": len(explicit_frames),
                        "provisional_dense_boxes": sum(map(len, frame_boxes.values())),
                        "provisional_frames_with_boxes": len(frame_boxes),
                        "provisional_frames_without_boxes": data["frame_count"] - len(frame_boxes),
                        "provisional_multi_chimp_frames": sum(len(boxes) > 1 for boxes in frame_boxes.values()),
                        "unknown_action_regions": unknown, "missing_action_regions": missing_action,
                        "review_note_count": sum(r["type"] == "textarea" for r in result),
                        "ground_truth_flag": annotation.get("ground_truth"), "export_file": filename,
                        "original_action_matches_manifest": data["original_focal_action"] == extra["segment_label"]})
    friend2["action_values"] = dict(actions)
    friend2["action_label_count_histogram"] = dict(action_counts)
    friend2["keyframe_geometry_flags"] = dict(friend2["keyframe_geometry_flags"])
    friend2["result_origins"] = dict(friend2["result_origins"])
    friend2["alignment_ious"] = {k: {"regions_compared": len(v), "mean_iou": sum(v) / len(v) if v else None} for k, v in alignment.items()}
    friend2["totals"] = {field: sum(row[field] for row in f2_rows) for field in (
        "frames", "duration_seconds", "region_tracks", "stored_region_keyframes", "distinct_explicit_frame_positions",
        "provisional_dense_boxes", "provisional_frames_with_boxes", "provisional_frames_without_boxes",
        "provisional_multi_chimp_frames", "unknown_action_regions", "missing_action_regions")}
    friend2["unique_parent_recordings"] = len({r["parent_recording"] for r in f2_rows})
    friend2["by_batch"] = {batch: {"videos": len([r for r in f2_rows if r["batch"] == batch]),
                                          "frames": sum(r["frames"] for r in f2_rows if r["batch"] == batch)}
                            for batch in sorted({r["batch"] for r in f2_rows})}
    friend2["by_existing_split"] = {split: {"videos": sum(r["existing_split"] == split for r in f2_rows),
                                                     "frames": sum(r["frames"] for r in f2_rows if r["existing_split"] == split)}
                                       for split in sorted({r["existing_split"] for r in f2_rows})}
    friend2["overlap_with_friend1_video_ids"] = sorted(set(by_video) & set(unique))
    summary["friend2"] = friend2
    summary["media_presence"] = {
        "friend1_missing_original_videos": [uid for uid in by_video if not (ROOT / "data" / videos[uid]["relative_path"]).is_file()],
        "friend2_missing_original_videos": [uid for uid in unique if not (ROOT / "data" / videos[uid]["relative_path"]).is_file()],
    }
    write_csv(output / "friend2_by_video.csv", f2_rows)
    write_csv(output / "friend2_notes.csv", [{**r, "text": json.dumps(r["text"])} for r in friend2["notes"]])
    write_csv(output / "reference_detector_frames.csv", summary["reference_detector_frames"])
    write_csv(output / "overlap_candidates.csv", overlaps)
    summary["overlap_candidate_pairs_by_video"] = dict(collections.Counter(r["friend"] + "/" + r["video_id"] for r in overlaps))
    dump(output / "audit.json", summary)
    if args.previews:
        render_previews(output, videos, f1_states, f2_states)
        render_survey(output, videos, f2_states)
    if args.motion_checks:
        render_motion_checks(output, videos, f2_states)
    print(json.dumps({"report": str(output / "audit.json"), "friend1": friend1["totals"],
                      "friend2": friend2["totals"], "overlap_candidate_pairs": len(overlaps)}, indent=2))


def render_previews(output, videos, f1_states, f2_states):
    import cv2
    from PIL import Image, ImageDraw

    selections = [
        ("friend1", "Colebe4_9_154", 70), ("friend1", "Colebe6_2498_4130", 122),
        ("friend1", "Jacky4_413_1153", 370), ("friend1", "Colebe5_1224_1700", 238),
        ("friend2", "Benga1_5280_5446", 83), ("friend2", "Benga4_6127_6433", 153),
        ("friend2", "Fahamu4_6174_6250", 38), ("friend2", "Jacky3_625_735", 55),
        ("friend2", "Fahamu4_1_1007", 503), ("friend2", "Benga4_6807_9175", 1184),
        ("friend2", "Jacky8_3344_6411", 1533), ("friend2", "Jacky6_6272_13388", 3558)]
    colors = [(30, 255, 90), (255, 125, 35), (80, 160, 255), (250, 75, 230), (255, 230, 60)]
    sheet = Image.new("RGB", (1440, 4 * 316), "#161a20")
    records = []
    for pos, (friend, vid, index) in enumerate(selections):
        uid = "chimpbehave/" + vid
        video = videos[uid]
        cap = cv2.VideoCapture(str(ROOT / "data" / video["relative_path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            records.append({"friend": friend, "video_id": vid, "frame_index": index, "decode": False})
            continue
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((480, 270))
        draw = ImageDraw.Draw(picture)
        if friend == "friend1":
            frames, instances = f1_states[uid]
            boxes = [{"box": i["bbox_xyxy"], "region_id": str(i["track_local_id"]), "actions": i["native_labels"]}
                     for i in instances if i["frame_index"] == index and not i["deleted"]]
            status = frames[index]["scope"]
        else:
            boxes = f2_states[uid].get(index, [])
            status = "provisional interpolation"
        for j, box in enumerate(boxes):
            xy = [box["box"][0] * 480 / video["width"], box["box"][1] * 270 / video["height"],
                  box["box"][2] * 480 / video["width"], box["box"][3] * 270 / video["height"]]
            color = colors[j % len(colors)]
            draw.rectangle(xy, outline=color, width=2)
            draw.text((max(0, xy[0]), max(0, xy[1] - 12)), f"{j+1}: {','.join(box['actions']) or 'unknown'}", fill=color, stroke_width=1, stroke_fill="black")
        cell = Image.new("RGB", (480, 316), "#161a20")
        cell.paste(picture, (0, 46))
        label = ImageDraw.Draw(cell)
        label.text((8, 4), f"{friend} / {vid} / frame {index}", fill="white")
        label.text((8, 22), f"{len(boxes)} boxes / {status}", fill="#b9c4d5")
        sheet.paste(cell, ((pos % 3) * 480, (pos // 3) * 316))
        records.append({"friend": friend, "video_id": vid, "frame_index": index, "decode": True,
                        "boxes": len(boxes), "coverage": status})
        picture.save(output / f"{friend}_{vid}_f{index:07d}.jpg", quality=93)
    sheet.save(output / "sample_overlays.jpg", quality=93)
    dump(output / "preview_frames.json", records)


def render_survey(output, videos, states):
    """One midpoint/clip plus targeted overlaps and extra long-clip samples."""
    import cv2
    from PIL import Image, ImageDraw

    selections = [(uid, videos[uid]["frame_count"] // 2) for uid in sorted(states)]
    selections += [("chimpbehave/" + vid, index) for vid, index in (
        ("Fahamu4_6174_6250", 1), ("Fahamu5_393_671", 60), ("Xindra5_1468_3398", 651))]
    for uid in sorted(states):
        if videos[uid]["frame_count"] > 2000:
            selections.extend((uid, round((videos[uid]["frame_count"] - 1) * fraction)) for fraction in (0.1, 0.9))
    records = []
    palette = ["#2aff69", "#ff8a36", "#75bbff", "#ff72ea", "#fff266"]
    for start in range(0, len(selections), 12):
        sheet = Image.new("RGB", (1440, 1264), "#161a20")
        for position, (uid, index) in enumerate(selections[start:start + 12]):
            video = videos[uid]
            cap = cv2.VideoCapture(str(ROOT / "data" / video["relative_path"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                records.append({"video_uid": uid, "frame_index": index, "decoded": False})
                continue
            pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((960, 540))
            draw = ImageDraw.Draw(pic)
            boxes = states[uid].get(index, [])
            for j, item in enumerate(boxes):
                b = item["box"]
                xy = [b[0] * 960 / video["width"], b[1] * 540 / video["height"],
                      b[2] * 960 / video["width"], b[3] * 540 / video["height"]]
                draw.rectangle(xy, outline=palette[j % len(palette)], width=3)
                draw.text((max(0, xy[0]), max(0, xy[1] - 14)), f"{j+1}: {item['region_id']}",
                          fill=palette[j % len(palette)], stroke_width=1, stroke_fill="black")
            pic.save(output / f"survey_{video['native_video_id']}_f{index:07d}.jpg", quality=93)
            cell = Image.new("RGB", (480, 316), "#161a20")
            cell.paste(pic.resize((480, 270)), (0, 46))
            labels = ImageDraw.Draw(cell)
            labels.text((8, 4), f"{video['native_video_id']} / frame {index}", fill="white")
            labels.text((8, 22), f"{len(boxes)} boxes / provisional interpolation", fill="#b9c4d5")
            sheet.paste(cell, ((position % 3) * 480, (position // 3) * 316))
            records.append({"video_uid": uid, "frame_index": index, "decoded": True,
                            "boxes": len(boxes), "sheet": start // 12 + 1})
        sheet.save(output / f"survey_sheet_{start // 12 + 1:02d}.jpg", quality=93)
    dump(output / "survey_frames.json", records)


def render_motion_checks(output, videos, states):
    import cv2
    from PIL import Image, ImageDraw

    for vid, indices in (("Xindra5_1468_3398", [630, 640, 651, 660, 670]),
                         ("Fahamu5_393_671", [40, 60, 80, 100, 120])):
        uid = "chimpbehave/" + vid
        video = videos[uid]
        sheet = Image.new("RGB", (1920, 5 * 200), "#161a20")
        cap = cv2.VideoCapture(str(ROOT / "data" / video["relative_path"]))
        for pos, index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((640, 360))
            draw = ImageDraw.Draw(pic)
            for j, item in enumerate(states[uid].get(index, [])):
                b = item["box"]
                xy = [b[0] * 640 / video["width"], b[1] * 360 / video["height"],
                      b[2] * 640 / video["width"], b[3] * 360 / video["height"]]
                draw.rectangle(xy, outline=["#2aff69", "#ff8a36", "#75bbff"][j % 3], width=2)
            cell = Image.new("RGB", (640, 400), "#161a20")
            cell.paste(pic, (0, 40))
            ImageDraw.Draw(cell).text((8, 8), f"{vid} / frame {index}", fill="white")
            # Three columns, two rows; cells retain readable sequence order.
            sheet.paste(cell, ((pos % 3) * 640, (pos // 3) * 400))
        cap.release()
        sheet.crop((0, 0, 1920, 800)).save(output / f"motion_{vid}.jpg", quality=93)


if __name__ == "__main__":
    main()
