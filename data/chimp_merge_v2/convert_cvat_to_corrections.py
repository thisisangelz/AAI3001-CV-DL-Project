"""Convert reviewed ChimpBehave CVAT video annotations to merge corrections."""
import argparse
import copy
import csv
import hashlib
import json
import math
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def same_box(first, second):
    return max(abs(a - b) for a, b in zip(first, second)) <= 0.02


def convert(repo, export, video_id, reviewed_frames, reviewer, focal_track, job_id):
    base = repo / "data" / "chimp_merge_v2"
    core = runpy.run_path(str(base / "merge_core.py"))
    video_uid = "chimpbehave/" + video_id
    parent, first, last = video_id.rsplit("_", 2)
    frame_count = int(last) - int(first) + 1
    requested = sorted(set(reviewed_frames))
    if not requested or any(frame < 0 or frame >= frame_count for frame in requested):
        raise ValueError("Reviewed frames must be within the source video.")

    annotation = repo / "data" / "chimpbehave" / "bboxes" / (video_id + "_bboxes.json")
    source_hash = hashlib.sha256(annotation.read_bytes()).hexdigest()
    reference = base / "references" / "chimpbehave" / "source_file_fingerprints.csv"
    reference_path = "data/chimpbehave/bboxes/" + annotation.name
    with reference.open(encoding="utf-8-sig", newline="") as handle:
        expected = next(row["sha256"] for row in csv.DictReader(handle)
                        if row["path"].replace("\\", "/") == reference_path)
    if source_hash != expected:
        raise ValueError("Source annotation differs from its reference fingerprint.")
    with (repo / "data" / "chimpbehave" / "labels.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        label = next(row["class"] for row in csv.DictReader(handle)
                     if row["new_filename_with_ext"] == video_id + ".mp4")

    if export.suffix.lower() == ".zip":
        with ZipFile(export) as archive:
            names = [name for name in archive.namelist() if name.endswith(".xml")]
            if len(names) != 1:
                raise ValueError("Use a CVAT video export containing one XML.")
            root = ET.fromstring(archive.read(names[0]))
    else:
        root = ET.parse(export).getroot()

    job = root.find("./meta/job")
    if job is None or job.findtext("id") != str(job_id):
        raise ValueError("CVAT job ID differs from the configured job.")
    if (job.findtext("size"), job.findtext("start_frame"), job.findtext("stop_frame")) != (
        str(frame_count), "0", str(frame_count - 1)
    ):
        raise ValueError("Export the complete original video with frame step 1.")
    if job.findtext("frame_filter", "") not in ("", "step=1"):
        raise ValueError("Frame subsampling requires a separate index conversion.")
    size = root.find("./meta/original_size")
    if size is None or (size.findtext("width"), size.findtext("height")) != ("1920", "1080"):
        raise ValueError("Export dimensions differ from the original video.")
    tracks = root.findall("track")
    if any(child.tag not in {"version", "meta", "track"} for child in root):
        raise ValueError("Only CVAT bounding-box tracks are supported.")
    if len({track.get("id") for track in tracks}) != len(tracks):
        raise ValueError("Duplicate CVAT track IDs.")
    if sum(track.get("id") == str(focal_track) for track in tracks) != 1:
        raise ValueError("Identify the CVAT track for the original focal chimp.")

    active = read_json(base / "inputs" / "corrections.json")
    if active.get("schema_version") != 1:
        raise ValueError("Unsupported corrections schema.")
    result = copy.deepcopy(active)
    existing = [patch for patch in active["patches"] if patch["video_uid"] == video_uid]
    spec = {
        "source": "chimpbehave", "video_uid": video_uid, "annotation": annotation,
        "annotation_sha256": source_hash, "segment_label": label,
        "parent_first": int(first), "parent_last": int(last),
    }
    frames, instances, _ = core["native_records"](spec, {"frame_count": frame_count})
    core["apply_corrections"](spec, {"frame_count": frame_count}, frames, instances, existing)

    proposals = {}
    for track in tracks:
        if track.get("label") != "chimpanzee" or any(
            child.tag != "box" for child in track
        ):
            raise ValueError("Use the chimpanzee rectangle label and box tracks.")
        records = {}
        action = "unknown"
        for box in sorted(track.findall("box"), key=lambda item: int(item.get("frame"))):
            frame = int(box.get("frame"))
            if frame in records or not 0 <= frame < frame_count:
                raise ValueError("Duplicate or out-of-range exported frame.")
            for attribute in box.findall("attribute"):
                if attribute.get("name") == "action":
                    action = attribute.text or "unknown"
            if action not in set(core["CB_LABELS"]) | {"unknown"}:
                raise ValueError("Action is outside the ChimpBehave vocabulary.")
            coords = [float(box.get(key)) for key in ("xtl", "ytl", "xbr", "ybr")]
            if not all(math.isfinite(value) for value in coords):
                raise ValueError("Non-finite box coordinates.")
            if not (0 <= coords[0] < coords[2] <= 1920 and
                    0 <= coords[1] < coords[3] <= 1080):
                raise ValueError("Exported box is outside the original image.")
            records[frame] = (box.get("outside") == "1", coords, action)
        if not records:
            continue
        for frame in requested:
            record = records.get(frame)
            if record is None:
                prior = [index for index in records if index < frame]
                if not prior or records[max(prior)][0]:
                    continue
                raise ValueError(
                    f"Track {track.get('id')} lacks frame {frame}. "
                    "Use CVAT's dense video export rather than a sparse keyframe XML."
                )
            if not record[0]:
                proposals.setdefault(frame, []).append((track.get("id"), *record[1:]))

    export_hash = hashlib.sha256(export.read_bytes()).hexdigest()
    new = []
    for frame in requested:
        visible = proposals.get(frame, [])
        if sum(track == str(focal_track) for track, _, _ in visible) != 1:
            raise ValueError(f"Focal chimp missing at frame {frame}; deletion needs review.")
        current = [item for item in instances
                   if item["frame_index"] == frame and not item["deleted"]]
        matched = set()
        for track, coords, action in visible:
            is_focal = track == str(focal_track)
            instance_key = f"cvat-job-{job_id}-track-{track}"
            target_uid = core["frame_uid"](video_uid, frame) + (
                "/i:0" if is_focal else "/i:manual:" + instance_key
            )
            target = next((item for item in current
                           if item["instance_uid"] == target_uid), None)
            if target is None and not is_focal:
                candidates = [item for item in current
                              if "/i:manual:" in item["instance_uid"]
                              and item["instance_uid"] not in matched
                              and same_box(item["bbox_xyxy"], coords)]
                if len(candidates) > 1:
                    raise ValueError("Ambiguous existing manual box; map it explicitly.")
                target = candidates[0] if candidates else None
            common = {
                "video_uid": video_uid, "status": "approved", "author": reviewer,
                "reason": f"Reviewed CVAT job {job_id}, track {track}, frame {frame}.",
                "base_annotation_sha256": source_hash,
            }
            if is_focal and target is None:
                raise ValueError("The original focal instance is missing; review its mapping.")
            patch = None
            if target is None:
                patch = {
                    **common, "operation": "add_instance", "frame_index": frame,
                    "instance_key": instance_key, "bbox_xyxy": coords,
                    "native_labels": [] if action == "unknown" else [action],
                    "track_local_id": None,
                }
            else:
                if target["instance_uid"] in matched:
                    raise ValueError("Two CVAT boxes map to one existing instance.")
                matched.add(target["instance_uid"])
                changes = {}
                clipped, _ = core["clipped_box"](target["bbox_xyxy"], 1920, 1080)
                if clipped is None or not same_box(clipped, coords):
                    changes["bbox_xyxy"] = coords
                if action != "unknown" and target["native_labels"] != [action]:
                    changes["native_labels"] = [action]
                if changes:
                    patch = {
                        **common, "operation": "update_instance",
                        "instance_uid": target["instance_uid"],
                        "expected": {key: target[key] for key in changes},
                        "changes": changes,
                    }
            if patch:
                identity = json.dumps(patch, sort_keys=True, separators=(",", ":"))
                patch["patch_id"] = "cvat-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
                new.append(patch)
        if any(item["instance_uid"] not in matched for item in current):
            raise ValueError("Export omitted an existing box; review deletions separately.")

    combined = existing + new
    check_frames, check_instances, _ = core["native_records"](spec, {"frame_count": frame_count})
    core["apply_corrections"](
        spec, {"frame_count": frame_count}, check_frames, check_instances, combined
    )
    result["patches"].extend(new)
    ids = [patch["patch_id"] for patch in result["patches"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate patch IDs.")
    return result, {
        "new_patches": len(new), "total_patches": len(ids),
        "reviewed_frames": requested, "export_sha256": export_hash,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--video", required=True, help="Native video stem without .mp4")
    parser.add_argument("--frames", required=True, help="Inclusive ranges, e.g. 92 or 0-145")
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--focal-track", default="0")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = []
    for part in args.frames.split(","):
        bounds = part.strip().split("-")
        if len(bounds) == 1:
            frames.append(int(bounds[0]))
        elif len(bounds) == 2 and int(bounds[0]) <= int(bounds[1]):
            frames.extend(range(int(bounds[0]), int(bounds[1]) + 1))
        else:
            parser.error("Use frame numbers or inclusive ranges.")
    if not args.reviewer.strip():
        parser.error("A reviewer name is required.")
    result, summary = convert(
        args.repo.resolve(), args.export.resolve(), args.video, frames,
        args.reviewer, args.focal_track, args.job_id
    )
    active = args.repo.resolve() / "data/chimp_merge_v2/inputs/corrections.json"
    if args.output.resolve() == active:
        parser.error("Choose a separate output for review before replacing active corrections.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    if read_json(args.output) != result:
        raise ValueError("Output verification failed.")
    print(json.dumps(summary, indent=2))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()

