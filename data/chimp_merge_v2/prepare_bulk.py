import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import av


VERSION = "cb-batch001-v1"
FPS = 25


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_audit(path):
    spec = importlib.util.spec_from_file_location("chimpbehave_audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def existing_tasks(work, project):
    database = (work / "data" / "label_studio.sqlite3").resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        require(
            db.execute("SELECT id FROM project WHERE id = ?", (project,)).fetchone(),
            f"Label Studio project {project} is missing",
        )
        rows = db.execute(
            "SELECT id, data FROM task WHERE project_id = ?", (project,)
        ).fetchall()
    return [(task_id, json.loads(data)) for task_id, data in rows]


def extra_tracks(detections, audit, high_score):
    tracks = []
    active = []

    for index, row in enumerate(detections):
        boxes = [
            detection["box"]
            for detection in row["detections"]
            if row["matched"]
            and detection["role"] == "outside_focal_region"
            and detection["score"] >= high_score
        ]

        # Extend a track only if the adjacent-frame match is unique both ways.
        links = [
            [
                j for j, box in enumerate(boxes)
                if audit.overlap(previous, box)["iou"] >= 0.50
            ]
            for previous, _ in active
        ]
        counts = Counter(j for choices in links for j in choices)
        linked = {
            choices[0]: active[i][1]
            for i, choices in enumerate(links)
            if len(choices) == 1 and counts[choices[0]] == 1
        }

        active = []
        for j, box in enumerate(boxes):
            track = linked.get(j)
            if track is None:
                track = {}
                tracks.append(track)
            track[index] = box
            active.append((box, track))

    return [track for track in tracks if len(track) >= 3]


def track_results(track_id, boxes, clip, action):
    sequence = []
    previous = None
    width, height = clip["width"], clip["height"]
    total = clip["frame_count"]

    def stop_after(index):
        if index + 1 < total:
            sequence.append({
                **sequence[-1],
                "frame": index + 2,
                "time": (index + 2) / FPS,
                "enabled": False,
            })

    for index, box in sorted(boxes.items()):
        require(0 <= index < total, "Box frame outside source clip")
        require(len(box) == 4 and all(math.isfinite(v) for v in box), "Invalid box")
        x1, y1, x2, y2 = box
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "Box outside image")

        if previous is not None and index > previous + 1:
            stop_after(previous)

        position = index + 1
        sequence.append({
            "frame": position,
            "time": position / FPS,
            "enabled": True,
            "rotation": 0,
            "x": 100 * x1 / width,
            "y": 100 * y1 / height,
            "width": 100 * (x2 - x1) / width,
            "height": 100 * (y2 - y1) / height,
        })
        previous = index

    if previous is None:
        return []

    stop_after(previous)
    geometry = {
        "sequence": sequence,
        "framesCount": total,
        "duration": total / FPS,
    }
    base = {"id": track_id, "to_name": "video"}
    return [
        {
            **base,
            "from_name": "box",
            "type": "videorectangle",
            "value": {**geometry, "labels": ["chimpanzee"]},
        },
        {
            **base,
            "from_name": "action",
            "type": "choices",
            "value": {**geometry, "choices": [action]},
        },
    ]


def prepare_media(source, target, clip, timestamps, batch, audit):
    receipt = target / "receipt.json"
    movie = target / "view.mp4"
    expected = {
        "source_sha256": clip["source_video_sha256"],
        "encoder": "libx264 CRF18 fast yuv420p faststart",
        "frame_count": clip["frame_count"],
        "fps": FPS,
        "width": clip["width"],
        "height": clip["height"],
    }

    if target.exists():
        require(receipt.is_file() and movie.is_file(), f"Incomplete media bundle: {target}")
        saved = read_json(receipt)
        require(
            saved == {**expected, "media_sha256": audit.file_hash(movie)},
            f"Conflicting media bundle: {target}",
        )
        return

    with TemporaryDirectory(prefix="stage-", dir=batch) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        encoded = staged / movie.name

        with av.open(str(source)) as original:
            stream = original.streams.video[0]
            require(
                stream.average_rate == FPS and not original.streams.audio,
                f"Unexpected source format: {source.name}",
            )
            with av.open(str(encoded), "w", options={"movflags": "+faststart"}) as output:
                out = output.add_stream("libx264", rate=FPS)
                out.width, out.height = expected["width"], expected["height"]
                out.pix_fmt = "yuv420p"
                out.options = {"crf": "18", "preset": "fast"}

                count = 0
                for index, frame in enumerate(original.decode(video=0)):
                    require(
                        index < len(timestamps)
                        and frame.pts * frame.time_base == timestamps[index],
                        f"Source timing differs: {source.name}, frame {index}",
                    )
                    require(
                        (frame.width, frame.height) == (out.width, out.height),
                        f"Unexpected source dimensions: {source.name}",
                    )
                    frame.pts = index
                    frame.time_base = Fraction(1, FPS)
                    for packet in out.encode(frame):
                        output.mux(packet)
                    count += 1

                require(count == len(timestamps), f"Source frame count differs: {source.name}")
                for packet in out.encode():
                    output.mux(packet)

        with av.open(str(encoded)) as copy:
            stream = copy.streams.video[0]
            require(
                stream.codec_context.name == "h264"
                and stream.average_rate == FPS
                and (stream.width, stream.height) == (expected["width"], expected["height"]),
                f"Viewing copy metadata differs: {source.name}",
            )
            copied_times = [frame.pts * frame.time_base for frame in copy.decode(video=0)]

        require(copied_times == timestamps, f"Viewing copy timing differs: {source.name}")
        (staged / receipt.name).write_text(
            json.dumps({**expected, "media_sha256": audit.file_hash(encoded)}, indent=2),
            encoding="utf-8",
        )
        staged.rename(target)


def prepare(repo, work, batch, project, first, last, dry_run=False):
    selection = read_json(work / "bulk/batch_001/selection.json")
    audit_root = repo / "data/chimp_merge_v2/chimpbehave_missing"
    audit = load_audit(audit_root / "audit.py")

    split = repo / "data/chimp_merge_v2/inputs/split_manifest.json"
    require(
        audit.file_hash(split) == selection["source_split_manifest_sha256"],
        "Frozen split fingerprint differs",
    )
    assignments = read_json(split)["assignments"]

    run = audit_root / "runs" / selection["audit_analysis_id"]
    checksums = read_json(run / "checksums.json")
    for name in ("all_frame_audit.csv", "provenance.json"):
        require(audit.file_hash(run / name) == checksums[name], f"Audit file differs: {name}")

    provenance = read_json(run / "provenance.json")
    inference = provenance["inference_id"]
    config = provenance["analysis_config"]

    clips = sorted(
        (clip for clip in selection["clips"] if first <= clip["review_order"] <= last),
        key=lambda clip: clip["review_order"],
    )
    require(len(clips) == last - first + 1, "Requested orders are missing from the selection")
    ids = {clip["video_id"] for clip in clips}
    require(len(ids) == len(clips), "Repeated video in selection")

    rows = defaultdict(list)
    with (run / "all_frame_audit.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["video_id"] in ids:
                rows[row["video_id"]].append({
                    "index": int(row["frame_index"]),
                    "matched": row["geometric_focal_match"] == "1",
                    "detections": json.loads(row["detections_json"]),
                })

    imported = existing_tasks(work, project)
    tasks = []

    for clip in clips:
        video = clip["video_id"]
        require(re.fullmatch(r"[A-Za-z0-9_-]+", video), "Invalid source video ID")
        require(
            clip["split"] == assignments.get("chimpbehave/" + clip["parent_recording"]) == "train",
            f"Expected training clip: {video}",
        )
        require(clip["fps"] == FPS, f"Unexpected frame rate: {video}")

        source = repo / clip["source_video"]
        digest = clip["source_video_sha256"]
        require(audit.file_hash(source) == digest, f"Original video fingerprint differs: {video}")

        key = f"{VERSION}:{video}:{digest}"
        found = [
            (task_id, data)
            for task_id, data in imported
            if data.get("original_video_id") == video
        ]
        if found:
            require(
                len(found) == 1 and found[0][1].get("bulk_key") == key,
                f"Conflicting or duplicate Label Studio task: {video}",
            )
            print(f"Already imported: {video} (task {found[0][0]})")
            continue

        total = clip["frame_count"]
        cache = audit_root / "cache" / inference / f"{video}__{digest[:16]}.jsonl"
        require(
            audit.file_hash(cache) == provenance["cached_predictions"][video],
            f"Detector cache fingerprint differs: {video}",
        )
        header = {
            "video_id": video,
            "video_sha256": digest,
            "inference_id": inference,
            "frame_count": total,
            "frame_stride": 1,
            "width": clip["width"],
            "height": clip["height"],
        }
        cached = audit.cache_rows(cache, header)
        timestamps = [
            Fraction(row["pts"] * row["time_base_num"], row["time_base_den"])
            for row in cached
        ]
        require(
            timestamps == [Fraction(i, FPS) for i in range(total)],
            f"Unexpected source timing: {video}",
        )

        require(
            provenance["annotations"][video] == clip["source_bboxes_sha256"],
            f"Audit used different focal boxes: {video}",
        )
        focal = audit.focal_annotations(repo, {
            "annotation_path": clip["source_bboxes"],
            "annotation_sha256": clip["source_bboxes_sha256"],
            "width": clip["width"],
            "height": clip["height"],
        }, config)
        require(all(0 <= index < total for index in focal), f"Focal frame outside clip: {video}")
        focal_boxes = {
            index: row["box"] for index, row in focal.items() if row["box"] is not None
        }
        require(focal_boxes, f"No usable focal boxes: {video}")
        results = track_results("focal0", focal_boxes, clip, clip["selection_label"])

        detections = sorted(rows[video], key=lambda row: row["index"])
        require(
            [row["index"] for row in detections] == list(range(total)),
            f"Frozen frame audit is incomplete: {video}",
        )
        extras = extra_tracks(detections, audit, config["high_score"])
        for index, track in enumerate(extras, 1):
            results.extend(track_results(f"extra{index:03d}", track, clip, "unknown"))

        name = f"{video}__{digest[:12]}"
        media = batch / "media" / "videos" / name
        if not dry_run:
            media.parent.mkdir(parents=True, exist_ok=True)
            prepare_media(source, media, clip, timestamps, batch, audit)

        tasks.append({
            "data": {
                "video": f"/data/local-files/?d=videos/{quote(name)}/view.mp4",
                "original_video_id": video,
                "bulk_key": key,
                "source_video_sha256": digest,
                "source_bboxes_sha256": clip["source_bboxes_sha256"],
                "source_action": clip["selection_label"],
                "source_split": "train",
                "review_order": clip["review_order"],
                "queue": clip["queue"],
                "frame_count": total,
                "fps": FPS,
            },
            "predictions": [{"model_version": VERSION, "result": results}],
        })
        print(f"{clip['review_order']:3} {video}: {total} frames, {len(extras)} proposed extra tracks")

    if dry_run or not tasks:
        print(f"Validated {len(tasks)} pending tasks." if dry_run else "No pending tasks to import.")
        return tasks

    payload = json.dumps(tasks, indent=2, allow_nan=False)
    suffix = hashlib.sha256(payload.encode()).hexdigest()[:12]
    destination = batch / "tasks" / f"orders_{first:03d}_{last:03d}_{suffix}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        require(destination.read_text(encoding="utf-8") == payload, "Conflicting task file")
    else:
        with TemporaryDirectory(prefix="stage-", dir=batch) as temp:
            staged = Path(temp) / destination.name
            staged.write_text(payload, encoding="utf-8")
            staged.rename(destination)

    print(f"Import {len(tasks)} pending tasks from {destination}")
    print(f"Label Studio media root: {batch / 'media'}")
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--project", type=int, default=1)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=3)
    args = parser.parse_args()

    require(1 <= args.first <= args.last <= 100, "Use review orders within 1..100")
    work = args.work.resolve()
    prepare(
        args.repo.resolve(),
        work,
        work / "bulk/batch_001",
        args.project,
        args.first,
        args.last,
    )