"""Export the approved chimp_merge_v3 action16 windows as a compact manifest for PriVi extraction.

Colab gets the repo through git, not the 1.4 GB v3 build, so this writes the few
fields the extraction and evaluation notebooks need, tied to the build ID:

  windows.csv.gz  one row per approved ChimpACT action16 window: window_uid, video file,
                  split, recording (component_uid, for recording-clustered uncertainty),
                  track, anchor frame, the 16 native frame indices, crop box, 16-slot target
  videos.json.gz  per video: file name, size, SHA-256, frame size, timescale and the
                  presentation time of every native frame (for exact-timestamp decoding)
  meta.json       build ID, protocol, class order, counts and the approval filter used

Only rows with training_approved = 1 are kept (v3's own default), so run this on a
build whose inputs/reviews.json records the alignment review.

Usage, from the repo root:
    python tools/v3_privi_manifest.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--merge-dir", type=Path, default=REPO / "data" / "chimp_merge_v3")
    parser.add_argument("--out", type=Path, default=REPO / "notebooks" / "work" / "privi_v3_phase_a_artifacts" / "manifest")
    return parser.parse_args()


def write_gzip(path, text):
    # mtime=0 keeps the file byte-identical across reruns, so git only sees real changes
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
        handle.write(text.encode("utf-8"))


def main():
    args = parse_args()
    current = json.loads((args.merge_dir / "CURRENT.json").read_text(encoding="utf-8"))
    build = args.merge_dir / current["relative_build_path"]
    tasks = json.loads((build / "tasks.json").read_text(encoding="utf-8"))
    class_names = tasks["chimpact_initial_training_labels"]
    db = sqlite3.connect(f"file:{(build / 'manifest.sqlite').as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    components = {r["source_group"]: r["component_uid"] for r in db.execute("SELECT * FROM split_assignments")}

    rows, skipped = [], Counter()
    with open(build / "views" / "behavior_action16.csv", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["source_id"] != "chimpact":
                skipped["not chimpact"] += 1
                continue
            if r["training_approved"] != "1":
                skipped["not approved"] += 1
                continue
            mask = json.loads(r["native_known_mask_json"])
            if not all(mask):
                skipped["partially unknown target"] += 1
                continue
            rows.append({"window_uid": r["window_uid"], "video_file": Path(r["relative_path"]).name,
                         "video_uid": r["video_uid"], "split": r["split"],
                         "component_uid": components[r["source_group"]], "track_uid": r["track_uid"],
                         "anchor_frame": int(r["anchor_frame"]), "sample_indices": r["sample_indices_json"],
                         "crop_xyxy": r["crop_xyxy_json"], "target": r["native_target_json"],
                         "interpolated_sample_count": int(r["interpolated_sample_count"])})
    if not rows:
        raise SystemExit("No approved action16 windows: record the review in inputs/reviews.json and rebuild first.")
    rows.sort(key=lambda r: (r["split"], r["video_file"], r["anchor_frame"], r["window_uid"]))

    videos = {}
    for uid in sorted({r["video_uid"] for r in rows}):
        v = db.execute("SELECT * FROM videos WHERE video_uid=?", (uid,)).fetchone()
        videos[Path(v["relative_path"]).name] = {
            "video_uid": uid, "relative_path": v["relative_path"], "sha256": v["video_sha256"],
            "width": v["width"], "height": v["height"], "fps_num": v["fps_num"], "fps_den": v["fps_den"],
            "timescale": v["timescale"], "frame_count": v["frame_count"], "pts": json.loads(v["pts_json"])}

    args.out.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_gzip(args.out / "windows.csv.gz", buffer.getvalue())
    write_gzip(args.out / "videos.json.gz", json.dumps(videos, sort_keys=True, separators=(",", ":")))

    per_split = Counter(r["split"] for r in rows)
    positives = {split: [0] * len(class_names) for split in per_split}
    for r in rows:
        for k, on in enumerate(json.loads(r["target"])):
            positives[r["split"]][k] += on
    meta = {"build_id": current["build_id"],
            "protocol": "chimp_merge_v3_recording_holdout_action16_background_v2",
            "task": "action16 (ChimpACT native, multilabel)", "class_names": class_names,
            "filter": "source_id == chimpact and training_approved == 1 and all 16 targets known",
            "windows_per_split": dict(sorted(per_split.items())),
            "videos_per_split": {s: len({r["video_file"] for r in rows if r["split"] == s}) for s in sorted(per_split)},
            "recordings_per_split": {s: len({r["component_uid"] for r in rows if r["split"] == s}) for s in sorted(per_split)},
            "positives_per_split": {s: dict(zip(class_names, positives[s])) for s in sorted(positives)},
            "skipped": dict(skipped)}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("build_id", "windows_per_split", "videos_per_split",
                                           "recordings_per_split", "skipped")}, indent=2))
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
