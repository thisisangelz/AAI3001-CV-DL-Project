"""Read native datasets/MP4 headers and prepare auditable README evidence.

No source edits, training, or predictions. Selected frames are decoded separately.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/dataset_review"
QA = ROOT / "artifacts_build/dataset_review"
OUT.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("_dataset_review_core", ROOT / "data/chimp_merge_v3/merge_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

readme = (ROOT / "README.md").read_bytes()
start = readme.index(b"## Data and evaluation integrity")
stop = readme.index(b"## Detector development", start)
baseline = QA / "readme_before.md"
if not baseline.exists():
    baseline.write_bytes(readme)
    (OUT / "readme_edit_guard.json").write_text(json.dumps({
        "original_sha256": hashlib.sha256(readme).hexdigest(),
        "prefix_sha256": hashlib.sha256(readme[:start]).hexdigest(),
        "suffix_sha256": hashlib.sha256(readme[stop:]).hexdigest(),
        "scope": "Replace data section only; all other bytes preserved",
    }, indent=2), encoding="utf-8")

base = ROOT / "data/chimp_merge_v3"
current = json.loads((base / "CURRENT.json").read_text(encoding="utf-8"))
build = base / current["relative_build_path"]
db = sqlite3.connect((build / "manifest.sqlite").as_uri()+"?mode=ro", uri=True)
db.row_factory = sqlite3.Row
prior = {r["video_uid"]: dict(r) for r in db.execute("SELECT * FROM videos")}
specs, extras, duplicate_labels = core.discover(ROOT / "data")
stats = defaultdict(Counter)
durations, resolutions, fps = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
classes, parents = defaultdict(Counter), defaultdict(set)
rows, changes, candidates = [], [], defaultdict(list)
metadata_cache, selected_specs = {}, {}
for index, item in enumerate(specs):
    src, uid = item["source"], item["video_uid"]
    meta = core.video_timing(item["media"])
    frames, instances, notes = core.native_records(item, meta)
    ann_sha = hashlib.sha256(item["annotation"].read_bytes()).hexdigest()
    item["annotation_sha256"] = ann_sha
    old = prior[uid]
    checks = {k: meta[k] == old[k] for k in ("width", "height", "frame_count", "fps_num", "fps_den")}
    if ann_sha != old["annotation_sha256"] or not all(checks.values()):
        changes.append({"video_uid": uid, "metadata_matches": checks, "annotation_hash_matches": ann_sha == old["annotation_sha256"]})
    metadata_cache[uid] = meta
    selected_specs[uid] = item
    by_frame = defaultdict(list)
    for a in instances:
        by_frame[a["frame_index"]].append(a)
        classes[src].update(a["native_labels"])
        stats[src]["multilabel_instances"] += len(a["native_labels"]) > 1
        stats[src]["instances_without_action"] += not a["native_labels"]
        stats[src]["keypoint_instances"] += bool(a.get("keypoints"))
        stats[src]["visibility_instances"] += a.get("visibility") is not None
        x1,y1,x2,y2 = a["bbox_xyxy"]
        stats[src]["out_of_bounds_boxes"] += x1 < 0 or y1 < 0 or x2 > meta["width"] or y2 > meta["height"]
    for frame, obs in by_frame.items():
        if old["split"] != "train" or frame < 30:
            continue
        area = [max(0,a["bbox_xyxy"][2]-a["bbox_xyxy"][0])*max(0,a["bbox_xyxy"][3]-a["bbox_xyxy"][1])/(meta["width"]*meta["height"]) for a in obs]
        if src == "chimpact":
            eligible = 2 <= len(obs) <= 3 and any(len(a["native_labels"]) > 1 for a in obs) and all(a["native_labels"] for a in obs) and min(area) > .018 and max(map(lambda a:len(a["native_labels"]),obs)) <= 3
        elif src == "panaf500_chimp":
            eligible = 1 <= len(obs) <= 2 and min(area) > .035 and all(a["native_labels"] for a in obs)
        else:
            eligible = len(obs) == 1 and area[0] > .07 and meta["frame_count"] >= 100
        if eligible and not any(c["video_uid"] == uid for c in candidates[src]) and len(candidates[src]) < 80:
            candidates[src].append({"video_uid":uid,"frame_index":frame,"labels":[a["native_labels"] for a in obs],"score":min(area),"relative_video":str(item["media"].relative_to(ROOT)).replace("\\","/")})
    counts = stats[src]
    counts["videos"] += 1
    counts["video_frames"] += meta["frame_count"]
    counts["explicit_annotation_frames"] += len(frames)
    counts["box_observations"] += len(instances)
    counts["explicit_empty_frames"] += sum(not by_frame.get(f) for f in frames)
    counts["frames_with_multiple_boxes"] += sum(len(v)>1 for v in by_frame.values())
    counts["missing_expected_keyframes"] += sum(len(x[1]["frames"]) for x in notes if x[0]=="missing_expected_keyframes")
    counts["shorter_than_0_8s"] += meta["duration_seconds"] < .8
    counts["shorter_than_2_5s"] += meta["duration_seconds"] < 2.5
    durations[src].append(meta["duration_seconds"])
    fps[src][str(meta["fps_num"]/meta["fps_den"])] += 1
    resolutions[src][f'{meta["width"]}x{meta["height"]}'] += 1
    parents[src].add(item["group"])
    rows.append(dict(source=src,video_uid=uid,relative_video=str(item["media"].relative_to(ROOT)).replace("\\","/"),
                     annotation=str(item["annotation"].relative_to(ROOT)).replace("\\","/"),annotation_sha256=ann_sha,
                     parent_group=old["source_group"],native_split=old["native_split"],project_split=old["split"],
                     width=meta["width"],height=meta["height"],fps=meta["fps_num"]/meta["fps_den"],
                     frames=meta["frame_count"],seconds=meta["duration_seconds"],
                     annotated_frames=len(frames),boxes=len(instances)))
    if (index+1)%300 == 0:
        print(f"Read {index+1}/{len(specs)} native files and MP4 headers", flush=True)

summary = {}
for src in stats:
    ds = durations[src]
    summary[src] = dict(stats[src]) | dict(mean_seconds=statistics.mean(ds),median_seconds=statistics.median(ds),
        min_seconds=min(ds),max_seconds=max(ds),total_seconds=sum(ds),
        fps_counts=dict(fps[src]),resolution_counts=dict(resolutions[src]),
        identifiable_parent_count=len(parents[src]),native_class_count=len(core.VOCABS[src]),
        labels=list(core.VOCABS[src]),label_box_observation_counts=dict(classes[src]))

split_rows = []
for r in db.execute("SELECT v.source_id, v.split, COUNT(*) clips, COUNT(DISTINCT s.component_uid) components FROM videos v JOIN split_assignments s USING(source_group) GROUP BY v.source_id,v.split"):
    split_rows.append(dict(r))

native_split_groups = defaultdict(lambda:defaultdict(set))
for item in specs:
    if item["native_split"]:
        native_split_groups[item["source"]][item["group"]].add(item["native_split"])
native_overlap = {src:[g for g,parts in groups.items() if len(parts)>1] for src,groups in native_split_groups.items()}

v4 = ROOT / "data/chimp_merge_v4"
patches = json.loads((v4/"friend1_corrections.json").read_text(encoding="utf-8"))["patches"]
by_video = defaultdict(list)
for patch in patches:
    by_video[patch["video_uid"]].append(patch)
replayed = []
for uid, batch in by_video.items():
    frames, instances, _ = core.native_records(selected_specs[uid], metadata_cache[uid])
    core.apply_corrections(selected_specs[uid], metadata_cache[uid], frames, instances, batch)
    replayed.append(uid)
tasks, duplicates, conflicts = {}, 0, []
for path in sorted(v4.glob("friend2*_reviewed.json")):
    for task in json.loads(path.read_text(encoding="utf-8")):
        vid = task["data"]["original_video_id"]
        annotation = [a for a in task["annotations"] if not a.get("was_cancelled",False)]
        assert len(annotation)==1
        result = annotation[0]["result"]
        if vid in tasks:
            duplicates += 1
            if tasks[vid] != result:
                conflicts.append(vid)
        tasks[vid] = result
regions = [r for result in tasks.values() for r in result if r.get("type")=="videorectangle"]
assert not conflicts
manual = dict(friend1_patch_count=len(patches),friend1_operations=dict(Counter(p["operation"] for p in patches)),
    friend1_clips=len(by_video),friend1_replayed_without_error=len(replayed),
    friend1_explicit_review_frames=len(json.loads((v4/"friend1_reviews.json").read_text(encoding="utf-8"))["frames"]),
    friend2_unique_clips=len(tasks),friend2_repeated_tasks=duplicates,friend2_conflicts=conflicts,friend2_rectangle_regions=len(regions),
    frozen_v3_active_patch_count=len(json.loads((base/"inputs/corrections.json").read_text())["patches"]),
    v4_is_built_release=(v4/"CURRENT.json").exists(),
    scope_note="Submissions remain separate from frozen v3. External evaluation uses its own reviewer-confirmed manifest; not every submitted/keyframe count is an independent human-drawn box.")

with (OUT/"native_video_inventory.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/"native_statistics.json").write_text(json.dumps(dict(date="2026-11-29",scope="Fresh native annotation parsing and MP4 sample-table headers; no full-video decoding or inference",frozen_build=current["build_id"],sources=summary,annotation_or_header_changes_from_frozen_build=changes,duplicate_identical_cb_label_rows=duplicate_labels,project_splits=split_rows,native_parent_split_overlaps=native_overlap,manual=manual),indent=2),encoding="utf-8")

# Candidate selection is prediction-blind, training-only, for annotation legibility.
selection = {}
for src,items in candidates.items():
    distinct={}
    for item in sorted(items,key=lambda x:-x["score"]):
        distinct.setdefault(item["video_uid"],item)
    selection[src]=list(distinct.values())[:4]
(QA/"example_candidates.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
print(json.dumps({"counts":{k:{f:v for f,v in s.items() if f not in {"labels","label_box_observation_counts"}} for k,s in summary.items()},"changed_inputs":changes,"manual":manual},indent=2),flush=True)
