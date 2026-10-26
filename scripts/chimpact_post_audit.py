"""Focused ChimpACT follow-up. Reuses prior audit evidence, never reruns it.

Stages: --snapshot, --build, --verify. Writes only chimpact_post_audit outputs.
No model, feature-cache, official-split or raw-dataset writes are implemented.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re
import sys
import textwrap
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data_audit/chimpact_individual"
OUT = ROOT / "data_audit/chimpact_post_audit"
RAW = ROOT / "data/ChimpACT_release_v1"
PARSER = ROOT / "notebooks/video_pipeline/chimpact.py"
SEED = 42
SPLITS = ("train", "val", "test")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(paths):
    return {str(p.resolve()): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns, "sha256": digest(p)}
            for p in sorted(set(paths))}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, fields):
    target = (OUT / name).resolve()
    if OUT.resolve() not in target.parents:
        raise ValueError("Refusing output outside the post-audit directory")
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def protected_paths():
    split_root = ROOT / "data/old_stuff/ChimpACT_processed/annotations/action"
    return [p for folder in (RAW, OLD) for p in folder.rglob("*") if p.is_file()] + [
        split_root / f"{s}_action.ava.csv" for s in SPLITS] + [ROOT / "notebooks/exploration/fusion_baseline.py"]


def snapshot_before():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Refusing to overwrite a previous post-audit investigation")
    if not OLD.is_dir():
        raise ValueError("Existing individual audit is required")
    previous = json.loads((OLD / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    if previous["status"] != "PASS":
        raise ValueError("Previous source-integrity audit did not pass")
    before = fingerprint(protected_paths())
    prior_raw_differences = [name for name, entry in previous["after"].items()
                            if RAW.resolve() in Path(name).parents and before.get(name, {}).get("sha256") != entry["sha256"]]
    if prior_raw_differences:
        raise ValueError(f"Raw sources differ from audited snapshot: {prior_raw_differences}")
    OUT.mkdir(parents=True, exist_ok=True)
    state = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "IN_PROGRESS", "before": before,
             "intentional_parser_before": fingerprint([PARSER]), "raw_changed_since_first_audit": prior_raw_differences,
             "protected_scope": "entire ChimpACT root, entire first audit directory, official split files and split-definition code"}
    (OUT / "SOURCE_INTEGRITY.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"Protected before-snapshot recorded: {len(before)} files; raw files match first audit.")


def verify_integrity():
    path = OUT / "SOURCE_INTEGRITY.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    after = fingerprint(protected_paths())
    before = state["before"]
    changed = [p for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]
    state.update(after=after, changed_protected_files=changed, intentional_parser_after=fingerprint([PARSER]),
                 status="PASS" if not changed else "FAIL", verified_utc=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if changed:
        raise ValueError(f"Protected source/prior-audit files changed: {changed}")
    print(f"Source integrity PASS: all {len(before)} protected files unchanged.")


def load_raw_counts():
    """Targeted corrected-label aggregation only, not video/geometry re-audit."""
    sys.path.insert(0, str(ROOT))
    from notebooks.video_pipeline.chimpact import parse_chimpact_action_list
    official_names = parse_chimpact_action_list(RAW / "action_list.txt")
    names = {i: official_names[i + 1]["name"] for i in range(23)}
    for raw, expected in {0: "moving", 1: "climbing", 2: "resting", 22: "displaying"}.items():
        assert names[raw] == expected
    metadata = {r["video_id"]: r for r in read_csv(OLD / "video_metadata.csv")}
    for row in metadata.values():
        row["fps"] = float(row["fps"])
        row["clip_start"] = int(row["clip_start"])
    counts, frame_rows, run_counts = {}, defaultdict(list), Counter()
    known_pass = False
    for video, meta in sorted(metadata.items()):
        raw = json.loads((RAW / "labels" / (video + ".json")).read_text(encoding="utf-8"))
        images = {im["id"]: int(Path(im["file_name"]).stem) * 10 for im in raw["images"]}
        actions = np.zeros(23, dtype=np.int64)
        tracks = defaultdict(list)
        for a in raw["annotations"]:
            ids = a["behaviors"]
            if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 23 for i in ids):
                raise ValueError(f"Invalid raw IDs in {video}: {ids!r}")
            frame = images[a["image_id"]]
            ids = sorted(set(ids))
            for i in ids:
                actions[i] += 1
                tracks[a["bbox_id_ori"], i].append(frame)
            frame_rows[video, frame].append({"bbox_id_ori": a["bbox_id_ori"], "raw_ids": ids, "actions": [names[i] for i in ids]})
            if video == "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000" and frame == 280 and a["bbox_id_ori"].startswith("28a1117a"):
                assert ids == [0]
                known_pass = True
        for (_, action), frames in tracks.items():
            frames = sorted(set(frames))
            run_counts[video, action] += 1 + sum(b - a != 10 for a, b in zip(frames, frames[1:]))
        counts[video] = {"instances": len(raw["annotations"]), "positives": actions, **meta}
    if not known_pass:
        raise ValueError("Known raw-ID-zero regression case failed")
    expected = {int(r["raw_id"]): int(r["total"]) for r in read_csv(OLD / "class_distribution_by_split.csv")}
    actual = sum((r["positives"] for r in counts.values()), np.zeros(23, dtype=np.int64))
    if any(actual[i] != expected[i] for i in range(23)):
        raise ValueError("Current raw action counts disagree with existing audit; stop rather than silently combine snapshots")
    return names, counts, frame_rows, run_counts


def focused_review(names, counts, annotations):
    candidates = read_csv(OLD / "near_duplicate_frame_candidates.csv")
    hashes = {(r["video_id"], int(r["frame"])): r for r in read_csv(OLD / "sampled_frame_hashes.csv")}
    relations = {tuple(sorted((r["video_a"], r["video_b"]))): r for r in read_csv(OLD / "clip_range_relationships.csv")}
    def key(r):
        rel = relations[tuple(sorted((r["video_a"], r["video_b"])))]
        return (int(r["phash_distance"]), r["session_a"] != r["session_b"], rel["relationship"] != "adjacent",
                int(rel["gap_source_frames"]), tuple(sorted((r["split_a"], r["split_b"]))), r["video_a"], int(r["frame_a"]), r["video_b"], int(r["frame_b"]))
    ranked = sorted(candidates, key=key)
    chosen, groups = [], defaultdict(list)
    for row in ranked:
        pair = tuple(sorted((row["video_a"], row["video_b"])))
        if not groups[pair]:
            groups[pair].append(row)
            chosen.append(row)
    # Include the two adjacent structural pairs with no <=6 pHash candidate.
    # Reuse sampled endpoint hashes; do not manufacture a low perceptual distance.
    for pair, rel in sorted(relations.items()):
        if rel["cross_split"] != "True" or rel["relationship"] != "adjacent" or pair in groups:
            continue
        va, vb = rel["video_a"], rel["video_b"]
        sa = max((r for (v, _), r in hashes.items() if v == va), key=lambda r: int(r["frame"]))
        sb = min((r for (v, _), r in hashes.items() if v == vb), key=lambda r: int(r["frame"]))
        row = {"video_a": va, "video_b": vb, "frame_a": sa["frame"], "frame_b": sb["frame"],
               "split_a": sa["split"], "split_b": sb["split"], "session_a": sa["session"], "session_b": sb["session"],
               "phash_distance": str((int(sa["phash"]) ^ int(sb["phash"])).bit_count()),
               "image_a": sa["review_image"], "image_b": sb["review_image"]}
        groups[pair].append(row)
        chosen.append(row)
    # Additional low-distance contexts, capped at two cases per video pair.
    for row in ranked:
        if len(chosen) >= 28:
            break
        pair = tuple(sorted((row["video_a"], row["video_b"])))
        if len(groups[pair]) >= 2 or any(row == r for r in groups[pair]):
            continue
        first = groups[pair][0]
        if max(abs(int(row["frame_a"]) - int(first["frame_a"])), abs(int(row["frame_b"]) - int(first["frame_b"]))) < 111:
            continue
        groups[pair].append(row)
        chosen.append(row)
    chosen.sort(key=key)
    output, index = [], []
    folder = OUT / "cross_split_visual_review"
    folder.mkdir(exist_ok=True)
    for number, row in enumerate(chosen, 1):
        case = f"CS{number:03d}"
        va, vb = row["video_a"], row["video_b"]
        fa, fb = int(row["frame_a"]), int(row["frame_b"])
        ha, hb = hashes[va, fa], hashes[vb, fb]
        rel = relations[tuple(sorted((va, vb)))]
        distance = int(row["phash_distance"])
        equality = ha["pixel_sha256"] == hb["pixel_sha256"]
        result = {"case_id": case, "session": row["session_a"], "same_session": row["session_a"] == row["session_b"],
                  "split_a": row["split_a"], "video_a": va, "frame_a": fa, "timestamp_a_seconds": fa / counts[va]["fps"],
                  "split_b": row["split_b"], "video_b": vb, "frame_b": fb, "timestamp_b_seconds": fb / counts[vb]["fps"],
                  "phash_distance": distance, "within_original_phash_threshold": distance <= 6,
                  "exact_pixel_hash_equal": equality, "pixel_sha256_a": ha["pixel_sha256"], "pixel_sha256_b": hb["pixel_sha256"],
                  "clip_relationship": "overlapping" if rel["relationship"] == "overlap" else rel["relationship"],
                  "clip_gap_source_frames": int(rel["gap_source_frames"]), "clip_gap_seconds_estimate": rel["gap_seconds_estimate"],
                  "review_frame_separation_source_frames": abs(counts[va]["clip_start"] + fa - counts[vb]["clip_start"] - fb),
                  "review_frame_separation_seconds_estimate": abs(counts[va]["clip_start"] + fa - counts[vb]["clip_start"] - fb) / counts[va]["fps"]
                        if counts[va]["fps"] == counts[vb]["fps"] else "",
                  "automatic_categories": ";".join(["STRUCTURAL_DEPENDENCE"] + (["ADJACENT_CONTEXT"] if rel["relationship"] == "adjacent" else [])
                       + (["VISUAL_SIMILARITY_CANDIDATE"] if distance <= 6 else []) + (["EXACT_DUPLICATE"] if equality else ["NO_EXACT_DUPLICATE"])),
                  "reviewer_decision": "", "reviewer_notes": ""}
        for side, video, frame in (("a", va, fa), ("b", vb, fb)):
            instances = annotations.get((video, frame))
            result[f"annotation_status_{side}"] = "ANNOTATED" if instances is not None else "UNANNOTATED_FRAME"
            result[f"action_labels_{side}"] = json.dumps(sorted({a for r in instances for a in r["actions"]})) if instances is not None else ""
            result[f"chimp_annotations_{side}"] = json.dumps(instances) if instances is not None else ""
            nearest = min((f for v, f in annotations if v == video), key=lambda f: (abs(f - frame), f))
            result[f"nearest_annotated_frame_{side}"] = nearest
            result[f"nearest_frame_action_labels_{side}"] = json.dumps(sorted({a for r in annotations[video, nearest] for a in r["actions"]}))
        path = folder / (case + ".jpg")
        make_pair_image(path, result, OLD / row["image_a"], OLD / row["image_b"])
        result["comparison_image"] = str(path.relative_to(OUT))
        output.append(result)
        index.append({"case_id": case, "image": result["comparison_image"], "video_a": va, "frame_a": fa, "video_b": vb, "frame_b": fb,
                      "phash_distance": distance, "clip_relationship": result["clip_relationship"]})
    write_csv("CROSS_SPLIT_REVIEW.csv", output, list(output[0]))
    write_csv("CROSS_SPLIT_VISUAL_REVIEW_INDEX.csv", index, list(index[0]))
    # Four-case overview pages assist actual visual review, not automatic labels.
    for start in range(0, len(output), 4):
        page = Image.new("RGB", (1400, 800), "white")
        for j, row in enumerate(output[start:start + 4]):
            with Image.open(OUT / row["comparison_image"]) as image:
                page.paste(image.resize((700, 400)), ((j % 2) * 700, (j // 2) * 400))
        page.save(folder / f"overview_{start // 4 + 1:02d}.jpg", quality=95)
    return output


def make_pair_image(path, row, path_a, path_b):
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    f = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    f2 = ImageFont.truetype(str(font_path), 17) if font_path.exists() else ImageFont.load_default()
    image = Image.new("RGB", (1400, 800), "white")
    d = ImageDraw.Draw(image)
    d.text((16, 12), f"{row['case_id']} | pHash {row['phash_distance']} | exact pixels equal: {row['exact_pixel_hash_equal']} | {row['clip_relationship']}", fill="black", font=f)
    d.text((16, 42), f"Audit layout only. Similarity is NOT duplicate proof. Session: {row['session']}", fill="black", font=f2)
    for i, side, path_in in ((0, "a", path_a), (1, "b", path_b)):
        x = 10 + i * 700
        with Image.open(path_in) as original:
            image.paste(ImageOps.pad(original.convert("RGB"), (680, 525), color=(24, 24, 24)), (x, 80))
        lines = [row[f"split_{side}"], *textwrap.wrap(row[f"video_{side}"], width=61),
                 f"frame={row[f'frame_{side}']} | nominal time={row[f'timestamp_{side}_seconds']:.3f}s"]
        for j, text in enumerate(lines):
            d.text((x + 3, 620 + j * 27), text, font=f2, fill="black")
    image.save(path, quality=95)


def search_grouped(counts, trials=200000):
    """Seeded multi-start search over session assignments, never over frames."""
    sessions = sorted({r["session"] for r in counts.values()})
    group_counts = np.array([[sum(r["session"] == g for r in counts.values()),
                              sum(r["instances"] for r in counts.values() if r["session"] == g)] for g in sessions], dtype=float)
    action_counts = np.array([sum((r["positives"] for r in counts.values() if r["session"] == g), np.zeros(23, dtype=np.int64)) for g in sessions], dtype=float)
    totals = action_counts.sum(0)
    support = (action_counts > 0).sum(0)
    possible = np.minimum(3, support)
    forced = sorted({int(np.flatnonzero(action_counts[:, a])[0]) for a in range(23) if support[a] == 1})
    target = np.array([[sum(r["split"] == s for r in counts.values()) / len(counts),
                        sum(r["instances"] for r in counts.values() if r["split"] == s) / sum(r["instances"] for r in counts.values())] for s in SPLITS])
    target_actions = np.array([sum((r["positives"] for r in counts.values() if r["split"] == s), np.zeros(23, dtype=np.int64)) / totals for s in SPLITS])
    def score(assignments, details=False):
        assignments = np.atleast_2d(assignments)
        gc = np.stack([(assignments == s).astype(float) @ group_counts for s in range(3)], axis=1)
        ac = np.stack([(assignments == s).astype(float) @ action_counts for s in range(3)], axis=1)
        fractions = gc / group_counts.sum(0)
        valid = (gc[:, :, 0] > 0).all(1) & (fractions[:, 0, 0] >= .60) & (fractions[:, 0, 0] <= .90)
        valid &= (fractions[:, 1:, 0] >= .05).all(1) & (fractions[:, 1:, 0] <= .25).all(1)
        missing_train = (ac[:, 0] == 0).sum(1)
        lost_coverage = (possible[None, :] - (ac > 0).sum(1)).sum(1)
        size_error = (((fractions - target) ** 2) / (target + .02)).sum(axis=(1, 2))
        label_error = np.abs(ac[:, :, support >= 3] / totals[support >= 3] - target_actions[:, support >= 3]).mean(axis=(1, 2))
        value = 10000 * missing_train + 25 * lost_coverage + 100 * size_error + 2 * label_error
        value[~valid] = float("inf")
        if details:
            return {"score": float(value[0]), "missing_train_classes": int(missing_train[0]),
                    "lost_potential_class_split_coverage": int(lost_coverage[0]), "size_error": float(size_error[0]),
                    "label_fraction_error": float(label_error[0]), "videos_instances_by_split": gc[0].astype(int).tolist()}
        return value
    rng = np.random.default_rng(SEED)
    best = {}
    eligible = 0
    for start in range(0, trials, 4096):
        n = min(4096, trials - start)
        draw = rng.random((n, len(sessions)))
        assignments = np.where(draw < target[0, 0], 0, np.where(draw < target[:2, 0].sum(), 1, 2)).astype(np.int8)
        assignments[:, forced] = 0
        scores = score(assignments)
        eligible += int(np.isfinite(scores).sum())
        for index in np.argsort(scores, kind="stable")[:20]:
            if np.isfinite(scores[index]):
                key = tuple(int(n) for n in assignments[index])
                best[key] = float(scores[index])
        best = dict(sorted(best.items(), key=lambda item: (item[1], item[0]))[:20])
    if not best:
        raise ValueError("No admissible grouped proposal found")
    local_evaluations = 0
    for initial in list(best)[:10]:
        current = np.array(initial, dtype=np.int8)
        for _ in range(10):
            neighbours = [current.copy()]
            for i in range(len(sessions)):
                if i in forced:
                    continue
                for s in range(3):
                    if s != current[i]:
                        a = current.copy()
                        a[i] = s
                        neighbours.append(a)
            for i, j in combinations(range(len(sessions)), 2):
                if i not in forced and j not in forced and current[i] != current[j]:
                    a = current.copy()
                    a[i], a[j] = a[j], a[i]
                    neighbours.append(a)
            neighbours = np.array(neighbours)
            values = score(neighbours)
            local_evaluations += len(values)
            index = int(np.argmin(values))
            if values[index] >= values[0] - 1e-12:
                break
            current = neighbours[index]
        best[tuple(int(n) for n in current)] = float(score(current)[0])
    chosen = min(best, key=lambda key: (best[key], key))
    assignment = {g: SPLITS[chosen[i]] for i, g in enumerate(sessions)}
    search = {"seed": SEED, "random_assignments_evaluated": trials, "eligible_random_assignments_including_repeats": eligible,
              "local_neighbour_evaluations": local_evaluations, "local_starts": 10, "max_local_iterations": 10,
              "forced_training_sessions_for_single_session_classes": [sessions[i] for i in forced],
              "weights": {"absent_training_class": 10000, "lost_potential_class_split_coverage": 25, "size_error": 100, "label_fraction_error": 2},
              "size_formula": "sum over splits and video/instance totals of (fraction-target)^2/(target+.02)",
              "label_formula": "mean absolute class-fraction deviation from official split fractions, classes with >=3 supporting sessions only",
              "constraints": "session isolation; nonempty splits; train 60..90% videos, each heldout split 5..25%; singleton-support sessions in train",
              "objective": score(np.array(chosen), details=True), "global_optimality_claim": False,
              "target_video_instance_fractions": target.tolist(),
              "top_assignments": [{"score": value, "assignment": dict(zip(sessions, (SPLITS[i] for i in key)))} for key, value in sorted(best.items(), key=lambda p: (p[1], p[0]))[:10]]}
    (OUT / "GROUPED_SEARCH.json").write_text(json.dumps(search, indent=2), encoding="utf-8")
    return assignment, search


def feasibility(positives, sessions, phase):
    """Descriptive triage heuristics, NOT statistical power thresholds."""
    if positives == 0:
        return {"train": "NOT_LEARNABLE_FROM_TRAIN", "val": "NOT_EVALUABLE_IN_VALIDATION", "test": "NOT_EVALUABLE_IN_TEST"}[phase]
    if positives >= 100 and sessions >= 3:
        return "ADEQUATE"
    if positives >= 20 and sessions >= 2:
        return "LIMITED"
    return "VERY_LIMITED"


def distribution_tables(names, counts, runs, assignment):
    proposal = [{"protocol": "session_grouped_proposal", "video": r["filename"], "video_id": v, "parent_session": r["session"],
                 "official_split": r["split"], "proposed_split": assignment[r["session"]], "instance_count": r["instances"],
                 "action_positive_count": int(r["positives"].sum())} for v, r in sorted(counts.items())]
    write_csv("session_grouped_proposal.csv", proposal, list(proposal[0]))
    if len(proposal) != len(counts) or len({r["video"] for r in proposal}) != len(counts):
        raise ValueError("Proposal does not cover each video exactly once")
    grouped_distribution, learnability = [], []
    summaries = {}
    for protocol in ("official", "session_grouped_proposal"):
        summaries[protocol] = []
        for split in SPLITS:
            subset = [r for r in counts.values() if (r["split"] if protocol == "official" else assignment[r["session"]]) == split]
            summaries[protocol].append({"split": split, "sessions": len({r["session"] for r in subset}), "videos": len(subset),
                          "video_fraction": len(subset) / len(counts), "instances": sum(r["instances"] for r in subset),
                          "instance_fraction": sum(r["instances"] for r in subset) / sum(r["instances"] for r in counts.values()),
                          "action_positives": int(sum(r["positives"].sum() for r in subset)),
                          "classes_with_positives": int((sum((r["positives"] for r in subset), np.zeros(23)) > 0).sum())})
    for action, name in names.items():
        supporting = [(v, r) for v, r in counts.items() if r["positives"][action] > 0]
        row = {"raw_id": action, "model_class_index": action, "action_list_id": action + 1, "action": name,
               "total_positives": int(sum(r["positives"][action] for _, r in supporting)), "videos": len(supporting),
               "sessions": len({r["session"] for _, r in supporting}), "temporal_action_runs": sum(runs[v, action] for v, _ in supporting),
               "all_three_splits_impossible_with_isolation": len({r["session"] for _, r in supporting}) < 3}
        gd = {"raw_id": action, "action": name}
        for protocol, short in (("official", "official"), ("session_grouped_proposal", "grouped")):
            for split in SPLITS:
                vv = [(v, r) for v, r in supporting if (r["split"] if protocol == "official" else assignment[r["session"]]) == split]
                n = int(sum(r["positives"][action] for _, r in vv))
                ns = len({r["session"] for _, r in vv})
                row[f"{short}_{split}_positives"] = n
                row[f"{short}_{split}_supporting_videos"] = len(vv)
                row[f"{short}_{split}_supporting_sessions"] = ns
                row[f"{short}_{split}_temporal_runs"] = sum(runs[v, action] for v, _ in vv)
                row[f"{short}_{split}_feasibility"] = feasibility(n, ns, split)
                if short == "grouped":
                    gd[f"{split}_positives"] = n
                    gd[f"{split}_supporting_sessions"] = ns
                    gd[f"{split}_supporting_videos"] = len(vv)
        learnability.append(row)
        grouped_distribution.append(gd)
    write_csv("session_grouped_class_distribution.csv", grouped_distribution, list(grouped_distribution[0]))
    write_csv("class_learnability.csv", learnability, list(learnability[0]))
    summary_rows = [{"protocol": protocol, **row} for protocol, rows in summaries.items() for row in rows]
    write_csv("protocol_summary.csv", summary_rows, list(summary_rows[0]))
    return proposal, grouped_distribution, learnability, summaries


def md_table(rows, fields):
    def c(v):
        return str(v).replace("|", "/").replace("\n", " ")
    return "| " + " | ".join(fields) + " |\n| " + " | ".join("---" for _ in fields) + " |\n" + "\n".join("| " + " | ".join(c(r.get(k, "")) for k in fields) + " |" for r in rows)


def render_reports(names, counts, review, assignment, search, learned, summaries):
    audit = json.loads((OLD / "audit_summary.json").read_text(encoding="utf-8"))
    missing = {protocol: {s: [r["action"] for r in learned if r[f"{protocol}_{s}_positives"] == 0] for s in SPLITS} for protocol in ("official", "grouped")}
    summary_text = {}
    for protocol, rows in summaries.items():
        summary_text[protocol] = md_table([{**r, "video_fraction": f"{r['video_fraction']:.1%}", "instance_fraction": f"{r['instance_fraction']:.1%}"} for r in rows],
                                        ["split", "sessions", "videos", "video_fraction", "instances", "instance_fraction", "action_positives", "classes_with_positives"])
    chosen_summary = summary_text["session_grouped_proposal"]
    mapping_rows = [{"parent_session": g, "proposed_split": split, "videos": sum(r["session"] == g for r in counts.values())} for g, split in sorted(assignment.items())]
    shared_official = sum(row["cross_split"] == "True" for row in read_csv(OLD / "session_split_overlap.csv"))
    adjacent = sum(r["clip_relationship"] == "adjacent" for r in review)
    phash = sum(r["within_original_phash_threshold"] for r in review)
    exact = sum(r["exact_pixel_hash_equal"] for r in review)
    combinations_ = Counter(" / ".join(sorted((r["split_a"], r["split_b"]))) for r in review)
    impossible = [r["action"] for r in learned if r["all_three_splits_impossible_with_isolation"]]
    grouped_body = f"""# session_grouped_proposal (not official)

## Size and isolation

{chosen_summary}

All {len(counts)} videos are assigned exactly once. All {len(assignment)} filename-derived parent sessions belong to exactly one proposed split. Cross-split parent-session overlap: **0**, compared with **{shared_official}** in the official protocol. No source, official split file or training configuration was changed.

Absent from grouped train: **{missing['grouped']['train']}**.

Absent from grouped validation: **{missing['grouped']['val']}**.

Absent from grouped test: **{missing['grouped']['test']}**.

## Search and policy

Seed {SEED}; {search['random_assignments_evaluated']:,} random assignments evaluated ({search['eligible_random_assignments_including_repeats']:,} admissible, including repeats), followed by {search['local_neighbour_evaluations']:,} move/swap neighbour evaluations across 10 starting assignments. This is a finite heuristic search, not a proven global optimum. Exact objective, target fractions, top alternatives and assignment are in `GROUPED_SEARCH.json`.

Hard constraints: one split per session, nonempty splits, training 60–90% of videos and each held-out split 5–25%. These are broad search bounds, not desired final proportions. Sessions containing any class supported by only one session are allocated to training: `{search['forced_training_sessions_for_single_session_classes']}`. This is an explicit **trainability-priority policy**, not a claim that these rare actions become learnable from one event. It sacrifices their held-out evaluation because the same session cannot be duplicated into validation/test.

Score = 10000 x absent training classes + 25 x lost potential class/split coverage + 100 x size error + 2 x action-fraction error. Potential coverage per class is min(3, supporting sessions); it is an upper bound, not a guarantee that all classes can reach it simultaneously. Size error compares both video and instance fractions with official targets. Action error averages class-positive fractions only for classes with at least three supporting sessions. Coverage includes rare classes but never manufactures examples or duplicates sessions. Final objective components: `{search['objective']}`.

## Trade-offs

Classes mathematically unable to cover all three splits under session isolation: {', '.join(impossible)}. Their support spans fewer than three sessions. Three or more supporting sessions is necessary, not sufficient, for simultaneous full coverage across all labels. The chosen assignment's actual absences are reported above; no fake balance is claimed.

This proposal uses dataset labels for stratification only. It was not selected using model/test performance. Treat it as **pending user approval** and freeze/version any accepted protocol before training. It tests held-out filename-derived recording sessions, not guaranteed unseen biological individuals or new sites. There are only {len(assignment)} independent recording groups, and temporal observations inside them remain correlated.

{md_table(mapping_rows, ['parent_session','proposed_split','videos'])}
"""
    (OUT / "session_grouped_summary.md").write_text(grouped_body, encoding="utf-8")
    compare = f"""# Official versus session-grouped evaluation

## Official protocol

{summary_text['official']}

Advantages: preserves comparability with the existing local official ChimpACT split/benchmark convention. Limitations: **{shared_official}/{len(assignment)}** parent sessions cross splits and the first audit found 19 adjacent cross-split clip pairs. Same-session context is structural dependence, not proof that video files or sampled pixels are duplicates. Existing exact video/frame hash checks found none. Official train absences: {missing['official']['train']}; validation absences: {missing['official']['val']}; test absences: {missing['official']['test']}.

## Proposed session_grouped_proposal

{chosen_summary}

Advantages: zero parent-session sharing across splits, a stronger held-out-recording test and transparent grouped allocation. Limitations: fewer independent groups per evaluation split, changed rare-action support, and no direct equivalence to published official-split scores. Grouped train absences: {missing['grouped']['train']}; validation absences: {missing['grouped']['val']}; test absences: {missing['grouped']['test']}.

The singleton-session training policy deliberately changes which questions can be evaluated: putting the sole erection/begging-related session in train does not create held-out test support. A rare class present in training may still be VERY_LIMITED. Neither protocol is universally better. Use the official split for benchmark comparability and, if approved, a separately labelled grouped experiment for unseen-session generalisation. Do not pool the two protocols' scores or overwrite official split files. No protocol was installed in a loader/config, and no training or model selection took place.

See `RARE_CLASS_EVALUATION_REPORT.md` for the per-action comparison and support heuristics, and `session_grouped_summary.md` for search details and full session assignments.
"""
    (OUT / "OFFICIAL_VS_SESSION_GROUPED.md").write_text(compare, encoding="utf-8")
    rare_lines = ["# Rare-class learnability and evaluation", "",
        "Counts were recomputed directly from the current raw ChimpACT JSON with validated raw 0..22 mapping, and reconciled against the first audit's class totals. No processed action columns or historical model outputs were used. One positive means one chimp-instance annotation with that action, not one independent behaviour event.", "",
        "## Transparent descriptive heuristics", "",
        "- Zero train positives: NOT_LEARNABLE_FROM_TRAIN. Zero validation positives: NOT_EVALUABLE_IN_VALIDATION. Zero test positives: NOT_EVALUABLE_IN_TEST (no positive-class discrimination/AP support; negative-only false-positive checks remain possible).",
        "- At least 100 positives AND at least 3 supporting sessions in that split: ADEQUATE for descriptive triage, not proven statistical power or model quality.",
        "- Otherwise at least 20 positives AND at least 2 supporting sessions: LIMITED.",
        "- Any remaining nonzero support: VERY_LIMITED. A large frame count from one session is still VERY_LIMITED by this rule.",
        "- These are explicit project review heuristics, not universal statistical thresholds. An evaluation split with positives but no training examples does not establish learned recognition of that class; consult both statuses together.", "",
        "## Global support and temporal clustering", "",
        md_table([{"Action": r["action"], "Positives": r["total_positives"], "Videos": r["videos"], "Sessions": r["sessions"], "Action runs": r["temporal_action_runs"]} for r in learned], ["Action", "Positives", "Videos", "Sessions", "Action runs"]), "",
        "A temporal action run is consecutive appearances of one action in one clip/original-UUID namespace at 10-frame annotation gaps. Other co-occurring labels can change without ending that action's run. Missing observations or clip boundaries break runs. Runs are not independently validated events: one event can span multiple clips/runs, while behaviour can change between samples. These action-specific runs therefore differ legitimately from the first audit's exact-multi-label-set runs. For example, 45 begging positives must not be described as 45 independent events."]
    for protocol, title in (("official", "Official"), ("grouped", "Proposed grouped")):
        rare_lines += ["", f"## {title} support and feasibility for every action", "", md_table([
            {"Action": r["action"], "Train +": r[f"{protocol}_train_positives"], "Train status": r[f"{protocol}_train_feasibility"],
             "Val +": r[f"{protocol}_val_positives"], "Val status": r[f"{protocol}_val_feasibility"],
             "Test +": r[f"{protocol}_test_positives"], "Test status": r[f"{protocol}_test_feasibility"]} for r in learned],
            ["Action", "Train +", "Train status", "Val +", "Val status", "Test +", "Test status"])]
    rare_lines += ["", "## Constraints and implications", "", f"Fewer-than-three-session classes: {', '.join(impossible)}. They cannot occupy all three disjoint session splits. Under the selected training-priority policy, grouped train is missing {len(missing['grouped']['train'])} classes and grouped test is missing {len(missing['grouped']['test'])}. These absences are real constraints/trade-offs, not annotations to delete or fill synthetically.",
                   "The full machine-readable per-action comparison, including video/session support and temporal runs in each split, is `class_learnability.csv`. Preserve all 23 classes. Report per-class supports and uncertainty alongside any later metrics. Do not average undefined positive-class AP values as if they were supported measurements. No rare class was removed, reweighted, relabelled or trained here."]
    (OUT / "RARE_CLASS_EVALUATION_REPORT.md").write_text("\n".join(rare_lines) + "\n", encoding="utf-8")
    (OUT / "NEXT_STEP_CLEANLAB.md").write_text("""# Cleanlab remains deferred

No Cleanlab API, model training or embeddings were run.

A later phase needs corrected stable multi-label targets, fixed class ordering
(raw/model 0..22; moving first, displaying last), stable clip/frame/original-UUID
sample IDs, and explicit namespace metadata on every exported label column.
The current legacy manifest API uses one-based action-list IDs and must be mapped
exactly once into model indices. Do not reuse cached targets without provenance
and row-alignment checks.

Generate session-grouped out-of-fold predictions: every scored example's session
must be absent from the fitting data for that prediction. Keep an aligned N x23
matrix of out-of-sample probabilities plus fold/group membership and calibration
provenance. Never use same-example in-sample predictions as evidence of label
errors, and never tune a label-quality rule using final test outcomes.

Singleton-session actions cannot simultaneously supply training and held-out
examples in the fold where their session is held out. Near-zero/absent training
support requires a declared exclusion-from-automated-scoring or uncertainty policy,
not fabricated confident probabilities. Human review is especially important.

Use a suitable multi-label method for potential missing/spurious-label
prioritisation, not automatic correction. Optional later embeddings/outlier or
non-IID review may complement it. Cleanlab does not solve session leakage itself,
establish biological identity, prove perceptual duplicates or replace a grouped
evaluation design. Decide/freeze the protocol and resolve parser/cache provenance
before any such phase.
""", encoding="utf-8")
    report = f"""# ChimpACT post-audit follow-up

## 1. Executive Summary

This is a targeted follow-up using the immutable first audit, not a full audit rerun. No source video was decoded again, no global pHash search was repeated, and no dataset outside ChimpACT was used. Raw JSON was read only to validate labels, annotate review references and calculate grouped/rare-class support.

| Finding | Severity | Status | Evidence / action |
| --- | --- | --- | --- |
| Official parent-session sharing | HIGH | CONFIRMED | {shared_official}/{len(assignment)} sessions cross splits; preserve official benchmark and assess an additional grouped protocol |
| Similar/adjacent context | MEDIUM | CANDIDATE | {len(review)} curated cases; {phash} within pHash<=6. Visual similarity is not duplicate proof |
| Exact video/pixel duplicates | INFORMATIONAL | NO EVIDENCE FOUND | Prior audit zero exact matches; {exact} exact pixel matches in curated set |
| Shared legacy action parsers | HIGH | CONFIRMED, FIXED IN CODE | Raw zero retained, names corrected, invalid IDs fail; historical outputs untouched |
| Independent whole-video notebook copy | HIGH | CONFIRMED, STILL UNSAFE | Does not call fixed helper; documented do-not-run warning, not programmatically blocked or edited |
| Grouped evaluation | INFORMATIONAL | PROPOSAL ONLY | Zero shared sessions; not installed or called official |
| Rare-action weakness | HIGH | CONFIRMED | {len(impossible)} classes cannot cover three isolated splits; feasibility tables required before training |

## 2. Cross-Split Review

**{len(review)} cases prepared**, spanning {len({tuple(sorted((r['video_a'],r['video_b']))) for r in review})} distinct video pairs. {adjacent} adjacent-context cases, {len(review) - adjacent} separate-range cases; {phash} perceptual candidates and {len(review) - phash} structural endpoint cases above the original pHash threshold. Split combinations: `{dict(combinations_)}`. The set includes all 19 adjacent cross-split clip relationships, even the two without pHash<=6 candidates. No relation is automatically labelled LEAKAGE. Automatic categories describe only same-session, adjacency, exact pixel equality and threshold facts.

`CROSS_SPLIT_REVIEW.csv` records nominal frame/FPS timestamps, exact RGB SHA-256 equality from the original pre-JPEG hash evidence, pHash distance, inferred source-frame separation, relationship, and exact-frame raw action labels when available. Many endpoint frames (e.g. 999) are not annotated: their status is UNANNOTATED_FRAME, not empty/background. Nearest annotated labels have separately named columns and are NOT attributed to the reviewed frame. Multiple chimps' UUIDs and labels are retained in JSON cells.

Every case has a side-by-side image and index entry. Media are reused from prior sampled JPEGs; only new display copies/captions/padding are created. The original exact hashes were computed before lossy JPEG export, so the hash column does not certify JPEG pixel equivalence. Nominal seconds and source-frame range interpretation are estimates, not independently verified recording timestamps.

VISUAL_REVIEW_STATUS_PENDING: The generated comparison images require actual visual inspection before final delivery. Human reviewer_decision and reviewer_notes fields remain blank by request.

## 3. Legacy Parser

The known raw frame-280 `[0]` case passed before editing. Both `extract_chimpact_actions` and the equivalent per-chimp loop in `notebooks/video_pipeline/chimpact.py` are repaired. parse_action_list remains in the 1..23 namespace; raw r is looked up at r+1. Compatibility is explicit: raw `[0,19]` -> manifest action IDs `[1,20]` -> model indices `[0,19]` -> moving/playing. Empty lists remain empty. Invalid/unmapped IDs raise clearly instead of partially shifting labels.

28 relevant parser/pipeline tests passed, zero failed, including exact raw/list/model index alignment. The initial sandbox run hit temporary-directory access errors; the approved normal-environment rerun passed. `LEGACY_PARSER_IMPACT.md` records 3 executable shared-helper caller paths and one independent unsafe notebook copy. The latter is a remaining decision, not falsely claimed fixed/quarantined. Source references alone do not prove that any particular saved model/cache is corrupted. No historical manifest, target, feature bundle, head, threshold, prediction or caption was regenerated.

## 4. Official vs Session-Grouped Protocol

Official:

{summary_text['official']}

Proposed **session_grouped_proposal**:

{chosen_summary}

Official session overlap: {shared_official}. Proposed overlap: **0**. The proposal searched {search['random_assignments_evaluated']:,} seeded assignments plus local refinement with size, action and rare-class coverage terms. All clips stay with their parent session. It is not a new official split and has not changed any loader/config. It measures a different generalisation question, so it is not automatically superior for every research aim. See `OFFICIAL_VS_SESSION_GROUPED.md` and `session_grouped_summary.md`.

## 5. Rare-Class Feasibility

Official training absences: {missing['official']['train']}. Official test absences: {missing['official']['test']}.

Grouped training absences: {missing['grouped']['train']}. Grouped validation absences: {missing['grouped']['val']}. Grouped test absences: {missing['grouped']['test']}.

Classes supported by fewer than three sessions: {', '.join(impossible)}. The proposal places singleton-support sessions in training to prefer target availability, which prevents held-out positive evaluation of those actions. One positive erection frame in train still does not make the class meaningfully learnable. ADEQUATE/LIMITED/VERY_LIMITED and zero-support statuses use documented descriptive heuristics, not universal power thresholds. `RARE_CLASS_EVALUATION_REPORT.md` covers every action under both protocols with video, session and action-specific temporal-run support. 45 begging positives are not 45 independent events.

## 6. Recommendations Before Training

1. Do not rerun the independently broken whole-video notebook extraction. Decide whether to patch/remove that copied parser in a separate authorised change. Shared parser fixes do not migrate cached artifacts.
2. Review `CROSS_SPLIT_REVIEW.csv` with its images and record human decisions. Keep perceptual similarities as candidates without exact/temporal evidence sufficient for a stronger claim.
3. Decide which research question is primary. Keep official benchmarking; approve/version the separate grouped protocol before fitting or comparing models. Do not duplicate sessions to force rare-class coverage.
4. Agree which classes can support training, threshold calibration and positive test metrics. Preserve all source classes and explicitly report unsupported metrics/very limited support.
5. Separately assess cache/manifest provenance and aligned targets before any requested regeneration. Only afterward design grouped out-of-sample multi-label predictions for a later label-quality phase (`NEXT_STEP_CLEANLAB.md`).

### Preservation and scope

`SOURCE_INTEGRITY.json` verifies raw videos/JSON/action_list, official split definitions and the entire previous audit directory. Existing-code edits are limited to the parser and its relevant existing tests; new code consists of the focused follow-up script and regression tests. No official split, dataset file, old audit result or model artifact is written. Cleanlab/model training/other-dataset analysis: **NO**.
"""
    (OUT / "CHIMPACT_POST_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    summary = {"protocol": "session_grouped_proposal", "seed": SEED, "review_cases": len(review), "adjacent_context_cases": adjacent,
               "visual_similarity_candidates_retained": phash, "exact_reviewed_pixel_duplicates": exact,
               "distinct_review_video_pairs": len({tuple(sorted((r['video_a'], r['video_b']))) for r in review}),
               "split_pair_case_counts": dict(combinations_), "official_cross_split_sessions": shared_official,
               "grouped_cross_split_sessions": 0, "grouped_split_summary": summaries["session_grouped_proposal"],
               "official_absent_classes": missing["official"], "grouped_absent_classes": missing["grouped"],
               "full_three_split_coverage_impossible_classes": impossible, "production_shared_parser_caller_paths": 3,
               "independent_unsafe_notebook_copies": 1, "parser_regression_tests_passed": 28,
               "visual_review_status": "PENDING", "trained_model": False, "cleanlab_run": False, "other_datasets_used": False}
    (OUT / "POST_AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build():
    if not (OUT / "SOURCE_INTEGRITY.json").is_file():
        raise ValueError("Run --snapshot before any follow-up writes")
    if (OUT / "CROSS_SPLIT_REVIEW.csv").exists():
        raise ValueError("Refusing to overwrite an existing review set or reviewer decisions")
    verify_integrity()
    names, counts, annotations, runs = load_raw_counts()
    print("Targeted raw-label reconciliation and frame-280 safeguard PASS", flush=True)
    review = focused_review(names, counts, annotations)
    print(f"Curated {len(review)} cases; searching seeded grouped assignments (no training)", flush=True)
    assignment, search = search_grouped(counts)
    _, _, learned, summaries = distribution_tables(names, counts, runs, assignment)
    summary = render_reports(names, counts, review, assignment, search, learned, summaries)
    verify_integrity()
    print(json.dumps(summary, indent=2))


def finalise():
    """Validate focused outputs and incorporate actual recorded visual review."""
    notes = OUT / "VISUAL_REVIEW_OBSERVATIONS.md"
    if not notes.is_file() or not notes.read_text(encoding="utf-8").strip():
        raise ValueError("Actual visual review notes are required")
    review = read_csv(OUT / "CROSS_SPLIT_REVIEW.csv")
    index = read_csv(OUT / "CROSS_SPLIT_VISUAL_REVIEW_INDEX.csv")
    assert len(review) == len(index) == len({r["case_id"] for r in review})
    assert 20 <= len(review) <= 40
    assert all(not r["reviewer_decision"] and not r["reviewer_notes"] for r in review)
    hashes = {(r["video_id"], int(r["frame"])): r for r in read_csv(OLD / "sampled_frame_hashes.csv")}
    actions, _, annotation_rows, _ = load_raw_counts()
    for row in review:
        a, b = hashes[row["video_a"], int(row["frame_a"])], hashes[row["video_b"], int(row["frame_b"])]
        distance = (int(a["phash"]) ^ int(b["phash"])).bit_count()
        assert distance == int(row["phash_distance"])
        assert row["exact_pixel_hash_equal"] == str(a["pixel_sha256"] == b["pixel_sha256"])
        assert "LEAKAGE" not in row["automatic_categories"]
        for side in ("a", "b"):
            video, frame = row[f"video_{side}"], int(row[f"frame_{side}"])
            actual = annotation_rows.get((video, frame))
            if actual is None:
                assert row[f"annotation_status_{side}"] == "UNANNOTATED_FRAME"
                assert row[f"action_labels_{side}"] == ""
            else:
                assert row[f"annotation_status_{side}"] == "ANNOTATED"
                assert json.loads(row[f"chimp_annotations_{side}"]) == actual
                assert json.loads(row[f"action_labels_{side}"]) == sorted({a for r in actual for a in r["actions"]})
    proposal = read_csv(OUT / "session_grouped_proposal.csv")
    assert len(proposal) == len({r["video"] for r in proposal}) == 163
    by_session = defaultdict(set)
    for row in proposal:
        assert (RAW / "videos_full" / row["video"]).is_file()
        by_session[row["parent_session"]].add(row["proposed_split"])
    assert all(len(s) == 1 for s in by_session.values())
    required = ["CHIMPACT_POST_AUDIT_REPORT.md", "CROSS_SPLIT_REVIEW.csv", "CROSS_SPLIT_VISUAL_REVIEW_INDEX.csv",
                "LEGACY_PARSER_IMPACT.md", "session_grouped_proposal.csv", "session_grouped_class_distribution.csv",
                "session_grouped_summary.md", "OFFICIAL_VS_SESSION_GROUPED.md", "RARE_CLASS_EVALUATION_REPORT.md", "NEXT_STEP_CLEANLAB.md"]
    assert all((OUT / name).is_file() for name in required)
    csv_counts = {}
    for path in OUT.glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames
            rows = list(reader)
            assert all(None not in r and all(v is not None for v in r.values()) for r in rows)
            csv_counts[path.name] = len(rows)
    for path in (OUT / "cross_split_visual_review").glob("*.jpg"):
        with Image.open(path) as image:
            image.verify()
    assert all((OUT / r["image"]).is_file() for r in index)
    test_root = ET.parse(OUT / "regression_tests.xml").getroot()
    cases = list(test_root.iter("testcase"))
    failed = sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
    skipped = sum(c.find("skipped") is not None for c in cases)
    assert failed == skipped == 0
    parser_cases = [c for c in cases if "test_video_pipeline" in c.attrib.get("classname", "") or "test_chimpact_parser_regression" in c.attrib.get("classname", "")]
    assert len(parser_cases) == 28
    summary_path = OUT / "POST_AUDIT_SUMMARY.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(visual_review_status="COMPLETE: agent viewed all 28 pairs through 7 overview pages, plus native CS005; human decisions blank",
                   regression_tests_passed=len(cases), regression_tests_failed=failed,
                   followup_script_sha256=digest(Path(__file__)), parser_sha256=digest(PARSER),
                   intentional_existing_code_changes=[str(PARSER.relative_to(ROOT)), "tests/test_video_pipeline.py"],
                   new_code=[str(Path(__file__).relative_to(ROOT)), "tests/test_chimpact_parser_regression.py", "tests/test_chimpact_post_audit.py"])
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path = OUT / "CHIMPACT_POST_AUDIT_REPORT.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace("VISUAL_REVIEW_STATUS_PENDING: The generated comparison images require actual visual inspection before final delivery. Human reviewer_decision and reviewer_notes fields remain blank by request.",
        "All 28 pairs were actually visually inspected on seven overview pages, with CS005 additionally checked at native size. The review found similar/near-continuous enclosure context, and several clear subject-pose differences despite pHash 0. No perceptual pair was promoted to an exact duplicate. CS027–CS028 are structural-only cases at pHash 8, not original <=6 candidates. See VISUAL_REVIEW_OBSERVATIONS.md for the bounded case-group notes. Human reviewer_decision and reviewer_notes fields remain blank by request.")
    test_line = f"Final combined regression run: **{len(cases)} passed, {failed} failed**, comprising 28 parser/pipeline checks and {len(cases) - 28} follow-up logic checks. Results: `regression_tests.xml`."
    if test_line not in report:
        report = report.replace("## 4. Official vs Session-Grouped Protocol", test_line + "\n\n## 4. Official vs Session-Grouped Protocol")
    change_line = "Intentional existing-code changes: `notebooks/video_pipeline/chimpact.py` and `tests/test_video_pipeline.py` only. New code: `scripts/chimpact_post_audit.py`, `tests/test_chimpact_parser_regression.py`, and `tests/test_chimpact_post_audit.py`. No notebook was edited."
    if change_line not in report:
        report += "\n" + change_line + "\n"
    report_path.write_text(report, encoding="utf-8")
    assert len([l for l in report.splitlines() if l.startswith("## ")]) == 6
    validation = {"status": "PASS", "csv_row_counts": csv_counts, "comparison_images": len(index),
                  "all_jpeg_files_open": True, "exact_frame_action_references_match_raw": True,
                  "review_hashes_match_first_audit": True, "proposed_videos_exist": True,
                  "proposal_cross_split_sessions": 0, "human_review_fields_blank": True,
                  "test_passed": len(cases), "test_failed": failed,
                  "visual_review_status": summary["visual_review_status"], "full_audit_rerun": False}
    (OUT / "OUTPUT_VALIDATION.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    for path in OUT.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    verify_integrity()
    print("\nChimpACT post-audit follow-up complete.\n")
    print(f"Cross-split review cases: {len(review)}\nExact duplicates confirmed: {summary['exact_reviewed_pixel_duplicates']}\nAdjacent-context cases reviewed: {summary['adjacent_context_cases']}\nVisual-similarity candidates retained: {summary['visual_similarity_candidates_retained']}")
    print("\nLegacy parser:")
    for raw in (0, 1, 2, 22):
        print(f"raw {raw} -> {actions[raw]}: PASS")
    print(f"Affected shared-parser caller paths identified: 3 (plus 1 independent unsafe notebook copy)\nRegression tests passed: {len(cases)}\nRegression tests failed: {failed}")
    print("\nOfficial split: cross-session overlap remains documented; unchanged\n\nSession-grouped proposal:")
    for row in summary["grouped_split_summary"]:
        print(f"{row['split']} sessions: {row['sessions']} | videos: {row['videos']}")
    print(f"cross-split session overlap: 0\nClasses not learnable from grouped training (zero support): {len(summary['grouped_absent_classes']['train'])}\nClasses not evaluable in grouped test (zero positives): {len(summary['grouped_absent_classes']['test'])}")
    print("\nRaw source files modified: NO\nOfficial split modified: NO\nPrevious audit modified: NO\nCleanlab run: NO\nModel trained: NO\nOther datasets used: NO")
    print(f"\nMain report:\n{report_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--finalize", action="store_true")
    args = p.parse_args()
    if args.snapshot:
        snapshot_before()
    if args.build:
        build()
    if args.verify:
        verify_integrity()
    if args.finalize:
        finalise()


if __name__ == "__main__":
    main()
