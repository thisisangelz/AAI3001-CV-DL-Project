"""Non-destructive ChimpACT/PanAf500 pre-merge audit, never a training script.

Reads ChimpACT labels independently of historical manifest/parser code. Writes
new canonical/review/audit artifacts only. Candidate taxonomy is never applied.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from itertools import combinations
import json
import math
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

if __package__:
    from .filter_panaf500_chimp import sha256, reference, write_csv
else:
    from filter_panaf500_chimp import sha256, reference, write_csv


ROOT = Path(__file__).resolve().parents[1]
CHIMP_PAPER = "https://arxiv.org/html/2310.16447v1"
PANAF_PAPER = "https://arxiv.org/html/2401.13554v2#S3.SS2"
CANONICAL_FIELDS = ["dataset", "split", "video_id", "source_video_path", "frame_index", "timestamp",
                    "track_id", "bbox_id_ori", "local_bbox_id", "species", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                    "raw_action_id", "model_class_index", "action_list_id", "original_action", "annotation_source_file",
                    "source_annotation_index", "source_annotation_id", "source_image_id", "source_image_file_name",
                    "source_bbox_xywh", "label_status", "video_fps", "timestamp_source"]

# Brief paraphrases, not a replacement ethogram. Full operational definitions
# and examples belong to the cited original Table A1.
CHIMP_DEFINITIONS = ["Horizontal locomotion.", "Vertical locomotion.", "Stationary posture.", "Resting; eyes shut.",
    "Solitary exploratory play.", "Processing/consuming food.", "Non-feeding object handling.", "Cleaning another chimp.",
    "Receiving fur cleaning.", "Directed aggression.", "Arm embrace.", "Requesting possessions.", "Receiving requests.",
    "Acquiring another's object.", "Possessions taken away.", "Transporting another >2 steps.", "Being transported >2 steps.",
    "Providing breastfeeding.", "Receiving breastfeeding.", "Social mock-fighting/play.", "Other social body contact.",
    "Penile erection.", "Dominance display."]
PROPOSALS = [
    dict(common_action="horizontal_locomotion", chimpact=["moving"], panaf=["walking", "running"], confidence="high_for_coarse_relationship",
         limitations="Directional/gait detail is lost; PanAf gaits may not exhaust all ChimpACT horizontal movement. No one-to-one exact equivalence."),
    dict(common_action="vertical_locomotion", chimpact=["climbing"], panaf=["climbing_up", "climbing_down"], confidence="high_for_coarse_relationship",
         limitations="Direction is lost; stationary hanging is excluded, not silently counted as climbing."),
    dict(common_action="stationary_posture", chimpact=["resting"], panaf=["sitting", "standing"], confidence="medium_conditional",
         limitations="Requires confirming stationary posture operationally; ChimpACT also includes lying. Posture alone is not inactivity or absence of concurrent social actions."),
]


def load(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def parse_action_list(path):
    mapping = {}
    text = path.read_text(encoding="utf-8")
    for block in re.findall(r"item\s*\{(.*?)\}", text, re.S):
        identifier = int(re.search(r"\bid\s*:\s*(\d+)", block)[1])
        name = re.search(r'\bname\s*:\s*"([^"]+)"', block)[1]
        if identifier in mapping:
            raise ValueError("Duplicate action_list ID")
        mapping[identifier] = name
    if set(mapping) != set(range(1, 24)) or mapping[1] != "moving" or mapping[23] != "displaying":
        raise ValueError("Unexpected ChimpACT action_list namespace")
    return mapping


def decode_actions(raw, mapping):
    if not isinstance(raw, list) or any(type(v) is not int or v not in range(23) for v in raw):
        raise ValueError(f"Invalid raw ChimpACT behavior list: {raw!r}")
    return [v + 1 for v in raw], [mapping[v + 1] for v in raw]


def split_membership(label_paths, project):
    """Read membership only, never labels, from AVA; verify against AST literals."""
    inventory = load(project / "data_audit/manifests/input_inventory.json")
    processed = project / inventory["processed_dir"]
    result = {}
    for split, source_name in (("train", "train"), ("validation", "val"), ("test", "test")):
        with (processed / f"{source_name}_action.ava.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                video_id = Path(row[0].replace("\\", "/")).stem
                if video_id in result and result[video_id] != split:
                    raise ValueError(f"Conflicting split membership for {video_id}")
                result[video_id] = split
    definition_file = project / "notebooks/exploration/fusion_baseline.py"
    constants = {}
    for node in ast.parse(definition_file.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"VAL_VIDEOS", "TEST_VIDEOS"}:
                    constants[target.id] = set(ast.literal_eval(node.value))
    if set(constants) != {"VAL_VIDEOS", "TEST_VIDEOS"}:
        raise ValueError("Cannot independently read split constants")
    expected_ids = {p.stem for p in label_paths}
    if set(result) != expected_ids:
        raise ValueError("Split membership and raw annotation inventory differ")
    for video_id, split in result.items():
        expected = "validation" if video_id in constants["VAL_VIDEOS"] else "test" if video_id in constants["TEST_VIDEOS"] else "train"
        if split != expected:
            raise ValueError(f"AVA/AST split disagreement: {video_id}")
    return result, [definition_file, project / "data_audit/manifests/input_inventory.json", *processed.glob("*_action.ava.csv")]


def canonical_chimpact_rows(document, source, split, mapping, video, fps, frames, project):
    images = {image["id"]: image for image in document["images"]}
    categories = {category["id"]: category["name"].lower() for category in document["categories"]}
    for index, annotation in enumerate(document["annotations"]):
        if categories[annotation["category_id"]] != "chimpanzee":
            raise ValueError(f"Unexpected non-chimp category in {source}")
        image = images[annotation["image_id"]]
        frame = int(Path(image["file_name"].replace("\\", "/")).stem) * 10
        if not 0 <= frame < frames:
            raise ValueError(f"Raw image frame outside video: {source}, {image}")
        raw = annotation["behaviors"]  # Missing is an error, not an empty list.
        listed, names = decode_actions(raw, mapping)
        box = annotation["bbox"]
        if len(box) != 4 or any(type(v) not in (float, int) or not math.isfinite(v) for v in box):
            raise ValueError(f"Invalid source bbox: {source}:{index}")
        x, y, width, height = box
        track = annotation["bbox_id_ori"]
        if not isinstance(track, str) or not track:
            raise ValueError(f"Missing original track ID: {source}:{index}")
        yield dict(dataset="ChimpACT", split=split, video_id=source.stem, source_video_path=reference(video, project),
                   frame_index=frame, timestamp=round(frame / fps, 9), track_id=track, bbox_id_ori=track,
                   local_bbox_id=annotation["bbox_id"], species="chimpanzee", bbox_x1=x, bbox_y1=y,
                   bbox_x2=x + width, bbox_y2=y + height, raw_action_id=json.dumps(raw), model_class_index=json.dumps(raw),
                   action_list_id=json.dumps(listed), original_action=json.dumps(names), annotation_source_file=reference(source, project),
                   source_annotation_index=index, source_annotation_id=annotation["id"], source_image_id=annotation["image_id"],
                   source_image_file_name=image["file_name"], source_bbox_xywh=json.dumps(box),
                   label_status="genuinely_empty" if len(raw) == 0 else "labelled", video_fps=fps,
                   timestamp_source="derived_from_zero_based_video_frame_and_fps")


def add_observation(stats, dataset, split, video_id, actions):
    stats["instances"][dataset] += 1
    stats["split_instances"][dataset][split] += 1
    stats["lengths"][dataset][len(actions)] += 1
    for action in set(actions):
        stats["actions"][dataset][action] += 1
        stats["action_splits"][dataset][action][split] += 1
        stats["action_videos"][dataset][action].add(video_id)
    for proposal in PROPOSALS:
        labels = proposal["chimpact" if dataset == "ChimpACT" else "panaf"]
        if set(actions).intersection(labels):
            stats["candidate_counts"][dataset][proposal["common_action"]] += 1


def new_stats():
    return dict(instances=Counter(), split_instances=defaultdict(Counter), lengths=defaultdict(Counter),
                actions=defaultdict(Counter), action_splits=defaultdict(lambda: defaultdict(Counter)),
                action_videos=defaultdict(lambda: defaultdict(set)), candidate_counts=defaultdict(Counter))


def collect_panaf(canonical, native_root, stats):
    """Verify the existing canonical table against native JSON, without changing it."""
    videos, current_id, document, frames = {}, None, None, {}
    with canonical.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            video_id, split = row["video_id"], row["split"]
            if row["dataset"] != "PanAf500" or row["species"] != "chimpanzee":
                raise ValueError("Non-chimp or wrong dataset in existing PanAf table")
            if current_id != video_id:
                current_id = video_id
                source = native_root / "annotations" / split / (video_id + ".json")
                document = load(source)
                frames = {f["frame_id"]: f for f in document["annotations"]}
                videos[video_id] = dict(dataset="PanAf500", split=split, video_id=video_id,
                                        path=native_root / "videos" / (video_id + ".mp4"), source=source)
            instance = frames[int(row["source_frame_id"])]["detections"][int(row["source_instance_index"])]
            assert instance["species"] == row["species"]
            assert instance["behaviour"] == row["original_action"]
            assert instance["ape_id"] == int(row["track_id"])
            assert int(row["frame_index"]) == int(row["source_frame_id"]) - 1
            assert [float(row[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")] == instance["bbox"]
            assert row["original_action_id"] == "", "PanAf source has no numeric action ID"
            assert videos[video_id]["path"].is_file()
            add_observation(stats, "PanAf500", split, video_id, [row["original_action"]])
    return list(videos.values())


def fingerprint(path):
    stat = path.stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256(path))


def sample_video(record, before):
    video = record["path"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot inspect video: {video}")
    samples, errors = [], []
    count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if count <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata: {video}")
    try:
        for frame_index in sorted({round(f * (count - 1)) for f in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)}):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                errors.append(frame_index)
                continue
            ok, frame = cap.read()
            actual = round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if not ok or actual != frame_index:
                errors.append(frame_index)
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            dct = cv2.dct(thumb.astype(np.float32))[:8, :8].reshape(-1)
            bits = dct > np.median(dct[1:])
            bits[0] = False
            dh = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            samples.append(dict(frame=frame_index, phash=int.from_bytes(np.packbits(bits).tobytes(), "big"),
                                dhash=int.from_bytes(np.packbits(dh[:, 1:] > dh[:, :-1]).tobytes(), "big"),
                                pixel_sha256=__import__("hashlib").sha256(frame.tobytes()).hexdigest(),
                                low_information=float(thumb.std()) < 5, thumb=thumb))
    finally:
        cap.release()
    return {**record, "frame_count": count, "fps": fps, "width": width, "height": height, "duration": count / fps,
            "sha256": before[str(video.resolve())]["sha256"], "samples": samples, "sample_errors": errors}


def compare_videos(a, b):
    exact = a["sha256"] == b["sha256"]
    best_ph, best_dh, best_mae, best_frames = 65, 65, "", []
    possible, exact_frames = [], []
    aa = [s for s in a["samples"] if not s["low_information"]]
    bb = [s for s in b["samples"] if not s["low_information"]]
    for x in aa:
        for y in bb:
            ph, dh = (x["phash"] ^ y["phash"]).bit_count(), (x["dhash"] ^ y["dhash"]).bit_count()
            if ph < best_ph or (ph == best_ph and dh < best_dh):
                best_ph, best_dh, best_frames = ph, dh, [x["frame"], y["frame"]]
                best_mae = round(float(np.abs(x["thumb"].astype(float) - y["thumb"].astype(float)).mean() / 255), 6)
            if x["pixel_sha256"] == y["pixel_sha256"] and (a["width"], a["height"]) == (b["width"], b["height"]):
                exact_frames.append([x["frame"], y["frame"]])
            if ph <= 6 and dh <= 8:
                mae = float(np.abs(x["thumb"].astype(float) - y["thumb"].astype(float)).mean() / 255)
                if mae <= 0.08:
                    possible.append([x["frame"], y["frame"]])
    if exact:
        classification, rationale = "confirmed duplicate", "Identical complete-file SHA256."
    elif len({x[0] for x in exact_frames}) >= 2 and len({x[1] for x in exact_frames}) >= 2:
        classification, rationale = "likely related", "Multiple exact decoded frames; source sequence needs manual verification."
    elif possible:
        classification, rationale = "uncertain", "Bounded perceptual candidate; similar background alone is not duplicated footage."
    elif a["sample_errors"] or b["sample_errors"] or not aa or not bb:
        classification, rationale = "uncertain", "Insufficient informative decoded samples; byte hashes differ."
    else:
        classification, rationale = "no evidence of overlap", "Identifiers, full-file hashes and six-frame screening found no match; not proof of independence."
    return dict(dataset_a=a["dataset"], video_a=a["video_id"], split_a=a["split"], dataset_b=b["dataset"], video_b=b["video_id"],
                split_b=b["split"], filename_equal=a["path"].name == b["path"].name, video_id_equal=a["video_id"] == b["video_id"],
                sha256_a=a["sha256"], sha256_b=b["sha256"], sha256_equal=exact,
                frame_count_a=a["frame_count"], frame_count_b=b["frame_count"], fps_a=a["fps"], fps_b=b["fps"],
                resolution_a=f"{a['width']}x{a['height']}", resolution_b=f"{b['width']}x{b['height']}",
                duration_a=a["duration"], duration_b=b["duration"],
                min_phash_distance=best_ph if best_ph <= 64 else "", dhash_at_best_phash=best_dh if best_dh <= 64 else "",
                thumbnail_mae_at_best_phash=best_mae, best_sample_frames=json.dumps(best_frames),
                matching_sample_frames=json.dumps(possible), exact_decoded_sample_pairs=json.dumps(exact_frames),
                classification=classification, rationale=rationale,
                cross_split=a["split"] != b["split"], creation_time_available=False,
                source_session_comparison="PanAf camera/site/session mapping unavailable; any ChimpACT session derives from clip name")


def taxonomy(stats, mapping, output):
    comparisons, candidates = [], []
    grouped = {dataset: {} for dataset in ("ChimpACT", "PanAf500")}
    for proposal in PROPOSALS:
        c, p = proposal["chimpact"], proposal["panaf"]
        cn, pn = (stats["candidate_counts"][dataset][proposal["common_action"]] for dataset in ("ChimpACT", "PanAf500"))
        candidates.append(dict(common_action=proposal["common_action"], ChimpACT_source_labels=json.dumps(c), PanAf500_source_labels=json.dumps(p),
                               ChimpACT_sample_count=cn, PanAf500_sample_count=pn, combined_sample_count=cn + pn,
                               datasets_contributing="ChimpACT|PanAf500", semantic_confidence=proposal["confidence"],
                               known_limitations=proposal["limitations"], status="proposal_only_requires_approval"))
        for dataset, labels in (("ChimpACT", c), ("PanAf500", p)):
            for label in labels:
                grouped[dataset][label] = proposal
    for dataset, labels in (("ChimpACT", [mapping[i] for i in range(1, 24)]), ("PanAf500", sorted(stats["actions"]["PanAf500"]))):
        for label in labels:
            proposal = grouped[dataset].get(label)
            if proposal:
                common, confidence = proposal["common_action"], proposal["confidence"]
                mapping_type = "broader_than" if dataset == "ChimpACT" else "narrower_than"
                if common == "stationary_posture":
                    mapping_type = "approximate"
                rationale = "Coarse candidate, not exact label equivalence; original labels remain unchanged."
                ambiguity = proposal["limitations"]
            else:
                common, confidence, mapping_type = f"{dataset}::{label}", "not_established_cross_dataset", "no_equivalent"
                rationale = "Retain dataset-specific label; no validated counterpart in the other dataset's available annotations."
                ambiguity = "No counterpart does not mean the behaviour never occurs; the other dataset does not supply this target."
                if label in {"being carried", "sitting_on_back"}:
                    mapping_type, confidence = "ambiguous", "low"
                    ambiguity = "Back posture is not proof of carried motion for >2 steps; carrier/recipient roles differ. Do not merge."
                if label == "hanging":
                    ambiguity = "Stationary suspension is not vertical locomotion. No automatic climbing or resting mapping."
                if label == "camera_interaction":
                    ambiguity = "Camera-directed label lacks a verified operational boundary; not automatically object manipulation or social touching."
                count = stats["actions"][dataset][label]
                candidates.append(dict(common_action=common, ChimpACT_source_labels=json.dumps([label] if dataset == "ChimpACT" else []),
                                       PanAf500_source_labels=json.dumps([label] if dataset == "PanAf500" else []),
                                       ChimpACT_sample_count=count if dataset == "ChimpACT" else 0, PanAf500_sample_count=count if dataset == "PanAf500" else 0,
                                       combined_sample_count=count, datasets_contributing=dataset, semantic_confidence="dataset_specific_only",
                                       known_limitations=ambiguity, status="retain_dataset_specific_no_merge"))
            raw = next((i - 1 for i in mapping if mapping[i] == label), None) if dataset == "ChimpACT" else None
            split_counts = stats["action_splits"][dataset][label]
            comparisons.append(dict(dataset=dataset, original_action=label,
                original_definition_if_available=CHIMP_DEFINITIONS[raw] if raw is not None else "",
                number_of_instances=stats["actions"][dataset][label], number_of_videos=len(stats["action_videos"][dataset][label]),
                train_count=split_counts["train"], validation_count=split_counts["validation"], test_count=split_counts["test"],
                candidate_common_action=common, mapping_type=mapping_type, confidence=confidence, rationale=rationale, ambiguity_notes=ambiguity,
                definition_source=CHIMP_PAPER if dataset == "ChimpACT" else PANAF_PAPER,
                definition_status="brief_paraphrase_see_original_ethogram" if dataset == "ChimpACT" else "operational_definition_not_available_in_reviewed_sources",
                raw_action_id=raw if raw is not None else "", action_list_id=raw + 1 if raw is not None else "",
                model_class_index=raw if raw is not None else ""))
    write_csv(output / "action_taxonomy_comparison.csv", list(comparisons[0]), comparisons)
    write_csv(output / "candidate_common_actions.csv", list(candidates[0]), candidates)
    return comparisons, candidates


def render_candidate_review(rows, output):
    """Preview only: decode existing candidate frames without touching originals."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    font = ImageFont.truetype("arial.ttf", 13)
    for start in range(0, len(rows), 7):
        batch = rows[start:start + 7]
        sheet = Image.new("RGB", (760, 242 * len(batch)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            indices = json.loads(row["best_sample_frames"])
            for column, suffix in enumerate(("a", "b")):
                video_id = row[f"video_{suffix}"]
                cap = cv2.VideoCapture(str(ROOT / "data/PanAf500/videos" / (video_id + ".mp4")))
                try:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, indices[column])
                    ok, frame = cap.read()
                finally:
                    cap.release()
                if not ok:
                    raise ValueError(f"Cannot render candidate {video_id}")
                image = ImageOps.contain(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (370, 205))
                x, y = column * 380, index * 242
                draw.text((x + 5, y + 3), f"Pair {start + index + 1}: {video_id} [{row[f'split_{suffix}']}], f{indices[column]}", fill="black", font=font)
                sheet.paste(image, (x + 5, y + 27))
        target = output / f"panaf_candidate_review_{start // 7 + 1}.jpg"
        sheet.save(target, quality=94)
        print(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dataset_harmonisation")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    run(args.output_dir.resolve(), args.workers)


def run(output, workers):
    chimp = ROOT / "data/ChimpACT_release_v1"
    panaf = ROOT / "data/PanAf500"
    derived = ROOT / "data/PanAf500_chimp"
    panaf_table = ROOT / "dataset_harmonisation/panaf500_chimp_annotations.csv"
    for source in (chimp, panaf, derived):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Audit output must be separate from source dataset roots")
    expected = ["chimpact_chimp_annotations.csv", "CHIMPACT_CANONICAL_REPORT.md", "action_taxonomy_comparison.csv", "candidate_common_actions.csv",
                "chimpact_panaf500_overlap.csv", "split_harmonisation_report.md", "HARMONISATION_PREMERGE_REPORT.md", "premerge_validation.json"]
    if any((output / name).exists() for name in expected):
        raise ValueError("Pre-merge outputs already exist; refusing to overwrite")
    labels = sorted((chimp / "labels").glob("*.json"))
    mapping = parse_action_list(chimp / "action_list.txt")
    splits, split_sources = split_membership(labels, ROOT)
    print("Fingerprinting protected datasets and existing canonical files...", flush=True)
    protected = set(split_sources + [panaf_table, ROOT / "notebooks/video_pipeline/chimpact.py"])
    for directory in (chimp, panaf, derived):
        protected.update(p for p in directory.rglob("*") if p.is_file())
    protected.update(p for p in (ROOT / "dataset_harmonisation").glob("*") if p.is_file())
    before = {str(path.resolve()): fingerprint(path) for path in sorted(protected)}
    stats = new_stats()
    records = [dict(dataset="ChimpACT", split=splits[p.stem], video_id=p.stem,
                    path=chimp / "videos_full" / (p.stem + ".mp4"), source=p) for p in labels]
    panaf_records = collect_panaf(panaf_table, panaf, stats)
    records += panaf_records
    if len(labels) != 163 or len(panaf_records) != 359:
        raise ValueError("Unexpected dataset inventory; review scope before proceeding")
    print(f"Collecting metadata and bounded similarity samples for {len(records)} videos...", flush=True)
    cv2.setNumThreads(1)
    inspected = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(sample_video, record, before): record for record in records}
        for future in as_completed(futures):
            inspected.append(future.result())
            if len(inspected) % 50 == 0:
                print(f"Video metadata/sampling: {len(inspected)}/{len(records)}", flush=True)
    inspected.sort(key=lambda v: (v["dataset"], v["video_id"]))
    by_video = {(v["dataset"], v["video_id"]): v for v in inspected}
    output.mkdir(parents=True, exist_ok=True)
    table = output / "chimpact_chimp_annotations.csv"
    chimp_rows, historical = [], []
    for source in labels:
        meta = by_video["ChimpACT", source.stem]
        for row in canonical_chimpact_rows(load(source), source, splits[source.stem], mapping, meta["path"], meta["fps"], meta["frame_count"], ROOT):
            chimp_rows.append(row)
            names, raw = json.loads(row["original_action"]), json.loads(row["raw_action_id"])
            assert json.loads(row["model_class_index"]) == raw
            assert json.loads(row["action_list_id"]) == [v + 1 for v in raw]
            add_observation(stats, "ChimpACT", row["split"], row["video_id"], names)
            if row["video_id"] == "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000" and row["frame_index"] == 280 and row["track_id"].startswith("28a1117a"):
                historical.append(row)
    write_csv(table, CANONICAL_FIELDS, chimp_rows)
    # Full round-trip check; aligned lists and exact raw-source records survive CSV.
    assert read_csv(table) == [{key: str(value) for key, value in row.items()} for row in chimp_rows]
    assert len(historical) == 1 and json.loads(historical[0]["raw_action_id"]) == [0] and json.loads(historical[0]["original_action"]) == ["moving"]
    assert len({(r["annotation_source_file"], r["source_annotation_index"]) for r in chimp_rows}) == len(chimp_rows)
    raw_seen = {v for row in chimp_rows for v in json.loads(row["raw_action_id"])}
    assert raw_seen == set(range(23))
    comparisons, candidates = taxonomy(stats, mapping, output)
    map_rows = [dict(raw_action_id=i, model_class_index=i, action_list_id=i + 1, original_action=mapping[i + 1]) for i in range(23)]
    write_csv(output / "chimpact_action_id_mapping.csv", list(map_rows[0]), map_rows)
    meta_rows = [{k: (reference(v, ROOT) if isinstance(v, Path) else json.dumps(v) if isinstance(v, list) else v)
                  for k, v in meta.items() if k not in {"samples"}} for meta in inspected]
    write_csv(output / "premerge_video_inventory.csv", list(meta_rows[0]), meta_rows)
    print("Comparing cross-dataset identifiers, hashes, metadata, and bounded frame samples...", flush=True)
    ch = [v for v in inspected if v["dataset"] == "ChimpACT"]
    pa = [v for v in inspected if v["dataset"] == "PanAf500"]
    overlap = [compare_videos(a, b) for a in ch for b in pa]
    write_csv(output / "chimpact_panaf500_overlap.csv", list(overlap[0]), overlap)
    internal = [r for a, b in combinations(pa, 2) if a["split"] != b["split"]
                for r in [compare_videos(a, b)] if r["classification"] != "no evidence of overlap"]
    write_csv(output / "panaf500_cross_split_similarity_candidates.csv", list(overlap[0]), internal)
    sessions = defaultdict(list)
    for record in ch:
        session = re.sub(r"_clip_\d+_\d+$", "", record["video_id"])
        sessions[session].append(record)
    session_rows = [dict(recording_session=session, splits=json.dumps(sorted({r["split"] for r in members})),
                         video_count=len(members), cross_split=len({r["split"] for r in members}) > 1,
                         video_ids=json.dumps([r["video_id"] for r in members])) for session, members in sorted(sessions.items())]
    write_csv(output / "chimpact_session_split_review.csv", list(session_rows[0]), session_rows)
    print("Rechecking all protected input hashes...", flush=True)
    integrity = []
    for name, old in before.items():
        path = Path(name)
        new = fingerprint(path) if path.is_file() else {}
        integrity.append(dict(path=reference(path, ROOT), bytes_before=old["bytes"], bytes_after=new.get("bytes", ""),
                              sha256_before=old["sha256"], sha256_after=new.get("sha256", ""),
                              mtime_ns_before=old["mtime_ns"], mtime_ns_after=new.get("mtime_ns", ""), unchanged=old == new))
    write_csv(output / "premerge_input_integrity.csv", list(integrity[0]), integrity)
    assert all(row["unchanged"] for row in integrity)
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), repository_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   chimp_instances=stats["instances"]["ChimpACT"], panaf_instances=stats["instances"]["PanAf500"],
                   chimp_action_annotations=sum(stats["actions"]["ChimpACT"].values()),
                   chimp_label_cardinality=dict(stats["lengths"]["ChimpACT"]),
                   split_instances={d: dict(c) for d, c in stats["split_instances"].items()},
                   chimpact_moving_instances=stats["actions"]["ChimpACT"]["moving"],
                   raw_ids_seen=sorted(raw_seen), historical_bug_sample=historical[0],
                   chimp_recording_sessions=len(sessions), chimp_cross_split_sessions=sum(r["cross_split"] for r in session_rows),
                   cross_dataset_pairs=len(overlap), overlap_classifications=dict(Counter(r["classification"] for r in overlap)),
                   panaf_cross_split_similarity_candidates=len(internal),
                   panaf_cross_split_candidate_classifications=dict(Counter(r["classification"] for r in internal)),
                   metadata_sample_failures=sum(len(v["sample_errors"]) for v in inspected),
                   protected_inputs=len(integrity), protected_inputs_unchanged=True,
                   exact_cross_dataset_action_equivalences=0, candidate_mappings_applied=False,
                   frames_resampled=False, splits_changed=False, models_trained=False)
    write_reports(output, summary, stats, mapping, comparisons, candidates, overlap, session_rows)
    with (output / "premerge_validation.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "historical_bug_sample"}, indent=2), flush=True)


def write_reports(output, s, stats, mapping, comparisons, candidates, overlap, sessions):
    canonical = ["# ChimpACT canonical annotation report", "",
        "Source of truth: all raw JSON files in `data/ChimpACT_release_v1/labels/` and the original `action_list.txt`. Historical per-chimp manifests and the currently stale parser are NOT used to decode behaviours.", "",
        "## Row contract and namespaces", "",
        "One row = one raw chimp annotation record at one annotated frame. Multi-label fields `raw_action_id`, `model_class_index`, `action_list_id`, and `original_action` are aligned JSON arrays, preserving source order. Nothing is exploded into arbitrary single labels or merged across records. Empty arrays remain `[]` with `label_status=genuinely_empty`; `[0]` is moving, not background.", "",
        "`model_class_index = raw_action_id` element-wise, and `action_list_id = raw_action_id + 1`. All 23 values are explicitly checked against the action list. A missing/malformed behaviour field aborts rather than becoming empty.", "",
        "Raw image filename `000028.jpg` maps to video frame 280 (filename index times 10), not image_id and not frame 279. `frame_index` is zero-based, timestamp is frame_index/video_fps. Raw XYWH becomes un-clipped pixel XYXY by x2=x+w and y2=y+h. Original box values and source file/annotation/image indices are retained for traceability. No box cleaning, resampling, or behaviour remapping was performed.", "",
        "`track_id` is the unchanged `bbox_id_ori`, not a guaranteed cross-video biological identity. The raw local `bbox_id` remains in `local_bbox_id`. Split names use `validation` for source `val`; membership is independently checked between AVA video membership and AST-read project split constants. AVA action columns are NOT used.", "",
        "## Counts", "", f"Chimp instances: **{s['chimp_instances']:,}**. Action annotations: **{s['chimp_action_annotations']:,}**.", "",
        f"Single-label instances: {stats['lengths']['ChimpACT'][1]:,}. Multi-label instances: {sum(n for k, n in stats['lengths']['ChimpACT'].items() if k > 1):,}. Genuinely empty: {stats['lengths']['ChimpACT'][0]}.", "",
        "| Labels per instance | Instances |", "|---|---:|"]
    for length, count in sorted(stats["lengths"]["ChimpACT"].items()):
        canonical.append(f"| {length} | {count:,} |")
    canonical += ["", "## Complete behaviour mapping and distribution", "", "| Raw/model ID | action_list ID | Original action | Instances | Train | Validation | Test |", "|---:|---:|---|---:|---:|---:|---:|"]
    for i in range(23):
        action = mapping[i + 1]
        c = stats["action_splits"]["ChimpACT"][action]
        canonical.append(f"| {i} | {i+1} | {action} | {stats['actions']['ChimpACT'][action]:,} | {c['train']:,} | {c['validation']:,} | {c['test']:,} |")
    canonical += ["", "## Split instance counts", "", *[f"- {split}: {count:,}" for split, count in sorted(stats["split_instances"]["ChimpACT"].items())], "",
        f"Historical regression sample: video `Azibo_ObsChimp_2015_11_26_a_clip_1000_2000`, frame 280, original track prefix `28a1117a`: raw `[0]`, model `[0]`, action-list `[1]`, names `[\"moving\"]`. Moving survives in all **{s['chimpact_moving_instances']:,}** raw-positive instances. All {s['chimp_instances']:,} CSV records passed a full round-trip check.", "",
        "Warning: this checkout's `notebooks/video_pipeline/chimpact.py` still discards raw ID 0 and indexes other raw IDs directly against the one-based action list. This independent audit bypasses it. Its source is preserved, not fixed or used to regenerate any historical artifact. New canonical correctness does not repair old features, targets, classifiers, evaluations, or notebook outputs.", ""]
    (output / "CHIMPACT_CANONICAL_REPORT.md").write_text("\n".join(canonical), encoding="utf-8")
    split_lines = ["# Split harmonisation risk review", "", "No splits were created or changed.", "",
        "## ChimpACT", "", f"Recomputed from source clip names and verified membership: {s['chimp_recording_sessions']} recording sessions, **{s['chimp_cross_split_sessions']} shared across official/project splits**. See `chimpact_session_split_review.csv`. This session reuse predates adding PanAf500 and is not repaired by pooling official training partitions.", "",
        "A shared session means contextual/group dependence, not proof of duplicated frames. The existing read-only audit in `data_audit/split_reports/clip_range_relationships.csv` distinguishes adjacent clips from overlapping source-frame ranges. Do not call a shared enclosure or a near-identical static background an exact duplicate. Track UUIDs are not validated biological grouping labels.", "",
        "## PanAf500 chimp subset", "", "The original video split is preserved after species filtering: train 301 videos, validation 25, test 33. Raw JSON provides video IDs and video-local ape IDs, but no camera/site/session identifier. Opaque filenames and per-video ape IDs must not be promoted to site or biological identity groups.", "",
        f"Additional bounded cross-split sampling found **{s['panaf_cross_split_similarity_candidates']} candidate video pairs**; see `panaf500_cross_split_similarity_candidates.csv`. These require review, not automatic deletion or group assignments. Even zero candidates cannot establish camera/site-disjoint splits when group metadata is missing.", "",
        "If the optional candidate contact sheets have been reviewed, see `PANAF500_CROSS_SPLIT_VISUAL_REVIEW.md` for human observations. Apparent shared fixed-camera scenes support a context-generalisation risk but do not establish duplicate footage or official camera/site IDs.", "",
        "## Combining official splits", "", f"Cross-dataset screening: `{json.dumps(s['overlap_classifications'])}` over {s['cross_dataset_pairs']:,} pairs. Exact train/test byte duplicates would be leakage; an uncertain perceptual match is only a candidate. Similar vegetation, chimps, enclosures, or action is domain similarity unless there is evidence for reused source footage.", "",
        "No obvious new byte-level cross-dataset duplication does not establish independent test sets. ChimpACT has confirmed session reuse across splits, and PanAf500 site/camera separation remains unverified. Official train+train/test+test pooling must therefore not be advertised as source/session/site-disjoint evaluation.", "",
        "## Future grouping requiring approval", "", "Use dataset-qualified source-video groups at a minimum, ChimpACT parent recording sessions, and PanAf500 camera/site/session groups if metadata can be obtained. Resolve any duplicate/related-source connected components before splitting. Keep all overlapping temporal windows, frames, tracks, and augmentations of a group together. Do not split individual frames at random.", "",
        "ChimpACT is annotated every 10 video frames (25 FPS videos), whereas PanAf500 uses dense frame labels (24 FPS videos). Counts are correlated observations, not equivalent independent clips. Future temporal windows, loss masking for dataset-specific labels, and sampling policy require separate decisions. No such processing was performed here.", "",
        f"Publisher context and original video-level splitting: [PanAf20K Sections 3 and 4.1]({PANAF_PAPER}). ChimpACT acquisition and annotation context: [original paper](https://arxiv.org/html/2310.16447v1#S3). Local data, not paper headline totals, determine this audit's counts.", ""]
    (output / "split_harmonisation_report.md").write_text("\n".join(split_lines), encoding="utf-8")
    report = ["# ChimpACT / PanAf500 pre-merge review", "", f"Created: {s['created_at_utc']}", "",
        "## Status", "", f"ChimpACT: {s['chimp_instances']:,} canonical chimp/frame records and {s['chimp_action_annotations']:,} action positives read directly from raw JSON. PanAf500: existing {s['panaf_instances']:,}-row chimp table verified against original JSON, not regenerated or modified. PanAf-SBR is outside scope.", "",
        "The new canonical CSV fixes the namespace at the export boundary only. The historical stale parser remains unchanged in this checkout and must not be used to override these labels. See `CHIMPACT_CANONICAL_REPORT.md` for all class/split counts and the known regression sample.", "",
        "## Evidence and candidate relationships", "",
        f"Primary definitions: [ChimpACT Table A1]({CHIMP_PAPER}). PanAf raw action inventory/granularity: [PanAf20K Section 3.2]({PANAF_PAPER}), plus the existing local PanAf schema/filter reports. The reviewed PanAf materials list nine classes and examples, not a complete operational ethogram; `original_definition_if_available` is therefore left blank for PanAf rows rather than inventing definitions.", "",
        "**No one-to-one exact cross-dataset action equivalent is established.** The defensible proposals are coarse relationships, with remaining labels kept dataset-specific. `mapping_type` describes the original class relative to the other dataset's proposed source labels, not an already-applied transformation. Definition text is a brief paraphrase; use the source ethogram for operational details.", "",
        "| Candidate coarse class | ChimpACT positives | PanAf500 positives | Combined hypothetical positives | Confidence |", "|---|---:|---:|---:|---|"]
    for row in candidates[:3]:
        report.append(f"| {row['common_action']} | {row['ChimpACT_sample_count']:,} | {row['PanAf500_sample_count']:,} | {row['combined_sample_count']:,} | {row['semantic_confidence']} |")
    report += ["", "These counts are unique positive instances per candidate class, not independent videos/events or an applied merged target matrix. Multi-label ChimpACT rows can contribute to more than one candidate. The combined totals describe a what-if label coarsening only; no mapping has been applied.", "",
        "Walking/running fit a horizontal-motion candidate; up/down climbing fit a vertical-motion candidate. Standing/sitting need stationary-posture review and omit the broader source's lying cases. Do not add hanging to climbing automatically. Back-sitting versus being-carried is blocked by role, motion, and duration ambiguity. Camera interaction is not automatically object manipulation or social touching. All other absent-counterpart labels remain dataset-specific, including rare labels; no classes were removed.", "",
        "## Overlap/leakage evidence", "",
        f"Compared 163 ChimpACT clips with 359 retained PanAf videos: **{s['cross_dataset_pairs']:,} cross-dataset pairs**. Evidence covers filenames, IDs, complete-file SHA256, dimensions, frame counts, FPS, duration, and available session/source context. Outcomes: `{json.dumps(s['overlap_classifications'])}`.", "",
        "Identifiers/byte hashes alone cannot exclude re-encoding or subclips, so a bounded six-frame perceptual screen was added. Fractions: 0.05, 0.20, 0.40, 0.60, 0.80, 0.95 of each video. Low-information samples (32x32 gray standard deviation <5) are excluded. Candidates require pHash Hamming <=6, dHash <=8, and normalized gray-thumbnail mean absolute difference <=0.08. Exact full-file hashes establish duplicate files; multiple identical decoded samples suggest related material; perceptual similarity alone remains uncertain.", "",
        f"Frame read/seek failures: {s['metadata_sample_failures']}. All source/camera/site metadata is not available: PanAf lacks per-video site/session keys, and creation times were not extracted. ChimpACT parent sessions come from source clip names. The sampled check does not rule out short, cropped, flipped, re-timed, or visually altered overlaps. `no evidence of overlap` is not a proof of independence.", "",
        "Domain context differs (captive focal recordings versus wild camera traps), which supports but does not by itself prove separate footage. Shared species/action/background appearance is domain similarity, not confirmed train/test leakage.", "",
        "## Split risks", "", f"ChimpACT has **{s['chimp_cross_split_sessions']} cross-split recording sessions**. PanAf camera/site/session separation cannot be established from the current schema. Preserve the current memberships for this audit and review group-level evaluation separately; see `split_harmonisation_report.md`.", "",
        "## Decisions requiring approval", "",
        "1. Whether to adopt any of the three coarse candidates and accept loss of gait/direction/posture detail.",
        "2. Operational boundaries for stationary posture, hanging, camera interaction, and carried-recipient/back-sitting labels. No forced correspondence is proposed for blocked cases.",
        "3. Multi-label targets and dataset-specific missing-label masks. Absence of a PanAf social label is not a negative social annotation.",
        "4. Review uncertain/related footage candidates, obtain PanAf camera/site grouping if available, and approve a future grouped split.",
        "5. Later temporal-window/resampling and class-weighting policies. Counts at 2.5 labelled frames/sec versus 24/sec must not be interpreted as independent equivalent samples.", "",
        f"## Preservation and verification\n\nAll **{s['protected_inputs']:,} protected input files** have unchanged SHA256, size, and modification time. Existing PanAf canonical/derivative files, raw datasets, split sources, and the stale parser were preserved. See `premerge_input_integrity.csv`. All action IDs 0..22 survive with the verified offset, including {s['chimpact_moving_instances']:,} moving instances and {stats['lengths']['ChimpACT'][0]} genuinely empty lists.", "",
        "Outputs: the requested canonical/taxonomy/candidate/overlap CSVs and three Markdown reports, with machine-readable validation, action mapping, video inventory, session review, and candidate-pair sidecars. No merged annotations, class removal, resampling, balancing, changed split, training, or applied common taxonomy was produced.", ""]
    (output / "HARMONISATION_PREMERGE_REPORT.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
