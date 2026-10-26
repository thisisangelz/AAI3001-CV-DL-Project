"""Validate raw JSON records and measure label namespaces without editing them."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from common import AUDIT, ROOT, SPLITS, clip_info, finite_numbers, parse_actions, relative, write_csv


def load_annotations(inputs, videos):
    samples, issues, identity_rows = [], [], []
    video_by_id = {v["video_id"]: v for v in videos}
    def issue(stem, location, code, detail="", severity="warning"):
        issues.append({"video_id": stem, "annotation_path": relative(inputs["labels"][stem]), "location": location, "issue": code, "severity": severity, "details": detail})
    for stem, path in sorted(inputs["labels"].items()):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issue(stem, "root", "malformed_json", str(exc), "error")
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), list) or not isinstance(payload.get("annotations"), list):
            issue(stem, "root", "invalid_top_level_schema", severity="error")
            continue
        categories = payload.get("categories", [])
        category_ids = {c.get("id") for c in categories if isinstance(c, dict)} if isinstance(categories, list) else set()
        images, seen_ann_ids, seen_content, track_pairs = {}, set(), set(), set()
        for i, image in enumerate(payload["images"]):
            loc = f"images[{i}]"
            if not isinstance(image, dict) or not isinstance(image.get("id"), int) or isinstance(image.get("id"), bool):
                issue(stem, loc, "invalid_image_record", severity="error")
                continue
            if image["id"] in images:
                issue(stem, loc, "duplicate_image_id", image["id"], "error")
            valid_dimensions = all(isinstance(image.get(k), int) and not isinstance(image.get(k), bool) and image[k] > 0 for k in ("width", "height"))
            if not valid_dimensions:
                issue(stem, loc, "invalid_image_dimensions_schema", {"width": image.get("width"), "height": image.get("height")})
            elif image.get("width") != video_by_id[stem]["width"] or image.get("height") != video_by_id[stem]["height"]:
                issue(stem, loc, "image_video_dimension_mismatch", {"annotation": [image.get("width"), image.get("height")], "video": [video_by_id[stem]["width"], video_by_id[stem]["height"]]})
            try:
                frame = int(Path(image["file_name"]).stem) * 10
                if frame < 0 or frame >= video_by_id[stem]["frame_count"]:
                    issue(stem, loc, "image_frame_outside_video", frame, "error")
                if Path(image["file_name"]).parts[0] != stem:
                    issue(stem, loc, "image_path_video_mismatch", image["file_name"])
            except (KeyError, ValueError, TypeError):
                issue(stem, loc, "invalid_image_file_name", severity="error")
                frame = None
            images[image["id"]] = {**image, "frame": frame}
        image_counts = Counter()
        for i, ann in enumerate(payload["annotations"]):
            loc = f"annotations[{i}]"
            if not isinstance(ann, dict):
                issue(stem, loc, "annotation_not_object", severity="error")
                continue
            ann_id = ann.get("id")
            if not isinstance(ann_id, int) or isinstance(ann_id, bool) or ann_id < 0:
                issue(stem, loc, "invalid_annotation_id", repr(ann_id))
            elif ann_id in seen_ann_ids:
                issue(stem, loc, "duplicate_annotation_id", ann_id, "error")
            else:
                seen_ann_ids.add(ann_id)
            content = json.dumps({k: v for k, v in ann.items() if k != "id"}, sort_keys=True)
            if content in seen_content:
                issue(stem, loc, "duplicate_annotation_content")
            seen_content.add(content)
            image_id = ann.get("image_id")
            if not isinstance(image_id, int) or isinstance(image_id, bool) or image_id not in images:
                issue(stem, loc, "broken_image_reference", repr(image_id), "error")
                continue
            image = images[image_id]
            image_counts[image_id] += 1
            width, height = image.get("width"), image.get("height")
            if not isinstance(width, (int, float)) or not isinstance(height, (int, float)) or width <= 0 or height <= 0:
                issue(stem, loc, "invalid_dimensions", severity="error")
                continue
            if ann.get("category_id") not in category_ids:
                issue(stem, loc, "unknown_category_id", ann.get("category_id"))
            bbox = ann.get("bbox")
            if not finite_numbers(bbox, 4):
                issue(stem, loc, "invalid_bbox_schema", repr(bbox), "error")
                continue
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                issue(stem, loc, "nonpositive_bbox", bbox, "error")
            if x < -1e-3 or y < -1e-3 or x + w > width + 1e-3 or y + h > height + 1e-3:
                issue(stem, loc, "bbox_outside_image", bbox)
            area = ann.get("area")
            if not isinstance(area, (int, float)) or not np.isfinite(area) or abs(area - w * h) > max(1, abs(w*h)*.01):
                issue(stem, loc, "area_bbox_mismatch", repr(area))
            keypoints = ann.get("keypoints")
            if not finite_numbers(keypoints, 48):
                issue(stem, loc, "invalid_keypoint_schema", "Expected 16 numeric x,y,visibility triples")
            else:
                out, invalid_vis = [], []
                for joint in range(16):
                    px, py, vis = keypoints[joint*3:joint*3+3]
                    if vis not in (0, 1, 2):
                        invalid_vis.append(joint)
                    if vis > 0 and (px < 0 or py < 0 or px > width or py > height):
                        out.append(joint)
                if out:
                    issue(stem, loc, "labelled_keypoints_outside_image", out)
                if invalid_vis:
                    issue(stem, loc, "invalid_keypoint_visibility", invalid_vis)
                if "num_keypoints" in ann and ann["num_keypoints"] != sum(keypoints[j] > 0 for j in range(2,48,3)):
                    issue(stem, loc, "num_keypoints_mismatch")
            local_id, original_id = ann.get("bbox_id"), ann.get("bbox_id_ori")
            if not isinstance(local_id, int) or isinstance(local_id, bool) or local_id < 0:
                issue(stem, loc, "invalid_local_bbox_id", repr(local_id))
            if not isinstance(original_id, str) or not original_id.strip():
                issue(stem, loc, "missing_or_invalid_original_bbox_id", repr(original_id))
            duplicate_key = (image_id, str(local_id))
            if duplicate_key in track_pairs:
                issue(stem, loc, "duplicate_track_in_image", repr(duplicate_key))
            track_pairs.add(duplicate_key)
            raw = ann.get("behaviors")
            if raw is None:
                issue(stem, loc, "missing_behaviors", severity="error")
                raw = []
            if not isinstance(raw, list):
                issue(stem, loc, "invalid_behaviors_type", type(raw).__name__, "error")
                raw = []
            valid_ids = [v for v in raw if isinstance(v, int) and not isinstance(v, bool)]
            if len(valid_ids) != len(raw):
                issue(stem, loc, "nonnumeric_behavior_id", repr(raw))
            if any(v < 0 or v > 23 for v in valid_ids):
                issue(stem, loc, "behavior_id_outside_candidate_namespaces", valid_ids, "error")
            if len(set(valid_ids)) != len(valid_ids):
                issue(stem, loc, "duplicate_behavior_id", valid_ids)
            samples.append({"video_id": stem, "split": inputs["splits"][stem], "recording_session": clip_info(stem)[0], "frame": image["frame"], "annotation_id": ann_id, "bbox_id": str(local_id), "bbox_id_ori": str(original_id), "raw_behavior_ids": sorted(set(valid_ids)), "normalized_bbox": [x/width, y/height, (x+w)/width, (y+h)/height]})
        for image_id, image in images.items():
            if "box_cnt" in image and image["box_cnt"] != image_counts[image_id]:
                issue(stem, f"image_id={image_id}", "box_count_mismatch", {"declared": image["box_cnt"], "observed": image_counts[image_id]})
    write_csv(AUDIT / "label_reports/annotation_anomalies.csv", issues, ["video_id", "annotation_path", "location", "issue", "severity", "details"])
    return samples, issues


def check_mapping(inputs, samples, actions):
    """Test raw-to-processed offsets using the same video, frame, ID and box."""
    processed = defaultdict(lambda: {"actions": set(), "boxes": [], "splits": set()})
    processed_counts = Counter()
    anomalies = []
    for split, path in inputs["csv_paths"].items():
        seen_rows = set()
        with path.open(encoding="utf-8", newline="") as handle:
            for line_number, row in enumerate(csv.reader(handle), 1):
                if not row:
                    continue
                try:
                    if len(row) != 8:
                        raise ValueError(f"expected 8 fields, got {len(row)}")
                    stem, frame = Path(row[0]).stem, int(row[1])
                    box = [float(v) for v in row[2:6]]
                    action_id, identity = int(row[6]), str(int(row[7]))
                    if tuple(row) in seen_rows:
                        anomalies.append({"path": relative(path), "row": line_number, "issue": "duplicate_processed_row"})
                    seen_rows.add(tuple(row))
                    if action_id not in actions:
                        anomalies.append({"path": relative(path), "row": line_number, "issue": "processed_action_outside_action_list", "value": action_id})
                    if not all(np.isfinite(v) and 0 <= v <= 1 for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                        anomalies.append({"path": relative(path), "row": line_number, "issue": "invalid_processed_bbox", "value": box})
                    key = (stem, frame, identity)
                    processed[key]["actions"].add(action_id)
                    processed[key]["boxes"].append(box)
                    processed[key]["splits"].add(split)
                    processed_counts[split, action_id] += 1
                except (ValueError, IndexError) as exc:
                    anomalies.append({"path": relative(path), "row": line_number, "issue": "malformed_processed_row", "value": str(exc)})
    rows, failures = [], []
    raw_groups = defaultdict(list)
    for sample in samples:
        raw_groups[sample["video_id"], sample["frame"], sample["bbox_id"]].append(sample)
    totals = {offset: Counter() for offset in (-1, 0, 1)}
    matched = 0
    for key, entries in raw_groups.items():
        if key not in processed:
            failures.append({"video_id": key[0], "frame": key[1], "bbox_id": key[2], "issue": "raw_sample_missing_from_processed"})
            continue
        target = processed[key]
        boxes = [entry["normalized_bbox"] for entry in entries]
        box_agrees = all(any(max(abs(x-y) for x,y in zip(box, candidate)) <= .002 for candidate in target["boxes"]) for box in boxes)
        if not box_agrees:
            failures.append({"video_id": key[0], "frame": key[1], "bbox_id": key[2], "issue": "bbox_match_failed"})
            continue
        matched += 1
        raw_ids = {i for entry in entries for i in entry["raw_behavior_ids"]}
        for offset in totals:
            shifted = {i + offset for i in raw_ids}
            totals[offset]["matched_samples"] += 1
            totals[offset]["exact_label_set_matches"] += shifted == target["actions"]
            totals[offset]["raw_ids_outside_action_list_after_offset"] += sum(i not in actions for i in shifted)
            if shifted != target["actions"] and offset == 1:
                failures.append({"video_id": key[0], "frame": key[1], "bbox_id": key[2], "issue": "plus_one_label_set_mismatch", "raw_ids": sorted(raw_ids), "processed_ids": sorted(target["actions"])})
    for key in processed.keys() - raw_groups.keys():
        failures.append({"video_id": key[0], "frame": key[1], "bbox_id": key[2], "issue": "processed_sample_missing_from_raw"})
    for offset, counts in totals.items():
        rows.append({"check": "raw_to_processed_offset_hypothesis", "offset": offset, **dict(counts), "agreement_rate": counts["exact_label_set_matches"] / matched if matched else 0, "interpretation": "Measured on matched video/frame/local-ID/box; diagnostic interpretation only"})
    best = max(totals, key=lambda offset: totals[offset]["exact_label_set_matches"])
    rate = totals[best]["exact_label_set_matches"] / matched if matched else 0
    selected = best if matched and rate >= .999 else None
    rows.append({"check": "selected_audit_interpretation", "offset": selected, "agreement_rate": rate, "interpretation": "Used only to name audit distribution columns; original raw IDs preserved and inputs unchanged" if selected is not None else "Unresolved; name counts by raw ID"})
    manifest_checks = []
    for path in inputs["manifest_paths"]:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                identity = str(row["chimp_id"])
                # Identity namespaces differ; lookup raw samples by original ID.
                manifest_checks.append((path.stem, row["video_id"], int(row["centre_frame"]), identity, json.loads(row["action_ids"])))
    raw_original = {(s["video_id"], s["frame"], s["bbox_id_ori"]): s["raw_behavior_ids"] for s in samples}
    for name in sorted({r[0] for r in manifest_checks}):
        counts = Counter()
        for source, stem, frame, identity, ids in manifest_checks:
            if source != name:
                continue
            raw = raw_original.get((stem, frame, identity))
            if raw is None:
                counts["unmatched_samples"] += 1
                continue
            counts["matched_samples"] += 1
            counts["equals_unshifted_raw_nonzero"] += set(ids) == {i for i in raw if i != 0}
            counts["manifest_empty_label_samples"] += len(ids) == 0
            counts["raw_empty_label_samples"] += len(raw) == 0
            if selected is not None:
                counts["equals_supported_processed_mapping"] += set(ids) == {i + selected for i in raw}
            counts["raw_zero_samples"] += 0 in raw
        rows.append({"check": f"manifest_mapping:{name}", **dict(counts), "interpretation": "Compare cached-manifest label IDs to the empirically supported raw/processed mapping"})
    code_findings = []
    path = ROOT / "notebooks/video_pipeline/chimpact.py"
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if "Behavior ID 0" in text or "Behaviour ID 0" in text or "behavior_id == 0" in text or "action_map.get(behavior_id)" in text:
            code_findings.append({"path": relative(path), "line": line, "text": text.strip(), "interpretation": "Compare to raw_to_processed_offset_hypothesis; do not change code during audit"})
    write_csv(AUDIT / "label_reports/action_mapping_checks.csv", rows)
    write_csv(AUDIT / "label_reports/processed_annotation_anomalies.csv", anomalies, ["path", "row", "issue", "value"])
    write_csv(AUDIT / "label_reports/raw_processed_matching_exceptions.csv", failures, ["video_id", "frame", "bbox_id", "issue", "raw_ids", "processed_ids"])
    write_csv(AUDIT / "label_reports/existing_code_mapping_assumptions.csv", code_findings)
    return {"offset": selected, "agreement_rate": rate, "matched_samples": matched, "checks": rows, "exceptions": len(failures), "processed_anomalies": len(anomalies), "processed_counts": processed_counts}


def distributions(samples, actions, mapping):
    offset = mapping["offset"]
    names = {raw: actions.get(raw + offset, f"unresolved_raw_{raw}") if offset is not None else f"unresolved_raw_{raw}" for raw in range(23)}
    counts, raw_counts, split_samples, multiplicity, cooccurrences = Counter(), Counter(), Counter(), Counter(), Counter()
    combinations_count = Counter()
    identity_sample_counts, session_sample_counts = Counter(), Counter()
    id_counts, session_counts = Counter(), Counter()
    identity_by_split = defaultdict(Counter)
    local_by_video = defaultdict(set)
    original_by_local = defaultdict(set)
    for s in samples:
        split, identity, session = s["split"], s["bbox_id_ori"], s["recording_session"]
        ids = s["raw_behavior_ids"]
        split_samples[split] += 1
        multiplicity[split, min(3, len(ids))] += 1
        combinations_count[split, tuple(ids)] += 1
        identity_sample_counts[identity] += 1
        session_sample_counts[session] += 1
        identity_by_split[identity][split] += 1
        local_by_video[s["bbox_id"]].add(s["video_id"])
        original_by_local[s["video_id"], s["bbox_id"]].add(identity)
        for raw in ids:
            raw_counts[split, raw] += 1
            counts[split, raw] += 1
            id_counts[identity, raw] += 1
            session_counts[session, raw] += 1
        for a,b in combinations(ids, 2):
            cooccurrences[split,a,b] += 1
    rows = []
    largest_train = max((counts["train",i] for i in range(23)), default=0)
    for raw in range(23):
        row = {"raw_behavior_id": raw, "audit_action_list_id": raw + offset if offset is not None else None, "behaviour": names[raw], "audit_offset": offset, "total_count": sum(counts[split,raw] for split in SPLITS)}
        for split in SPLITS:
            row[f"{split}_count"] = counts[split,raw]
            row[f"{split}_sample_percentage"] = 100*counts[split,raw]/split_samples[split] if split_samples[split] else 0
            row[f"{split}_share_of_behaviour_percentage"] = 100*counts[split,raw]/row["total_count"] if row["total_count"] else 0
        row["train_support_flag"] = "no_train_positives" if counts['train',raw] == 0 else "rare_under_100" if counts['train',raw] < 100 else "supported"
        row["largest_to_class_train_count_ratio"] = largest_train/counts['train',raw] if counts['train',raw] else None
        rows.append(row)
    write_csv(AUDIT / "label_reports/behaviour_distribution.csv", rows)
    write_csv(AUDIT / "label_reports/raw_behavior_id_counts.csv", [{"split":split,"raw_behavior_id":raw,"count":n} for (split,raw),n in sorted(raw_counts.items())])
    multi = [{"split": split, "label_count": str(k) if k < 3 else "3+", "samples": multiplicity[split,k], "percentage": 100*multiplicity[split,k]/split_samples[split]} for split in SPLITS for k in range(4)]
    write_csv(AUDIT / "label_reports/multilabel_distribution.csv", multi)
    co = [{"split": split, "raw_id_a": a, "raw_id_b": b, "behaviour_a": names.get(a), "behaviour_b": names.get(b), "count": n} for (split,a,b),n in cooccurrences.most_common()]
    write_csv(AUDIT / "label_reports/behaviour_cooccurrences.csv", co, ["split","raw_id_a","raw_id_b","behaviour_a","behaviour_b","count"])
    write_csv(AUDIT / "label_reports/behaviour_combinations.csv", [{"split":split,"raw_behavior_ids":list(ids),"behaviours":[names.get(i, f'unresolved_raw_{i}') for i in ids],"samples":n} for (split,ids),n in combinations_count.most_common()])
    idrows = [{"identity_namespace": "bbox_id_ori", "identity": identity, "samples": sum(c.values()), "split_count": len(c), "splits": "|".join(split for split in SPLITS if c[split]), **{f"{split}_samples": c[split] for split in SPLITS}} for identity,c in sorted(identity_by_split.items())]
    write_csv(AUDIT / "split_reports/identity_distribution.csv", idrows)
    write_csv(AUDIT / "split_reports/identity_overlap.csv", [r for r in idrows if r["split_count"] > 1], list(idrows[0]) if idrows else None)
    localrows = [{"identity_namespace":"bbox_id_local", "bbox_id": local, "videos_using_integer":len(videos), "video_ids":sorted(videos), "scope_note":"Numeric ID may be reused; do not treat it as a biological identity"} for local,videos in sorted(local_by_video.items())]
    write_csv(AUDIT / "split_reports/local_bbox_id_scope.csv", localrows)
    scoped = [{"video_id": v, "bbox_id": local, "bbox_id_ori_count":len(ids), "bbox_id_ori_values":sorted(ids)} for (v,local),ids in sorted(original_by_local.items())]
    write_csv(AUDIT / "split_reports/local_to_original_identity_mapping.csv", scoped)

    def matrix(entity_counts, entity_sizes, prefix):
        raw_matrix, norm_matrix, strong = [], [], []
        for entity,n in sorted(entity_sizes.items()):
            raw_matrix.append({"entity": entity, "samples":n, **{names[i]:entity_counts[entity,i] for i in range(23)}})
            norm_matrix.append({"entity":entity,"samples":n,**{names[i]:entity_counts[entity,i]/n for i in range(23)}})
            for i in range(23):
                positive = entity_counts[entity,i]
                global_positive = sum(counts[split,i] for split in SPLITS)
                proportion = positive/n
                concentration = positive/global_positive if global_positive else 0
                prevalence = global_positive/len(samples)
                if positive >= 20 and (proportion >= .8 or concentration >= .5):
                    strong.append({"entity":entity,"behaviour":names[i],"positive_samples":positive,"entity_samples":n,"per_entity_behaviour_proportion":proportion,"share_of_all_behaviour_positives":concentration,"global_prevalence":prevalence,"prevalence_lift":proportion/prevalence if prevalence else None,"interpretation":"Association candidate, not evidence of causal shortcut learning"})
        write_csv(AUDIT/f"label_reports/{prefix}_behaviour_counts.csv",raw_matrix)
        write_csv(AUDIT/f"label_reports/{prefix}_behaviour_proportions.csv",norm_matrix)
        write_csv(AUDIT/f"label_reports/{prefix}_behaviour_associations.csv",strong,["entity","behaviour","positive_samples","entity_samples","per_entity_behaviour_proportion","share_of_all_behaviour_positives","global_prevalence","prevalence_lift","interpretation"])
        return strong
    idstrong = matrix(id_counts,identity_sample_counts,"identity")
    sessionstrong = matrix(session_counts,session_sample_counts,"session")
    concentration=[]
    for i in range(23):
        positive=[(session,session_counts[session,i]) for session in session_sample_counts if session_counts[session,i]]
        positive.sort(key=lambda r:r[1], reverse=True)
        total=sum(n for _,n in positive)
        concentration.append({"behaviour":names[i],"raw_behavior_id":i,"positive_samples":total,"sessions_with_positives":len(positive),"top_session":positive[0][0] if positive else None,"top_session_share":positive[0][1]/total if total else 0,"top_three_session_share":sum(n for _,n in positive[:3])/total if total else 0,"high_concentration":bool(total and (len(positive)<=3 or positive[0][1]/total >=.8))})
    write_csv(AUDIT/"label_reports/behaviour_session_concentration.csv",concentration)
    return {"samples":len(samples),"samples_by_split":dict(split_samples),"original_ids":len(idrows),"local_ids":len(localrows),"original_ids_shared":sum(r["split_count"]>1 for r in idrows),"original_ids_unique_to_split":sum(r["split_count"]==1 for r in idrows),"local_mapping_conflicts":sum(r["bbox_id_ori_count"]>1 for r in scoped),"distribution":rows,"multilabel":multi,"session_concentration":concentration,"identity_association_candidates":len(idstrong),"session_association_candidates":len(sessionstrong)}
