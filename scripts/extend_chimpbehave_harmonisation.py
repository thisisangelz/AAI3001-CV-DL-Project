"""Incremental, proposal-only ChimpBehave extension. Never reruns old pair analyses.

Run: python -B -m scripts.extend_chimpbehave_harmonisation
All native sources, prior CSVs/reports, and existing acquisition evidence are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from scripts.acquire_chimpbehave import table, dump, sha256
from scripts.premerge_harmonisation_audit import compare_videos, sample_video

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset_harmonisation"
CB = ROOT / "data/chimpbehave"
PAPER = "https://arxiv.org/html/2405.20025v1"
COUNTS_UNIT = "source_label_row_x_focal_frame_box_including_duplicates"
CANONICAL = ["dataset", "official_fold", "split", "video_id", "sequence_id", "miniclip_id",
    "source_video_path", "frame_index", "timestamp", "track_id", "individual_id", "species",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "original_action", "original_action_id",
    "annotation_source_file", "bbox_annotation_source_file", "source_label_row_index", "source_csv_line",
    "source_frame_record_index", "source_bbox_group_index", "source_bbox_index", "source_bbox_payload",
    "bbox_extra_value", "bbox_out_of_bounds", "duplicate_source_row", "duplicate_of_source_row",
    "source_key_has_duplicate_rows", "annotation_granularity", "timestamp_source", "label_scope"]
CORE = ["chimpbehave_canonical_annotations.csv", "CHIMPBEHAVE_CANONICAL_REPORT.md",
    "chimpbehave_panaf500_action_comparison.csv", "action_taxonomy_comparison_3datasets.csv",
    "candidate_common_actions_3datasets.csv", "dataset_label_availability_3datasets.csv",
    "chimpbehave_panaf500_overlap.csv", "chimpbehave_chimpact_overlap.csv",
    "chimpbehave_split_integration_notes.md", "CHIMPBEHAVE_HARMONISATION_ADDENDUM.md"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fingerprint(path):
    st = path.stat()
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha256(path))


def protect():
    files = set()
    for name in ["data/ChimpACT_release_v1", "data/PanAf500", "data/PanAf500_chimp", "data/chimpbehave", "data_audit", "dataset_harmonisation"]:
        files.update(p for p in (ROOT / name).rglob("*") if p.is_file())
    print(f"Fingerprinting {len(files):,} existing source/evidence files...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        before = dict(pool.map(lambda p: (p.relative_to(ROOT).as_posix(), fingerprint(p)), sorted(files)))
    dump(OUT / "chimpbehave_extension_input_snapshot.json", before)
    return before


def verify_preserved(before):
    print("Verifying all protected input fingerprints...", flush=True)
    def one(item):
        name, old = item
        path = ROOT / name
        after = fingerprint(path) if path.is_file() else None
        return dict(path=name, sha256_before=old["sha256"], sha256_after=after["sha256"] if after else "",
                    unchanged=after == old)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, before.items()))
    table(OUT / "chimpbehave_extension_input_integrity.csv", rows)
    changed = [r["path"] for r in rows if not r["unchanged"]]
    if changed:
        raise RuntimeError(f"Protected inputs changed: {changed}")
    return len(rows)


def parse_miniclip(name):
    match = re.fullmatch(r"(.+)_(sitting|standing|walking|hanging|climbing_up|climbing_down|running)_clip_(\d+)_(\d+)\.mp4", PurePosixPath(name).name)
    if not match:
        raise ValueError(f"Unexpected official miniclip filename: {name}")
    return match[1] + ".mp4", match[2], int(match[3]), int(match[4])


def fold_evidence(cb=CB):
    clips = {}
    for path in sorted((cb / "miniclips").glob("*.mp4")):
        video, action, start, end = parse_miniclip(path.name)
        if end - start != 19:
            raise ValueError("Unexpected supplied clip length")
        clips[path.name] = dict(video=video, action=action, start=start, end=end, files=[])
    files = {}
    for path in sorted((cb / "official_metadata/cross_validation_annotations/chimpbehave").glob("*.txt")):
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            source_name, class_id = line.rsplit(maxsplit=1)
            name = PurePosixPath(source_name).name
            if name not in clips:
                raise ValueError(f"Official reference lacks supplied miniclip: {source_name}")
            clip = clips[name]
            clip["files"].append(path.stem)
            rows.append(dict(name=name, class_id=int(class_id), **{k:clip[k] for k in ["video", "action", "start", "end"]}))
        files[path.stem] = rows
    by_frame = defaultdict(dict)
    for name, clip in clips.items():
        for frame in range(clip["start"], clip["end"] + 1):
            if frame in by_frame[clip["video"]]:
                raise ValueError("Supplied miniclips unexpectedly overlap")
            by_frame[clip["video"]][frame] = (name, sorted(clip["files"]))
    reviews = []
    for fold in range(1, 6):
        train, test = files[f"CB_train_cv{fold}"], files[f"CB_test_cv{fold}"]
        a, b = {r["video"] for r in train}, {r["video"] for r in test}
        # Filename prefixes are source-recording candidates only, not verified IDs.
        parent_a = {re.sub(r"_\d+_\d+\.mp4$", "", v) for v in a}
        parent_b = {re.sub(r"_\d+_\d+\.mp4$", "", v) for v in b}
        reviews.append(dict(fold=fold, train_miniclips=len(train), test_miniclips=len(test),
            shared_identical_miniclips=len({r["name"] for r in train} & {r["name"] for r in test}),
            train_original_sequences=len(a), test_original_sequences=len(b), shared_original_sequences=len(a & b),
            shared_original_sequence_ids=sorted(a & b), shared_candidate_recording_prefixes=len(parent_a & parent_b)))
    return by_frame, files, reviews


def canonical_rows(source_row, row_index, duplicate_of, key_count, frames, inventory, fold_frames, bbox_path):
    """One row per source-label-row x frame x focal box; duplicate rows survive."""
    filename = source_row["new_filename_with_ext"]
    for record_index, frame in enumerate(frames):
        frame_index = frame["frame_id"]
        mini, memberships = fold_frames.get(filename, {}).get(frame_index, ("", []))
        for group_index, group in enumerate(frame["track_bboxes"]):
            for box_index, box in enumerate(group):
                track, x1, y1, x2, y2, extra = box
                outside = x1 < 0 or y1 < 0 or x2 > int(inventory["width"]) or y2 > int(inventory["height"])
                yield dict(dataset="ChimpBehave", official_fold=json.dumps(memberships), split="",
                    video_id=Path(filename).stem, sequence_id=Path(filename).stem, miniclip_id=mini,
                    source_video_path=inventory["source_video_path"], frame_index=frame_index,
                    timestamp=frame_index / float(inventory["fps"]), track_id=track, individual_id="", species="chimpanzee",
                    bbox_x1=x1, bbox_y1=y1, bbox_x2=x2, bbox_y2=y2, original_action=source_row["class"],
                    original_action_id=int(source_row["class_id"]), annotation_source_file="data/chimpbehave/labels.csv",
                    bbox_annotation_source_file=bbox_path, source_label_row_index=row_index, source_csv_line=row_index+1,
                    source_frame_record_index=record_index, source_bbox_group_index=group_index, source_bbox_index=box_index,
                    source_bbox_payload=json.dumps(box), bbox_extra_value=extra, bbox_out_of_bounds=outside,
                    duplicate_source_row=duplicate_of is not None, duplicate_of_source_row=duplicate_of if duplicate_of is not None else "",
                    source_key_has_duplicate_rows=key_count > 1,
                    annotation_granularity="sequence_action_propagated_to_focal_track_frame",
                    timestamp_source="derived_local_zero_based_frame_divided_by_video_fps",
                    label_scope="focal_sequence_not_all_visible_chimpanzees")


def extract_canonical(fold_frames):
    labels = read_csv(CB / "labels.csv")
    inventory = {Path(r["source_video_path"]).name:r for r in read_csv(OUT / "chimpbehave_inventory.csv")}
    key_counts = Counter(tuple(r.items()) for r in labels)
    first_seen = {}
    actions, unique_actions, videos = Counter(), Counter(), defaultdict(set)
    folds, action_folds = Counter(), defaultdict(Counter)
    rows = anomalies = extra = 0
    duplicates = []
    with (OUT / CORE[0]).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CANONICAL)
        writer.writeheader()
        for index, label in enumerate(labels, 1):
            key = tuple(label.items())
            duplicate_of = first_seen.get(key)
            if duplicate_of is None:
                first_seen[key] = index
            else:
                duplicates.append(dict(source_label_row_index=index, duplicate_of_source_row=duplicate_of, **label))
            native_path = "data/chimpbehave/bboxes/" + Path(label["new_filename_with_ext"]).stem + "_bboxes.json"
            frames = json.loads((ROOT / native_path).read_text(encoding="utf-8"))
            for row in canonical_rows(label, index, duplicate_of, key_counts[key], frames,
                                      inventory[label["new_filename_with_ext"]], fold_frames, native_path):
                writer.writerow(row)
                action = row["original_action"]
                actions[action] += 1
                videos[action].add(row["video_id"])
                rows += 1
                anomalies += row["bbox_out_of_bounds"]
                extra += row["duplicate_source_row"]
                if duplicate_of is None:
                    unique_actions[action] += 1
                for f in json.loads(row["official_fold"]):
                    folds[f] += 1
                    action_folds[action][f] += 1
    result = dict(canonical_rows=rows, unique_frame_box_instances=sum(unique_actions.values()),
        duplicate_expansion_rows=extra, duplicate_label_rows=duplicates, out_of_bounds_canonical_rows=anomalies,
        action_counts=dict(actions), unique_frame_action_counts=dict(unique_actions),
        action_video_counts={k:len(v) for k,v in videos.items()}, fold_row_counts=dict(folds),
        action_fold_counts={k:dict(v) for k,v in action_folds.items()}, count_unit=COUNTS_UNIT)
    if len(duplicates) != 2 or anomalies != 1693 or sum(unique_actions.values()) != 193372:
        raise ValueError("Source anomaly/instance totals differ from acquisition evidence; inspect without cleaning")
    table(OUT / "chimpbehave_duplicate_label_row_provenance.csv", duplicates)
    return result


def candidate_for(action, baseline):
    matches = [r for r in baseline if action in json.loads(r["PanAf500_source_labels"])]
    if len(matches) != 1:
        raise ValueError(f"Baseline candidate association not unique: {action}")
    return matches[0]["common_action"]


def extend_taxonomy(stats, baseline_taxonomy, baseline_candidates):
    pan = {r["original_action"]:r for r in baseline_taxonomy if r["dataset"] == "PanAf500"}
    native_ids = {r["class"]:int(r["class_id"]) for r in read_csv(CB / "labels.csv")}
    comparison, additions = [], []
    for action, count in stats["action_counts"].items():
        target = pan[action]
        coarse = candidate_for(action, baseline_candidates)
        caveat = "Author states intentional PanAf alignment, but operational ethograms are not fully specified; sequence labels and focal model-assisted tracks differ from per-instance frame actions. No unconditional equivalence or target conversion is applied."
        recommendation = "REVIEW" if coarse == "stationary_posture" else "ACCEPT"
        comparison.append(dict(ChimpBehave_action=action, PanAf500_action=action,
            ChimpBehave_count=count, ChimpBehave_unique_frame_instances=stats["unique_frame_action_counts"][action],
            PanAf500_count=int(target["number_of_instances"]), exact_label_spelling_match=True,
            semantic_definition_match="intended_alignment_supported_operational_thresholds_unverified",
            annotation_granularity_match=False, behavioural_meaning_match="supported_by_author_intent_not_name_alone",
            bbox_action_association_match="partial_focal_sequence_vs_per_instance_frame",
            safely_reusable_as_same_canonical_label="conditional_manual_review_no_mapping_applied",
            semantic_relationship="author_intended_common_behavior_vocabulary_different_annotation_units",
            mapping_type="approximate", confidence="high_for_intended_vocabulary_alignment_not_operational_identity",
            rationale="Primary paper Sections 2.1, 3 and 4.1 explicitly links the ChimpBehave seven-class scheme to PanAf.",
            ambiguity_notes=caveat, count_unit=COUNTS_UNIT, definition_source=PAPER))
        additions.append(dict(dataset="ChimpBehave", original_action=action,
            original_definition_if_available="", definition_status="class_and_intended_alignment_documented_operational_ethogram_unavailable",
            definition_source=PAPER, annotation_granularity="sequence_action_propagated_to_focal_track_frame",
            number_of_instances=count, number_of_unique_frame_instances=stats["unique_frame_action_counts"][action],
            number_of_videos=stats["action_video_counts"][action], train_count="", validation_count="", test_count="",
            fold_distribution=json.dumps(stats["action_fold_counts"][action], sort_keys=True),
            original_action_id=native_ids[action], raw_action_id="", action_list_id="", model_class_index="",
            candidate_common_action=coarse, mapping_type="approximate" if coarse == "stationary_posture" else
                ("narrower_than" if coarse in {"horizontal_locomotion", "vertical_locomotion"} else "approximate"),
            confidence="medium_conditional" if coarse == "stationary_posture" else "high_for_candidate_vocabulary",
            rationale="Incremental contribution to existing candidate; author-supported PanAf alignment, not inferred from spelling alone.",
            ambiguity_notes=caveat, recommendation=recommendation, count_unit=COUNTS_UNIT,
            baseline_source="action_taxonomy_comparison.csv + candidate_common_actions.csv"))
    extended = [{**r, "annotation_granularity":"multi_label_chimp_instance_at_sparse_frame" if r["dataset"] == "ChimpACT" else "single_action_ape_instance_at_dense_frame",
                 "baseline_source":"action_taxonomy_comparison.csv"} for r in baseline_taxonomy] + additions
    table(OUT / "chimpbehave_panaf500_action_comparison.csv", comparison)
    table(OUT / "action_taxonomy_comparison_3datasets.csv", extended)
    candidates = []
    for base in baseline_candidates:
        actions = [a for a in stats["action_counts"] if a in json.loads(base["PanAf500_source_labels"])]
        contribution = sum(stats["action_counts"][a] for a in actions)
        unique = sum(stats["unique_frame_action_counts"][a] for a in actions)
        old_total = int(base["combined_sample_count"])
        common = base["common_action"]
        review = common == "stationary_posture"
        strengthened = "strengthened_author_supported_PanAf_alignment" if actions and not review else (
            "vocabulary_support_strengthened_but_resting_posture_boundary_unresolved" if review else "unchanged_no_new_counterpart")
        info_loss = ("Gait distinction between walking and running." if common == "horizontal_locomotion" else
            "Direction distinction between climbing_up and climbing_down." if common == "vertical_locomotion" else
            "Sitting versus standing and ChimpACT lying scope; concurrent actions are not captured by posture alone." if review else
            "None proposed; preserve original label and granularity.")
        candidates.append({**base, "ChimpBehave_source_labels":json.dumps(actions), "ChimpBehave_sample_count":contribution,
            "ChimpBehave_unique_frame_instances":unique, "combined_sample_count":old_total + contribution,
            "combined_hypothetical_count":old_total + contribution, "baseline_combined_sample_count":old_total,
            "datasets_contributing":base["datasets_contributing"] + ("|ChimpBehave" if actions else ""),
            "semantic_confidence":"author_supported_vocabulary_with_granularity_caveat" if actions and not review else base["semantic_confidence"],
            "information_lost_by_merging":info_loss, "ambiguity":base["known_limitations"] +
                (" Sequence-labelled focal boxes are not equivalent to exhaustive per-instance actions; manual approval required." if actions else ""),
            "recommendation":"REVIEW" if review else "ACCEPT", "recommendation_scope":"proposal_design_only_not_authorisation_to_apply",
            "effect_of_ChimpBehave":strengthened, "ChimpBehave_count_unit":COUNTS_UNIT,
            "proposed_display_name":"hanging" if common == "PanAf500::hanging" else common,
            "status":"proposal_only_not_applied"})
    table(OUT / "candidate_common_actions_3datasets.csv", candidates)
    return comparison, extended, candidates


def availability(baseline_taxonomy, candidates, stats):
    vocab = {dataset:{r["original_action"] for r in baseline_taxonomy if r["dataset"] == dataset} for dataset in ["ChimpACT", "PanAf500"]}
    vocab["ChimpBehave"] = set(stats["action_counts"])
    rows = []
    originals = [(r["dataset"], r["original_action"]) for r in baseline_taxonomy] + [("ChimpBehave", a) for a in vocab["ChimpBehave"]]
    for dataset, action in originals:
        row = dict(behaviour_id=f"{dataset}::{action}", behaviour=action, row_type="original", source_dataset=dataset)
        for target in vocab:
            row[target] = "annotated" if action in vocab[target] else "not annotated"
        row.update(interpretation="Exact native vocabulary availability only; author-supported PanAf/ChimpBehave names still require granularity review.",
                   missing_label_policy="not annotated = unknown, never false; this is not a target matrix")
        rows.append(row)
    for candidate in candidates:
        row = dict(behaviour_id="candidate::" + candidate["common_action"], behaviour=candidate["common_action"], row_type="candidate", source_dataset="proposal")
        for dataset in vocab:
            labels = json.loads(candidate[f"{dataset}_source_labels"])
            row[dataset] = "ambiguous" if labels and candidate["recommendation"] == "REVIEW" else ("annotated" if labels else "not annotated")
        row.update(interpretation="Source-label support for a proposal, not an applied common target. Ambiguous coverage needs review.",
                   missing_label_policy="not annotated = unknown, never false; this is not a target matrix")
        rows.append(row)
    table(OUT / "dataset_label_availability_3datasets.csv", sorted(rows, key=lambda r:r["behaviour_id"]))
    return rows


def new_overlap(before):
    records = []
    # Reuse existing inventory, not the old canonical extraction or pair results.
    for row in read_csv(OUT / "premerge_video_inventory.csv"):
        path = ROOT / row["path"]
        if before[row["path"]]["sha256"] != row["sha256"]:
            raise ValueError("Previously inventoried video has changed")
        records.append(dict(dataset=row["dataset"], split=row["split"], video_id=row["video_id"], path=path))
    for row in read_csv(OUT / "chimpbehave_inventory.csv"):
        records.append(dict(dataset="ChimpBehave", split="official_five_fold_cv_not_fixed_split",
                            video_id=row["video_id"], path=ROOT / row["source_video_path"]))
    absolute = {str((ROOT / name).resolve()):value for name,value in before.items()}
    print(f"Bounded six-frame sampling of {len(records)} videos for NEW pairs only...", flush=True)
    sampled = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, record in enumerate(pool.map(lambda r: sample_video(r, absolute), records), 1):
            sampled.append(record)
            if index % 200 == 0:
                print(f"  sampled {index}/{len(records)}", flush=True)
    inventory = []
    sample_rows = []
    for record in sampled:
        inventory.append({k:v for k,v in record.items() if k not in {"samples", "path"}} | {"path":record["path"].relative_to(ROOT).as_posix(), "sample_errors":json.dumps(record["sample_errors"])})
        for s in record["samples"]:
            sample_rows.append(dict(dataset=record["dataset"], video_id=record["video_id"], frame_index=s["frame"],
                phash64=str(s["phash"]), dhash64=str(s["dhash"]), decoded_pixel_sha256=s["pixel_sha256"],
                low_information=s["low_information"], gray32x32_pixels=json.dumps(s["thumb"].tolist())))
    table(OUT / "chimpbehave_extension_video_inventory.csv", inventory)
    table(OUT / "chimpbehave_extension_frame_fingerprints.csv", sample_rows)
    by_dataset = {d:[r for r in sampled if r["dataset"] == d] for d in ["ChimpACT", "PanAf500", "ChimpBehave"]}
    summaries = {}
    candidates = []
    for other, filename in [("PanAf500", "chimpbehave_panaf500_overlap.csv"), ("ChimpACT", "chimpbehave_chimpact_overlap.csv")]:
        counts = Counter()
        path = OUT / filename
        print(f"Comparing only ChimpBehave x {other}: {len(by_dataset['ChimpBehave'])*len(by_dataset[other]):,} pairs...", flush=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = None
            for index, a in enumerate(by_dataset["ChimpBehave"], 1):
                for b in by_dataset[other]:
                    result = compare_videos(a, b)
                    result["cross_split"] = ""
                    result["split_comparability"] = "five_fold_memberships_vs_fixed_split_not_directly_comparable"
                    result["source_session_comparison"] = "ChimpBehave sequence/source-name prefix vs PanAf unavailable site IDs" if other == "PanAf500" else "ChimpBehave sequence/source-name prefix vs ChimpACT recording-session names"
                    result["source_path_a"] = a["path"].relative_to(ROOT).as_posix()
                    result["source_path_b"] = b["path"].relative_to(ROOT).as_posix()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
                    counts[result["classification"]] += 1
                    if result["classification"] != "no evidence of overlap":
                        candidates.append(result)
                if index % 250 == 0:
                    print(f"  compared {index}/1021 ChimpBehave sequences", flush=True)
        summaries[other] = dict(pairs=sum(counts.values()), classifications=dict(counts))
    if candidates:
        table(OUT / "chimpbehave_new_overlap_candidates.csv", candidates)
    return summaries, candidates, sum(bool(r["sample_errors"]) for r in sampled)


def reports(s, reviews, candidates, files):
    held_out = Counter(r["name"] for i in range(1, 6) for r in files[f"CB_test_cv{i}"])
    all_clips = {r["name"] for r in files["CB_train_cv1"] + files["CB_test_cv1"]}
    coverage = dict(unique_supplied_clips=len(all_clips), unique_held_out_clips=len(held_out),
        held_out_frequency_distribution=dict(Counter(held_out.values())),
        never_held_out_clips=sorted(all_clips - set(held_out)))
    s["official_cv_held_out_coverage"] = coverage
    dump(OUT / "chimpbehave_official_cv_held_out_coverage.json", coverage)
    rows = ["# ChimpBehave canonical annotation report", "", f"Created: {s['created_at_utc']}", "",
        "## Representation and unchanged sources", "",
        "One row = one labels.csv source row linked to one local focal frame/box. The sequence action is propagated, not newly annotated at frame level. Duplicate source rows are intentionally expanded, never dropped. Raw XYXY float pixels, local track ID 0, original class names and native class IDs are unchanged. No shared/model class ID is invented. Native IDs are dataset-local: ChimpBehave ID 0 means sitting, whereas ChimpACT raw/model ID 0 means moving. Do not combine these integers as shared targets.", "",
        f"Canonical rows: **{s['canonical_rows']:,}**; unique video/frame/box instances: **{s['unique_frame_box_instances']:,}**. The two duplicate label rows contribute **{s['duplicate_expansion_rows']}** additional provenance-linked rows. There remain **{s['out_of_bounds_canonical_rows']:,}** out-of-bounds rows, unchanged. Distinct duplicate source-row indices: 1022 and 1023 (one-based data rows; CSV lines 1023 and 1024). `duplicate_source_row` marks later duplicate occurrences; `source_key_has_duplicate_rows` marks both copies. The complete native label row is recoverable from its source index.", "",
        "`frame_index` is zero-based within the original sequence, timestamp is seconds = frame/25, and `individual_id` is blank because no global identity field exists. `official_fold` is a JSON list of exact annotation-list memberships for the covering supplied miniclip. Frames outside supplied/official clips have [] and retain their annotations. `split` is blank, not guessed from a fold. Fold memberships overlap across repeated CV runs and must not be summed as independent data.", "",
        "## Behaviour counts", "", "| Exact original action | Canonical rows incl duplicates | Unique frame/box instances | Original sequences |", "|---|---:|---:|---:|"]
    rows += [f"| {a} | {s['action_counts'][a]} | {s['unique_frame_action_counts'][a]} | {s['action_video_counts'][a]} |" for a in sorted(s["action_counts"])]
    rows += ["", "## Fold distribution of canonical rows", "", "| Official annotation list | Canonical rows |", "|---|---:|"]
    rows += [f"| {f} | {n} |" for f,n in sorted(s["fold_row_counts"].items())]
    rows += ["", "## Source relationships", "",
        "1,021 original sequence videos have 1,021 primary bbox JSONs and 1,023 labels.csv rows. The archive supplies 9,187 non-overlapping, 20-frame, cropped miniclips. Those miniclips reuse original sequence footage; they are not extra independent videos or canonical instances. Trailing frames and short sequences lacking miniclips are retained here. The checkpoint bbox JSON is an ancillary copy, not an additional sequence annotation. `annotation_source_file` identifies labels.csv; `bbox_annotation_source_file` plus record/group/box indices identifies the raw spatial annotation.", "",
        "The focal sequence label is not an exhaustive behaviour label for every chimp visible in the frame. No bbox clipping, duplicate removal, new miniclip creation, resampling, harmonised target, or raw-file edit occurred. See chimpbehave_duplicate_label_row_provenance.csv and chimpbehave_extension_validation.json for machine-readable reconciliation.", ""]
    (OUT / "CHIMPBEHAVE_CANONICAL_REPORT.md").write_text("\n".join(rows), encoding="utf-8")
    split = ["# ChimpBehave split integration notes", "", "Incremental scope only: the previous ChimpACT/PanAf500 split analysis is referenced, not recomputed. No split was created or changed.", "",
        "Official CV has five alternative train/test runs, not five partitions that can be relabelled train/validation/test arbitrarily. The file named test serves the held-out CV role; without a separate nested selection set it is not automatically an untouched final test. Balanced and OOD lists are alternative protocols, not additional independent data.", "",
        "## Measured grouping of official all-class folds", "", "| Fold | Train clips | Test clips | Shared identical clips | Shared original sequences | Shared candidate recording prefixes |", "|---:|---:|---:|---:|---:|---:|"]
    split += [f"| {r['fold']} | {r['train_miniclips']} | {r['test_miniclips']} | {r['shared_identical_miniclips']} | {r['shared_original_sequences']} | {r['shared_candidate_recording_prefixes']} |" for r in reviews]
    supplied = {p.name for p in (CB / "miniclips").glob("*.mp4")}
    covered = {r["name"] for r in files["CB_train_cv1"] + files["CB_test_cv1"]}
    split += ["", f"The all-class lists cover {len(covered):,} of {len(supplied):,} supplied miniclips per train/test run; {len(supplied-covered)} supplied clips are outside the first official run. Preserve this coverage, do not silently discard unmatched canonical frames or invent memberships. Shared parent sequences prove sequence grouping is imperfect even though identical miniclips do not cross train/test. Adjacent frames from the same focal recording may remain dependent. Prefixes parsed from names are only candidate recording groups, not verified biological IDs.", "",
        f"Across all five official test lists, {len(held_out):,} unique miniclips are held out once each; **{len(all_clips-set(held_out))} supplied miniclips are never held out** and remain in training in every official run. This is observed source-list coverage, not a new exclusion or correction. See chimpbehave_official_cv_held_out_coverage.json for exact filenames. Do not claim every supplied miniclip has out-of-fold predictions under these files.", "",
        "Before a merged split: approve the evaluation objective (within-domain, cross-domain, or pooled), decide final held-out/nested selection roles, validate source-recording/session identifiers, keep original sequences and their crops/windows/augmentations together, and group any confirmed shared footage before partitioning. Resolve source provenance and missing-label masks first. Do not pool CV folds as extra examples or infer fixed test membership for each canonical frame.", "",
        f"Publisher rationale and stratification are described in [the ChimpBehave paper]({PAPER}); the grouping counts above come from preserved local official lists. Previous two-dataset risks remain in split_harmonisation_report.md without reanalysis.", ""]
    (OUT / "chimpbehave_split_integration_notes.md").write_text("\n".join(split), encoding="utf-8")
    add = ["# ChimpBehave incremental harmonisation addendum", "", f"Created: {s['created_at_utc']}", "",
        "## Scope and lineage", "",
        "This extends, rather than replaces, action_taxonomy_comparison.csv and candidate_common_actions.csv. Their 32 existing taxonomy rows are copied unchanged in their original columns; 7 ChimpBehave rows are appended. All 26 historical candidate IDs remain traceable. Existing canonical tables, overlap CSV and split report were not regenerated. No mappings are applied.", "",
        "## New canonical evidence", "",
        f"ChimpBehave adds {s['canonical_rows']:,} source-provenance frame rows representing {s['unique_frame_box_instances']:,} unique focal frame/box instances across 1,021 original sequences. Exact actions are sitting, standing, walking, hanging, climbing_up, climbing_down, running. The 2 duplicate CSV rows and {s['out_of_bounds_canonical_rows']:,} unmodified out-of-bounds boxes are retained and flagged. Counts including duplicate provenance and unique-frame counts are both supplied; neither is a count of independent behavioural events.", "",
        "## Effect on previous proposals", "", "| Candidate ID retained from baseline | ChimpBehave labels | Added canonical rows | New hypothetical total | Recommendation |", "|---|---|---:|---:|---|"]
    for c in candidates:
        if json.loads(c["ChimpBehave_source_labels"]):
            add.append(f"| {c['common_action']} | {', '.join(json.loads(c['ChimpBehave_source_labels']))} | {c['ChimpBehave_sample_count']} | {c['combined_hypothetical_count']} | {c['recommendation']} |")
    add += ["", "ACCEPT means the proposal's design is supported, not permission to apply labels. Horizontal and vertical candidates gain vocabulary support but still lose gait/direction distinctions. Stationary posture remains REVIEW: the additional source does not resolve resting versus posture, lying scope, or concurrent behaviour. The historical `PanAf500::hanging` candidate ID is retained for lineage; its proposed display name is hanging and its new support is PanAf500 + ChimpBehave only. Do not attach hanging to ChimpACT climbing. Other dataset-specific labels are retained without forcing counterparts.", "",
        f"The authors explicitly designed ChimpBehave classes around PanAf. This supports reuse of a common vocabulary, but not identical frame/instance supervision. Local ChimpBehave actions label focal sequences; PanAf actions label ape instances at frames. Full operational boundaries remain unverified. [Primary source]({PAPER}).", "",
        "Missing taxonomy entries are unknown/not annotated, not negative examples. The new availability CSV is a coverage review, not a negative-target matrix. In particular, grooming remains not annotated for ChimpBehave.", "",
        "## New overlap checks only", ""]
    for other, result in s["new_overlap"].items():
        add.append(f"- ChimpBehave / {other}: {result['pairs']:,} original-video pairs; `{json.dumps(result['classifications'])}`.")
    add += ["", "Scope is 1,021 ChimpBehave originals against 359 retained PanAf500 chimp-subset videos and 163 ChimpACT videos; gorilla-only PanAf500 videos are outside this chimp-only comparison. Identifiers and complete-file hashes were checked, then bounded six-frame screening was used because re-encoding/subclips cannot be excluded by names or hashes alone. Sampling fractions, exclusions and pHash/dHash/thumbnail thresholds match the previous screen; only NEW ChimpBehave pairs were compared. Metadata and frame fingerprints are in the new extension sidecars. Prior ChimpACT/PanAf500 pairs were not re-run. Supplied miniclips are linked internal derivatives, not additional independent source footage.", "",
        "A matching background alone does not establish duplicate footage. No evidence of overlap is not proof of independence: short, cropped, flipped, retimed or altered overlap may evade this bounded check. Manual review is required for uncertain candidates. Camera/source metadata is incomplete. The ChimpBehave bbox model's reported ChimpACT pretraining is model provenance, not proof that the datasets share source footage.", "",
        "## New split and source ambiguities", "",
        f"{len(all_clips-set(held_out))} supplied miniclips never appear in any official held-out fold; they remain in every training list. Exact filenames are recorded without changing membership.", "",
        "The five CV runs are not interchangeable with fixed train/validation/test partitions. Measured sequence sharing within every train/test run is documented in chimpbehave_split_integration_notes.md, without modifying the official folds. Local focal track IDs are not verified global identities. The paper headline segment count differs from the 1,021 acquired original files; local inventory determines this addendum's counts. Data licence/redistribution remains unresolved from acquisition.", "",
        "## Decisions before any merge", "",
        "1. Approve or revise each candidate; ACCEPT/REVIEW are recommendations only.\n2. Approve annotation-unit and sequence-to-frame supervision policies, including how to count/mask duplicate provenance.\n3. Resolve stationary posture, hanging boundaries, missing-label masks, and operational equivalence.\n4. Review new overlap candidates and approve source/session grouping and evaluation design.\n5. Audit, but do not yet fix, 1,693 out-of-bounds boxes and 2 duplicate label rows.\n6. Confirm dataset usage permissions.", "",
        f"Preservation: {s['protected_inputs']:,} pre-existing source/evidence files verified unchanged by SHA256, size and modification time. No prior report overwrite, raw edit, clipping, deduplication, common target application, new split, rebalancing, model training or final multi-dataset audit occurred.", ""]
    (OUT / "CHIMPBEHAVE_HARMONISATION_ADDENDUM.md").write_text("\n".join(add), encoding="utf-8")


def main():
    if any((OUT / name).exists() for name in CORE):
        raise RuntimeError("Incremental outputs already exist; refusing overwrite")
    baseline_taxonomy = read_csv(OUT / "action_taxonomy_comparison.csv")
    baseline_candidates = read_csv(OUT / "candidate_common_actions.csv")
    before = protect()
    try:
        fold_frames, files, reviews = fold_evidence()
        dump(OUT / "chimpbehave_official_fold_grouping.json", reviews)
        print("Exporting duplicate-preserving ChimpBehave canonical table...", flush=True)
        stats = extract_canonical(fold_frames)
        comparison, extended, candidates = extend_taxonomy(stats, baseline_taxonomy, baseline_candidates)
        available = availability(baseline_taxonomy, candidates, stats)
        overlap, matches, errors = new_overlap(before)
        protected_count = verify_preserved(before)
        stats.update(created_at_utc=datetime.now(timezone.utc).isoformat(), protected_inputs=protected_count,
            protected_inputs_unchanged=True, old_taxonomy_rows_reused=len(baseline_taxonomy), three_dataset_taxonomy_rows=len(extended),
            baseline_candidate_ids_retained=len(candidates), availability_rows=len(available),
            new_overlap=overlap, new_overlap_candidates=len(matches), sampling_error_videos=errors,
            old_dataset_pair_analysis_repeated=False, mappings_applied=False, raw_files_modified=False,
            duplicates_removed=False, boxes_clipped=False, splits_created=False, models_trained=False)
        reports(stats, reviews, candidates, files)
        dump(OUT / "chimpbehave_extension_validation.json", stats)
        print(json.dumps({k:v for k,v in stats.items() if k not in {"action_fold_counts", "fold_row_counts"}}, indent=2), flush=True)
    finally:
        verify_preserved(before)


if __name__ == "__main__":
    main()
