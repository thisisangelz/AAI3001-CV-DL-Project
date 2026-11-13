"""Versioned full-frame detector inputs from Chimp Merge v3.

The master/source datasets are read-only. Frame selection, decoded JPEGs and
COCO exports belong to one explicit experiment directory. No work runs on import.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from . import rfdetr_baseline as rf


ARRAY_COLUMNS = ("gt_boxes", "gt_chimp_ids", "instance_uids")


def require_v3(build):
    """Refuse a legacy pinned run instead of silently training on v2 again."""
    path = Path(build) / "split_manifest.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != 3 or not protocol.get("protocol_name", "").startswith("chimp_merge_v3_"):
        raise ValueError("Expected chimp_merge_v3. Use a new EXPERIMENT_NAME for v3; legacy runs remain pinned to their original data.")
    return protocol


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Output must stay inside {root}: {path}")
    return path


def resolve_build(project_root, requested=None, run_dir=None):
    """An existing experiment retains its pinned build even when CURRENT moves."""
    root = Path(project_root).resolve()
    saved = Path(run_dir) / "run_config.json" if run_dir else None
    if requested is not None:
        build = Path(requested)
        build = build if build.is_absolute() else root / build
    elif saved is not None and saved.is_file():
        build = root / json.loads(saved.read_text())["merged_build"]
    else:
        merge = root / "data/chimp_merge_v3"
        build = merge / json.loads((merge / "CURRENT.json").read_text())["relative_build_path"]
    if not (build / "manifest.sqlite").is_file():
        raise FileNotFoundError(f"Missing merged master: {build}")
    require_v3(build)
    return build.resolve()


def build_identity(build):
    build = Path(build).resolve()
    protocol = require_v3(build)
    checksums = json.loads((build / "checksums.json").read_text())
    # Hash the actual master, not just its small checksum sidecar.
    for name in ("manifest.sqlite", "split_manifest.json", "reports/summary.json"):
        if name not in checksums or rf.file_hash(build / name) != checksums[name]:
            raise ValueError(f"Merged release integrity mismatch: {name}")
    return {"build_id": build.name, "schema_version": 3, "protocol_name": protocol["protocol_name"],
            "master_sha256": checksums["manifest.sqlite"],
            "split_sha256": checksums["split_manifest.json"],
            "summary_sha256": checksums["reports/summary.json"]}


def _media_path(project, relative, source, roots):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Master media paths must be safe relative paths")
    if source in roots:
        # An override points at that source's dataset folder, e.g. PanAf500_chimp.
        return (Path(roots[source]).resolve() / Path(*relative.parts[1:])).resolve()
    return (project / "data" / relative).resolve()


def select_frames(project_root, build, run_dir, *, sources=("chimpact", "panaf500_chimp"),
                  panaf_train_gap_seconds=0.4, annotation_policy="native_benchmark", media_roots=None):
    """Select train/validation only, retaining every animal and explicit empties.

    Native benchmark permission is deliberately limited to ChimpACT and PanAf.
    Future focal-only sources require reviewed frame coverage and approvals.
    PanAf temporal thinning affects TRAIN only; validation remains complete.
    """
    project, build, run_dir = Path(project_root).resolve(), Path(build).resolve(), Path(run_dir).resolve()
    sources, roots = tuple(sorted(set(sources))), media_roots or {}
    if not sources or not set(sources) <= {"chimpact", "panaf500_chimp", "chimpbehave"}:
        raise ValueError("Unknown/empty source selection")
    if annotation_policy not in {"native_benchmark", "approved_only"}:
        raise ValueError("Unknown annotation policy")
    if not math.isfinite(panaf_train_gap_seconds) or panaf_train_gap_seconds < 0:
        raise ValueError("Training gap must be finite and nonnegative")
    if not set(roots) <= set(sources):
        raise ValueError("Media overrides must name selected sources")
    identity = build_identity(build)
    placeholders = ",".join("?" for _ in sources)
    db = sqlite3.connect((build / "manifest.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        # Audit the complete recording graph, including excluded sources and holdouts.
        inventory = [dict(r) for r in db.execute("""SELECT v.*,s.component_uid,s.split AS assigned_split
            FROM videos v LEFT JOIN split_assignments s USING(source_group) ORDER BY v.video_uid""")]
        groups, hashes, components = {}, {}, {}
        for v in inventory:
            if not v["component_uid"] or v["assigned_split"] != v["split"]:
                raise ValueError("Missing component assignment or assignment differs from video split")
            if v["split"] not in {"train", "validation", "test", "holdout"}:
                raise ValueError("Unknown v3 split")
            for mapping, key in ((groups, v["source_group"]), (hashes, v["video_sha256"]),
                                 (components, v["component_uid"])):
                mapping.setdefault(key, set()).add(v["split"])
        if any(len(s) != 1 for s in [*groups.values(), *hashes.values(), *components.values()]):
            raise ValueError("Recording component, source group or byte-identical video crosses splits")
        videos = {v["video_uid"]: v for v in inventory if v["source_id"] in sources}
        query = f"""SELECT f.* FROM frames f JOIN videos v USING(video_uid)
            WHERE v.source_id IN ({placeholders}) AND v.split IN ('train','validation')
            AND f.detector_eligible=1 ORDER BY v.source_id,v.native_video_id,f.frame_index"""
        selected, last_time, available, media_paths = [], {}, Counter(), {}
        for raw in db.execute(query, sources):
            f = dict(raw); v = videos[f["video_uid"]]
            source, split = v["source_id"], {"validation": "val", "train": "train"}[v["split"]]
            available[source, split] += 1
            if annotation_policy == "approved_only" and not f["detector_approved"]:
                continue
            if source == "chimpbehave" and (f["annotation_scope"] != "full_scene_reviewed" or not f["detector_approved"]):
                continue
            stamp = Fraction(f["pts_ticks"], v["timescale"])
            if abs(float(stamp) - f["timestamp_seconds"]) > 1e-8:
                raise ValueError("Master PTS/time mismatch")
            if source == "panaf500_chimp" and split == "train":
                previous = last_time.get(v["video_uid"])
                if previous is not None and stamp - previous < Fraction(str(panaf_train_gap_seconds)):
                    continue
                last_time[v["video_uid"]] = stamp
            sample = source + "__" + rf.digest(f["frame_uid"])[:24]
            if v["video_uid"] not in media_paths:
                media = _media_path(project, v["relative_path"], source, roots)
                if not media.is_file():
                    raise FileNotFoundError(media)
                media_paths[v["video_uid"]] = str(media)
            selected.append({"sample_id": sample, "frame_uid": f["frame_uid"],
                "source_id": source, "video_id": v["video_uid"], "native_video_id": v["native_video_id"],
                "video_path": media_paths[v["video_uid"]], "video_sha256": v["video_sha256"],
                "recording_group": v["source_group"], "component_uid": v["component_uid"],
                "centre_frame": f["frame_index"],
                "timestamp_seconds": f["timestamp_seconds"], "pts_ticks": f["pts_ticks"],
                "timescale": v["timescale"], "frame_count": v["frame_count"],
                "width": v["width"], "height": v["height"],
                "fps": v["fps_num"] / v["fps_den"], "split": split,
                "explicit_empty": f["explicit_empty"], "training_approved": f["detector_approved"],
                "annotation_scope": f["annotation_scope"], "gt_boxes": [], "gt_chimp_ids": [],
                "instance_uids": [], "image_path": str(run_dir / "data/images" / (sample + ".jpg"))})
        lookup = {r["frame_uid"]: r for r in selected}
        query = f"""SELECT i.* FROM instances i JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
            WHERE v.source_id IN ({placeholders}) AND v.split IN ('train','validation')
            AND f.detector_eligible=1 AND i.deleted=0 ORDER BY i.instance_uid"""
        for a in db.execute(query, sources):
            row = lookup.get(a["frame_uid"])
            if row is None:
                continue
            box = json.loads(a["bbox_xyxy_json"])
            if not a["bbox_valid"] or box is None or len(box) != 4 or not all(math.isfinite(x) for x in box):
                raise ValueError("Eligible frame contains an invalid animal; never silently drop its box")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError("Canonical box lies outside original image")
            row["gt_boxes"].append(box)
            row["gt_chimp_ids"].append(a["track_uid"] or a["instance_uid"])
            row["instance_uids"].append(a["instance_uid"])
    finally:
        db.close()
    if not selected:
        raise ValueError("No detector frames admitted under this annotation policy")
    for row in selected:
        row["num_chimps"] = len(row["gt_boxes"])
        if bool(row["explicit_empty"]) != (not row["gt_boxes"]):
            raise ValueError("Explicit-empty flag contradicts active boxes")
        if len(set(row["gt_chimp_ids"])) != row["num_chimps"]:
            raise ValueError("Appearance track repeats in a frame")
    rows = pd.DataFrame(selected).sort_values(["split", "source_id", "video_id", "centre_frame"]).reset_index(drop=True)
    if rows.sample_id.duplicated().any():
        raise ValueError("Frame sample ID collision")
    for source in sources:
        if set(rows.loc[rows.source_id.eq(source), "split"]) != {"train", "val"}:
            raise ValueError(f"{source} needs admitted train and validation frames")
    signature_rows = rows.drop(columns=["image_path", "video_path"]).to_dict("records")
    identity.update(sources=list(sources), annotation_policy=annotation_policy,
                    recording_unit="split_assignments.component_uid",
                    panaf_train_gap_seconds=panaf_train_gap_seconds, selected_frames_sha256=rf.digest(signature_rows),
                    validation="all eligible native validation frames; no temporal thinning",
                    available_counts={f"{s}/{p}": n for (s,p),n in sorted(available.items())})
    identity["dataset_signature"] = rf.digest(identity)
    return rows, identity


def save_manifest(rows, path):
    saved = rows.copy()
    for name in ARRAY_COLUMNS:
        saved[name] = saved[name].map(json.dumps)
    rf.atomic_write(path, lambda p: saved.to_csv(p, index=False, lineterminator="\n"))


def load_manifest(path):
    rows = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    for name in ARRAY_COLUMNS:
        rows[name] = rows[name].map(json.loads)
    return rows


def load_frozen_dataset(project_root, reference_dir):
    """Reuse the exact existing pool/split and image paths for a new training recipe."""
    root, reference = Path(project_root).resolve(), Path(reference_dir).resolve()
    config = json.loads((reference / "run_config.json").read_text())
    build = resolve_build(root, run_dir=reference)
    identity = config["dataset_identity"]
    if any(identity.get(k) != v for k, v in build_identity(build).items()):
        raise ValueError("Frozen dataset differs from its pinned v3 release")
    manifest = reference / "frame_manifest.csv"
    integrity = json.loads((reference / "manifest_integrity.json").read_text())
    if rf.file_hash(manifest) != integrity["frames"] or integrity["dataset"] != config["dataset"]:
        raise ValueError("Frozen reference manifest integrity mismatch")
    rows = load_manifest(manifest)
    if (set(rows.split) != {"train", "val"} or rows.sample_id.duplicated().any()
            or any(rows.groupby("component_uid").split.nunique() != 1)):
        raise ValueError("Frozen selection contains unsafe splits or duplicate samples")
    if rf.digest(rows.drop(columns=["image_path", "video_path"]).to_dict("records")) != identity["selected_frames_sha256"]:
        raise ValueError("Frozen dataset frame/box identity mismatch")
    return build, rows, identity, config


def reuse_frozen_export(rows, run_dir, signature, reference_dir):
    """Write new COCO indices referencing verified existing JPEGs read-only."""
    reference = Path(reference_dir).resolve()
    source = json.loads((reference / "run_config.json").read_text())
    if source["dataset"] != signature:
        raise ValueError("Cannot reuse JPEGs for a different frozen dataset")
    frozen = load_manifest(reference / "frame_manifest.csv")
    if rf.digest(rows.to_dict("records")) != rf.digest(frozen.to_dict("records")):
        raise ValueError("Reused export must retain the full ordered frozen pool and image paths")
    target_data = Path(run_dir).resolve() / "data"
    if target_data == reference / "data":
        raise ValueError("Use a new experiment for the reused export")
    # Checks pixels/boxes/split aliases before publishing any new indices.
    rf.validate_export(rows, reference / "data", signature)
    rf.guard_config(target_data / "export_identity.json", {"dataset": signature, "jpeg_quality": 95, "format": 1})
    rf.atomic_json(json.loads((reference / "data/image_index.json").read_text()), target_data / "image_index.json")
    for folder, split in (("train", "train"), ("valid", "val"), ("test", "val")):
        target = target_data / "coco" / folder
        records = rows.loc[rows.split.eq(split)].to_dict("records")
        for r in records:
            r["file_name"] = Path(os.path.relpath(r["image_path"], target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records), target / "_annotations.coco.json")
    rf.atomic_json({"test_is_validation_alias": True, "held_out_test_exported": False,
        "shared_images_read_only": True, "image_store": str(reference / "data/images"),
        "source_export_identity_sha256": rf.file_hash(reference / "data/export_identity.json")},
        target_data / "split_policy.json")
    return rows


def frame_counts(rows):
    return rows.groupby(["source_id", "split"], sort=True).agg(
        videos=("video_id", "nunique"), recordings=("component_uid", "nunique"),
        source_groups=("recording_group", "nunique"),
        frames=("sample_id", "size"), boxes=("num_chimps", "sum"),
        empty_frames=("explicit_empty", "sum"), manually_approved=("training_approved", "sum")).reset_index()


def historical_reference_policy(rows, reference_dir):
    """Describe prior exposure without treating the old model as a matched control."""
    reference = Path(reference_dir).resolve()
    manifest = reference / "frame_manifest.csv"
    policy = {"role": "historical_reference", "matched_v3_control": False,
        "checkpoint_path": str(reference / "models/rfdetr_small/checkpoint_best_total.pth"),
        "training_use": "evaluation_only; new training starts from released RF-DETR initialization",
        "reference_manifest_sha256": rf.file_hash(manifest) if manifest.is_file() else None,
        "exposure_audit_status": "available" if manifest.is_file() else "reference_manifest_unavailable",
        "interpretation": "Historical comparison only. Prior training/selection exposure and different protocols prevent a clean matched-control claim.",
        "validation_exposure": []}
    frames = {s: set() for s in ("train", "val")}
    components = {s: set() for s in ("train", "val")}
    if manifest.is_file():
        old = pd.read_csv(manifest, keep_default_na=False,
            usecols=lambda c: c in {"video_id", "centre_frame", "split", "recording_group", "component_uid", "source_id"})
        if not {"video_id", "centre_frame", "split"} <= set(old):
            raise ValueError("Historical reference manifest lacks video/frame/split identity")
        for r in old.to_dict("records"):
            split = "val" if r["split"] == "validation" else r["split"]
            if split not in frames:
                continue
            source = r.get("source_id") or "chimpact"
            uid = str(r["video_id"])
            uid = uid if "/" in uid else source + "/" + uid
            component = str(r.get("component_uid") or r.get("recording_group") or uid)
            component = component if "/" in component else source + "/" + component
            frames[split].add((uid, int(r["centre_frame"])))
            components[split].add(component)
    for source, pool in rows.loc[rows.split.eq("val")].groupby("source_id", sort=True):
        current = {(r.video_id, int(r.centre_frame)) for r in pool.itertuples()}
        units = set(pool.component_uid)
        available = manifest.is_file()
        policy["validation_exposure"].append({"source_id": source, "validation_frames": len(pool),
            "reference_train_seen_frames": len(current & frames["train"]) if available else None,
            "reference_prior_val_seen_frames": len(current & frames["val"]) if available else None,
            "reference_train_seen_components": len(units & components["train"]) if available else None,
            "reference_prior_val_seen_components": len(units & components["val"]) if available else None})
    return policy


def decode_frame(row):
    """Exact-PTS seek for inspection, normalized to first decoded presentation frame."""
    import av
    row = row._asdict() if hasattr(row, "_asdict") else row
    target = Fraction(int(row["pts_ticks"]), int(row["timescale"]))
    with av.open(str(row["video_path"]), mode="r") as container:
        stream = container.streams.video[0]
        first = next(container.decode(video=0))
        origin = first.pts * first.time_base
        if target == 0:
            result = first
        else:
            container.seek(int((origin + target) / stream.time_base), stream=stream, backward=True)
            result = None
            for frame in container.decode(video=0):
                actual = frame.pts * frame.time_base - origin
                if actual == target:
                    result = frame; break
                if actual > target:
                    break
            if result is None:
                raise ValueError(f"Exact PTS unavailable: {row['sample_id']}")
        if (result.width, result.height) != (int(row["width"]), int(row["height"])):
            raise ValueError("Decoded dimensions differ from master")
        return result.to_image().convert("RGB")


def preflight(rows, destination):
    """One GT-only contact sheet per source, including empty/crowded examples."""
    import matplotlib.pyplot as plt
    destination = Path(destination)
    paths = []
    for source, pool in rows.groupby("source_id", sort=True):
        choices = [pool.head(1), pool.loc[pool.num_chimps.eq(0)].head(1), pool.nlargest(1, "num_chimps")]
        chosen = pd.concat(choices + [pool.query("split == 'val'").head(1)]).drop_duplicates("sample_id")
        fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 3.7), squeeze=False)
        for ax, row in zip(axes.ravel(), chosen.itertuples()):
            ax.imshow(decode_frame(row)); ax.axis("off")
            rf._boxes(ax, row.gt_boxes, color="lime")
            ax.set_title(f"{source} | {row.native_video_id}\nf{row.centre_frame}; {row.num_chimps} boxes; {row.split}", fontsize=8)
        path = destination / (source + "_native_gt.png")
        rf._save_figure(fig, path); paths.append(path)
    return paths


def export_data(rows, run_dir, signature):
    """Decode once per video, verify exact timing/source hashes, resume JPEG export."""
    import av
    run_dir = Path(run_dir).resolve(); data = run_dir / "data"
    rf.guard_config(data / "export_identity.json", {"dataset": signature, "jpeg_quality": 95, "format": 1})
    index_path = data / "image_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    if not set(index) <= set(rows.sample_id):
        raise ValueError("Foreign samples in export ledger")
    for video, group in tqdm(rows.groupby("video_id", sort=True), desc="Verify/decode source videos"):
        first_row = group.iloc[0]
        before = Path(first_row.video_path).stat()
        if rf.file_hash(first_row.video_path) != first_row.video_sha256:
            raise ValueError(f"Source video differs from pinned master: {video}")
        needed = {}
        for row in group.itertuples():
            target = within(row.image_path, data)
            if target.is_file() and row.sample_id in index:
                if rf.file_hash(target) != index[row.sample_id]:
                    raise ValueError(f"Changed exported JPEG: {row.sample_id}")
            else:
                needed[int(row.centre_frame)] = row
        if needed:
            origin, found = None, set()
            with av.open(str(first_row.video_path), mode="r") as container:
                for frame_index, frame in enumerate(container.decode(video=0)):
                    if frame.pts is None:
                        raise ValueError("Decoder frame has no PTS")
                    stamp = frame.pts * frame.time_base
                    if origin is None:
                        origin = stamp
                    row = needed.get(frame_index)
                    if row is not None:
                        if stamp - origin != Fraction(int(row.pts_ticks), int(row.timescale)):
                            raise ValueError(f"Decoded frame/PTS mismatch: {row.sample_id}")
                        if (frame.width, frame.height) != (row.width, row.height):
                            raise ValueError("Decoded dimensions disagree")
                        rgb = frame.to_image().convert("RGB")
                        rf.atomic_write(row.image_path, lambda p: rgb.save(p, format="JPEG", quality=95))
                        index[row.sample_id] = rf.file_hash(row.image_path)
                        found.add(frame_index)
                    if len(found) == len(needed):
                        break
            if found != set(needed):
                raise ValueError(f"Requested source frames missing: {video}")
        after = Path(first_row.video_path).stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Source video changed during export")
        rf.atomic_json(index, index_path)
    for folder, split in (("train", "train"), ("valid", "val"), ("test", "val")):
        target = data / "coco" / folder
        records = rows.loc[rows.split.eq(split)].to_dict("records")
        for r in records:
            r["file_name"] = Path(os.path.relpath(r["image_path"], target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records), target / "_annotations.coco.json")
    rf.atomic_json({"test_is_validation_alias": True, "held_out_test_exported": False,
                    "reason": "RF-DETR requires the directory; run_test=False; no held-out test frames"},
                   data / "split_policy.json")
    rf.validate_export(rows, data, signature)
    return rows
