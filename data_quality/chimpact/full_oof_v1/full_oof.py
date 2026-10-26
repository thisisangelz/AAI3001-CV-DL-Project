"""Full official-training ChimpACT OOF pipeline. No Cleanlab/calibration.

Stages: prepare, smoke, extract, train, verify, all. Re-run the same command to
resume committed feature shards. Immutable outputs are verified, never replaced;
only this run's extraction_progress.json is atomically updated.
"""
from __future__ import annotations
import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
PILOT = PROJECT / "data_quality/chimpact/pre_cleanlab_oof_pilot"
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(PROJECT))
import build_oof_pilot as pilot  # READ-ONLY: reuse pure tested label/head functions only.
import cv2
import numpy as np
from sklearn.model_selection import GroupKFold
import sklearn
import torch
from torch import nn
from notebooks.video_pipeline.video import (
    sample_centered_frame_indices, crop_rgb_frames, preprocess_frames_for_privi,
    read_video_centered,
)

CHECKPOINT = PROJECT / "notebooks/work/shared_privi/privi_original_with_epoch.pth"
HEAD_CONFIG = dict(pilot.CONFIG)
HEAD_CONFIG.pop("folds")
PREPROCESS = dict(num_frames=16, temporal_window_frames=64, image_size=224,
                  context_scale=1.4, rgb=True, resize="OpenCV INTER_AREA direct resize",
                  normalization="ImageNet mean=[.485,.456,.406], std=[.229,.224,.225]",
                  feature_layer=23, pooling="mean over tokens", embedding_dim=1024,
                  encoder="target_encoder", training_mode="frozen",
                  wrapper_cfg_frames_per_clip=8,
                  precision="historical wrapper dtype default float32; outer FP16 context preserved",
                  decode="same OpenCV indexed RGB frames; bounded per-thread frame LRU")
THREAD_LOCAL = threading.local()


def path(name):
    rel = Path(name)
    pilot.require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe output path")
    target = (ROOT / rel).resolve()
    pilot.require(target.is_relative_to(ROOT) and target != ROOT, "Write outside full_oof_v1")
    return target


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def commit(name, writer, verify_existing=None):
    """Crash-safe commit. Never replace an existing immutable result."""
    target = path(name)
    if target.exists():
        pilot.require(verify_existing is not None, f"Refusing overwrite: {target}")
        verify_existing(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    # Single-writer stage. Windows rename refuses to overwrite an existing file.
    pilot.require(not target.exists(), "Concurrent output writer detected")
    temporary.rename(target)
    return target


def bytes_file(name, value):
    return commit(name, lambda stream: stream.write(value),
                  lambda existing: pilot.require(existing.read_bytes() == value, f"Existing content differs: {name}"))


def json_file(name, value):
    data = (json.dumps(jsonable(value), indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()
    return bytes_file(name, data)


def text_file(name, text):
    return bytes_file(name, text.encode("utf-8"))


def csv_file(name, rows):
    pilot.require(bool(rows), f"Empty CSV: {name}")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return bytes_file(name, stream.getvalue().encode("utf-8"))


def pt_file(name, value, verify_existing=None):
    return commit(name, lambda stream: torch.save(value, stream), verify_existing)


def npy_file(name, value):
    return commit(name, lambda stream: np.save(stream, value, allow_pickle=False),
                  lambda existing: pilot.require(np.array_equal(np.load(existing, allow_pickle=False), value),
                                                 f"Existing NumPy array differs: {name}"))


def read_json(name):
    return json.loads(path(name).read_text(encoding="utf-8"))


def update_progress(value):
    # Explicit whitelist: no other existing file is ever replaced.
    target = path("features/extraction_progress.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name("progress." + uuid.uuid4().hex + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(jsonable(value), stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


def support_status(positives, negatives, sessions):
    if positives == 0:
        return "NO_POSITIVE_TRAINING_SUPPORT"
    if negatives == 0:
        return "NO_NEGATIVE_TRAINING_SUPPORT"
    if sessions == 1:
        return "ONE_POSITIVE_SESSION"
    if sessions == 2:
        return "TWO_POSITIVE_SESSIONS"
    return "SUPPORTED"


def population():
    official = pilot.official_videos()
    reference = pilot.read_csv(pilot.ARTIFACTS / "full_per_chimp_manifest.csv")
    reference = [row for row in reference if row["split"] == "train"]
    by_id = {row["sample_id"]: row for row in reference}
    pilot.require(len(by_id) == len(reference), "Duplicate official-training manifest IDs")
    geometry = {}
    for video in sorted(official["train"]):
        source = pilot.RAW / (video + ".json")
        source_video = PROJECT / "data/ChimpACT_release_v1/videos_full" / (video + ".mp4")
        pilot.require(source_video.is_file(), f"Missing training video: {source_video}")
        for (frame, chimp), matches in pilot.raw_index(source).items():
            _, annotation, image, _ = pilot.unique_raw_match({(frame, chimp): matches}, frame, chimp, video)
            sid = f"{video}__f{frame:06d}__chimp{chimp}"
            pilot.require(sid not in geometry, f"Duplicate raw sample: {sid}")
            pilot.require(sid in by_id, f"Raw training sample missing from full manifest: {sid}")
            box = pilot.raw_box(annotation, image)
            old = by_id[sid]
            pilot.require(old["video_id"] == video and int(old["centre_frame"]) == frame and old["chimp_id"] == chimp,
                          f"Non-label identity mismatch: {sid}")
            pilot.require(np.allclose(box, json.loads(old["bbox_xyxy"]), atol=1e-6, rtol=0), f"Geometry mismatch: {sid}")
            pilot.require((PROJECT / old["video_path"]).resolve() == source_video.resolve(), "Video-path mismatch")
            geometry[sid] = dict(sample_id=sid, video=video, frame_index=frame, chimp_id=chimp,
                                 source_video_path=str(source_video.resolve()), bbox_xyxy=box)
    pilot.require(set(geometry) == set(by_id), "Raw/current official-training population differs")
    # Preserve established full-manifest order without trusting its action fields.
    return [geometry[row["sample_id"]] for row in reference]


def read_old_features():
    cache_path = pilot.ARTIFACTS / "train_privi_features_fast.pt"
    feature, ids = pilot.extract_features_and_ids(torch.load(cache_path, weights_only=True, map_location="cpu"))
    return feature, ids, cache_path


def assess_folds(rows, targets):
    groups = np.asarray([row["session_id"] for row in rows])
    all_support, designs = [], []
    for count in (3, 4, 5):
        folds = list(GroupKFold(count).split(np.zeros(len(rows)), groups=groups))
        pilot.validate_folds(groups, folds)
        missing_pairs = weak_pairs = unseen_positive_labels = unsupported_combinations = 0
        for fold, (train, held) in enumerate(folds):
            for column, name in enumerate(pilot.CLASSES):
                train_pos = int(targets[train, column].sum())
                held_pos = int(targets[held, column].sum())
                train_sessions = len(set(groups[train][targets[train, column] == 1]))
                held_sessions = len(set(groups[held][targets[held, column] == 1]))
                status = support_status(train_pos, len(train)-train_pos, train_sessions)
                if status.startswith("NO_"):
                    missing_pairs += len(held)
                    unseen_positive_labels += held_pos
                    unsupported_combinations += 1
                elif status != "SUPPORTED":
                    weak_pairs += len(held)
                all_support.append(dict(n_folds=count, fold=fold, model_class_index=column, action=name,
                     train_samples=len(train), held_out_samples=len(held), train_sessions=len(set(groups[train])),
                     held_out_sessions=len(set(groups[held])), training_positives=train_pos,
                     training_negatives=len(train)-train_pos, held_out_positives=held_pos,
                     held_out_negatives=len(held)-held_pos, positive_training_sessions=train_sessions,
                     positive_held_out_sessions=held_sessions, support_status=status))
        designs.append(dict(n_folds=count, unlearnable_held_out_positive_labels=unseen_positive_labels,
                            unsupported_sample_class_pairs=missing_pairs, weak_sample_class_pairs=weak_pairs,
                            unsupported_class_fold_combinations=unsupported_combinations))
    # Predeclared support-only lexicographic rule; no probabilities/performance exist yet.
    selected = min(designs, key=lambda d: (d["unlearnable_held_out_positive_labels"],
                   d["unsupported_sample_class_pairs"], d["weak_sample_class_pairs"], d["n_folds"]))["n_folds"]
    folds = list(GroupKFold(selected).split(np.zeros(len(rows)), groups=groups))
    csv_file("candidate_fold_class_support.csv", all_support)
    csv_file("candidate_fold_design_summary.csv", designs)
    selected_support = [row for row in all_support if row["n_folds"] == selected]
    csv_file("fold_class_support.csv", selected_support)
    json_file("fold_design_v1.json", dict(selected_folds=selected, candidate_designs=designs,
              selection_rule="min lexicographically: unlearnable held-out positive labels; unsupported sample/class pairs; weak 1-2-positive-session sample/class pairs; fold count"))
    lines = ["# Full OOF fold design (chosen before head fitting)", "",
             "Only official-training labels/group support were used; no held-out model performance.", "",
             "| Folds | Held-out positives with no train support | Unsupported sample/class pairs | Weak sample/class pairs | Unsupported fold/class combinations |",
             "|---|---:|---:|---:|---:|"]
    for d in designs:
        lines.append(f"| {d['n_folds']} | {d['unlearnable_held_out_positive_labels']} | {d['unsupported_sample_class_pairs']} | {d['weak_sample_class_pairs']} | {d['unsupported_class_fold_combinations']} |")
    lines += ["", f"Selected: **{selected} folds**. Minimize the support deficits in table-column order, then prefer fewer heads on a tie.",
              "Counts are weighted by held-out samples to compare designs with different fold counts fairly.",
              "No session/example duplication, label synthesis, individual session-boundary moves or class dropping.",
              "`fold_class_support.csv` records all 23 classes, including zero-positive and 1/2-positive-session statuses.",
              "The conservative automatic-conclusion mask is true only for SUPPORTED (at least 3 positive training sessions and some negatives).",
              "All 23 probability columns are retained. A separate has-training-examples mask distinguishes merely nonzero support."]
    text_file("OOF_FOLD_DESIGN_REPORT.md", "\n".join(lines)+"\n")
    held_folds = np.full(len(rows), -1, dtype=int)
    assignment = []
    mask = np.zeros((len(rows), 23), dtype=bool)
    has_examples = np.zeros_like(mask)
    for fold, (train, held) in enumerate(folds):
        held_folds[held] = fold
        for info in selected_support:
            if info["fold"] == fold:
                mask[held, info["model_class_index"]] = info["support_status"] == "SUPPORTED"
                has_examples[held, info["model_class_index"]] = not info["support_status"].startswith("NO_")
        for role, indices in (("train", train), ("held_out", held)):
            assignment.extend(dict(sample_id=rows[i]["sample_id"], video=rows[i]["video"],
                              session_id=str(groups[i]), fold=fold, role=role) for i in indices)
    csv_file("oof_fold_assignment.csv", assignment)
    npy_file("oof_class_supported_mask.npy", mask)
    npy_file("oof_class_has_training_examples_mask.npy", has_examples)
    return groups, folds, held_folds, selected_support


def prepare():
    print("Verifying full official-training population/targets before extraction...", flush=True)
    geometry = population()
    names = pilot.class_order(pilot.ACTION_LIST)
    pilot_class = (PILOT / "class_order_v1.json").read_bytes()
    pilot.require(json.loads(pilot_class)["class_names"] == names, "Class order differs from pilot")
    rows, targets = pilot.reconstruct_targets(geometry, names)
    ids = [row["sample_id"] for row in rows]
    pilot.verify_alignment(ids, ids)
    verification = pilot.verify_targets_against_raw(rows, targets)
    regressions = pilot.regression_checks(names)
    old_x, old_ids, cache_path = read_old_features()
    pilot.require(set(old_ids).issubset(ids), "Cached training sample outside official population")
    # Compare validated pilot targets to the independently reconstructed full targets.
    pilot_targets = torch.load(PILOT / "corrected_targets_v1.pt", weights_only=True)
    pilot.verify_alignment(old_ids, pilot_targets["sample_ids"])
    location = {sid: i for i, sid in enumerate(ids)}
    pilot.require(np.array_equal(targets[[location[sid] for sid in old_ids]], pilot_targets["targets"].numpy()),
                  "Full targets disagree with validated pilot targets")
    old_lookup = {sid: i for i, sid in enumerate(old_ids)}
    coverage = [dict(sample_id=sid, feature_status="REUSED_EXISTING" if sid in old_lookup else "NEEDS_EXTRACTION",
                    source_cache=str(cache_path.resolve()) if sid in old_lookup else "",
                    source_row=old_lookup.get(sid, "")) for sid in ids]
    protected = [p for p in PILOT.rglob("*") if p.is_file()]
    protected += [p for p in pilot.ARTIFACTS.rglob("*") if p.is_file()]
    protected += [pilot.RAW / (video + ".json") for video in sorted({row["video"] for row in rows})]
    protected += list(pilot.SPLITS.glob("*_action.ava.csv"))
    protected += [pilot.ACTION_LIST, PROJECT / "PRE_CLEANLAB_FEASIBILITY_REPORT.md", CHECKPOINT]
    protected += [PROJECT / "notebooks/video_pipeline/video.py", PROJECT / "notebooks/privi_per_chimp_classifer.ipynb"]
    snapshot_path = path("protected_sources_v1.json")
    if snapshot_path.exists():
        snapshot = read_json("protected_sources_v1.json")
        pilot.verify_sources(snapshot)
        pilot.require(set(snapshot) == {str(p.resolve()) for p in protected}, "Protected source set changed")
    else:
        snapshot = pilot.snapshot_sources(protected)
        json_file("protected_sources_v1.json", snapshot)
    video_stats = {row["source_video_path"]: dict(bytes=Path(row["source_video_path"]).stat().st_size,
                   mtime_ns=Path(row["source_video_path"]).stat().st_mtime_ns) for row in rows}
    json_file("source_video_stats_v1.json", video_stats)
    bytes_file("class_order_v1.json", pilot_class)
    csv_file("official_training_population.csv", [{key: row[key] for key in
             ("sample_id", "video", "session_id", "frame_id", "frame_index", "chimp_id", "source_annotation")} for row in rows])
    csv_file("corrected_targets_full_v1.csv", rows)
    pt_file("corrected_targets_full_v1.pt", dict(sample_ids=ids, targets=torch.from_numpy(targets),
             class_names=names, target_version=pilot.TARGET_VERSION),
             lambda existing: verify_target_file(existing, ids, targets, names))
    csv_file("feature_coverage_before_extraction.csv", coverage)
    csv_file("session_grouping_full_v1.csv", [dict(sample_id=r["sample_id"], video=r["video"], session_id=r["session_id"]) for r in rows])
    session_rows = []
    for group in sorted({row["session_id"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["session_id"] == group]
        item = dict(session_id=group, videos=len({rows[i]["video"] for i in indices}), samples=len(indices))
        item.update({"positive_"+name.replace(" ", "_"): int(targets[indices, j].sum()) for j, name in enumerate(names)})
        session_rows.append(item)
    csv_file("session_support_full_v1.csv", session_rows)
    verify_target_file(path("corrected_targets_full_v1.pt"), ids, targets, names)
    pilot.verify_targets_against_raw(pilot.read_csv(path("corrected_targets_full_v1.csv")), targets)
    json_file("target_verification_full_v1.json", dict(verification, regressions=regressions))
    text_file("TARGET_VERIFICATION_FULL_REPORT.md", "# Full target verification\n\nPASS before any extraction.\n\n"
              + "\n".join(f"- {key}: {value}" for key, value in verification.items())
              + f"\n\nVideos: {len({r['video'] for r in rows})}; sessions: {len(session_rows)}.\n"
              + "Population independently enumerated from raw JSON for AVA official-training video IDs and exactly matches full-manifest non-label geometry/IDs.\n"
              + "Pilot's tested reconstruction/regression logic reused unchanged; all cached pilot target rows match. Raw r maps to model r.\n"
              + "Known [0], [1], [0,19], [4], [22], invalid-ID and historical frame-280 regressions pass. Class-order file byte-identical to pilot.\n")
    extraction_cfg = dict(PREPROCESS, checkpoint_path=str(CHECKPOINT.resolve()),
                         checkpoint_sha256=snapshot[str(CHECKPOINT.resolve())]["sha256"],
                         sample_manifest_sha256=pilot.sha256(path("official_training_population.csv")),
                         preprocessing_source_sha256=pilot.sha256(PROJECT / "notebooks/video_pipeline/video.py"))
    vendor = PROJECT / "notebooks/privi-main/privi"
    extraction_cfg["vendor_source_hashes"] = {str(p.relative_to(vendor)): pilot.sha256(p) for p in
        [vendor / "backbones/vjepa.py", vendor / "jepa/src/utils/model_loader.py",
         vendor / "jepa/src/models/vision_transformer.py", vendor / "jepa/src/models/utils/modules.py"]}
    json_file("features/extraction_config.json", extraction_cfg)
    groups, folds, held_folds, support = assess_folds(rows, targets)
    print(f"TARGET PASS: {len(rows)} samples, {len({r['video'] for r in rows})} videos, {len(set(groups))} sessions; "
          f"reusable={len(old_ids)}, missing={len(rows)-len(old_ids)}, selected folds={len(folds)}", flush=True)
    return rows, targets, old_x, old_lookup, groups, folds, held_folds, support, snapshot


def verify_target_file(existing, ids, targets, names):
    saved = torch.load(existing, weights_only=True, map_location="cpu")
    pilot.verify_alignment(ids, saved["sample_ids"])
    pilot.require(saved["class_names"] == names and torch.equal(saved["targets"], torch.from_numpy(targets)), "Saved target mismatch")


class FrameReader:
    """Bounded decoder optimization; sampling/crop/normalization remain unchanged."""
    def __init__(self):
        self.video = None
        self.capture = None
        self.cache = OrderedDict()

    def read(self, video, centre):
        if video != self.video:
            if self.capture is not None:
                self.capture.release()
            self.capture = cv2.VideoCapture(video)
            pilot.require(self.capture.isOpened(), f"Cannot open {video}")
            self.video, self.cache = video, OrderedDict()
        count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        pilot.require(count > 0, f"Unknown frame count: {video}")
        indices = sample_centered_frame_indices(count, centre, 16, 64)
        frames = []
        for index in indices:
            if index not in self.cache:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = self.capture.read()
                pilot.require(ok and bgr is not None, f"Cannot decode {video}, frame {index}")
                self.cache[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if len(self.cache) > 96:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(index)
            frames.append(self.cache[index])
        return np.stack(frames)


def prepare_clip(row):
    if not hasattr(THREAD_LOCAL, "reader"):
        THREAD_LOCAL.reader = FrameReader()
    frames = THREAD_LOCAL.reader.read(row["source_video_path"], int(row["frame_index"]))
    crop = crop_rgb_frames(frames, json.loads(row["bbox_xyxy"]), context_scale=1.4)
    result = preprocess_frames_for_privi(crop, image_size=224)
    pilot.require(result.shape == (3, 16, 224, 224) and torch.isfinite(result).all(), "Invalid clip tensor")
    return result


def load_backbone():
    pilot.require(torch.cuda.is_available(), "CUDA unavailable; do not silently start a large CPU extraction")
    sys.path.insert(0, str(PROJECT / "notebooks/privi-main"))
    from privi.backbones.vjepa import VJEPA
    torch.manual_seed(42)
    # Exactly notebook cell 22 cfg, including frames_per_clip/dtype defaults.
    capture = io.StringIO()
    with redirect_stdout(capture):
        model = VJEPA(dict(pretrained_path=str(CHECKPOINT), training_mode="frozen", out_layers=[23]), device="cuda")
    text_file("features/backbone_initialization.txt", capture.getvalue())
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    pilot.require(not any(p.requires_grad for p in model.parameters()), "Backbone not frozen")
    return model


def shard_paths():
    return sorted(path("features/shards").glob("shard_*.pt"))


def committed_features(rows, old_lookup):
    expected = {row["sample_id"] for row in rows} - set(old_lookup)
    committed = {}
    signature = pilot.sha256(path("features/extraction_config.json"))
    for shard_path in shard_paths():
        shard = torch.load(shard_path, weights_only=True, map_location="cpu")
        ids, features = shard["sample_ids"], shard["features"]
        pilot.require(shard["extraction_config_sha256"] == signature, "Shard extraction config mismatch")
        pilot.verify_alignment(ids, ids)
        pilot.require(features.shape == (len(ids), 1024) and torch.isfinite(features).all(), "Invalid committed shard")
        for index, sid in enumerate(ids):
            pilot.require(sid in expected and sid not in committed, f"Unexpected/duplicate extracted embedding: {sid}")
            committed[sid] = (str(shard_path.relative_to(ROOT)), index)
    return committed


def save_shard(ids, features):
    signature = pilot.sha256(path("features/extraction_config.json"))
    name = f"features/shards/shard_{uuid.uuid4().hex}.pt"
    pt_file(name, dict(sample_ids=ids, features=torch.cat(features).float(),
                      extraction_config_sha256=signature))


@torch.inference_mode()
def embedding_batch(model, clips):
    tensor = torch.stack(clips).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        tokens = model(tensor)[23]
        features = tokens.mean(dim=1)
    pilot.require(features.shape == (len(clips), 1024) and torch.isfinite(features).all(), "Nonfinite/wrong-shape embedding")
    return features.float().cpu(), str(tokens.dtype)


def tune_batch_size(rows, old_lookup):
    """Increase only after a smaller measured batch leaves substantial headroom."""
    if path("features/selected_batch_size.json").exists():
        return
    pilot.require(path("features/smoke_test.json").exists(), "Run conservative smoke first")
    model = load_backbone()
    measurements = [read_json("features/smoke_test.json")]
    for candidate in (4, 8, 16, 32):
        free, total = torch.cuda.mem_get_info()
        if free < 2 * 1024**3 or measurements[-1]["peak_reserved_bytes"] > total * .65:
            break
        committed = committed_features(rows, old_lookup)
        selected = [r for r in rows if r["sample_id"] not in old_lookup and r["sample_id"] not in committed][:candidate*2]
        if len(selected) < candidate:
            break
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        outputs, ids = [], []
        start = time.perf_counter()
        try:
            for offset in range(0, len(selected), candidate):
                batch = selected[offset:offset+candidate]
                clips = [prepare_clip(row) for row in batch]
                feature, dtype = embedding_batch(model, clips)
                outputs.append(feature)
                ids.extend(r["sample_id"] for r in batch)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            del outputs
            gc.collect()
            torch.cuda.empty_cache()
            json_file(f"features/batch_{candidate}_oom.json", dict(batch_size=candidate, status="OOM", fallback_batch_size=measurements[-1]["batch_size"]))
            break
        elapsed = time.perf_counter()-start
        measurement = dict(status="PASS", batch_size=candidate, samples=len(ids), seconds=elapsed,
                           clips_per_second=len(ids)/elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(), token_dtype=dtype, oom_retries=0)
        save_shard(ids, outputs)
        json_file(f"features/smoke_batch_{candidate}.json", measurement)
        measurements.append(measurement)
        print("BATCH MEASUREMENT: "+json.dumps(measurement), flush=True)
    total = torch.cuda.get_device_properties(0).total_memory
    safe = [m for m in measurements if m["peak_reserved_bytes"] < total * .75]
    selected = max(safe, key=lambda m: m["clips_per_second"])
    json_file("features/selected_batch_size.json", dict(batch_size=selected["batch_size"],
              policy="fastest measured candidate with peak reserved below 75% device VRAM", measurements=measurements))
    print("Selected measured extraction batch: "+str(selected["batch_size"]), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def extract(rows, old_lookup, smoke_only=False):
    committed = committed_features(rows, old_lookup)
    missing = [row for row in rows if row["sample_id"] not in old_lookup and row["sample_id"] not in committed]
    if not missing:
        print("All missing embeddings already committed; no backbone execution needed.", flush=True)
        return
    model = load_backbone()
    batch_size = 2
    if path("features/smoke_test.json").exists():
        smoke = read_json("features/smoke_test.json")
        pilot.require(smoke["status"] == "PASS", "Previous smoke test failed")
        batch_size = smoke["batch_size"]
        if path("features/selected_batch_size.json").exists():
            batch_size = read_json("features/selected_batch_size.json")["batch_size"]
        if smoke_only:
            return
    else:
        # Validate decoder pixel equivalence against the unchanged baseline helper.
        reference = read_video_centered(missing[0]["source_video_path"], int(missing[0]["frame_index"]), 16, 64)
        reader = FrameReader()
        actual = reader.read(missing[0]["source_video_path"], int(missing[0]["frame_index"]))
        pilot.require(np.array_equal(reference, actual), "Optimized decoder differs from baseline pixels")
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        retries, processed, token_dtype = 0, 0, None
        ids, outputs = [], []
        while processed < min(8, len(missing)):
            count = min(batch_size, min(8, len(missing))-processed)
            clips = [prepare_clip(row) for row in missing[processed:processed+count]]
            try:
                feature, token_dtype = embedding_batch(model, clips)
            except torch.cuda.OutOfMemoryError:
                retries += 1
                gc.collect()
                torch.cuda.empty_cache()
                pilot.require(batch_size > 1, "Smoke OOM at batch 1; stopping without lower-resolution fallback")
                batch_size = max(1, batch_size//2)
                continue
            outputs.append(feature)
            ids.extend(row["sample_id"] for row in missing[processed:processed+count])
            processed += count
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        smoke = dict(status="PASS", batch_size=batch_size, samples=processed,
                     seconds=elapsed, clips_per_second=processed/elapsed,
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     free_total_bytes=list(torch.cuda.mem_get_info()), token_dtype=token_dtype,
                     feature_shape=[processed, 1024], nan_inf=0, oom_retries=retries,
                     optimized_decoder_pixel_equivalence=True,
                     precision_note="Historical wrapper disables outer AMP internally with dtype default float32; preserved for compatibility")
        save_shard(ids, outputs)
        json_file("features/smoke_test.json", smoke)
        print("SMOKE PASS: " + json.dumps(smoke), flush=True)
        if smoke_only:
            update_progress(dict(status="SMOKE_COMPLETE", committed_new_features=len(committed)+processed,
                                 total_new_features=len(rows)-len(old_lookup), batch_size=batch_size))
            return
        committed = committed_features(rows, old_lookup)
        missing = [row for row in missing if row["sample_id"] not in committed]
    total_new = len(rows)-len(old_lookup)
    started = time.perf_counter()
    done = len(committed)
    pending_ids, pending_outputs = [], []
    retry_count = 0
    torch.cuda.reset_peak_memory_stats()
    # Bound preparation to two batches: never enqueue a full dataset of tensors.
    with ThreadPoolExecutor(max_workers=2) as executor:
        position = 0
        while position < len(missing):
            count = min(batch_size, len(missing)-position)
            selected = missing[position:position+count]
            clips = list(executor.map(prepare_clip, selected))
            try:
                features, _ = embedding_batch(model, clips)
            except torch.cuda.OutOfMemoryError:
                retry_count += 1
                gc.collect()
                torch.cuda.empty_cache()
                pilot.require(batch_size > 1, "Extraction OOM at batch 1; committed shards are resumable")
                batch_size = max(1, batch_size//2)
                continue
            pending_ids.extend(row["sample_id"] for row in selected)
            pending_outputs.append(features)
            position += count
            if len(pending_ids) >= 64 or position == len(missing):
                save_shard(pending_ids, pending_outputs)
                done += len(pending_ids)
                pending_ids, pending_outputs = [], []
                elapsed = time.perf_counter()-started
                speed = position/elapsed
                progress = dict(status="EXTRACTING" if done < total_new else "COMPLETE", committed_new_features=done,
                                total_new_features=total_new, remaining=total_new-done, batch_size=batch_size,
                                current_run_clips_per_second=speed, current_run_seconds=elapsed,
                                estimated_remaining_seconds=(total_new-done)/speed,
                                oom_retries=retry_count, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved(), updated_utc=datetime.now(timezone.utc).isoformat())
                update_progress(progress)
                print(f"FEATURES {done}/{total_new}; {speed:.2f} clips/s; ETA {(total_new-done)/speed/60:.1f} min; batch={batch_size}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def combine_features(rows, old_x, old_lookup):
    committed = committed_features(rows, old_lookup)
    pilot.require(len(committed)+len(old_lookup) == len(rows), "Missing embeddings; training prohibited")
    ids = [row["sample_id"] for row in rows]
    locations = {sid: i for i, sid in enumerate(ids)}
    matrix = torch.empty((len(rows), 1024), dtype=torch.float32)
    for sid, index in old_lookup.items():
        matrix[locations[sid]] = old_x[index]
    for shard_path in shard_paths():
        shard = torch.load(shard_path, weights_only=True, map_location="cpu")
        for index, sid in enumerate(shard["sample_ids"]):
            matrix[locations[sid]] = shard["features"][index]
    pilot.require(torch.isfinite(matrix).all(), "Combined features not finite")
    index_rows = [dict(sample_id=sid, status="REUSED_EXISTING" if sid in old_lookup else "EXTRACTED_NEW",
                 source_path=str(pilot.ARTIFACTS / "train_privi_features_fast.pt") if sid in old_lookup else committed[sid][0],
                 source_row=old_lookup[sid] if sid in old_lookup else committed[sid][1]) for sid in ids]
    csv_file("features/feature_index.csv", index_rows)
    text_file("FULL_FEATURE_VERIFICATION_REPORT.md", "# Full feature verification\n\nPASS.\n\n"
              + f"Rows={len(rows)}; dimensions=1024; reused={len(old_lookup)}; newly extracted={len(committed)}.\n"
              + "Missing, duplicate, mismatched or nonfinite embeddings: 0. All feature IDs resolve to exactly one corrected official-training target.\n"
              + "Immutable shards carry the extraction-config fingerprint. Valid committed shards are reused after interruption.\n"
              + "Old cache is referenced unchanged, not rewritten. New extraction settings/hashes and measured GPU smoke statistics are in features/.\n")
    return matrix


def train(rows, targets, features, groups, folds, held_folds):
    ids = [row["sample_id"] for row in rows]
    probs = np.full((len(rows), 23), np.nan, dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    truth = torch.from_numpy(targets)
    histories = []
    for fold, (training, held) in enumerate(folds):
        folder = f"fold_artifacts/fold_{fold}"
        seed = HEAD_CONFIG["seed"]+fold
        base_config = dict(HEAD_CONFIG, seed=seed, fold=fold, folds=len(folds),
                          train_sessions=sorted(set(map(str, groups[training]))),
                          held_out_sessions=sorted(set(map(str, groups[held]))),
                          train_samples=len(training), held_out_samples=len(held),
                          class_order_sha256=pilot.sha256(path("class_order_v1.json")),
                          corrected_target_sha256=pilot.sha256(path("corrected_targets_full_v1.pt")),
                          fold_assignment_sha256=pilot.sha256(path("oof_fold_assignment.csv")),
                          fresh_initialization=True)
        weights = pilot.positive_weights(truth[training])
        base_config["positive_weights"] = weights.tolist()
        checkpoint_path = path(folder+"/head.pt")
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
            pilot.require(checkpoint["config"] == base_config, "Existing fold head config mismatch")
            model = pilot.LinearHead().to(device)
            model.load_state_dict(checkpoint["model_state"])
            history = pilot.read_csv(path(folder+"/training_history.csv"))
            print(f"Fold {fold}: verified existing full-run head; no retraining", flush=True)
        else:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = pilot.LinearHead().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
            generator = torch.Generator().manual_seed(seed)
            history = []
            print(f"Training fresh full-population fold {fold}: {len(training)} / {len(held)} samples", flush=True)
            for epoch in range(1, 21):
                model.train()
                order = training[torch.randperm(len(training), generator=generator).numpy()]
                loss_sum = 0.0
                for start in range(0, len(order), 256):
                    batch = order[start:start+256]
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(features[batch].to(device)), truth[batch].to(device))
                    pilot.require(torch.isfinite(loss), "Nonfinite head loss")
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item()*len(batch)
                history.append(dict(epoch=epoch, train_loss=loss_sum/len(training)))
                if epoch in (1, 5, 10, 15, 20):
                    print(f"Fold {fold} epoch {epoch}/20: loss={history[-1]['train_loss']:.6f}", flush=True)
            csv_file(folder+"/training_history.csv", history)
            json_file(folder+"/config.json", base_config)
            pt_file(folder+"/head.pt", dict(head="linear", embedding_dim=1024,
                    model_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                    class_names=list(pilot.CLASSES), config=base_config,
                    train_sample_ids=[ids[i] for i in training], held_out_sample_ids=[ids[i] for i in held]))
            checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        pilot.require(checkpoint["train_sample_ids"] == [ids[i] for i in training], "Fold train membership mismatch")
        pilot.require(checkpoint["held_out_sample_ids"] == [ids[i] for i in held], "Fold held-out membership mismatch")
        pilot.require(not set(checkpoint["config"]["train_sessions"]) & set(map(str, groups[held])), "Session leakage")
        probs[held] = pilot.predict(model, features, held, device)
        replay = pilot.LinearHead().to(device)
        replay.load_state_dict(checkpoint["model_state"])
        pilot.require(np.array_equal(probs[held], pilot.predict(replay, features, held, device)), "Saved head replay mismatch")
        histories.append(dict(fold=fold, train_samples=len(training), held_out_samples=len(held),
                              train_sessions=len(set(groups[training])), held_out_sessions=len(set(groups[held])),
                              epochs=20, final_loss=float(history[-1]["train_loss"])))
    pilot.validate_folds(groups, folds)
    pilot.validate_probabilities(probs, len(rows))
    npy_file("oof_pred_probs_full_v1.npy", probs)
    prediction_rows = []
    for i, row in enumerate(rows):
        output = dict(sample_id=ids[i], video=row["video"], session_id=row["session_id"], held_out_fold=int(held_folds[i]))
        output.update({"prob_"+name.replace(" ", "_"): float(probs[i, j]) for j, name in enumerate(pilot.CLASSES)})
        prediction_rows.append(output)
    csv_file("oof_predictions_full_v1.csv", prediction_rows)
    json_file("training_summary.json", histories)
    return probs, histories


def verify_and_report(rows, targets, old_lookup, groups, folds, held_folds, support, snapshot):
    ids = [row["sample_id"] for row in rows]
    probability = np.load(path("oof_pred_probs_full_v1.npy"), allow_pickle=False)
    pilot.validate_probabilities(probability, len(rows))
    predictions = pilot.read_csv(path("oof_predictions_full_v1.csv"))
    pilot.verify_alignment(ids, [row["sample_id"] for row in predictions])
    csv_probs = np.asarray([[float(row["prob_"+name.replace(" ", "_")]) for name in pilot.CLASSES]
                            for row in predictions], dtype=np.float32)
    pilot.require(np.array_equal(csv_probs, probability), "CSV/NPY probabilities differ")
    pilot.validate_folds(groups, folds)
    for i, row in enumerate(predictions):
        pilot.require(row["session_id"] == str(groups[i]) and int(row["held_out_fold"]) == held_folds[i], "Prediction grouping mismatch")
    for fold, (training, held) in enumerate(folds):
        checkpoint = torch.load(path(f"fold_artifacts/fold_{fold}/head.pt"), weights_only=True)
        pilot.require(checkpoint["train_sample_ids"] == [ids[i] for i in training] and
                      checkpoint["held_out_sample_ids"] == [ids[i] for i in held], "Saved model sample membership differs")
        pilot.require(not set(checkpoint["config"]["train_sessions"]) & set(map(str, groups[held])), "Saved head session leakage")
    pilot.verify_sources(snapshot)
    for video, before in read_json("source_video_stats_v1.json").items():
        stat = Path(video).stat()
        pilot.require(stat.st_size == before["bytes"] and stat.st_mtime_ns == before["mtime_ns"], "Source video changed")
    integrity = dict(status="PASS", official_training_rows=len(rows), target_rows=len(targets), feature_rows=len(rows),
                     oof_rows=len(predictions), shape=list(probability.shape), duplicate_predictions=0, missing_predictions=0,
                     session_leakage_violations=0, nan_inf=0, invalid_probabilities=0, class_order_verified=True,
                     source_files_unchanged=True, protected_hashes=len(snapshot))
    json_file("oof_integrity_full_v1.json", integrity)
    new = len(committed_features(rows, old_lookup))
    stats = read_json("target_verification_full_v1.json")
    smoke = read_json("features/smoke_test.json")
    progress = read_json("features/extraction_progress.json")
    training = read_json("training_summary.json")
    unsupported = sum(row["support_status"].startswith("NO_") for row in support)
    provenance = dict(git_branch=pilot.git("branch", "--show-current"), git_commit=pilot.git("rev-parse", "HEAD"),
         python=sys.version, pytorch=str(torch.__version__), cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
         class_order_sha256=pilot.sha256(path("class_order_v1.json")),
         corrected_target_sha256=pilot.sha256(path("corrected_targets_full_v1.pt")),
         sample_manifest_sha256=pilot.sha256(path("official_training_population.csv")),
         fold_assignment_sha256=pilot.sha256(path("oof_fold_assignment.csv")),
         feature_sha256={str(p.relative_to(ROOT)): pilot.sha256(p) for p in shard_paths()},
         reused_cache_path=str(pilot.ARTIFACTS / "train_privi_features_fast.pt"),
         reused_cache_sha256=snapshot[str((pilot.ARTIFACTS / "train_privi_features_fast.pt").resolve())]["sha256"],
         extraction=read_json("features/extraction_config.json"), smoke=smoke, extraction_progress=progress,
         head_config=HEAD_CONFIG, fold_design=read_json("fold_design_v1.json"), seeds=[42+i for i in range(len(folds))],
         script_hashes={str(p.relative_to(ROOT)): pilot.sha256(p) for p in ROOT.glob("*.py")},
         reused_pilot_script_sha256=pilot.sha256(PILOT / "build_oof_pilot.py"),
         source_snapshot_sha256=pilot.sha256(path("protected_sources_v1.json")), integrity=integrity,
         official_validation_test_used=False, old_or_pilot_heads_reused=False, privi_finetuned=False,
         cleanlab_run=False, calibrated=False)
    json_file("full_oof_provenance.json", provenance)
    lines = ["# Full official-training ChimpACT OOF preparation", "", "**READY FOR CLEANLAB**, subject to the class-support masks and limitations below. Cleanlab has NOT been installed or run.",
             "", "## Population and targets", "", f"{len(rows):,} official-training instances; {len({r['video'] for r in rows})} videos; {len(set(groups))} recording sessions; 23 native actions.",
             f"Corrected targets: {len(rows):,}; raw moving positives: {stats['raw_moving_positives']}; true empty samples: {stats['true_empty_behavior_samples']}.",
             "Invalid IDs, duplicate/missing/ambiguous matches and reconstruction failures: 0. Class order is byte-identical to pilot; raw r → column r.",
             "", "## Features and GPU", "", f"Reused embeddings: {len(old_lookup):,}; newly extracted: {new:,}; missing/invalid/duplicates: 0.",
             f"Smoke batch size {smoke['batch_size']}; peak allocated {smoke['peak_allocated_bytes']/2**30:.3f} GiB; peak reserved {smoke['peak_reserved_bytes']/2**30:.3f} GiB; {smoke['clips_per_second']:.3f} clips/s including preparation.",
             f"Full-run latest throughput {progress.get('current_run_clips_per_second',0):.3f} clips/s; OOM retries {progress.get('oom_retries',0)}. See resumable extraction progress and config for details.",
             "Actual historical wrapper output is float32 despite an outer FP16 context; the same wrapper defaults were retained, not silently changed. Image size/frame count/crop/pooling are unchanged.",
             "New features are immutable, config-fingerprinted shards. Resume validates all existing shards and skips their sample IDs. No valid old embeddings were recomputed.",
             "", "## Fold design and training", "", f"Selected {len(folds)} GroupKFold folds using only pre-fit support counts; see OOF_FOLD_DESIGN_REPORT.md for 3/4/5-fold comparison.",
             "Fresh 25,623-parameter LayerNorm→Linear heads; AdamW lr=3e-4, wd=1e-3, 20 fixed epochs, batch 256. Seeds 42+fold.",
             "Fold-only positive weights=min(50, negatives/positives); zero-positive classes use the pilot's neutral weight 1 (no positive examples are invented). No outer-fold selection/calibration.",
             "", "| Fold | Train samples/sessions | Held-out samples/sessions | Final loss |", "|---|---:|---:|---:|"]
    for item in training:
        lines.append(f"| {item['fold']} | {item['train_samples']}/{item['train_sessions']} | {item['held_out_samples']}/{item['held_out_sessions']} | {item['final_loss']:.6f} |")
    for fold in range(len(folds)):
        unavailable = [r["action"] for r in support if r["fold"] == fold and r["support_status"].startswith("NO_")]
        rare = [r["action"]+" ("+str(r["positive_training_sessions"])+")" for r in support if r["fold"] == fold and r["support_status"] in ("ONE_POSITIVE_SESSION", "TWO_POSITIVE_SESSIONS")]
        lines += [f"\nFold {fold} unsupported: {', '.join(unavailable) or 'none'}.", f"Rare positive-session classes: {', '.join(rare) or 'none'}."]
    lines += ["", f"Unsupported fold/class combinations: {unsupported}. All 23 columns retained. Conservative mask permits automatic interpretation only for SUPPORTED (≥3 positive sessions and some negatives).",
              "", "## Integrity", "", f"OOF shape: {len(rows):,} × 23. Official population = targets = finite features = OOF rows.",
              "Duplicate/missing predictions, session leakage, NaN/Inf and probabilities outside [0,1]: 0. Saved heads reproduce held-out outputs; producing-model membership and CSV/NPY alignment checked.",
              f"Original inputs and prior pilot unchanged: {len(snapshot)} protected SHA-256 checks plus referenced video size/mtime checks. No official val/test features were used.",
              "", "## Readiness and limitations", "",
              "READY FOR CLEANLAB means aligned, supervised-head session-held-out scores are available for a later explicitly authorized stage, not that every class is automatically assessable.",
              "Exclude unsupported/weak fold-class conclusions according to masks; no automatic relabeling is authorized. Rare classes cannot support strong label-quality conclusions.",
              "Weighted BCE sigmoid scores are not calibrated posterior guarantees. Upstream frozen PriVi pretraining does not establish encoder-level session exclusion.",
              "The historical cache has incomplete extraction provenance; its validated vectors were reused as authorized. New features include checkpoint/preprocessing hashes.",
              "No Cleanlab, calibration, threshold selection, sample deletion, label edits or cleaned-data training occurred."]
    text_file("FULL_OOF_REPORT.md", "\n".join(lines)+"\n")
    print("ChimpACT full OOF preparation complete.\n"+json.dumps(dict(integrity, reused_embeddings=len(old_lookup),
          new_embeddings=new, selected_folds=len(folds), unsupported_class_fold_combinations=unsupported,
          readiness="READY FOR CLEANLAB (respect support masks)", official_validation_test_used=False,
          old_heads_reused=False, privi_finetuned=False, cleanlab_run=False, source_files_modified=False,
          report=str(path("FULL_OOF_REPORT.md"))), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "tune", "extract", "train", "verify", "all"), default="all", nargs="?")
    args = parser.parse_args()
    pilot.require(ROOT == (PROJECT / "data_quality/chimpact/full_oof_v1").resolve(), "Unsafe pipeline root")
    rows, targets, old_x, old_lookup, groups, folds, held_folds, support, snapshot = prepare()
    if args.stage == "prepare":
        return
    if args.stage == "tune":
        tune_batch_size(rows, old_lookup)
        return
    if args.stage in ("smoke", "extract", "all"):
        extract(rows, old_lookup, smoke_only=args.stage == "smoke")
    if args.stage in ("smoke", "extract"):
        return
    if args.stage in ("train", "all"):
        features = combine_features(rows, old_x, old_lookup)
        train(rows, targets, features, groups, folds, held_folds)
    verify_and_report(rows, targets, old_lookup, groups, folds, held_folds, support, snapshot)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {type(exc).__name__}: {exc}. Committed shards preserved; no later stage allowed.", file=sys.stderr, flush=True)
        raise
