"""ChimpACT native-label, fixed-encoder, session-held-out head-only pilot.

Run with the project's trusted local venv. All writes are exclusive-create and
confined to this new pilot directory. No old heads, targets, feature extractors,
backbones, validation/test caches, or Cleanlab are imported or executed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold
import torch
from torch import nn

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[2]
ARTIFACTS = PROJECT / "notebooks/work/privi_per_chimp_classifier_artifacts"
RAW = PROJECT / "data/ChimpACT_release_v1/labels"
ACTION_LIST = PROJECT / "data/ChimpACT_release_v1/action_list.txt"
SPLITS = PROJECT / "data/old_stuff/ChimpACT_processed/annotations/action"
TARGET_VERSION = "chimpact_raw_to_model_identity_v1"
CLASSES = (
    "moving", "climbing", "resting", "sleeping", "solitary object playing",
    "eating", "manipulating object", "grooming", "being groomed", "aggressing",
    "embracing", "begging", "being begged from", "taking object", "losing object",
    "carrying", "being carried", "nursing", "being nursed", "playing", "touching",
    "erection", "displaying",
)
CONFIG = dict(seed=42, folds=3, epochs=20, batch_size=256,
              optimizer="AdamW", learning_rate=3e-4, weight_decay=1e-3,
              loss="BCEWithLogitsLoss", pos_weight_cap=50.0,
              zero_positive_weight=1.0, early_stopping=False,
              calibration=False, threshold_selection=False,
              head="LayerNorm(1024) -> Linear(1024,23)",
              session_rule="strip anchored _clip_<start>_<end> suffix",
              annotation_frame_stride=10, rare_positive_session_cutoff=2)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def destination(root, relative):
    """Reject traversal, existing files, and symlink escapes before any write."""
    root = Path(root).resolve()
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts,
            "Output must be a relative path without traversal")
    target = (root / rel).resolve()
    require(target.is_relative_to(root) and target != root,
            "Output escapes pilot directory")
    require(not target.exists(), f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(relative, value):
    with destination(OUTPUT, relative).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_text(relative, value):
    with destination(OUTPUT, relative).open("x", encoding="utf-8") as stream:
        stream.write(value)


def write_csv(relative, rows):
    require(bool(rows), f"No rows for {relative}")
    with destination(OUTPUT, relative).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_pt(relative, value):
    with destination(OUTPUT, relative).open("xb") as stream:
        torch.save(value, stream)


def write_npy(relative, value):
    with destination(OUTPUT, relative).open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def class_order(path):
    text = Path(path).read_text(encoding="utf-8")
    entries = {}
    for block in re.findall(r"item\s*\{(.*?)\}", text, re.S):
        id_match = re.search(r"\bid\s*:\s*(\d+)", block)
        name_match = re.search(r'\bname\s*:\s*"([^"]+)"', block)
        require(id_match is not None and name_match is not None, "Malformed action-list item")
        index = int(id_match.group(1))
        require(index not in entries, "Duplicate action-list ID")
        entries[index] = name_match.group(1).strip()
    require(set(entries) == set(range(1, 24)), "Expected action-list IDs 1..23")
    result = [entries[r + 1] for r in range(23)]
    require(tuple(result) == CLASSES, "Unexpected ChimpACT native class order")
    return result


def encode_raw(raw_ids):
    require(isinstance(raw_ids, list), "Raw behaviors must be a list; missing is not empty")
    result = np.zeros(23, dtype=np.float32)
    for raw_id in raw_ids:
        require(type(raw_id) is int and 0 <= raw_id < 23,
                f"Invalid raw behaviour ID {raw_id!r}; expected integer 0..22")
        result[raw_id] = 1.0
    return result


def session_id(video):
    match = re.fullmatch(r"(.+)_clip_\d+_\d+", video)
    require(match is not None, f"Cannot derive recording session: {video}")
    return match.group(1)


def sample_identity(sample_id):
    match = re.fullmatch(r"(.+)__f(\d+)__chimp(.+)", sample_id)
    require(match is not None, f"Malformed sample ID: {sample_id}")
    return match.group(1), int(match.group(2)), match.group(3)


def verify_alignment(feature_ids, target_ids):
    require(len(feature_ids) > 0, "Empty sample IDs")
    require(len(set(feature_ids)) == len(feature_ids), "Duplicate feature sample IDs")
    require(len(set(target_ids)) == len(target_ids), "Duplicate target sample IDs")
    require(list(feature_ids) == list(target_ids), "Feature/target sample IDs or order differ")


def official_videos():
    result = {}
    for split in ("train", "val", "test"):
        with (SPLITS / f"{split}_action.ava.csv").open(newline="", encoding="utf-8-sig") as stream:
            result[split] = {Path(row[0]).stem for row in csv.reader(stream) if row}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        require(not result[a] & result[b], f"Official video split overlap: {a}, {b}")
    return result


def raw_index(path):
    """Keep all matches: ambiguous raw instances must fail, never first-match/union."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    images = payload["images"]
    by_id = {image["id"]: image for image in images}
    require(len(by_id) == len(images), f"Duplicate raw image IDs: {path}")
    matches = defaultdict(list)
    for position, annotation in enumerate(payload["annotations"]):
        image = by_id[annotation["image_id"]]
        frame_id = int(Path(image["file_name"].replace("\\", "/")).stem)
        identity = str(annotation.get("bbox_id_ori", "")).strip()
        if not identity:
            identity = str(annotation["bbox_id"])
        matches[(frame_id * CONFIG["annotation_frame_stride"], identity)].append(
            (position, annotation, image, frame_id))
    return matches


def unique_raw_match(index, frame, chimp, context):
    matches = index.get((frame, chimp), [])
    require(len(matches) == 1,
            f"Missing raw annotation match: {context}" if not matches else
            f"Multiple ambiguous raw matches ({len(matches)}): {context}")
    return matches[0]


def raw_box(annotation, image):
    x, y, width, height = map(float, annotation["bbox"])
    require(width > 0 and height > 0, "Invalid raw bbox area")
    return [max(0.0, x), max(0.0, y), min(float(image["width"]), x + width),
            min(float(image["height"]), y + height)]


def extract_features_and_ids(cache):
    # Deliberately do not read targets, class_names or other old label metadata.
    features = cache["features"].detach().clone().float()
    ids = list(cache["sample_ids"])
    del cache
    require(features.ndim == 2 and features.shape == (len(ids), 1024), "Unexpected feature shape")
    require(torch.isfinite(features).all().item(), "Non-finite cached features")
    verify_alignment(ids, ids)
    return features, ids


def load_features_and_geometry():
    cache_path = ARTIFACTS / "train_privi_features_fast.pt"
    features, ids = extract_features_and_ids(
        torch.load(cache_path, map_location="cpu", weights_only=True))
    fast = read_csv(ARTIFACTS / "fast_subset_manifest.csv")
    fast_train = [row for row in fast if row["split"] == "train"]
    verify_alignment(ids, [row["sample_id"] for row in fast_train])
    full = read_csv(ARTIFACTS / "full_per_chimp_manifest.csv")
    require(len({row["sample_id"] for row in full}) == len(full), "Duplicate full-manifest sample IDs")
    full_by_id = {row["sample_id"]: row for row in full}
    splits = official_videos()
    geometry = []
    for row in fast_train:
        sid = row["sample_id"]
        video, frame, chimp = sample_identity(sid)
        require((video, frame, chimp) == (row["video_id"], int(row["centre_frame"]), row["chimp_id"]),
                f"Manifest/sample identity mismatch: {sid}")
        require(video in splits["train"] and video not in splits["val"] | splits["test"],
                f"Non-official-training sample: {sid}")
        reference = full_by_id[sid]
        for key in ("sample_id", "video_id", "video_path", "centre_frame", "chimp_id", "split"):
            require(row[key] == reference[key], f"Full/fast non-label mismatch: {sid}, {key}")
        box = np.asarray(json.loads(row["bbox_xyxy"]), dtype=float)
        require(box.shape == (4,) and np.isfinite(box).all(), f"Invalid manifest geometry: {sid}")
        require(np.allclose(box, json.loads(reference["bbox_xyxy"]), rtol=0, atol=1e-6),
                f"Full/fast bbox mismatch: {sid}")
        source_video = (PROJECT / row["video_path"]).resolve()
        expected_video = (PROJECT / "data/ChimpACT_release_v1/videos_full" / (video + ".mp4")).resolve()
        require(source_video == expected_video and source_video.is_file(), f"Missing/mismatched video: {sid}")
        geometry.append(dict(sample_id=sid, video=video, frame_index=frame,
                             chimp_id=chimp, source_video_path=str(source_video), bbox_xyxy=box.tolist()))
    return features, ids, geometry, cache_path


def reconstruct_targets(geometry, names):
    by_video = defaultdict(list)
    for index, row in enumerate(geometry):
        by_video[row["video"]].append((index, row))
    rows = [None] * len(geometry)
    targets = np.zeros((len(rows), 23), dtype=np.float32)
    for video, group in sorted(by_video.items()):
        source = RAW / (video + ".json")
        index = raw_index(source)
        for row_index, row in group:
            position, annotation, _, frame_id = unique_raw_match(
                index, row["frame_index"], row["chimp_id"], row["sample_id"])
            raw = annotation.get("behaviors")
            target = encode_raw(raw)
            model_indices = np.flatnonzero(target).tolist()
            targets[row_index] = target
            rows[row_index] = dict(
                sample_id=row["sample_id"], video=video, frame_id=frame_id,
                frame_index=row["frame_index"], chimp_id=row["chimp_id"],
                session_id=session_id(video), raw_behavior_ids=json.dumps(raw),
                corrected_model_indices=json.dumps(model_indices),
                corrected_action_names=json.dumps([names[r] for r in model_indices]),
                num_positive_labels=len(model_indices), target_version=TARGET_VERSION,
                source_annotation=str(source.resolve()), raw_annotation_position=position,
                raw_annotation_id=annotation.get("id"), source_video_path=row["source_video_path"],
                bbox_xyxy=json.dumps(row["bbox_xyxy"]))
    return rows, targets


def verify_targets_against_raw(rows, targets):
    """Second pass: re-read JSON; validate raw IDs, names, geometry and saved row fields."""
    require(targets.shape == (len(rows), 23), "Wrong target shape")
    for video in sorted({row["video"] for row in rows}):
        index = raw_index(RAW / (video + ".json"))
        for row_number, row in enumerate(rows):
            if row["video"] != video:
                continue
            position, annotation, image, frame_id = unique_raw_match(
                index, int(row["frame_index"]), row["chimp_id"], row["sample_id"])
            raw = annotation["behaviors"]
            # Independent construction rather than reading old manifest labels.
            require(isinstance(raw, list) and all(type(r) is int and 0 <= r <= 22 for r in raw),
                    f"Invalid raw IDs: {row['sample_id']}")
            expected = np.asarray([int(column in raw) for column in range(23)], dtype=np.float32)
            require(np.array_equal(targets[row_number], expected), "Reconstructed target differs from raw")
            require(json.loads(row["raw_behavior_ids"]) == raw, "Raw behaviour list not preserved")
            indices = sorted(set(raw))
            require(json.loads(row["corrected_model_indices"]) == indices, "Model-index mismatch")
            require(json.loads(row["corrected_action_names"]) == [CLASSES[r] for r in indices], "Name mismatch")
            require(int(row["num_positive_labels"]) == len(indices), "Positive count mismatch")
            require(int(row["frame_id"]) == frame_id and int(row["raw_annotation_position"]) == position,
                    "Raw frame/annotation position mismatch")
            require(np.allclose(json.loads(row["bbox_xyxy"]), raw_box(annotation, image), rtol=0, atol=1e-6),
                    f"Raw/manifest bbox mismatch: {row['sample_id']}")
    return dict(samples_checked=len(rows), target_rows_reconstructed=len(rows),
                raw_moving_positives=int(targets[:, 0].sum()),
                true_empty_behavior_samples=int((targets.sum(axis=1) == 0).sum()),
                invalid_behavior_ids=0, duplicate_sample_ids=len(rows)-len({r["sample_id"] for r in rows}),
                missing_raw_annotation_matches=0, multiple_ambiguous_raw_matches=0,
                target_reconstruction_failures=0)


def regression_checks(names):
    examples = [([0], [0]), ([1], [1]), ([0, 19], [0, 19]), ([4], [4]), ([22], [22]), ([], [])]
    for raw, expected in examples:
        require(np.flatnonzero(encode_raw(raw)).tolist() == expected, f"Regression failed: {raw}")
    require(names[0] == "moving" and names[4] == "solitary object playing" and names[22] == "displaying",
            "Regression names failed")
    for invalid in (-1, 23, True, 1.5, "0", None):
        try:
            encode_raw([invalid])
        except ValueError:
            pass
        else:
            raise ValueError(f"Invalid raw ID accepted: {invalid!r}")
    # Historical regression case, independent of whether it is in the pilot subset.
    video = "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000"
    matches = [value for (frame, chimp), values in raw_index(RAW / (video + ".json")).items()
               if frame == 280 and chimp.startswith("28a1117a") for value in values]
    require(len(matches) == 1 and matches[0][1]["behaviors"] == [0], "Historical raw-zero regression changed")
    return dict(synthetic_mapping_cases=len(examples), invalid_id_cases=6,
                historical_frame_280_raw_zero="PASS")


def validate_folds(groups, folds):
    groups = np.asarray(groups)
    coverage = np.zeros(len(groups), dtype=int)
    for train, held in folds:
        train, held = np.asarray(train), np.asarray(held)
        require(len(train) > 0 and len(held) > 0, "Empty fold")
        require(not set(train) & set(held), "Train/held-out sample overlap")
        require(set(train) | set(held) == set(range(len(groups))), "Fold does not cover cohort")
        require(not set(groups[train]) & set(groups[held]), "Session leakage")
        coverage[held] += 1
    require(np.all(coverage == 1), "Every sample must be held out exactly once")
    return coverage


def fold_support(targets, groups, folds, names):
    rows, supported = [], np.zeros_like(targets, dtype=bool)
    for fold, (train, held) in enumerate(folds):
        training_pos = targets[train].sum(axis=0)
        training_neg = len(train) - training_pos
        supported[held] = (training_pos > 0) & (training_neg > 0)
        for role, indices in (("train", train), ("held_out", held)):
            for column, name in enumerate(names):
                pos = int(targets[indices, column].sum())
                positive_sessions = len(set(groups[indices][targets[indices, column] == 1]))
                rows.append(dict(fold=fold, role=role, model_class_index=column, action=name,
                                 samples=len(indices), sessions=len(set(groups[indices])), positives=pos,
                                 negatives=len(indices)-pos, positive_sessions=positive_sessions,
                                 unsupported=pos == 0 or pos == len(indices),
                                 extremely_few_positive_sessions=positive_sessions <= CONFIG["rare_positive_session_cutoff"]))
    return rows, supported


def positive_weights(train_targets):
    positives = train_targets.sum(dim=0)
    negatives = len(train_targets) - positives
    return torch.where(positives > 0, negatives / positives.clamp(min=1),
                       torch.ones_like(positives)).clamp(max=CONFIG["pos_weight_cap"])


def validate_probabilities(probabilities, count):
    require(probabilities.shape == (count, 23), "OOF probability shape must be N x 23")
    require(np.isfinite(probabilities).all(), "NaN/Inf probabilities")
    require(np.all((probabilities >= 0) & (probabilities <= 1)), "Probabilities outside [0,1]")


class LinearHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 23))

    def forward(self, features):
        return self.net(features)


def state_hash(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def predict(model, features, indices, device):
    model.eval()
    parts = []
    for start in range(0, len(indices), 1024):
        part = features[indices[start:start+1024]].to(device)
        parts.append(torch.sigmoid(model(part)).cpu().numpy())
    return np.concatenate(parts).astype(np.float32)


def train_folds(features, targets, ids, groups, folds, names, fingerprints):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    probabilities = np.full((len(ids), 23), np.nan, dtype=np.float32)
    truth = torch.from_numpy(targets)
    summaries = []
    for fold, (train, held) in enumerate(folds):
        seed = CONFIG["seed"] + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = LinearHead().to(device)
        initial_hash = state_hash(model)
        weights = positive_weights(truth[train])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                                     weight_decay=CONFIG["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        history = []
        print(f"Fold {fold}: {len(train)} train / {len(held)} held-out samples; fresh linear head", flush=True)
        for epoch in range(1, CONFIG["epochs"] + 1):
            model.train()
            order = train[torch.randperm(len(train), generator=generator).numpy()]
            total = 0.0
            for start in range(0, len(order), CONFIG["batch_size"]):
                indices = order[start:start+CONFIG["batch_size"]]
                batch_x, batch_y = features[indices].to(device), truth[indices].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(batch_x), batch_y)
                require(torch.isfinite(loss).item(), "Non-finite training loss")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(indices)
            history.append(dict(epoch=epoch, train_loss=total/len(train)))
            if epoch in (1, 5, 10, 15, CONFIG["epochs"]):
                print(f"  epoch {epoch:02d}/{CONFIG['epochs']}: train_loss={history[-1]['train_loss']:.6f}", flush=True)
        probabilities[held] = predict(model, features, held, device)
        folder = f"fold_artifacts/fold_{fold}"
        config = dict(CONFIG, fold=fold, seed=seed, device=str(device),
                      train_sessions=sorted(set(map(str, groups[train]))),
                      held_out_sessions=sorted(set(map(str, groups[held]))),
                      training_samples=len(train), held_out_samples=len(held),
                      positive_weights=weights.tolist(), fresh_initialization=True,
                      initial_state_sha256=initial_hash, final_state_sha256=state_hash(model),
                      model_selection="final fixed epoch; no outer-held-out selection",
                      fingerprints=fingerprints)
        write_json(folder + "/config.json", config)
        write_json(folder + "/loss_weights.json", dict(class_names=names, positive_weights=weights.tolist(),
                   formula="min(50, N_negative/N_positive); weight=1 if N_positive=0; outer-training only"))
        write_csv(folder + "/training_history.csv", history)
        checkpoint = dict(head="linear", embedding_dim=1024, class_names=names,
                          model_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                          target_version=TARGET_VERSION, fold=fold, config=config,
                          train_sample_ids=[ids[i] for i in train], held_out_sample_ids=[ids[i] for i in held])
        write_pt(folder + "/head.pt", checkpoint)
        # Verify serialization and producing-model membership, not just planned folds.
        loaded = torch.load(OUTPUT / folder / "head.pt", weights_only=True, map_location="cpu")
        require(loaded["class_names"] == names, "Checkpoint class order changed")
        require(loaded["train_sample_ids"] == [ids[i] for i in train], "Checkpoint train membership mismatch")
        require(loaded["held_out_sample_ids"] == [ids[i] for i in held], "Checkpoint held-out membership mismatch")
        require(not set(loaded["config"]["train_sessions"]) & set(groups[held]), "Producing-model session leakage")
        restored = LinearHead().to(device)
        restored.load_state_dict(loaded["model_state"])
        replay = predict(restored, features, held, device)
        require(np.array_equal(replay, probabilities[held]), "Saved checkpoint probability replay mismatch")
        summaries.append(dict(fold=fold, train_sessions=config["train_sessions"],
                              held_out_sessions=config["held_out_sessions"], train_samples=len(train),
                              held_out_samples=len(held), epochs=CONFIG["epochs"],
                              final_loss=history[-1]["train_loss"], seed=seed,
                              serialized_checkpoint_replay="bitwise identical"))
    validate_probabilities(probabilities, len(ids))
    return probabilities, summaries, str(device)


def snapshot_sources(paths):
    return {str(path.resolve()): dict(sha256=sha256(path), bytes=path.stat().st_size)
            for path in sorted(set(paths))}


def verify_sources(snapshot):
    for path, before in snapshot.items():
        require(Path(path).is_file() and sha256(path) == before["sha256"], f"Protected source changed: {path}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True, encoding="utf-8").strip()


def main():
    started = time.perf_counter()
    require(OUTPUT == (PROJECT / "data_quality/chimpact/pre_cleanlab_oof_pilot").resolve(),
            "Builder must remain in the prescribed pilot directory")
    require(not (OUTPUT / "corrected_targets_v1.csv").exists(),
            "Pilot outputs already exist; no automatic overwrite/resume")
    print("Reading official-training features/IDs and non-label geometry only...", flush=True)
    names = class_order(ACTION_LIST)
    features, ids, geometry, cache_path = load_features_and_geometry()
    videos = sorted({row["video"] for row in geometry})
    # Protect all old per-chimp artifacts without interpreting their unsafe labels.
    protected = [path for path in ARTIFACTS.rglob("*") if path.is_file()]
    protected += [RAW / (video + ".json") for video in videos]
    protected += [RAW / "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000.json", ACTION_LIST,
                  PROJECT / "PRE_CLEANLAB_FEASIBILITY_REPORT.md"]
    protected += list(SPLITS.glob("*_action.ava.csv"))
    sources = snapshot_sources(protected)
    video_stats = {row["source_video_path"]: dict(bytes=Path(row["source_video_path"]).stat().st_size,
                   mtime_ns=Path(row["source_video_path"]).stat().st_mtime_ns) for row in geometry}
    rows, targets = reconstruct_targets(geometry, names)
    verify_alignment(ids, [row["sample_id"] for row in rows])
    verification = verify_targets_against_raw(rows, targets)
    regressions = regression_checks(names)
    groups = np.asarray([row["session_id"] for row in rows])
    require(len(set(groups)) >= CONFIG["folds"], "Not enough sessions")
    folds = list(GroupKFold(n_splits=3).split(np.zeros(len(ids)), groups=groups))
    validate_folds(groups, folds)
    support, supported_mask = fold_support(targets, groups, folds, names)
    print(f"PRE-TRAIN PASS: {len(ids)} targets, {len(set(groups))} sessions, "
          f"{verification['raw_moving_positives']} raw-moving samples; no target/group failures.", flush=True)
    write_json("class_order_v1.json", dict(target_version=TARGET_VERSION, class_names=names,
               model_indices=list(range(23)), action_list_ids=list(range(1, 24)),
               contract="raw r -> model column r; action_list ID r+1"))
    write_csv("corrected_targets_v1.csv", rows)
    write_pt("corrected_targets_v1.pt", dict(sample_ids=ids, targets=torch.from_numpy(targets.copy()),
             class_names=names, target_version=TARGET_VERSION))
    write_csv("session_grouping_v1.csv", [dict(sample_id=r["sample_id"], video=r["video"],
              session_id=r["session_id"]) for r in rows])
    assignment, held_out_fold = [], np.full(len(ids), -1, dtype=int)
    for fold, (train, held) in enumerate(folds):
        held_out_fold[held] = fold
        for role, indices in (("train", train), ("held_out", held)):
            assignment.extend(dict(sample_id=ids[i], video=rows[i]["video"], session_id=groups[i],
                                   fold=fold, role=role) for i in indices)
    write_csv("oof_fold_assignment.csv", assignment)
    write_csv("fold_class_support.csv", support)
    sessions = Counter(groups)
    write_csv("session_summary.csv", [dict(session_id=session, samples=count,
              held_out_fold=int(held_out_fold[np.flatnonzero(groups == session)[0]]))
              for session, count in sorted(sessions.items())])
    write_json("target_verification.json", dict(verification, regression_checks=regressions,
               feature_rows=len(features), feature_dimension=1024, features_finite=True,
               feature_id_alignment="exact ordered match", geometry_alignment="full/fast/raw match",
               status="PASS", reconstructed_from="raw behaviors only"))
    write_text("TARGET_VERIFICATION_REPORT.md", "# Corrected target verification\n\n"
               + "Status: PASS before head training. No old targets or action fields were used.\n\n"
               + "\n".join(f"- {key}: {value}" for key, value in verification.items())
               + f"\n\nFeature shape: {tuple(features.shape)}. All finite. Ordered sample IDs match.\n"
               + "Full/fast geometry matches raw boxes within 1e-6. Official-training membership checked against AVA CSVs.\n"
               + "Frame index = numeric raw image filename × 10; frame_id retains that raw numeric filename. Frame zero is valid.\n"
               + "\nRegression PASS: [0], [1], [0,19], [4], [22], []; six invalid-ID cases rejected; historical frame-280 chimp 28a1117a remains moving.\n"
               + "\nRaw r is model index r; only action-list lookup uses r+1. No background class was introduced.\n")
    # Re-open new outputs and validate them before any model fitting.
    saved_targets = torch.load(OUTPUT / "corrected_targets_v1.pt", weights_only=True, map_location="cpu")
    verify_alignment(ids, saved_targets["sample_ids"])
    require(torch.equal(saved_targets["targets"], torch.from_numpy(targets)), "Saved PT target mismatch")
    require(saved_targets["class_names"] == names, "Saved target class order mismatch")
    saved_rows = read_csv(OUTPUT / "corrected_targets_v1.csv")
    verify_alignment(ids, [r["sample_id"] for r in saved_rows])
    verify_targets_against_raw(saved_rows, targets)
    require(json.loads((OUTPUT / "class_order_v1.json").read_text())["class_names"] == names, "Class-order mismatch")
    verify_sources(sources)
    fingerprints = dict(source_cache_sha256=sources[str(cache_path.resolve())]["sha256"],
                        corrected_targets_pt_sha256=sha256(OUTPUT / "corrected_targets_v1.pt"),
                        corrected_targets_csv_sha256=sha256(OUTPUT / "corrected_targets_v1.csv"),
                        class_order_sha256=sha256(OUTPUT / "class_order_v1.json"),
                        fold_assignment_sha256=sha256(OUTPUT / "oof_fold_assignment.csv"),
                        script_sha256=sha256(Path(__file__)))
    probabilities, training, device = train_folds(features, targets, ids, groups, folds, names, fingerprints)
    validate_folds(groups, folds)
    require(np.all(held_out_fold >= 0), "Missing held-out fold")
    prediction_rows = []
    for index, row in enumerate(rows):
        output = dict(sample_id=ids[index], video=row["video"], session_id=row["session_id"],
                      held_out_fold=int(held_out_fold[index]))
        output.update({"prob_" + name.replace(" ", "_"): float(probabilities[index, column])
                       for column, name in enumerate(names)})
        prediction_rows.append(output)
    write_npy("oof_pred_probs.npy", probabilities)
    write_npy("oof_class_supported_mask.npy", supported_mask)
    write_csv("oof_predictions.csv", prediction_rows)
    saved_probs = np.load(OUTPUT / "oof_pred_probs.npy", allow_pickle=False)
    validate_probabilities(saved_probs, len(ids))
    require(np.array_equal(saved_probs, probabilities), "NPY round-trip mismatch")
    saved_predictions = read_csv(OUTPUT / "oof_predictions.csv")
    verify_alignment(ids, [row["sample_id"] for row in saved_predictions])
    csv_probs = np.asarray([[float(row["prob_" + name.replace(" ", "_")]) for name in names]
                            for row in saved_predictions], dtype=np.float32)
    require(np.array_equal(csv_probs, probabilities), "CSV probability round-trip mismatch")
    for i, row in enumerate(saved_predictions):
        require(row["session_id"] == groups[i] and int(row["held_out_fold"]) == held_out_fold[i], "CSV fold mismatch")
    require(len(features) == len(rows) == len(saved_predictions), "Coverage mismatch")
    verify_sources(sources)
    for path, before in video_stats.items():
        current = Path(path).stat()
        require(current.st_size == before["bytes"] and current.st_mtime_ns == before["mtime_ns"],
                f"Source video stat changed: {path}")
    integrity = dict(status="PASS", oof_rows=len(ids), probability_shape=list(probabilities.shape),
                     duplicate_sample_ids=0, missing_predictions=0, session_leakage_violations=0,
                     nan_inf_values=0, probabilities_outside_unit_interval=0,
                     class_order_verified=True, serialized_checkpoints_replayed=True,
                     protected_file_hashes_unchanged=True, protected_source_files=len(sources),
                     source_video_stats_unchanged=True, source_videos=len(video_stats))
    write_json("oof_integrity_checks.json", integrity)
    output_hashes = {str(path.relative_to(OUTPUT)): sha256(path) for path in OUTPUT.rglob("*")
                     if path.is_file() and path.suffix != ".pyc"}
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                      source_cache_path=str(cache_path.resolve()), fingerprints=fingerprints,
                      feature_dimension=1024, sample_count=len(ids), sessions=len(sessions),
                      class_names=names, target_version=TARGET_VERSION, configuration=CONFIG,
                      device=device, torch_version=str(torch.__version__), sklearn_version=sklearn.__version__,
                      numpy_version=np.__version__, python_version=sys.version,
                      git_branch=git("branch", "--show-current"), git_commit=git("rev-parse", "HEAD"),
                      git_status=git("status", "--short"), protected_sources=sources,
                      source_video_stat_fingerprints=video_stats, training=training,
                      oof_integrity=integrity, output_sha256=output_hashes,
                      old_heads_reused=False, old_targets_reused=False, backbone_executed=False,
                      cleanlab_installed_or_run=False, runtime_seconds=time.perf_counter()-started)
    write_json("oof_pilot_provenance.json", provenance)
    report = ["# ChimpACT corrected-target + OOF pilot", "", "Status: **PASS**. Cleanlab was not installed or run.",
              "", "## Corrected targets and feature reuse", "",
              f"{len(ids):,} official-training samples; 1,024-D frozen features; 23 native actions.",
              f"Raw moving positives: {verification['raw_moving_positives']}; true empty samples: {verification['true_empty_behavior_samples']}.",
              "Invalid IDs, missing/ambiguous raw matches, duplicate IDs and reconstruction failures: **0**.",
              "All features finite; ordered IDs and non-label geometry verified against full/fast manifests and raw JSON.",
              "Class 0=moving; class 22=displaying. Targets reconstructed from raw IDs without a -1 shift.",
              "", "## Sessions and fixed training", "",
              f"{len(sessions)} parent-recording sessions; 3 GroupKFold folds. Samples per session and held-out folds: `session_summary.csv`.",
              "Fresh LayerNorm(1024) → Linear(1024,23) heads; 25,623 parameters each. No old head initialization.",
              f"Device: {device}. Seed 42+fold. Fixed 20 epochs, batch 256, AdamW lr=3e-4, wd=1e-3.",
              "BCEWithLogitsLoss; positive weight=min(50, negatives/positives), or 1 if no positives, using outer-training rows only.",
              "No early stopping, outer-score selection, thresholds, calibration or held-out hyperparameter tuning.",
              "", "| Fold | Train samples / sessions | Held-out samples / sessions | Epochs | Final train loss |",
              "|---|---:|---:|---:|---:|"]
    for item in training:
        report.append(f"| {item['fold']} | {item['train_samples']} / {len(item['train_sessions'])} | "
                      f"{item['held_out_samples']} / {len(item['held_out_sessions'])} | {item['epochs']} | {item['final_loss']:.6f} |")
    report += ["", "Exact training/held-out session lists and membership are saved in each fold config/checkpoint.",
               "", "## Fold support", ""]
    for fold in range(3):
        unsupported = [row["action"] for row in support if row["fold"] == fold and row["role"] == "train" and row["unsupported"]]
        rare = [f"{row['action']} ({row['positive_sessions']})" for row in support
                if row["fold"] == fold and row["role"] == "train" and 0 < row["positive_sessions"] <= 2]
        report += [f"- Fold {fold}: unsupported training classes: {', '.join(unsupported) or 'none'}.",
                   f"  Classes in only 1–2 positive training sessions: {', '.join(rare) or 'none'}."]
    report += ["", "All 23 columns retained. `fold_class_support.csv` contains positives/negatives and positive-session counts for both roles.",
               "`oof_class_supported_mask.npy` flags rows/classes with both positive and negative training examples; it is NOT a label-quality verdict.",
               "Unsupported classes must not receive automatic label-quality conclusions; rare classes still require caution/manual review.",
               "", "## OOF integrity", "",
               f"OOF shape: **{len(ids)} × 23**. Every sample held out exactly once; targets/features/probabilities align.",
               "Duplicate/missing predictions, session leakage, NaN/Inf and values outside [0,1]: **0**.",
               "CSV/NumPy round-trips match. Each serialized fold head reproduces its held-out probabilities bitwise.",
               f"SHA-256 unchanged for {len(sources)} protected inputs/old artifacts; size/mtime unchanged for {len(video_stats)} referenced videos.",
               "Writes are exclusive-create and confined to this pilot directory. No existing source/artifact was overwritten.",
               "Fingerprint, Git, environment and training records: `oof_pilot_provenance.json`.",
               "Targeted automated test results: `TEST_RESULTS.md` (31 passing tests before the successful run).",
               "The unsuccessful first serialization attempt is preserved under `attempt_01_serialization_failure/`; it is not used by this successful run.",
               "", "## Limitations / stop point", "",
               "1. Only the cached official-training fast subset is covered, not full ChimpACT. No validation/test features were loaded or pooled.",
               "2. Historical subset selection is label-dependent and used cross-split rarity counts. This is a fixed-cohort pipeline pilot, not an unbiased dataset-wide audit.",
               "3. Outer folds separate sessions for supervised head fitting. Upstream frozen PriVi pretraining provenance does not establish encoder-level ChimpACT exclusion.",
               "4. Rare/unsupported classes cannot support strong label-quality claims. Weighted-BCE sigmoids are uncalibrated; they are not automatically reliable posterior probabilities.",
               "5. Existing cache metadata lacks original video/backbone hashes. Geometry/IDs align, but historical extraction provenance cannot be certified retroactively.",
               "6. No label ranking, sample removal, cleaned data, split changes or Cleanlab execution occurred.",
               "", "Review these outputs before authorizing any Cleanlab stage.", ""]
    write_text("OOF_PILOT_REPORT.md", "\n".join(report))
    print("\nChimpACT corrected-target + OOF pilot complete.", flush=True)
    print(json.dumps(dict(integrity, target_verification=verification, sessions=len(sessions),
                          outer_folds=3, feature_dimension=1024, native_classes=23,
                          old_heads_reused=False, old_targets_reused=False,
                          privi_backbone_executed=False, cleanlab_run=False,
                          original_files_modified=False, folds=training,
                          report=str(OUTPUT / "OOF_PILOT_REPORT.md")), indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL — stopping without further fitting: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
