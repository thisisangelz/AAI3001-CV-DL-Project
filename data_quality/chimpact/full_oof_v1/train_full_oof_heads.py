"""Head-only full ChimpACT OOF. Never imports/executes a feature extractor.

Two explicit stages: prepare selects the structural design BEFORE fitting;
train consumes that immutable decision and stops after OOF verification.
All new outputs stay inside full_oof_v1. Eight superseded structural-only files
are preserved byte-for-byte before their authorized replacements are written.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
sys.path.insert(0, str(ROOT.parent / "pre_cleanlab_oof_pilot"))
import build_oof_pilot as pilot  # Pure validation/head helpers only; no pilot writers/training.
import numpy as np
from sklearn.model_selection import GroupKFold
import sklearn
import torch
from torch import nn

require = pilot.require
sha256 = pilot.sha256
read_csv = pilot.read_csv
SETTINGS = dict(pilot.CONFIG)
SETTINGS.pop("folds")
REPLAY_ATOL = 1e-7
REPLAY_RTOL = 1e-6
DESIGN_FILES = (
    "OOF_FOLD_DESIGN_REPORT.md", "candidate_fold_class_support.csv",
    "candidate_fold_design_summary.csv", "fold_design_v1.json",
    "fold_class_support.csv", "oof_fold_assignment.csv",
    "oof_class_supported_mask.npy", "oof_class_has_training_examples_mask.npy",
)
INPUT_FILES = (
    "features/full_training_features_v1.pt", "features/feature_index.csv",
    "corrected_targets_full_v1.pt", "corrected_targets_full_v1.csv",
    "official_training_population.csv", "class_order_v1.json",
    "FULL_FEATURE_VERIFICATION_REPORT.md",
    "features/fp16_v1/full_feature_verification.json",
)


def destination(relative):
    """Exclusive-create only, with lexical and resolved-path confinement."""
    return pilot.destination(ROOT, relative)


def write_json(relative, value):
    with destination(relative).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_text(relative, value):
    with destination(relative).open("x", encoding="utf-8") as stream:
        stream.write(value)


def write_csv(relative, rows):
    require(len(rows) > 0, f"Empty output {relative}")
    with destination(relative).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_npy(relative, value):
    with destination(relative).open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def write_pt(relative, value):
    with destination(relative).open("xb") as stream:
        torch.save(value, stream)


def load_inputs():
    """Read only the full feature tensor and corrected native target artifacts."""
    class_info = json.loads((ROOT / "class_order_v1.json").read_text(encoding="utf-8"))
    names = class_info["class_names"]
    require(names == pilot.class_order(pilot.ACTION_LIST), "Class artifact differs from native action list")
    require(class_info["model_indices"] == list(range(23)), "Model index contract changed")
    require(class_info["action_list_ids"] == list(range(1, 24)), "Action list namespace changed")
    feature_file = ROOT / INPUT_FILES[0]
    recorded = json.loads((ROOT / "features/fp16_v1/full_feature_verification.json").read_text())
    require("READY FOR FULL OOF TRAINING" in (ROOT / "FULL_FEATURE_VERIFICATION_REPORT.md").read_text(),
            "Feature verification did not pass")
    feature_hash = sha256(feature_file)
    # The verified hash is found in the extraction verifier's artifact record.
    require(feature_hash == "e12195a6e5ad5688a4bd16cd18628f9ed6033942d626815880470116b6d33fe4",
            "Validated feature matrix changed")
    feature_artifact = torch.load(feature_file, weights_only=True, map_location="cpu")
    target_artifact = torch.load(ROOT / "corrected_targets_full_v1.pt", weights_only=True, map_location="cpu")
    ids = feature_artifact["sample_ids"]
    require(all(type(s) is str for s in ids), "Non-string feature ID")
    pilot.verify_alignment(ids, target_artifact["sample_ids"])
    require(target_artifact["class_names"] == names, "Target class order differs")
    require(target_artifact["target_version"] == class_info["target_version"] == pilot.TARGET_VERSION,
            "Target version differs")
    features = feature_artifact["features"]
    targets = target_artifact["targets"].numpy()
    require(features.dtype == torch.float32 and features.shape == (len(ids), 1024), "Feature shape/dtype")
    require(torch.isfinite(features).all().item(), "Nonfinite features")
    require(not (features == 0).all(dim=1).any().item(), "All-zero feature row")
    require(targets.shape == (len(ids), 23) and np.isin(targets, [0, 1]).all(), "Invalid targets")
    population = read_csv(ROOT / "official_training_population.csv")
    target_rows = read_csv(ROOT / "corrected_targets_full_v1.csv")
    feature_index = read_csv(ROOT / "features/feature_index.csv")
    for rows in (population, target_rows, feature_index):
        pilot.verify_alignment(ids, [r["sample_id"] for r in rows])
    require([int(r["matrix_row"]) for r in feature_index] == list(range(len(ids))), "Feature index rows")
    groups = np.asarray([r["session_id"] for r in population])
    videos = {r["video"] for r in population}
    # Membership checks read video names only, never val/test labels/features for fitting.
    official = pilot.official_videos()
    require(videos <= official["train"] and not videos & (official["val"] | official["test"]),
            "Non-official-training video in cohort")
    for i, (row, label) in enumerate(zip(population, target_rows)):
        video, frame, chimp = pilot.sample_identity(ids[i])
        require(video == row["video"] == label["video"] and
                pilot.session_id(video) == row["session_id"] == label["session_id"] and
                frame == int(row["frame_index"]) == int(label["frame_index"]) and
                chimp == row["chimp_id"] == label["chimp_id"], "Sample/session identity mismatch")
        require(np.array_equal(pilot.encode_raw(json.loads(label["raw_behavior_ids"])), targets[i]),
                "Raw-ID metadata differs from corrected target")
    # Independent re-read of raw JSON, without changing any annotation or target file.
    raw_check = pilot.verify_targets_against_raw(target_rows, targets)
    require((len(ids), len(videos), len(set(groups))) == (44668, 127, 19), "Training population changed")
    hashes = dict(feature_hash=feature_hash,
                  target_hash=sha256(ROOT / "corrected_targets_full_v1.pt"),
                  target_csv_hash=sha256(ROOT / "corrected_targets_full_v1.csv"),
                  class_order_hash=sha256(ROOT / "class_order_v1.json"),
                  population_hash=sha256(ROOT / "official_training_population.csv"),
                  feature_index_hash=sha256(ROOT / "features/feature_index.csv"))
    print(f"Validated {len(ids):,} samples / {len(videos)} videos / {len(set(groups))} sessions; "
          f"features {tuple(features.shape)}, moving={raw_check['raw_moving_positives']}", flush=True)
    return features, targets, ids, population, groups, names, hashes, raw_check


def support_status(pos, neg, positive_sessions):
    if pos == 0:
        return "NO_POSITIVE_TRAINING_SUPPORT"
    if neg == 0:
        return "NO_NEGATIVE_TRAINING_SUPPORT"
    if positive_sessions == 1:
        return "ONE_POSITIVE_SESSION"
    if positive_sessions == 2:
        return "TWO_POSITIVE_SESSIONS"
    return "SUPPORTED"


def support_rows(targets, groups, folds, names):
    rows = []
    for fold, (train, held) in enumerate(folds):
        train_pos = targets[train].sum(0)
        held_pos = targets[held].sum(0)
        for j, name in enumerate(names):
            ps = len(set(groups[train][targets[train, j] == 1]))
            rows.append(dict(n_folds=len(folds), fold=fold, model_class_index=j, action=name,
                             train_samples=len(train), held_out_samples=len(held),
                             train_sessions=len(set(groups[train])), held_out_sessions=len(set(groups[held])),
                             training_positives=int(train_pos[j]), training_negatives=int(len(train)-train_pos[j]),
                             held_out_positives=int(held_pos[j]), held_out_negatives=int(len(held)-held_pos[j]),
                             positive_training_sessions=ps,
                             positive_held_out_sessions=len(set(groups[held][targets[held, j] == 1])),
                             support_status=support_status(train_pos[j], len(train)-train_pos[j], ps)))
    return rows


def design_key(summary):
    """Predeclared structural criterion; never uses model scores."""
    return (summary["avoidable_zero_positive_combinations"],
            summary["avoidable_conservative_combinations"],
            summary["masked_sample_class_pairs"], summary["n_folds"])


def assess_designs(targets, groups, names):
    positive_sessions = [len(set(groups[targets[:, j] == 1])) for j in range(23)]
    summaries, all_rows, candidates = [], [], {}
    for k in (3, 4, 5):
        folds = list(GroupKFold(k).split(np.zeros(len(groups)), groups=groups))
        pilot.validate_folds(groups, folds)
        rows = support_rows(targets, groups, folds, names)
        zero = [r for r in rows if r["support_status"] == "NO_POSITIVE_TRAINING_SUPPORT"]
        weak = [r for r in rows if r["support_status"] in ("ONE_POSITIVE_SESSION", "TWO_POSITIVE_SESSIONS")]
        masked = [r for r in rows if r["support_status"] != "SUPPORTED"]
        # For classes present in >=2 sessions, losing all positives is avoidable.
        # For >=4 sessions, >=3 positive train sessions can in principle be
        # retained on every holdout; observed <3 is an avoidable conservative gap.
        summary = dict(n_folds=k, session_leakage_violations=0, held_out_exactly_once=True,
                       held_out_samples=[len(h) for _, h in folds],
                       held_out_sessions=[len(set(groups[h])) for _, h in folds],
                       no_positive_class_fold_combinations=len(zero),
                       unavoidable_no_positive_lower_bound=k*positive_sessions.count(0)+positive_sessions.count(1),
                       avoidable_zero_positive_combinations=sum(positive_sessions[r["model_class_index"]] >= 2 for r in zero),
                       weak_class_fold_combinations=len(weak),
                       conservative_masked_class_fold_combinations=len(masked),
                       avoidable_conservative_combinations=sum(positive_sessions[r["model_class_index"]] >= 4 for r in masked),
                       masked_sample_class_pairs=sum(r["held_out_samples"] for r in masked),
                       held_out_positives_without_training_positives=sum(r["held_out_positives"] for r in zero))
        require(summary["no_positive_class_fold_combinations"] >= summary["unavoidable_no_positive_lower_bound"],
                "Impossible support summary")
        summaries.append(summary)
        all_rows.extend(rows)
        candidates[k] = folds
    selected = min(summaries, key=design_key)["n_folds"]
    return selected, candidates[selected], all_rows, summaries


def masks_from_support(rows, folds, count):
    supported = np.zeros((count, 23), dtype=bool)
    has_examples = supported.copy()
    for r in rows:
        held = folds[r["fold"]][1]
        j = r["model_class_index"]
        supported[held, j] = r["support_status"] == "SUPPORTED"
        has_examples[held, j] = r["training_positives"] > 0 and r["training_negatives"] > 0
    return supported, has_examples


def preserve_previous_design():
    archive = ROOT / "previous_structural_design_v1"
    require(not archive.exists(), "Previous-design archive exists; refusing a repeat preparation")
    require(all((ROOT / f).is_file() for f in DESIGN_FILES), "Expected prior structural files missing")
    archive.mkdir()
    records = []
    for relative in DESIGN_FILES:
        source, target = (ROOT / relative).resolve(), (archive / relative).resolve()
        require(source.is_relative_to(ROOT) and target.is_relative_to(ROOT), "Archive path escape")
        before = sha256(source)
        source.rename(target)  # Exact named files only; no directory tree moves/deletions.
        require(sha256(target) == before, "Archived design changed")
        records.append(dict(original_path=str(source), preserved_path=str(target), sha256=before))
    write_json("previous_structural_design_v1/PRESERVATION.json", records)
    return records


def source_paths():
    old = json.loads((ROOT / "features/fp16_v1/source_integrity_before.json").read_text())
    mutable = {(ROOT / f).resolve() for f in DESIGN_FILES}
    paths = {Path(s).resolve() for s in old} - mutable
    # Protect ALL existing extraction outputs, full targets/population, and code.
    paths |= {p.resolve() for p in ROOT.rglob("*") if p.is_file() and
              not p.relative_to(ROOT).parts[0].startswith("head_oof_") and
              p.relative_to(ROOT).parts[0] != "previous_structural_design_v1" and p.resolve() not in mutable}
    return sorted(paths)


def hash_sources(paths):
    snapshot, last = {}, time.perf_counter()
    for index, path in enumerate(paths, 1):
        require(path.is_file(), f"Protected source missing: {path}")
        snapshot[str(path)] = dict(bytes=path.stat().st_size, sha256=sha256(path))
        if time.perf_counter()-last > 20:
            print(f"Protected source hashes: {index:,}/{len(paths):,}", flush=True)
            last = time.perf_counter()
    return snapshot


def verify_sources(snapshot):
    last = time.perf_counter()
    for index, (path, expected) in enumerate(snapshot.items(), 1):
        require(Path(path).is_file() and Path(path).stat().st_size == expected["bytes"] and
                sha256(path) == expected["sha256"], f"Protected source changed: {path}")
        if time.perf_counter()-last > 20:
            print(f"Source re-verification: {index:,}/{len(snapshot):,}", flush=True)
            last = time.perf_counter()


def design_report(summaries, selected, rows):
    lines = ["# Full OOF structural fold decision", "",
             "Chosen BEFORE any full OOF head fitting; only corrected official-training support and session sizes used.", "",
             "| Folds | Held-out samples | Held-out sessions | No-positive combos / unavoidable lower bound | Avoidable zero-positive gaps | Avoidable conservative gaps | Masked sample/class pairs |",
             "|---|---|---|---|---|---|---|"]
    for s in summaries:
        lines.append(f"| {s['n_folds']} | {s['held_out_samples']} | {s['held_out_sessions']} | "
                     f"{s['no_positive_class_fold_combinations']} / {s['unavoidable_no_positive_lower_bound']} | "
                     f"{s['avoidable_zero_positive_combinations']} | {s['avoidable_conservative_combinations']} | "
                     f"{s['masked_sample_class_pairs']} |")
    lines += ["", f"Selected **{selected} folds** using the predeclared lexicographic structural criterion:", "",
              "1. Require zero session leakage and exactly one held-out assignment per sample.",
              "2. Minimize avoidable zero-positive train combinations (classes with >=2 global positive sessions).",
              "3. Minimize avoidable conservative support gaps (classes with >=4 global positive sessions but <3 in outer training).",
              "4. Minimize held-out sample/class pairs masked as unsupported/weak; prefer fewer folds on a tie.", "",
              "The zero-positive lower bound is k times the count of globally absent classes, plus the count of singleton-session classes. "
              "All candidates attain this bound. Four folds additionally preserves >=3 positive training sessions for every class "
              "represented in >=4 sessions: no extra weak-support gaps, compared with four for 3-fold and one for 5-fold. "
              "Held-out folds remain practical and balanced (10,837–11,453 samples; 4–5 sessions).", "",
              "This supersedes the earlier 5-fold structural-only choice, which optimized no-example sample/class pairs before weak support. "
              "Its eight files are preserved byte-for-byte under previous_structural_design_v1/. No prior full OOF heads existed.", "",
              "## Support policy", "",
              "All 23 columns remain. NO_POSITIVE_TRAINING_SUPPORT means zero training positives. ONE_POSITIVE_SESSION and "
              "TWO_POSITIVE_SESSIONS are weak, not zero-example classes. The conservative supported mask is true only for >=3 positive "
              "training sessions AND some negative examples. A separate has-training-examples mask records the less restrictive positive/negative test.", "",
              "These masks are eligibility safeguards, not label-error verdicts. No rare examples are duplicated, reassigned across sessions, or dropped.", "",
              "candidate_fold_class_support.csv includes every class/fold in all three designs, with train/held positives and positive-session counts. "
              "fold_class_support.csv holds the chosen design; fold_composition.json records exact session lists.", ""]
    for fold in sorted({r["fold"] for r in rows}):
        subset = [r for r in rows if r["fold"] == fold]
        lines += [f"### Fold {fold}", ""]
        for status in ("NO_POSITIVE_TRAINING_SUPPORT", "ONE_POSITIVE_SESSION", "TWO_POSITIVE_SESSIONS"):
            lines.append(f"- {status}: " + (", ".join(r["action"] for r in subset if r["support_status"] == status) or "none"))
        lines.append("")
    return "\n".join(lines)


def prepare():
    require(not (ROOT / "head_oof_preparation.json").exists(), "OOF preparation already exists")
    features, targets, ids, population, groups, names, hashes, raw_check = load_inputs()
    selected, folds, candidate_rows, summaries = assess_designs(targets, groups, names)
    require(selected == 4, "Structural evidence changed; review before training")
    rows = [r for r in candidate_rows if r["n_folds"] == selected]
    supported, has_examples = masks_from_support(rows, folds, len(ids))
    print(f"Structural decision: {selected} folds; hashing protected inputs before any fitting", flush=True)
    snapshot = hash_sources(source_paths())
    write_json("head_oof_source_integrity_before.json", snapshot)
    preserved = preserve_previous_design()
    write_csv("candidate_fold_class_support.csv", candidate_rows)
    write_csv("candidate_fold_design_summary.csv", [dict(s, held_out_samples=json.dumps(s["held_out_samples"]),
                                                        held_out_sessions=json.dumps(s["held_out_sessions"])) for s in summaries])
    write_csv("fold_class_support.csv", rows)
    fold_ids = np.full(len(ids), -1, dtype=np.int64)
    composition = []
    for f, (train, held) in enumerate(folds):
        fold_ids[held] = f
        composition.append(dict(fold=f, training_samples=len(train), held_out_samples=len(held),
                                training_sessions=sorted(set(map(str, groups[train]))),
                                held_out_sessions=sorted(set(map(str, groups[held])))))
    write_csv("oof_fold_assignment.csv", [dict(sample_id=sid, video=row["video"], session_id=row["session_id"],
                                            held_out_fold=int(fold_ids[i])) for i, (sid, row) in enumerate(zip(ids, population))])
    write_npy("oof_class_supported_mask.npy", supported)
    write_npy("oof_class_has_training_examples_mask.npy", has_examples)
    write_json("fold_composition.json", composition)
    decision = dict(selected_folds=selected, structural_selection_key="avoidable zero-positive; avoidable conservative; masked sample/class pairs; fold count",
                    summaries=summaries, chosen_before_training=True, model_scores_used=False,
                    conservative_support="at least 3 positive training sessions and some negatives",
                    settings=SETTINGS, input_hashes=hashes, prior_structural_artifacts=preserved)
    write_json("fold_design_v1.json", decision)
    write_text("OOF_FOLD_DESIGN_REPORT.md", design_report(summaries, selected, rows))
    fingerprints = dict(hashes, fold_assignment_hash=sha256(ROOT / "oof_fold_assignment.csv"),
                        fold_design_hash=sha256(ROOT / "fold_design_v1.json"),
                        support_mask_hash=sha256(ROOT / "oof_class_supported_mask.npy"),
                        support_table_hash=sha256(ROOT / "fold_class_support.csv"),
                        source_snapshot_hash=sha256(ROOT / "head_oof_source_integrity_before.json"),
                        runner_hash=sha256(Path(__file__)), test_hash=sha256(ROOT / "test_train_full_oof_heads.py"))
    write_json("head_oof_preparation.json", dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
                fingerprints=fingerprints, selected_folds=selected, samples=len(ids), videos=len({r['video'] for r in population}),
                sessions=len(set(groups)), raw_target_validation=raw_check, settings=SETTINGS,
                protected_files=len(snapshot), status="DESIGN_LOCKED_BEFORE_TRAINING"))
    print(f"Preparation complete: {selected} folds locked, {len(snapshot):,} protected SHA-256 records. No heads trained.", flush=True)


def checked_preparation(hashes, ids, groups, targets, names):
    prep = json.loads((ROOT / "head_oof_preparation.json").read_text())
    require(prep["status"] == "DESIGN_LOCKED_BEFORE_TRAINING" and prep["settings"] == SETTINGS, "Preparation changed")
    for key, value in hashes.items():
        require(prep["fingerprints"][key] == value, f"Input fingerprint changed: {key}")
    mappings = dict(fold_assignment_hash="oof_fold_assignment.csv", fold_design_hash="fold_design_v1.json",
                    support_mask_hash="oof_class_supported_mask.npy", support_table_hash="fold_class_support.csv",
                    source_snapshot_hash="head_oof_source_integrity_before.json", runner_hash=Path(__file__).name,
                    test_hash="test_train_full_oof_heads.py")
    for key, path in mappings.items():
        require(sha256(ROOT / path) == prep["fingerprints"][key], f"Locked artifact changed: {path}")
    assignment = read_csv(ROOT / "oof_fold_assignment.csv")
    pilot.verify_alignment(ids, [r["sample_id"] for r in assignment])
    fold_ids = np.asarray([int(r["held_out_fold"]) for r in assignment])
    k = prep["selected_folds"]
    require(set(fold_ids) == set(range(k)), "Unexpected fold IDs")
    folds = [(np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f)) for f in range(k)]
    pilot.validate_folds(groups, folds)
    selected, expected_folds, _, _ = assess_designs(targets, groups, names)
    require(selected == k and all(np.array_equal(a, c) and np.array_equal(b, d)
                                for (a, b), (c, d) in zip(folds, expected_folds)), "Fold design no longer reproduces")
    for row, group in zip(assignment, groups):
        require(row["session_id"] == str(group) and row["video"] == pilot.sample_identity(row["sample_id"])[0], "Assignment identity changed")
    rows = support_rows(targets, groups, folds, names)
    expected_masks = masks_from_support(rows, folds, len(ids))
    for file, expected in zip(("oof_class_supported_mask.npy", "oof_class_has_training_examples_mask.npy"), expected_masks):
        stored = np.load(ROOT / file, allow_pickle=False)
        require(stored.dtype == bool and np.array_equal(stored, expected), "Support mask mismatch")
    return prep, folds, rows, fold_ids


def train_one_fold(features, truth, ids, groups, names, fingerprints, fold, train, held, device):
    seed = SETTINGS["seed"] + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = pilot.LinearHead().to(device)
    require(sum(p.numel() for p in model.parameters()) == 25623, "Head architecture changed")
    initial_hash = pilot.state_hash(model)
    weights = pilot.positive_weights(truth[train])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    history, started = [], time.perf_counter()
    print(f"Fold {fold}: fresh head; {len(train):,} train / {len(held):,} held out", flush=True)
    for epoch in range(1, SETTINGS["epochs"] + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        total = 0.0
        for start in range(0, len(order), SETTINGS["batch_size"]):
            indices = order[start:start+SETTINGS["batch_size"]]
            batch_x, batch_y = features[indices].to(device), truth[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append(dict(epoch=epoch, train_loss=total/len(train)))
        if epoch in (1, 5, 10, 15, SETTINGS["epochs"]):
            print(f"  epoch {epoch:02d}/20: train_loss={history[-1]['train_loss']:.6f}", flush=True)
    elapsed = time.perf_counter()-started
    probabilities = pilot.predict(model, features, held, device)
    pilot.validate_probabilities(probabilities, len(held))
    config = dict(SETTINGS, fold=fold, seed=seed, device=str(device), dtype="float32; no head autocast",
                  train_sessions=sorted(set(map(str, groups[train]))),
                  held_out_sessions=sorted(set(map(str, groups[held]))),
                  training_samples=len(train), held_out_samples=len(held),
                  ordered_train_sample_ids=[ids[i] for i in train], ordered_heldout_sample_ids=[ids[i] for i in held],
                  class_names=names, target_version=pilot.TARGET_VERSION,
                  positive_weights=weights.tolist(), fresh_initialization=True,
                  initial_state_sha256=initial_hash, final_state_sha256=pilot.state_hash(model),
                  model_selection="final fixed epoch; no held-out selection", fingerprints=fingerprints,
                  replay_atol=REPLAY_ATOL, replay_rtol=REPLAY_RTOL,
                  pos_weight_rule="min(50, negatives/positives); neutral 1 if zero positives; outer-train only",
                  training_wall_seconds=elapsed, parameter_count=25623)
    folder = f"fold_artifacts/fold_{fold}"
    write_json(folder + "/config.json", config)
    write_csv(folder + "/training_history.csv", history)
    write_text(folder + "/heldout_sample_ids.txt", "\n".join(config["ordered_heldout_sample_ids"]) + "\n")
    write_npy(folder + "/heldout_predictions.npy", probabilities)
    checkpoint = dict(head="linear", embedding_dim=1024, class_names=names, target_version=pilot.TARGET_VERSION,
                      model_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                      config=config, train_sample_ids=config["ordered_train_sample_ids"],
                      held_out_sample_ids=config["ordered_heldout_sample_ids"])
    write_pt(folder + "/head.pt", checkpoint)
    return probabilities, dict(fold=fold, training_samples=len(train), held_out_samples=len(held),
                              training_sessions=len(set(groups[train])), held_out_sessions=len(set(groups[held])),
                              final_train_loss=history[-1]["train_loss"], seed=seed,
                              probability_min=float(probabilities.min()), probability_max=float(probabilities.max()),
                              probability_mean=float(probabilities.mean()), training_wall_seconds=elapsed)


def replay_and_verify(features, targets, ids, population, groups, names, fingerprints, folds, probabilities, device):
    pilot.validate_probabilities(probabilities, len(ids))
    coverage = pilot.validate_folds(groups, folds)
    leakage, replay_rows = 0, []
    for f, (train, held) in enumerate(folds):
        folder = ROOT / f"fold_artifacts/fold_{f}"
        checkpoint = torch.load(folder / "head.pt", weights_only=True, map_location="cpu")
        config = json.loads((folder / "config.json").read_text())
        require(checkpoint["config"] == config, "Checkpoint/config differs")
        require(config["fingerprints"] == fingerprints and config["class_names"] == checkpoint["class_names"] == names,
                "Checkpoint input fingerprints/class order changed")
        expected_train = [ids[i] for i in train]
        expected_held = [ids[i] for i in held]
        require(checkpoint["train_sample_ids"] == config["ordered_train_sample_ids"] == expected_train and
                checkpoint["held_out_sample_ids"] == config["ordered_heldout_sample_ids"] == expected_held,
                "Producing-head sample membership changed")
        require((folder / "heldout_sample_ids.txt").read_text().splitlines() == expected_held, "Heldout IDs text mismatch")
        require(config["train_sessions"] == sorted(set(map(str, groups[train]))) and
                config["held_out_sessions"] == sorted(set(map(str, groups[held]))), "Producing-head sessions changed")
        require(config["training_samples"] == len(train) and config["held_out_samples"] == len(held), "Checkpoint sample counts")
        leakage += sum(str(groups[i]) in config["train_sessions"] for i in held)
        weights = pilot.positive_weights(torch.from_numpy(targets[train]))
        require(weights.tolist() == config["positive_weights"], "Weights not outer-training only")
        history = read_csv(folder / "training_history.csv")
        require([int(r["epoch"]) for r in history] == list(range(1, 21)), "Not exactly 20 fixed epochs")
        restored = pilot.LinearHead().to(device)
        restored.load_state_dict(checkpoint["model_state"], strict=True)
        require(pilot.state_hash(restored) == config["final_state_sha256"], "Reloaded head state mismatch")
        replay = pilot.predict(restored, features, held, device)
        saved = np.load(folder / "heldout_predictions.npy", allow_pickle=False)
        require(np.array_equal(saved, probabilities[held]), "Fold predictions do not match serialized full rows")
        max_diff = float(np.abs(replay-saved).max())
        require(np.allclose(replay, saved, atol=REPLAY_ATOL, rtol=REPLAY_RTOL), "Reload probability replay failed")
        replay_rows.append(dict(fold=f, maximum_absolute_difference=max_diff, bitwise_equal=bool(np.array_equal(replay, saved)),
                                atol=REPLAY_ATOL, rtol=REPLAY_RTOL, passed=True))
    require(leakage == 0, "Producing-head session leakage")
    matrix = np.load(ROOT / "oof_pred_probs_full_v1.npy", allow_pickle=False)
    require(np.array_equal(matrix, probabilities), "NPY round trip mismatch")
    csv_rows = read_csv(ROOT / "oof_predictions_full_v1.csv")
    pilot.verify_alignment(ids, [r["sample_id"] for r in csv_rows])
    expected_columns = ["sample_id", "video", "session_id", "held_out_fold"] + ["prob_"+name for name in names]
    require(list(csv_rows[0]) == expected_columns, "Probability column order mismatch")
    reconstructed = np.asarray([[float(r["prob_"+name]) for name in names] for r in csv_rows], dtype=np.float32)
    require(np.array_equal(reconstructed, probabilities), "CSV probabilities differ from NPY")
    expected_fold = np.empty(len(ids), dtype=int)
    for f, (_, held) in enumerate(folds):
        expected_fold[held] = f
    for i, row in enumerate(csv_rows):
        require(row["video"] == population[i]["video"] and row["session_id"] == str(groups[i]) and
                int(row["held_out_fold"]) == int(expected_fold[i]), "CSV row membership mismatch")
    return dict(sample_count=len(ids), class_count=23, probability_shape=list(probabilities.shape),
                session_leakage_violations=leakage, missing_predictions=int((coverage == 0).sum()),
                duplicate_predictions=int((coverage > 1).sum()), duplicate_sample_ids=len(ids)-len(set(ids)),
                nan_or_inf=int((~np.isfinite(probabilities)).sum()),
                probabilities_outside_0_1=int(((probabilities < 0) | (probabilities > 1)).sum()),
                coverage_counts_equal=True, native_class_order_verified=True, csv_npy_alignment_pass=True,
                mask_alignment_pass=True, serialized_head_replay_pass=True, reload_checks=replay_rows)


def full_report(prep, composition, rows, summaries, diagnostics, readiness, raw_check, source_count, elapsed):
    lines = ["# Full ChimpACT session-grouped OOF report", "",
             "## Population", "",
             "44,668 official-training samples; 127 videos; 19 parent sessions; 23 native ChimpACT classes. "
             "The validated [44668,1024] frozen feature tensor was reused; no feature extraction or PriVi execution occurred.", "",
             f"All corrected targets were independently checked against raw JSON: moving={raw_check['raw_moving_positives']}; "
             f"truly empty samples={raw_check['true_empty_behavior_samples']}; no dropped raw ID 0 or class shift.", "",
             "## Fold-design decision", "",
             "**4 GroupKFold folds**, selected and locked before fitting. See OOF_FOLD_DESIGN_REPORT.md for the complete 3/4/5 comparison. "
             "All attain the unavoidable zero-positive support bound; four folds uniquely has no avoidable conservative support gaps "
             "and the fewest masked sample/class pairs. No model scores were used. The earlier structural-only 5-fold files are preserved "
             "under previous_structural_design_v1/ with SHA-256 records.", "",
             "| Folds | Zero-positive combos (unavoidable) | Avoidable conservative gaps | Masked sample/class pairs |",
             "|---|---:|---:|---:|"]
    for s in prep["design_summaries"]:
        lines.append(f"| {s['n_folds']} | {s['no_positive_class_fold_combinations']} | {s['avoidable_conservative_combinations']} | {s['masked_sample_class_pairs']} |")
    lines += ["", "## Final fold composition", "", "| Fold | Train samples / sessions | Held-out samples / sessions | Final training loss | Training seconds |",
              "|---|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['fold']} | {s['training_samples']} / {s['training_sessions']} | "
                     f"{s['held_out_samples']} / {s['held_out_sessions']} | {s['final_train_loss']:.6f} | {s['training_wall_seconds']:.2f} |")
    for c in composition:
        lines += ["", f"### Fold {c['fold']} session membership", "",
                  "Training: " + "; ".join(c["training_sessions"]) + ".", "",
                  "Held out: " + "; ".join(c["held_out_sessions"]) + "."]
    lines += ["", "## Rare-class support", "",
              "Begging and erection have no positive official-training examples. Aggressing, being begged from, taking object, "
              "losing object and displaying each occur in exactly one training session; their all-positive-session holdouts are inevitably unsupported.", "",
              f"Zero-positive class/fold combinations: **{readiness['no_positive_training_class_fold_count']}**. "
              f"Conservatively masked combinations (zero/one/two positive sessions): **{readiness['unsupported_class_fold_count']}**. "
              f"Masked sample/class entries: {readiness['masked_sample_class_pairs']:,}. All 23 probability columns remain.", "",
              "The conservative oof_class_supported_mask.npy is true only for >=3 positive training sessions and some negative examples. "
              "oof_class_has_training_examples_mask.npy separately distinguishes nonzero positive/negative example support. "
              "The stricter mask is intentional and differs from the pilot's less restrictive has-examples mask.", ""]
    for fold in range(prep["selected_folds"]):
        lines.append(f"- Fold {fold}: " + "; ".join(status + " = " + (", ".join(r["action"] for r in rows if r["fold"] == fold and r["support_status"] == status) or "none")
                     for status in ("NO_POSITIVE_TRAINING_SUPPORT", "ONE_POSITIVE_SESSION", "TWO_POSITIVE_SESSIONS")) + ".")
    lines += ["", "## Training", "",
              "Fresh LayerNorm(1024) -> Linear(1024,23), 25,623 parameters per fold. No old or pilot head initialization. "
              "20 fixed epochs; AdamW lr=3e-4, weight_decay=1e-3; batch=256; BCEWithLogitsLoss. "
              "Outer-training-only pos_weight=min(50, negatives/positives), neutral 1 for zero positives. Seeds 42+fold. "
              "FP32 heads on CUDA; deterministic algorithms; TF32 disabled. Held-out data only used after fitting for predictions/diagnostics. "
              "No early stopping, thresholding, calibration or hyperparameter/model selection.", "",
              f"Head fitting total {sum(s['training_wall_seconds'] for s in summaries):.2f} seconds; "
              f"whole training/verification stage including source hashing {elapsed:.2f} seconds.", "",
              "## Basic diagnostics", "",
              "| Fold | Probability min | Probability max | Probability mean |",
              "|---|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['fold']} | {s['probability_min']:.8g} | {s['probability_max']:.8g} | {s['probability_mean']:.8g} |")
    lines += ["", "Per-class mean predicted probability, outer-train and held-out label prevalence, and support status are recorded "
              "for every fold/class in fold_probability_diagnostics.csv. These are pipeline checks, not final project performance or selection scores.", "",
              "## OOF integrity", "",
              "| Check | Result |", "|---|---|",
              f"| Matrix | {readiness['probability_shape']} |",
              f"| Missing / duplicate predictions | {readiness['missing_predictions']} / {readiness['duplicate_predictions']} |",
              f"| Session leakage violations | {readiness['session_leakage_violations']} |",
              f"| NaN/Inf / values outside [0,1] | {readiness['nan_or_inf']} / {readiness['probabilities_outside_0_1']} |",
              "| Population / targets / features / predictions | 44,668 each, exact ordered unique IDs |",
              "| Class order | verified all 23; 0=moving, 22=displaying |",
              "| CSV / NPY / fold predictions / masks | aligned; exact round trips |",
              f"| Saved-head reload | all {prep['selected_folds']} heads independently reloaded; atol={REPLAY_ATOL}, rtol={REPLAY_RTOL} |", ""]
    for check in readiness["reload_checks"]:
        lines.append(f"- Fold {check['fold']} replay: max absolute difference={check['maximum_absolute_difference']}; bitwise identical={check['bitwise_equal']}.")
    lines += ["", f"Source integrity: **{source_count:,} protected SHA-256 checks passed**. "
              "Includes raw videos/JSON, original artifacts/audits/pilot and all existing feature extraction files. "
              "Only the eight explicitly superseded structural outputs were replaced after byte-for-byte archival; source and feature files were not modified.", "",
              "Checkpoints/configs contain exact ordered train/heldout IDs, session lists, settings, loss weights and class/feature/target/fold fingerprints. "
              "Run/environment and output fingerprints are in head_oof_provenance.json. Hard gates and mask policy are in CLEANLAB_READINESS.json.", "",
              "## Limitations", "",
              "1. OOF guarantees separation at the supervised-head parent-session level, not biological identity or all pretraining stages.",
              "2. PriVi remains a fixed pretrained feature extractor; existing embeddings include documented historical FP32/FP16 provenance.",
              "3. PriVi pretraining provenance does not establish complete ChimpACT session exclusion from encoder training.",
              "4. Rare/unsupported classes cannot support strong automatic label-error conclusions; masks must accompany any downstream review.",
              "5. Weighted-BCE independent sigmoids are not guaranteed calibrated posterior probabilities; no calibration was performed. Any later calibration must itself be leakage-safe.",
              "6. Official validation/test remain untouched and were not used for fitting, model selection or calibration. Split-file video names were read only to check training membership.",
              "7. Readiness means OOF artifact integrity passed, not proof every class is learnable or that Cleanlab will identify true annotation errors.", "",
              "## Final verdict", "", "READY FOR CLEANLAB" if readiness["ready"] else "NOT READY FOR CLEANLAB", "",
              "STOPPED. Cleanlab not installed/run; no suspicious-label ranking, relabelling, sample removal, clean_v1 or baseline retraining.", ""]
    return "\n".join(lines)


def train():
    require(not (ROOT / "fold_artifacts").exists(), "Fold artifacts already exist; refusing overwrite/retraining")
    require(not (ROOT / "oof_pred_probs_full_v1.npy").exists(), "Full predictions already exist")
    started = time.perf_counter()
    features, targets, ids, population, groups, names, hashes, raw_check = load_inputs()
    prep, folds, rows, fold_ids = checked_preparation(hashes, ids, groups, targets, names)
    snapshot = json.loads((ROOT / "head_oof_source_integrity_before.json").read_text())
    print("Checking protected source fingerprints before training", flush=True)
    verify_sources(snapshot)
    fingerprints = prep["fingerprints"]
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # CPU indexing/thread startup can dominate this tiny head; fixed modest count.
    torch.set_num_threads(4)
    probabilities = np.full((len(ids), 23), np.nan, dtype=np.float32)
    truth = torch.from_numpy(targets)
    coverage = np.zeros(len(ids), dtype=np.int64)
    summaries = []
    for fold, (train_indices, held) in enumerate(folds):
        require(np.all(coverage[held] == 0), "Attempt to predict a sample twice")
        prediction, summary = train_one_fold(features, truth, ids, groups, names, fingerprints,
                                             fold, train_indices, held, device)
        probabilities[held] = prediction
        coverage[held] += 1
        summaries.append(summary)
    require(np.all(coverage == 1), "Missing/duplicate actual predictions")
    pilot.validate_probabilities(probabilities, len(ids))
    write_npy("oof_pred_probs_full_v1.npy", probabilities)
    prediction_rows = [dict(sample_id=sid, video=row["video"], session_id=row["session_id"], held_out_fold=int(fold_ids[i]),
                            **{"prob_"+name: float(probabilities[i, j]) for j, name in enumerate(names)})
                       for i, (sid, row) in enumerate(zip(ids, population))]
    write_csv("oof_predictions_full_v1.csv", prediction_rows)
    diagnostics = []
    for r in rows:
        held = folds[r["fold"]][1]
        j = r["model_class_index"]
        diagnostics.append(dict(fold=r["fold"], model_class_index=j, action=names[j], support_status=r["support_status"],
                                mean_predicted_probability=float(probabilities[held, j].mean()),
                                training_label_prevalence=r["training_positives"]/r["train_samples"],
                                heldout_label_prevalence=r["held_out_positives"]/r["held_out_samples"],
                                training_positives=r["training_positives"], heldout_positives=r["held_out_positives"],
                                positive_training_sessions=r["positive_training_sessions"]))
    write_csv("fold_probability_diagnostics.csv", diagnostics)
    write_csv("fold_training_summary.csv", summaries)
    print("Reloading every saved head and comparing serialized held-out predictions", flush=True)
    readiness = replay_and_verify(features, targets, ids, population, groups, names, fingerprints, folds, probabilities, device)
    checked_preparation(hashes, ids, groups, targets, names)
    print("Rechecking protected sources after head fitting and OOF serialization", flush=True)
    verify_sources(snapshot)
    # Verify preserved structural files against their pre-replacement hashes too.
    for record in json.loads((ROOT / "previous_structural_design_v1/PRESERVATION.json").read_text()):
        require(sha256(record["preserved_path"]) == record["sha256"], "Preserved old design changed")
    write_json("head_oof_source_integrity_after.json", dict(passed=True, protected_sha256_count=len(snapshot),
                feature_extraction_artifacts_modified=False, source_files_modified=False,
                preserved_structural_files=len(DESIGN_FILES), source_snapshot_hash=sha256(ROOT / "head_oof_source_integrity_before.json")))
    supported = np.load(ROOT / "oof_class_supported_mask.npy", allow_pickle=False)
    readiness.update(ready=True, selected_outer_folds=len(folds), videos=len({r["video"] for r in population}),
                     sessions=len(set(groups)), unsupported_class_fold_count=sum(r["support_status"] != "SUPPORTED" for r in rows),
                     no_positive_training_class_fold_count=sum(r["support_status"] == "NO_POSITIVE_TRAINING_SUPPORT" for r in rows),
                     masked_sample_class_pairs=int((~supported).sum()),
                     unsupported_definition="conservative: zero, one, or two positive training sessions (or no negatives)",
                     support_mask_required_for_downstream_automatic_conclusions=True,
                     weighted_bce_scores_calibrated=False, source_integrity_pass=True,
                     privi_executed=False, privi_finetuned=False, old_heads_reused=False,
                     official_val_test_used_for_fitting_or_model_selection=False, cleanlab_run=False,
                     **fingerprints)
    write_json("CLEANLAB_READINESS.json", readiness)
    composition = json.loads((ROOT / "fold_composition.json").read_text())
    design = json.loads((ROOT / "fold_design_v1.json").read_text())
    report_prep = dict(prep, design_summaries=design["summaries"])
    elapsed = time.perf_counter()-started
    write_text("FULL_OOF_REPORT.md", full_report(report_prep, composition, rows, summaries, diagnostics,
                                               readiness, raw_check, len(snapshot), elapsed))
    outputs = ["oof_pred_probs_full_v1.npy", "oof_predictions_full_v1.csv", "oof_fold_assignment.csv",
               "oof_class_supported_mask.npy", "oof_class_has_training_examples_mask.npy", "fold_class_support.csv",
               "fold_probability_diagnostics.csv", "fold_training_summary.csv", "CLEANLAB_READINESS.json", "FULL_OOF_REPORT.md"]
    outputs += [str(p.relative_to(ROOT)) for p in (ROOT / "fold_artifacts").rglob("*") if p.is_file()]
    write_json("head_oof_provenance.json", dict(completed_utc=datetime.now(timezone.utc).isoformat(),
                git_revision=pilot.git("rev-parse", "HEAD"), git_status=pilot.git("status", "--short"),
                python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda, sklearn=sklearn.__version__,
                numpy=np.__version__, gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                device=str(device), cpu_threads=torch.get_num_threads(), deterministic_algorithms=True,
                tf32=False, settings=SETTINGS, seeds=[42+f for f in range(len(folds))],
                input_fingerprints=fingerprints, output_sha256={f: sha256(ROOT / f) for f in outputs},
                stage_wall_seconds=elapsed, priVi_executed=False, cleanlab_run=False,
                protected_sources_verified=len(snapshot), prior_design_preserved=True))
    print("\nChimpACT full session-grouped OOF complete.\n"
          f"\nOfficial-training samples: {len(ids)}\nVideos: {readiness['videos']}\nSessions: {len(set(groups))}\nNative classes: 23\n"
          f"\nSelected outer folds: {len(folds)}\n\nOOF matrix:\nshape: {len(ids)} x 23\n"
          f"missing predictions: {readiness['missing_predictions']}\nduplicate predictions: {readiness['duplicate_predictions']}\n"
          f"session leakage violations: {readiness['session_leakage_violations']}\nNaN/Inf: {readiness['nan_or_inf']}\n"
          f"probabilities outside [0,1]: {readiness['probabilities_outside_0_1']}\n"
          f"\nUnsupported class/fold combinations: {readiness['unsupported_class_fold_count']} conservative; "
          f"{readiness['no_positive_training_class_fold_count']} zero-positive\n"
          "\nPriVi executed: NO\nPriVi fine-tuned: NO\nOld heads reused: NO\nOfficial val/test used: NO\n"
          "Cleanlab run: NO\nSource files modified: NO\n\nStatus:\nREADY FOR CLEANLAB\n\nReport:\n"
          + str(ROOT / "FULL_OOF_REPORT.md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        train()


if __name__ == "__main__":
    main()
