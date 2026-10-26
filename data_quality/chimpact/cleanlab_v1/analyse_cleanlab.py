"""Read-only-source ChimpACT multilabel Cleanlab analysis and temporal review pack.

Run from the project venv; only new cleanlab_v1 outputs are written. No training,
probability transforms/calibration, target changes, source edits or cleaned data.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import html
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
INPUT = ROOT.parent / "full_oof_v1"
import cleanlab
from cleanlab.multilabel_classification import filter as ml_filter
from cleanlab.multilabel_classification import rank as ml_rank
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm import tqdm

NATIVE_NAMES = (
    "moving", "climbing", "resting", "sleeping", "solitary object playing",
    "eating", "manipulating object", "grooming", "being groomed", "aggressing",
    "embracing", "begging", "being begged from", "taking object", "losing object",
    "carrying", "being carried", "nursing", "being nursed", "playing", "touching",
    "erection", "displaying",
)
FILTER_KWARGS = dict(filter_by="prune_by_noise_rate", frac_noise=1.0,
                     min_examples_per_class=1, return_indices_ranked_by=None,
                     n_jobs=1, verbose=False, low_memory=False)
SCORE_KWARGS = dict(method="self_confidence", adjust_pred_probs=False)
AGGREGATOR = dict(method="exponential_moving_average", alpha=0.8)
REVIEW_COUNT = 250
DECISIONS = ("CORRECT_LABEL", "CONFIRMED_LABEL_ERROR", "POSSIBLE_LABEL_ERROR",
             "AMBIGUOUS", "MODEL_ERROR", "INSUFFICIENT_CONTEXT")
SOURCE_DOCS = (
    "https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/filter.html",
    "https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/rank.html",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def destination(relative):
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe output path")
    path = (ROOT / rel).resolve()
    require(path.is_relative_to(ROOT.resolve()) and path != ROOT.resolve(), "Output escapes analysis directory")
    require(not path.exists(), f"Refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(relative, data):
    with destination(relative).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_text(relative, data):
    with destination(relative).open("x", encoding="utf-8") as stream:
        stream.write(data)


def write_csv(relative, rows, fields=None):
    require(bool(rows) or fields is not None, f"No schema for empty output: {relative}")
    with destination(relative).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_npy(relative, values):
    with destination(relative).open("xb") as stream:
        np.save(stream, values, allow_pickle=False)


def encoded(values):
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def labels_from_targets(targets):
    require(targets.ndim == 2 and np.isin(targets, [0, 1]).all(), "Expected multi-hot labels")
    return [np.flatnonzero(row).tolist() for row in targets]


def check_probabilities(probabilities, shape):
    require(probabilities.shape == shape, "Probability shape mismatch")
    require(np.isfinite(probabilities).all(), "Nonfinite probabilities")
    require(((probabilities >= 0) & (probabilities <= 1)).all(), "Probabilities outside [0,1]")


def inspect_api():
    functions = (ml_filter.find_label_issues, ml_filter.find_multilabel_issues_per_class,
                 ml_rank.get_label_quality_scores, ml_rank.get_label_quality_scores_per_class)
    evidence = []
    for function in functions:
        file = Path(inspect.getfile(function))
        evidence.append(dict(function=f"{function.__module__}.{function.__name__}",
                             signature=str(inspect.signature(function)), installed_source=str(file),
                             installed_source_sha256=sha256(file)))
    for key in FILTER_KWARGS:
        require(key in inspect.signature(ml_filter.find_multilabel_issues_per_class).parameters,
                f"Incompatible installed Cleanlab filter API: missing {key}")
    require("aggregator_kwargs" in inspect.signature(ml_rank.get_label_quality_scores).parameters,
            "Incompatible multilabel ranking API")
    return evidence


def validate_inputs():
    ready = json.loads((INPUT / "CLEANLAB_READINESS.json").read_text())
    require(ready["ready"] and ready["session_leakage_violations"] == 0, "OOF not ready")
    provenance = json.loads((INPUT / "head_oof_provenance.json").read_text())
    # Recheck every serialized OOF output, not just trust the prior PASS.
    for relative, expected in provenance["output_sha256"].items():
        require(sha256(INPUT / relative) == expected, f"OOF artifact hash mismatch: {relative}")
    for key, filename in dict(target_hash="corrected_targets_full_v1.pt", target_csv_hash="corrected_targets_full_v1.csv",
                              class_order_hash="class_order_v1.json", population_hash="official_training_population.csv",
                              feature_hash="features/full_training_features_v1.pt", feature_index_hash="features/feature_index.csv").items():
        require(sha256(INPUT / filename) == ready[key], f"Input hash mismatch: {filename}")
    classes = json.loads((INPUT / "class_order_v1.json").read_text())
    names = classes["class_names"]
    require(tuple(names) == NATIVE_NAMES and classes["model_indices"] == list(range(23)) and
            classes["action_list_ids"] == list(range(1, 24)), "Native class namespace/order mismatch")
    target_file = torch.load(INPUT / "corrected_targets_full_v1.pt", weights_only=True, map_location="cpu")
    ids = target_file["sample_ids"]
    targets = target_file["targets"].numpy()
    probabilities = np.load(INPUT / "oof_pred_probs_full_v1.npy", allow_pickle=False)
    mask = np.load(INPUT / "oof_class_supported_mask.npy", allow_pickle=False)
    require(targets.shape == (44668, 23) and np.isin(targets, [0, 1]).all(), "Invalid native targets")
    require(len(ids) == 44668 == len(set(ids)), "Sample IDs not 44668 unique values")
    require(target_file["class_names"] == names and target_file["target_version"] == classes["target_version"], "Target class contract mismatch")
    check_probabilities(probabilities, targets.shape)
    require(mask.dtype == bool and mask.shape == targets.shape, "Support mask shape/dtype mismatch")
    population = read_csv(INPUT / "official_training_population.csv")
    target_rows = read_csv(INPUT / "corrected_targets_full_v1.csv")
    prediction_rows = read_csv(INPUT / "oof_predictions_full_v1.csv")
    assignments = read_csv(INPUT / "oof_fold_assignment.csv")
    index_rows = read_csv(INPUT / "features/feature_index.csv")
    for rows in (population, target_rows, prediction_rows, assignments, index_rows):
        require([r["sample_id"] for r in rows] == ids, "Ordered sample ID alignment failure")
    expected_columns = ["sample_id", "video", "session_id", "held_out_fold"] + ["prob_"+n for n in names]
    require(list(prediction_rows[0]) == expected_columns, "OOF CSV probability class order mismatch")
    csv_probabilities = np.asarray([[float(r["prob_"+n]) for n in names] for r in prediction_rows], np.float32)
    require(np.array_equal(csv_probabilities, probabilities), "OOF CSV/NPY mismatch")
    require([int(r["matrix_row"]) for r in index_rows] == list(range(len(ids))), "Feature matrix row order mismatch")
    fold_ids = np.asarray([int(r["held_out_fold"]) for r in assignments])
    require(set(fold_ids) == set(range(4)), "Unexpected outer folds")
    sessions = np.asarray([r["session_id"] for r in population])
    require(len(set(sessions)) == 19 and len({r["video"] for r in population}) == 127, "Population changed")
    for i, row in enumerate(target_rows):
        raw = json.loads(row["raw_behavior_ids"])
        require(all(type(r) is int and 0 <= r < 23 for r in raw), "Invalid raw ID")
        require(np.flatnonzero(targets[i]).tolist() == sorted(set(raw)), "Raw/model conversion mismatch")
        require(json.loads(row["corrected_model_indices"]) == sorted(set(raw)) and
                json.loads(row["corrected_action_names"]) == [names[r] for r in sorted(set(raw))], "Corrected label metadata differs")
        for other in (population[i], assignments[i], prediction_rows[i]):
            require(row["video"] == other["video"] and row["session_id"] == other["session_id"], "Row identity mismatch")
        require(int(prediction_rows[i]["held_out_fold"]) == fold_ids[i], "Producing fold mismatch")
        require(row["session_id"] == row["video"].rsplit("_clip_", 1)[0], "Parent-session grouping mismatch")
        # Official-training provenance is locked and hashed in full_oof_v1; do not load val/test.
        require(Path(row["source_video_path"]).is_file() and Path(row["source_annotation"]).is_file(), "Referenced source missing")
    support = read_csv(INPUT / "fold_class_support.csv")
    require(len(support) == 4*23, "Support table must have exactly 92 rows")
    support_lookup = {}
    expected_mask = np.zeros_like(mask)
    expected_has_examples = np.zeros_like(mask)
    for row in support:
        f, j = int(row["fold"]), int(row["model_class_index"])
        require((f, j) not in support_lookup and row["action"] == names[j], "Support table duplicate/order mismatch")
        support_lookup[f, j] = row["support_status"]
        train, held = fold_ids != f, fold_ids == f
        pos, neg = int(targets[train, j].sum()), int(train.sum()-targets[train, j].sum())
        ps = len(set(sessions[train & (targets[:, j] == 1)]))
        status = ("NO_POSITIVE_TRAINING_SUPPORT" if pos == 0 else "NO_NEGATIVE_TRAINING_SUPPORT" if neg == 0 else
                  "ONE_POSITIVE_SESSION" if ps == 1 else "TWO_POSITIVE_SESSIONS" if ps == 2 else "SUPPORTED")
        require(row["support_status"] == status and int(row["training_positives"]) == pos and
                int(row["positive_training_sessions"]) == ps, "Support table disagrees with producing training samples")
        require(int(row["held_out_positives"]) == int(targets[held, j].sum()), "Held-out support count mismatch")
        expected_mask[held, j] = status == "SUPPORTED"
        expected_has_examples[held, j] = pos > 0 and neg > 0
    require(np.array_equal(mask, expected_mask), "Conservative support mask does not align with OOF rows/classes")
    require(np.array_equal(np.load(INPUT / "oof_class_has_training_examples_mask.npy"), expected_has_examples), "Example support mask mismatch")
    for f in range(4):
        config = json.loads((INPUT / f"fold_artifacts/fold_{f}/config.json").read_text())
        train, held = fold_ids != f, fold_ids == f
        require(config["ordered_train_sample_ids"] == [s for s, b in zip(ids, train) if b] and
                config["ordered_heldout_sample_ids"] == [s for s, b in zip(ids, held) if b], "Producing head ID membership mismatch")
        require(config["train_sessions"] == sorted(set(sessions[train])) and
                config["held_out_sessions"] == sorted(set(sessions[held])) and
                not set(config["train_sessions"]) & set(sessions[held]), "Session leakage in producing head")
    # Currently the strict mask excludes the same seven classes in all rows.
    require(np.all(mask == mask[0]), "Support pattern changed: review mask-aware aggregation methodology before continuing")
    require(int(mask[0].sum()) == 16, "Supported class count changed")
    evidence = dict(passed=True, samples=len(ids), classes=23, videos=127, sessions=19,
                    probability_shape=list(probabilities.shape), support_mask_shape=list(mask.shape),
                    duplicate_ids=0, missing_predictions=0, session_leakage_violations=0,
                    probability_source=str(INPUT / "oof_pred_probs_full_v1.npy"),
                    native_columns_verified=names, row_alignment_verified=True,
                    moving_positives=int(targets[:, 0].sum()), true_empty_samples=int((targets.sum(1) == 0).sum()),
                    supported_native_indices=np.flatnonzero(mask[0]).tolist(),
                    masked_class_fold_combinations=sum(s != "SUPPORTED" for s in support_lookup.values()),
                    source_ooF_output_hashes_checked=len(provenance["output_sha256"]))
    return targets, probabilities, ids, target_rows, fold_ids, sessions, names, mask, support_lookup, evidence


def protected_paths(rows):
    previous = json.loads((INPUT / "head_oof_source_integrity_before.json").read_text())
    paths = {Path(p).resolve() for p in previous}
    paths |= {p.resolve() for p in INPUT.rglob("*") if p.is_file()}
    paths |= {Path(r[k]).resolve() for r in rows for k in ("source_video_path", "source_annotation")}
    require(all(not p.is_relative_to(ROOT) for p in paths), "New analysis output in protected input list")
    return sorted(paths)


def snapshot_sources(paths):
    return {str(p): dict(bytes=p.stat().st_size, sha256=sha256(p))
            for p in tqdm(paths, desc="Fingerprinting sources", unit="files", mininterval=2)}


def verify_sources(snapshot):
    for path, before in tqdm(snapshot.items(), desc="Verifying unchanged sources", unit="files", mininterval=2):
        require(Path(path).is_file() and Path(path).stat().st_size == before["bytes"] and sha256(path) == before["sha256"],
                f"Protected source modified: {path}")


def analyse(targets, probabilities, mask):
    labels = labels_from_targets(targets)
    before_targets = targets.copy()
    before_probabilities = probabilities.copy()
    captured = []
    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always")
        class_scores = ml_rank.get_label_quality_scores_per_class(labels, probabilities, **SCORE_KWARGS)
        overall_scores = ml_rank.get_label_quality_scores(labels, probabilities, **SCORE_KWARGS, aggregator_kwargs=AGGREGATOR)
        issues = ml_filter.find_multilabel_issues_per_class(labels, probabilities, **FILTER_KWARGS)
        require(issues.shape == targets.shape and issues.dtype == bool, "Unexpected installed per-class issue API output")
        # Independent public multi-label example flag confirms any-class semantics.
        example_flags = ml_filter.find_label_issues(labels, probabilities, **FILTER_KWARGS)
        require(np.array_equal(example_flags, issues.any(1)), "Example/per-class Cleanlab flag mismatch")
        # Evidence-only projection, NOT target relabelling: retain exact native IDs
        # everywhere outside this library call; save the local->native map.
        require(np.all(mask == mask[0]), "Variable support needs a reviewed aggregation strategy")
        native_indices = np.flatnonzero(mask[0])
        supported_scores = ml_rank.get_label_quality_scores(
            labels_from_targets(targets[:, native_indices]), probabilities[:, native_indices],
            **SCORE_KWARGS, aggregator_kwargs=AGGREGATOR)
        for item in warning_records:
            captured.append(dict(category=item.category.__name__, message=str(item.message),
                                 source_file=item.filename, line=item.lineno))
    require(np.array_equal(targets, before_targets) and np.array_equal(probabilities, before_probabilities), "Cleanlab altered caller inputs")
    for scores, shape in ((class_scores, targets.shape), (overall_scores, (len(targets),)), (supported_scores, (len(targets),))):
        check_probabilities(scores, shape)
    eligible_issues = issues & mask
    unsupported_issues = issues & ~mask
    return dict(class_scores=class_scores, overall_scores=overall_scores, supported_scores=supported_scores,
                issues=issues, example_flags=example_flags, eligible_issues=eligible_issues,
                unsupported_issues=unsupported_issues, eligible_flags=eligible_issues.any(1), warnings=captured)


def ranked_indices(scores, ids, eligible=None):
    indices = range(len(ids)) if eligible is None else np.flatnonzero(eligible).tolist()
    return sorted(indices, key=lambda i: (float(scores[i]), ids[i]))


def issue_direction(given_target):
    # Descriptive given-target polarity, NOT a semantic error type inferred by Cleanlab.
    return "GIVEN_POSITIVE_FLAG" if given_target else "GIVEN_ABSENCE_FLAG"


def save_rankings(targets, probabilities, ids, rows, fold_ids, names, mask, support_lookup, result):
    order = ranked_indices(result["overall_scores"], ids)
    primary = ranked_indices(result["supported_scores"], ids, result["eligible_flags"])
    raw_ranks = np.empty(len(ids), int)
    for rank, i in enumerate(order, 1):
        raw_ranks[i] = rank
    primary_ranks = {i: rank for rank, i in enumerate(primary, 1)}
    examples, priorities = [], []
    for rank, i in enumerate(order, 1):
        examples.append(dict(rank=rank, sample_id=ids[i], video=rows[i]["video"], frame=int(rows[i]["frame_index"]),
                             session_id=rows[i]["session_id"], held_out_fold=int(fold_ids[i]),
                             given_labels=encoded([names[j] for j in np.flatnonzero(targets[i])]),
                             given_native_class_indices=encoded(np.flatnonzero(targets[i]).tolist()),
                             label_quality_score=float(result["overall_scores"][i]),
                             flagged=bool(result["example_flags"][i]),
                             supported_flagged_class_count=int(result["eligible_issues"][i].sum()),
                             unsupported_flagged_class_count=int(result["unsupported_issues"][i].sum()),
                             eligible_flagged=bool(result["eligible_flags"][i]),
                             supported_label_quality_score=float(result["supported_scores"][i]),
                             primary_review_rank=primary_ranks.get(i, "")))
    write_csv("cleanlab_example_ranking.csv", examples)
    flagged_pairs = np.argwhere(result["issues"])
    pair_order = sorted(flagged_pairs.tolist(), key=lambda pair: (float(result["class_scores"][tuple(pair)]), ids[pair[0]], pair[1]))
    pair_rows = []
    for rank, (i, j) in enumerate(pair_order, 1):
        pair_rows.append(dict(rank=rank, sample_id=ids[i], class_index=j, class_name=names[j],
                              given_target=int(targets[i, j]), oof_probability=float(probabilities[i, j]),
                              cleanlab_issue_score=float(result["class_scores"][i, j]),
                              support_status=support_lookup[int(fold_ids[i]), j],
                              eligible_for_review=bool(mask[i, j]),
                              reason="" if mask[i, j] else "INSUFFICIENT_OOF_CLASS_SUPPORT",
                              issue_direction=issue_direction(targets[i, j]),
                              score_direction="LOWER_MORE_SUSPICIOUS", video=rows[i]["video"],
                              frame=int(rows[i]["frame_index"]), session_id=rows[i]["session_id"],
                              held_out_fold=int(fold_ids[i])))
    pair_fields = ["rank", "sample_id", "class_index", "class_name", "given_target", "oof_probability",
                   "cleanlab_issue_score", "support_status", "eligible_for_review", "reason", "issue_direction",
                   "score_direction", "video", "frame", "session_id", "held_out_fold"]
    write_csv("cleanlab_class_issue_ranking.csv", pair_rows, pair_fields)
    tier1, tier2 = max(1, math.ceil(len(primary)*.10)), max(1, math.ceil(len(primary)*.50))
    priority_order = primary + [i for i in order if not result["eligible_flags"][i]]
    selected = primary[:REVIEW_COUNT]
    for i in priority_order:
        rank = primary_ranks.get(i)
        tier = ("TIER_1" if rank <= tier1 else "TIER_2" if rank <= tier2 else "TIER_3") if rank is not None else (
            "SECONDARY_UNSUPPORTED_ONLY" if result["example_flags"][i] else "NOT_FLAGGED")
        priorities.append(dict(primary_review_rank=rank if rank is not None else "", sample_id=ids[i],
                               video=rows[i]["video"], frame=int(rows[i]["frame_index"]),
                               session_id=rows[i]["session_id"], held_out_fold=int(fold_ids[i]),
                               priority_tier=tier, eligible_for_primary_review=rank is not None,
                               selected_for_manual_pack=i in selected,
                               supported_label_quality_score=float(result["supported_scores"][i]),
                               all_class_label_quality_score=float(result["overall_scores"][i]),
                               all_class_rank=int(raw_ranks[i]),
                               supported_flagged_classes=encoded([names[j] for j in np.flatnonzero(result["eligible_issues"][i])]),
                               unsupported_flagged_classes=encoded([names[j] for j in np.flatnonzero(result["unsupported_issues"][i])])))
    write_csv("review_priority.csv", priorities)
    write_json("ranking_policy.json", dict(full_quality_api="cleanlab.multilabel_classification.rank.get_label_quality_scores",
                class_issue_api="cleanlab.multilabel_classification.filter.find_multilabel_issues_per_class",
                filter_kwargs=FILTER_KWARGS, score_kwargs=SCORE_KWARGS, aggregator_kwargs=AGGREGATOR,
                original_targets_unchanged=True, all_native_columns_retained=True,
                all_class_ranking="ascending full 23-class quality; unsupported evidence diagnostic only",
                primary_ranking="samples with >=1 supported Cleanlab pair flag, ascending supported-only Cleanlab quality, sample_id tie break",
                supported_evidence_projection=[dict(local_index=k, native_index=int(j), class_name=names[j])
                                               for k, j in enumerate(np.flatnonzero(mask[0]))],
                projection_is_not_a_ground_truth_mask=True,
                tier_policy="eligible rank quantiles: first 10%, next 40%, remaining 50%; never deletion",
                manual_pack_selection="first min(250, eligible flagged samples), unique sample IDs",
                issue_direction="descriptive polarity of given_target only; API does not infer semantic error categories",
                lower_quality_is_more_suspicious=True, calibration=False, manual_probability_thresholds=False))
    return selected, raw_ranks, primary_ranks


def summaries(targets, rows, fold_ids, sessions, names, mask, result):
    class_rows = []
    for j, name in enumerate(names):
        eligible = result["eligible_issues"][:, j]
        unsupported = result["unsupported_issues"][:, j]
        denominator = int(mask[:, j].sum())
        class_rows.append(dict(class_index=j, class_name=name, given_positive_samples=int(targets[:, j].sum()),
                               given_positive_prevalence=float(targets[:, j].mean()),
                               eligible_sample_class_pairs=denominator, raw_flagged_pairs=int(result["issues"][:, j].sum()),
                               eligible_flagged_pairs=int(eligible.sum()), unsupported_flagged_pairs=int(unsupported.sum()),
                               eligible_flag_rate=float(eligible.sum()/denominator) if denominator else "",
                               eligible_given_positive_flags=int((eligible & (targets[:, j] == 1)).sum()),
                               eligible_given_absence_flags=int((eligible & (targets[:, j] == 0)).sum()),
                               positive_parent_sessions=len(set(sessions[targets[:, j] == 1])),
                               unsupported_reason="" if denominator else "INSUFFICIENT_OOF_CLASS_SUPPORT"))
    write_csv("cleanlab_summary_by_class.csv", class_rows)
    global_rate = float(result["eligible_flags"].mean())
    def grouped(values, label):
        output = []
        for value in sorted(set(values)):
            take = values == value
            rate = float(result["eligible_flags"][take].mean())
            output.append({label: str(value), "samples": int(take.sum()),
                           "population_share": float(take.mean()),
                           "raw_flagged_samples": int(result["example_flags"][take].sum()),
                           "eligible_flagged_samples": int(result["eligible_flags"][take].sum()),
                           "eligible_flag_rate": rate,
                           "eligible_flag_share": float(result["eligible_flags"][take].sum()/max(1, result["eligible_flags"].sum())),
                           "rate_ratio_to_population": rate/global_rate if global_rate else "",
                           "eligible_flagged_pairs": int(result["eligible_issues"][take].sum()),
                           "unsupported_flagged_pairs": int(result["unsupported_issues"][take].sum()),
                           "mean_all_class_quality": float(result["overall_scores"][take].mean()),
                           "mean_supported_quality": float(result["supported_scores"][take].mean())})
        return output
    session_rows = grouped(sessions, "session_id")
    fold_rows = grouped(fold_ids, "held_out_fold")
    write_csv("cleanlab_summary_by_session.csv", session_rows)
    write_csv("cleanlab_summary_by_fold.csv", fold_rows)
    score_distribution = []
    for kind in ("overall_scores", "supported_scores"):
        for quantile in (0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1):
            score_distribution.append(dict(score=kind, quantile=quantile, value=float(np.quantile(result[kind], quantile))))
    write_csv("label_quality_score_distribution.csv", score_distribution)
    return class_rows, session_rows, fold_rows


def font(size=21, bold=False):
    path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def wrap_lines(text, draw, selected_font, width):
    lines = []
    current = ""
    for word in text.split():
        # Split long sample IDs as well as whitespace-delimited text.
        if draw.textlength(word, font=selected_font) > width:
            if current:
                lines.append(current)
                current = ""
            chunk = ""
            for char in word:
                if draw.textlength(chunk+char, font=selected_font) > width:
                    lines.append(chunk)
                    chunk = char
                else:
                    chunk += char
            current = chunk
        elif not current or draw.textlength(current+" "+word, font=selected_font) <= width:
            current = (current+" "+word).strip()
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def raw_video_index(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    images = {image["id"]: image for image in payload["images"]}
    index = {}
    for annotation in payload["annotations"]:
        image = images[annotation["image_id"]]
        frame = int(Path(image["file_name"].replace("\\", "/")).stem)*10
        chimp = str(annotation.get("bbox_id_ori", "")).strip() or str(annotation["bbox_id"])
        key = (frame, chimp)
        require(key not in index, "Ambiguous raw annotation for temporal review")
        index[key] = dict(annotation, source_width=image["width"], source_height=image["height"])
    return index


def xyxy(annotation):
    x, y, w, h = map(float, annotation["bbox"])
    return [max(0.0, x), max(0.0, y), min(float(annotation.get("source_width", float("inf"))), x+w),
            min(float(annotation.get("source_height", float("inf"))), y+h)]


def temporal_indices(center, count):
    require(0 <= center < count, "Centre frame outside source video")
    return [min(count-1, max(0, center+offset)) for offset in range(-40, 41, 10)]


def render_strip(path, row, rank, raw_rank, probabilities, target, names, result, index, raw_annotations):
    center = int(row["frame_index"])
    capture = cv2.VideoCapture(row["source_video_path"])
    require(capture.isOpened(), f"Cannot open review video: {row['source_video_path']}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        require(np.isfinite(fps) and fps > 0 and frame_count > 0, "Invalid video metadata")
        frames = temporal_indices(center, frame_count)
        center_annotation = raw_annotations.get((center, row["chimp_id"]))
        require(center_annotation is not None, "Review centre has no raw chimp annotation")
        require(center_annotation["behaviors"] == json.loads(row["raw_behavior_ids"]), "Review label differs from raw centre annotation")
        require(np.allclose(xyxy(center_annotation), json.loads(row["bbox_xyxy"]), atol=1e-5, rtol=0), "Review box differs from target geometry")
        given = [names[j] for j in np.flatnonzero(target)]
        suspected = np.flatnonzero(result["eligible_issues"][index]).tolist()
        relevant = sorted(set(np.flatnonzero(target).tolist()) | set(suspected))
        header = [f"HUMAN REVIEW {rank:03d} | candidate only, not a confirmed annotation error",
                  "Sample: " + row["sample_id"],
                  f"Video: {row['video']} | center frame {center} | t={center/fps:.3f}s | OOF fold {int(row['held_out_fold'])}",
                  "Given labels: " + (", ".join(given) or "[] (truly empty annotation)"),
                  f"Cleanlab full-23 quality {result['overall_scores'][index]:.6f} (raw rank {raw_rank}); "
                  f"supported-only quality {result['supported_scores'][index]:.6f} (primary rank {rank})",
                  "Supported flags: " + "; ".join(f"{names[j]} [{issue_direction(target[j])}, p={probabilities[j]:.4f}, "
                                                 f"quality={result['class_scores'][index,j]:.4f}]" for j in suspected),
                  "Given/flagged class OOF scores: " + "; ".join(f"{names[j]}={probabilities[j]:.4f}" for j in relevant)]
        small, title_font = font(21), font(24, True)
        dummy = ImageDraw.Draw(Image.new("RGB", (1440, 1)))
        header_lines = []
        for line in header:
            header_lines.extend(wrap_lines(line, dummy, small, 1392))
        header_height = 24+len(header_lines)*29
        tile_w, tile_h, image_h = 480, 330, 294
        output = Image.new("RGB", (1440, header_height+3*tile_h+120), "#10212e")
        draw = ImageDraw.Draw(output)
        for n, text in enumerate(header_lines):
            draw.text((24, 12+n*29), text, font=small, fill="white" if n else "#ffdc75")
        checks = []
        for tile, frame_index in enumerate(frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            # OpenCV reports next-frame position; demand exact indexed seeks.
            actual = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
            ok, bgr = capture.read()
            require(ok and bgr is not None and actual == frame_index, f"Failed exact review decode at frame {frame_index}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            width, height = image.size
            annotation = raw_annotations.get((frame_index, row["chimp_id"]))
            box = xyxy(annotation) if annotation is not None else json.loads(row["bbox_xyxy"])
            x1, y1, x2, y2 = box
            cx, cy = (x1+x2)/2, (y1+y2)/2
            # Context crop is a derivative only; source pixels/files unchanged.
            crop_w, crop_h = max(240.0, (x2-x1)*2.0), max(180.0, (y2-y1)*2.0)
            crop_w = max(crop_w, crop_h*(tile_w/image_h))
            crop_h = crop_w*(image_h/tile_w)
            left, top = max(0, int(cx-crop_w/2)), max(0, int(cy-crop_h/2))
            right, bottom = min(width, int(cx+crop_w/2)), min(height, int(cy+crop_h/2))
            require(right > left and bottom > top, "Empty review crop")
            cropped = image.crop((left, top, right, bottom)).resize((tile_w, image_h), Image.Resampling.LANCZOS)
            if annotation is not None:
                overlay = ImageDraw.Draw(cropped)
                mapped = [(x1-left)*tile_w/(right-left), (y1-top)*image_h/(bottom-top),
                          (x2-left)*tile_w/(right-left), (y2-top)*image_h/(bottom-top)]
                overlay.rectangle(mapped, outline="#00efff", width=3)
            tx, ty = (tile % 3)*tile_w, header_height+(tile//3)*tile_h
            output.paste(cropped, (tx, ty+36))
            color = "#ffdc75" if frame_index == center else "#e6eef4"
            label = f"{'CENTER | ' if frame_index == center else ''}f={frame_index} | {frame_index/fps:.2f}s"
            if annotation is None:
                label += " | no raw box"
            draw.text((tx+10, ty+4), label, font=small, fill=color)
            checks.append(dict(frame_index=frame_index, timestamp_seconds=frame_index/fps,
                               raw_box_present=annotation is not None, actual_decoded_frame=actual,
                               crop_xyxy=[left, top, right, bottom]))
        foot = ["Cyan box = same chimp ID in raw JSON at that exact frame, not a model detection. Frame 0 is valid.",
                "No raw box: context crop only; identity/visibility is not inferred. Boundary frames may repeat.",
                "Scores are uncalibrated. Use temporal context; request the original video if this strip is insufficient."]
        for n, line in enumerate(foot):
            draw.text((20, header_height+3*tile_h+12+n*31), line, font=small, fill="#cbd9e4")
        output.save(path, format="JPEG", quality=88, subsampling=0)
        with Image.open(path) as saved:
            saved.verify()
        return dict(source_video_path=row["source_video_path"], center_frame=center, timestamp_seconds=center/fps,
                    fps=fps, source_frame_count=frame_count, temporal_frames=checks,
                    width=output.width, height=output.height, bytes=path.stat().st_size, sha256=sha256(path))
    finally:
        capture.release()


def create_review_pack(selected, raw_ranks, targets, probabilities, ids, rows, fold_ids, names, result):
    manual, evidence, cached_annotations = [], [], {}
    for rank, i in enumerate(tqdm(selected, desc="Generating temporal review pack", unit="samples", mininterval=2), 1):
        row = dict(rows[i], held_out_fold=int(fold_ids[i]))
        if row["source_annotation"] not in cached_annotations:
            cached_annotations[row["source_annotation"]] = raw_video_index(row["source_annotation"])
        asset = f"manual_review/sample_{rank:04d}.jpg"
        proof = render_strip(destination(asset), row, rank, int(raw_ranks[i]), probabilities[i], targets[i], names,
                             result, i, cached_annotations[row["source_annotation"]])
        proof.update(sample_id=ids[i], review_rank=rank, asset=asset)
        evidence.append(proof)
        suspect = np.flatnonzero(result["eligible_issues"][i]).tolist()
        manual.append(dict(review_rank=rank, sample_id=ids[i], video=row["video"], frame=int(row["frame_index"]),
                           timestamp_seconds=proof["timestamp_seconds"], session_id=row["session_id"],
                           held_out_fold=int(fold_ids[i]), original_labels=encoded([names[j] for j in np.flatnonzero(targets[i])]),
                           original_native_indices=encoded(np.flatnonzero(targets[i]).tolist()),
                           suspected_issue_classes=encoded([names[j] for j in suspect]),
                           suspected_issue_directions=encoded({names[j]: issue_direction(targets[i,j]) for j in suspect}),
                           oof_probabilities=encoded({name: float(probabilities[i, j]) for j, name in enumerate(names)}),
                           label_quality_score=float(result["overall_scores"][i]),
                           supported_label_quality_score=float(result["supported_scores"][i]),
                           temporal_asset=asset, source_video_path=row["source_video_path"],
                           review_decision="", reviewed_labels="", review_reason="", reviewer=""))
    fields = (list(manual[0]) if manual else ["review_rank", "sample_id", "video", "frame", "session_id", "original_labels",
              "suspected_issue_classes", "oof_probabilities", "label_quality_score", "review_decision", "reviewed_labels", "review_reason", "reviewer"])
    write_csv("MANUAL_REVIEW.csv", manual, fields)
    write_json("manual_review/asset_validation.json", evidence)
    cards = []
    for row in manual:
        cards.append(f'<section><h2>#{row["review_rank"]} — {html.escape(row["video"])}, frame {row["frame"]}</h2>'
                     f'<p>{html.escape(row["sample_id"])}</p><a href="{Path(row["temporal_asset"]).name}">'
                     f'<img loading="lazy" src="{Path(row["temporal_asset"]).name}" alt="Temporal review strip {row["review_rank"]}"></a>'
                     f'<p>Given: {html.escape(row["original_labels"])}. Supported flags: {html.escape(row["suspected_issue_classes"])}.</p></section>')
    write_text("manual_review/index.html", '<!doctype html><html lang="en"><meta charset="utf-8"><title>ChimpACT human label review</title>'
               '<style>body{font:17px system-ui;background:#f2f5f7;color:#172b3b;margin:24px auto;max-width:1440px;padding:0 20px}'
               'section{background:white;padding:16px;margin:24px 0;border:1px solid #cbd5df}img{max-width:100%;height:auto}p{overflow-wrap:anywhere}</style>'
               '<h1>ChimpACT temporal label-review candidates</h1><p>These are model-assisted review candidates, not confirmed errors. '
               'Fill the blank human fields in ../MANUAL_REVIEW.csv. Do not edit source annotations.</p>' + ''.join(cards) + '</html>')
    write_text("manual_review/README.md", "# Human temporal review\n\nOpen index.html to browse the ranked 250-or-fewer unique samples. "
               "Each JPEG has nine chronological frames spanning up to 3.2 seconds at 25 FPS, with actual per-video FPS/time recorded. "
               "The middle tile is the annotated centre; boundary frames repeat rather than inventing footage. Cyan boxes are matched "
               "raw annotations for the same chimp UUID at that frame. No-box tiles are context only. Crops use surrounding source context; "
               "if insufficient, inspect source_video_path around timestamp_seconds.\n\n"
               "In ../MANUAL_REVIEW.csv, fill review_decision, reviewed_labels, review_reason and reviewer only after human adjudication. "
               "All four fields are intentionally blank. Allowed decisions:\n\n" + ''.join('- '+decision+'\n' for decision in DECISIONS) +
               "\nCORRECT_LABEL means the existing annotation is judged correct; MODEL_ERROR means evidence suggests model failure. "
               "A flag is not a correction. Use native class names for reviewed_labels (a JSON list), including moving at native index 0. "
               "CONFIRMED_LABEL_ERROR still does not authorize editing the source dataset automatically.\n\n"
               "Primary order uses supported-only Cleanlab quality and at least one supported pair flag. Full 23-class quality is "
               "also shown for transparency; unsupported probabilities are excluded from shortlist eligibility and priority scoring. "
               "GIVEN_POSITIVE_FLAG / GIVEN_ABSENCE_FLAG describe existing target polarity only, not semantic error categories returned by Cleanlab.\n")
    return manual, evidence


def validate_outputs(ids, names, mask, result, selected, manual, evidence):
    example = read_csv(ROOT / "cleanlab_example_ranking.csv")
    require(len(example) == len(ids) and {r["sample_id"] for r in example} == set(ids), "Example ranking coverage mismatch")
    require([int(r["rank"]) for r in example] == list(range(1, len(ids)+1)), "Example rank discontinuity")
    lookup = {s: i for i, s in enumerate(ids)}
    pair_rows = read_csv(ROOT / "cleanlab_class_issue_ranking.csv")
    require(len(pair_rows) == int(result["issues"].sum()), "Flagged pair count mismatch")
    for row in pair_rows:
        i, j = lookup[row["sample_id"]], int(row["class_index"])
        require(row["class_name"] == names[j] and result["issues"][i, j], "Class issue row mapping mismatch")
        require((row["eligible_for_review"] == "True") == bool(mask[i, j]), "Support eligibility changed")
        if not mask[i, j]:
            require(row["reason"] == "INSUFFICIENT_OOF_CLASS_SUPPORT", "Missing support exclusion reason")
    require(len(selected) == min(REVIEW_COUNT, int(result["eligible_flags"].sum())), "Review pack size mismatch")
    require(len(set(selected)) == len(selected) == len(manual) == len(evidence), "Review pack duplicate/missing sample")
    stored_manual = read_csv(ROOT / "MANUAL_REVIEW.csv")
    require([r["sample_id"] for r in stored_manual] == [ids[i] for i in selected], "Manual CSV selection/order mismatch")
    for i, row, proof in zip(selected, stored_manual, evidence):
        require(result["eligible_flags"][i], "Unsupported-only sample in primary review pack")
        require(all(row[key] == "" for key in ("review_decision", "reviewed_labels", "review_reason", "reviewer")), "Automated human adjudication field")
        require(int(row["frame"]) == proof["center_frame"] and float(row["timestamp_seconds"]) == proof["timestamp_seconds"], "Manual reference timestamp mismatch")
        require(proof["temporal_frames"][4]["frame_index"] == proof["center_frame"], "Strip centre-frame mismatch")
        require(sha256(ROOT / proof["asset"]) == proof["sha256"], "Review image changed")
    return dict(passed=True, example_ranking_rows=len(example), flagged_pair_rows=len(pair_rows),
                review_pack_unique_samples=len(selected), human_fields_all_blank=True,
                temporal_assets_verified=len(evidence), source_frame_timestamp_mapping_verified=True,
                unsupported_pairs_excluded_from_primary=True, native_index_and_name_alignment=True)


def report_text(summary, class_rows, session_rows, fold_rows):
    top_classes = sorted(class_rows, key=lambda r: -r["eligible_flagged_pairs"])[:6]
    top_sessions = sorted(session_rows, key=lambda r: -r["eligible_flag_rate"])[:3]
    fold_rates = ", ".join(f"fold {r['held_out_fold']}: {r['eligible_flag_rate']:.2%}" for r in fold_rows)
    return ("# ChimpACT Cleanlab annotation-review analysis\n\n"
            "## Inputs and method\n\n"
            f"{summary['samples']:,} official-training instances, 127 videos, 19 parent sessions, 23 native actions; "
            f"Cleanlab {cleanlab.__version__}. Probability source: ../full_oof_v1/oof_pred_probs_full_v1.npy. "
            "All input hashes, ordered IDs, native columns (0=moving; 22=displaying), producing folds and support masks passed validation. "
            "No official validation/test, other datasets, old heads or old predictions were used.\n\n"
            "Used installed, source-inspected **multi-label** APIs: find_multilabel_issues_per_class and find_label_issues "
            "with prune_by_noise_rate defaults (n_jobs=1), plus get_label_quality_scores[_per_class] with self_confidence, "
            "no probability adjustment and exponential-moving-average aggregation alpha=0.8. Independent sigmoid scores were not normalized, "
            "thresholded or calibrated. API/version evidence and warnings are saved separately. "
            "[Filtering documentation](https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/filter.html), "
            "[ranking documentation](https://docs.cleanlab.ai/stable/cleanlab/multilabel_classification/rank.html).\n\n"
            "The full example ranking scores all 23 given annotation states, including empty sets. The conservative support mask "
            "is evidence eligibility, **not a ground-truth mask**: all native targets and probability columns remain unchanged. "
            "Primary shortlist requires a supported Cleanlab class-pair flag and ranks by the same Cleanlab aggregation over only the "
            "16 supported classes. This prevents unsupported scores influencing priority; the temporary local-to-native score-call mapping "
            "is recorded in ranking_policy.json, never written into target artifacts. Seven rare/absent classes are diagnostic-only.\n\n"
            "## Results\n\n"
            f"- Raw any-class Cleanlab flags: **{summary['raw_flagged_samples']:,}/{summary['samples']:,} ({summary['raw_flag_rate']:.2%})**.\n"
            f"- Eligible after support masking: **{summary['eligible_flagged_samples']:,} ({summary['eligible_flag_rate']:.2%})**.\n"
            f"- Unsupported-only flagged samples excluded from primary: {summary['unsupported_only_flagged_samples']:,}.\n"
            f"- Flagged class/sample pairs: {summary['raw_flagged_pairs']:,}; eligible {summary['eligible_flagged_pairs']:,}; "
            f"unsupported {summary['unsupported_flagged_pairs']:,}.\n"
            f"- Eligible given-positive flags: {summary['eligible_given_positive_flags']:,}; given-absence flags: {summary['eligible_given_absence_flags']:,}. "
            "These are descriptive target polarities, **not semantic error types provided by Cleanlab**.\n"
            f"- Temporal review pack: **{summary['manual_review_samples']} unique samples**, {summary['manual_review_assets_mib']:.2f} MiB of assets; "
            f"whole output directory (before this report/provenance) {summary['output_mib_before_report']:.2f} MiB.\n\n"
            "Largest eligible pair counts: " + ", ".join(f"{r['class_name']} ({r['eligible_flagged_pairs']:,})" for r in top_classes) +
            ". Compare with positive prevalence and eligible pair denominators in cleanlab_summary_by_class.csv; counts alone do not establish worse annotations.\n\n"
            "## Concentration / sanity diagnostics\n\n"
            "Eligible sample rates by fold: " + fold_rates + ". Highest session rates: " +
            ", ".join(f"{r['session_id']} ({r['eligible_flag_rate']:.2%}; {r['rate_ratio_to_population']:.2f}x population rate)" for r in top_sessions) +
            ". These concentrations may reflect session/domain shift, class mix or model errors, not annotation errors. "
            "All seven unsupported classes have zero eligible pairs. Raw unsupported flags are retained in the secondary class table, "
            "with eligible_for_review=false and INSUFFICIENT_OOF_CLASS_SUPPORT. Per-class positive-session support, fold/session rates, "
            "and quality-score quantiles are saved in summary CSVs. Samples within a recording are correlated; counts are not independent evidence.\n\n"
            "## Human review and preservation\n\n"
            "Open manual_review/index.html. Each selected sample has nine chronological context crops with matched raw chimp boxes, "
            "exact centre frame/time, given labels, relevant OOF scores and Cleanlab ranks/quality. Frame 0 is valid; boundary repeats and "
            "missing raw boxes are explicit. No predicted box is passed off as annotation. Top 250 eligible unique samples were selected "
            "by rank only; tiers use eligible-rank quantiles (10%/50%). MANUAL_REVIEW.csv keeps all four adjudication fields blank; "
            "manual_review/README.md documents decisions and how to request more temporal context.\n\n"
            f"Source integrity **PASS**: {summary['protected_source_count']:,} SHA-256 checks before/after, including raw data, "
            "OOF artifacts and all extraction files. Only new cleanlab_v1 outputs were created. The approved virtual-environment installation "
            "added Cleanlab 2.9.0 and termcolor 3.3.0; no existing dependency version was changed. No source label/split modification, "
            "sample removal, clean_v1, model retraining or backbone execution occurred.\n\n"
            "## Limitations\n\n"
            "1. Cleanlab ranks suspicious labels; it does not determine ground truth. A flag or low score is not proof of an error.\n"
            "2. OOF predictions are from session-disjoint supervised heads over a fixed pretrained PriVi encoder; upstream pretraining does not establish session exclusion.\n"
            "3. Rare classes have limited/absent support; masked probabilities cannot support strong automatic conclusions. Complete annotation quality for unsupported actions remains unresolved.\n"
            "4. Weighted-BCE sigmoid scores are not guaranteed calibrated probabilities. Confident-learning flags may overstate issues under domain shift/model error.\n"
            "5. Human temporal review is required before any dataset modification; contact strips may need longer original-video context.\n\n"
            "## Verdict\n\nREADY FOR MANUAL LABEL REVIEW\n")


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, message):
        self.console.write(message)
        self.log.write(message)
        return len(message)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return self.console.isatty()


def main():
    require(not (ROOT / "cleanlab_provenance.json").exists(), "Analysis already complete; refusing overwrite")
    require(not (ROOT / "cleanlab_example_ranking.csv").exists(), "Partial analysis outputs exist; inspect before retry")
    started = time.perf_counter()
    with destination("runtime.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print("Loading artifacts...", flush=True)
            api = inspect_api()
            print("Validating OOF matrix...", flush=True)
            targets, probabilities, ids, rows, folds, sessions, names, mask, support_lookup, gate = validate_inputs()
            write_json("input_integrity.json", gate)
            write_json("installed_api_evidence.json", dict(cleanlab_version=cleanlab.__version__, inspected_functions=api,
                        references=list(SOURCE_DOCS), per_class_output_shape_verified="N x K (not K x N)",
                        API_smoke_test="multi-label co-occurrence, empty annotation sets and globally absent classes validated in tests"))
            snapshot = snapshot_sources(protected_paths(rows))
            write_json("source_integrity_before.json", snapshot)
            print("Running Cleanlab...", flush=True)
            result = analyse(targets, probabilities, mask)
            write_json("cleanlab_warnings.json", result["warnings"])
            for name, array in dict(example_quality_scores=result["overall_scores"], supported_quality_scores=result["supported_scores"],
                                     per_class_quality_scores=result["class_scores"], raw_issue_mask=result["issues"],
                                     eligible_issue_mask=result["eligible_issues"]).items():
                write_npy(name+".npy", array)
            print("Ranking label issues...", flush=True)
            selected, raw_ranks, primary_ranks = save_rankings(targets, probabilities, ids, rows, folds, names, mask, support_lookup, result)
            class_rows, session_rows, fold_rows = summaries(targets, rows, folds, sessions, names, mask, result)
            print("Generating review pack...", flush=True)
            manual, assets = create_review_pack(selected, raw_ranks, targets, probabilities, ids, rows, folds, names, result)
            output_gate = validate_outputs(ids, names, mask, result, selected, manual, assets)
            write_json("output_integrity.json", output_gate)
            verify_sources(snapshot)
            write_json("source_integrity_after.json", dict(passed=True, protected_source_count=len(snapshot),
                        source_files_modified=False, annotations_modified=False, targets_modified=False,
                        ooF_modified=False, features_modified=False, videos_modified=False,
                        created_outputs_only_under=str(ROOT), environment_install_exception="cleanlab==2.9.0, termcolor==3.3.0; existing packages unchanged"))
            summary = dict(samples=len(ids), raw_flagged_samples=int(result["example_flags"].sum()),
                           raw_flag_rate=float(result["example_flags"].mean()), eligible_flagged_samples=int(result["eligible_flags"].sum()),
                           eligible_flag_rate=float(result["eligible_flags"].mean()),
                           unsupported_only_flagged_samples=int((result["example_flags"] & ~result["eligible_flags"]).sum()),
                           raw_flagged_pairs=int(result["issues"].sum()), eligible_flagged_pairs=int(result["eligible_issues"].sum()),
                           unsupported_flagged_pairs=int(result["unsupported_issues"].sum()),
                           eligible_given_positive_flags=int((result["eligible_issues"] & (targets == 1)).sum()),
                           eligible_given_absence_flags=int((result["eligible_issues"] & (targets == 0)).sum()),
                           manual_review_samples=len(selected), manual_review_assets_mib=sum(a["bytes"] for a in assets)/1024**2,
                           output_mib_before_report=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())/1024**2,
                           protected_source_count=len(snapshot), elapsed_seconds=time.perf_counter()-started,
                           status="READY FOR MANUAL LABEL REVIEW")
            write_json("analysis_summary.json", summary)
            write_text("CLEANLAB_ANALYSIS_REPORT.md", report_text(summary, class_rows, session_rows, fold_rows))
            outputs = {str(p.relative_to(ROOT)): sha256(p) for p in ROOT.rglob("*") if p.is_file() and p.name != "runtime.log"}
            provenance = dict(completed_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                              cleanlab_version=cleanlab.__version__, numpy_version=np.__version__, torch_version=str(torch.__version__),
                              cv2_version=cv2.__version__, git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                              input_directory=str(INPUT), input_gate=gate, filter_kwargs=FILTER_KWARGS,
                              score_kwargs=SCORE_KWARGS, aggregation=AGGREGATOR, native_class_names=names,
                              source_integrity_pass=True, protected_source_count=len(snapshot), output_sha256=outputs,
                              environment_changes=dict(added={"cleanlab": "2.9.0", "termcolor": "3.3.0"}, existing_packages_changed=False),
                              trained=False, priVi_executed=False, label_edits=False, sample_removals=False,
                              calibration=False, probability_normalization=False, official_val_test_used=False,
                              human_adjudication=False, summary=summary)
            write_json("cleanlab_provenance.json", provenance)
            print(f"PASS\nChimpACT samples analysed: {len(ids):,}\n"
                  f"Cleanlab eligible flagged samples: {summary['eligible_flagged_samples']:,} ({summary['eligible_flag_rate']:.2%})\n"
                  f"Manual review pack: {len(selected)} samples\nSource integrity: PASS\n"
                  f"Status: {summary['status']}\nOutput directory: {ROOT}\nReport: {ROOT / 'CLEANLAB_ANALYSIS_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
