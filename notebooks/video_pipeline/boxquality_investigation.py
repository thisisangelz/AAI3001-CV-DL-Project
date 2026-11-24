"""Read-only counterfactual target audit of saved MobileNet traces (no ML imports).

Inference proposals are NOT the historical sampled training RoIs. Reapplying the
training assignment/target rules diagnoses possible mismatches; it cannot recover
past gradients or establish why a training run converged as it did.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["no_rows"])
        writer.writeheader()
        writer.writerows(rows)


def hypothetical_target(pair, positive_threshold=.5):
    """Native label from ORIGINAL proposal; quality from refined assigned-GT IoU."""
    return float(pair["refined_IoU_same_gt"]) if pair["proposal_IoU"] >= positive_threshold else 0.


def inspect_trace(record):
    """Align final pre-NMS candidates with their original RPN proposals exactly."""
    raw = record["stages"]["roi_decoded_all"]
    before = record["stages"]["roi_before_nms"]
    lookup = defaultdict(list)
    for index, (box, score) in enumerate(zip(raw["boxes"], raw["scores"], strict=True)):
        lookup[tuple(box) + (score,)].append(index)
    regression = {p["proposal_index"]: p for p in record["regression_pairs"]}
    groups, good = defaultdict(list), []
    for box, score in zip(before["boxes"], before["scores"], strict=True):
        index = lookup[tuple(box) + (score,)].pop(0)
        if index not in regression:  # No GT in an annotated-empty frame.
            continue
        pair = regression[index] | {"target_q": hypothetical_target(regression[index])}
        pair["foreground_logit_derivative"] = score - pair["target_q"]
        if pair["refined_best_IoU"] >= .75:
            good.append(pair)
        if pair["refined_best_IoU"] >= .5:
            groups[pair["refined_best_gt"]].append(pair)
    comparisons = []
    for gt, pairs in groups.items():
        if len(pairs) < 2:
            continue
        best = max(pairs, key=lambda p: (p["refined_best_IoU"], -p["proposal_index"]))
        top = max(pairs, key=lambda p: (p["score"], -p["proposal_index"]))
        reversal = best["refined_best_IoU"] - top["refined_best_IoU"] >= .05 and top["score"] > best["score"]
        comparisons.append(dict(gt_index=gt, reversal=reversal, best=best, top=top))
    return good, comparisons


def run(run_directory, *, epoch=None):
    """Analyse saved traces only; write new tables inside this run's own artifacts."""
    root = Path(run_directory).resolve()
    selection = _read(root / "models/quality_ce/selected_checkpoint.json")
    epoch = selection["epoch"] if epoch is None else epoch
    if type(epoch) is not int or epoch <= 0:
        raise ValueError("Choose a positive committed epoch")
    audit = root / "pipeline_audit" / f"epoch_{epoch:04d}"
    status = _read(audit / "status.json")
    if not status["complete"] or status["run_id"] != selection["run_id"]:
        raise ValueError("Complete the matching saved pipeline audit first")
    counts, frame_sets, examples, fingerprints = defaultdict(lambda: defaultdict(float)), defaultdict(set), [], {}
    for method in ("reference", "quality_ce"):
        directories = sorted(p.parent for p in (audit / method).glob("*/identity.json"))
        if len(directories) != 1:
            raise ValueError(f"Expected one unambiguous saved audit for {method}")
        directory = directories[0]
        identity = _read(directory / "identity.json")
        audit_status = _read(directory / "status.json")
        if identity["method"] != method or identity["run_id"] != selection["run_id"] or not audit_status["complete"]:
            raise ValueError("Foreign/incomplete audit")
        for frame in identity["frames"]:
            path = directory / "frames" / (frame["sample_id"] + ".json")
            payload = path.read_bytes()
            record = json.loads(payload)
            if record["report_id"] != audit_status["report_id"] or not record["native_output_parity_verified"]:
                raise ValueError("Trace identity/parity differs")
            if not record["representative"]:
                continue  # Do not pool handpicked stress frames with population estimates.
            fingerprints[path.relative_to(root).as_posix()] = _hash(payload)
            key = (method, record["source_id"])
            weight = float(record["population_weight"])
            frame_sets[key].add(record["sample_id"])
            good, comparisons = inspect_trace(record)
            c = counts[key]
            for pair in good:
                c["good_candidates"] += weight
                c["good_background_rule"] += weight * (pair["proposal_IoU"] < .5)
            for comparison in comparisons:
                c["comparable_GT"] += weight
                if not comparison["reversal"]:
                    continue
                best, top = comparison["best"], comparison["top"]
                c["reversals"] += weight
                c["correct_target_order"] += weight * (best["target_q"] > top["target_q"])
                c["better_wants_up"] += weight * (best["foreground_logit_derivative"] < 0)
                c["worse_wants_down"] += weight * (top["foreground_logit_derivative"] > 0)
                c["better_background_rule"] += weight * (best["proposal_IoU"] < .5)
                example = dict(method=method, source_id=record["source_id"], video_id=record["video_id"],
                    sample_id=record["sample_id"], frame=record["centre_frame"], gt_index=comparison["gt_index"],
                    target_order_correct=best["target_q"] > top["target_q"])
                for label, pair in (("better", best), ("worse", top)):
                    example.update({label + "_" + name: pair[field] for name, field in (
                        ("proposal_IoU", "proposal_IoU"), ("refined_IoU", "refined_best_IoU"),
                        ("assigned_gt", "assigned_gt"), ("score", "score"), ("target_q", "target_q"),
                        ("logit_derivative", "foreground_logit_derivative"))})
                examples.append(example)
    rows = []
    for (method, source), c in sorted(counts.items()):
        percent = lambda numerator, denominator: 100 * c[numerator] / c[denominator] if c[denominator] else None
        rows.append(dict(method=method, source_id=source, representative_frames=len(frame_sets[(method, source)]),
            ranking_reversal_pct=percent("reversals", "comparable_GT"),
            good_candidates_background_target_pct=percent("good_background_rule", "good_candidates"),
            reversal_target_order_correct_pct=percent("correct_target_order", "reversals"),
            reversal_better_logit_wants_up_pct=percent("better_wants_up", "reversals"),
            reversal_worse_logit_wants_down_pct=percent("worse_wants_down", "reversals"),
            reversal_better_background_target_pct=percent("better_background_rule", "reversals")))
    history_path = root / "models/quality_ce/history.csv"
    history_data = history_path.read_bytes()
    history = list(csv.DictReader(history_data.decode("utf-8-sig").splitlines()))
    training = []
    for row in history:
        n = float(row["positive_rois"])
        training.append(dict(epoch=int(row["epoch"]), sampled_positive_rois=n,
            positive_below_050_pct=100 * (float(row["quality_bin_0_025"]) + float(row["quality_bin_025_050"])) / n,
            positive_050_075_pct=100 * float(row["quality_bin_050_075"]) / n,
            positive_075_100_pct=100 * float(row["quality_bin_075_100"]) / n,
            mean_positive_quality=float(row["mean_positive_quality"]), mean_positive_score=float(row["mean_positive_score"])))
    identity = dict(schema=1, run_id=selection["run_id"], epoch=epoch,
        code_sha256=_hash(Path(__file__).read_bytes()), history_sha256=_hash(history_data), traces=fingerprints,
        scope="representative_validation_only; population weighted per GT or per candidate as labelled",
        warning="Counterfactual rules on frozen inference proposals, not actual sampled training RoIs or parameter gradients")
    analysis_id = _hash(json.dumps(identity, sort_keys=True).encode())[:16]
    output = root / "loss_investigation" / f"epoch_{epoch:04d}" / analysis_id
    _write_json(output / "identity.json", identity)
    examples.sort(key=lambda r: (r["method"] != "quality_ce", r["target_order_correct"], r["better_score"], r["sample_id"]))
    _write_csv(output / "target_rule_summary.csv", rows)
    _write_csv(output / "training_quality_bins.csv", training)
    _write_csv(output / "reversal_examples.csv", examples)
    _write_json(output / "status.json", dict(complete=True, no_inference=True, no_training=True,
        representative_trace_count=len(fingerprints), reversal_examples=len(examples)))
    _write_json(root / "loss_investigation/LATEST.json", dict(directory=output.relative_to(root).as_posix()))
    return load(output)


def load(directory):
    """Reopen small result tables without rescanning traces or loading models."""
    directory = Path(directory)
    result = dict(directory=directory, identity=_read(directory / "identity.json"), status=_read(directory / "status.json"))
    for name in ("target_rule_summary", "training_quality_bins", "reversal_examples"):
        with (directory / (name + ".csv")).open(encoding="utf-8-sig") as stream:
            result[name] = list(csv.DictReader(stream))
    return result


def load_latest(run_directory):
    root = Path(run_directory).resolve()
    target = (root / _read(root / "loss_investigation/LATEST.json")["directory"]).resolve()
    if not target.is_relative_to(root / "loss_investigation"):
        raise ValueError("Investigation pointer leaves this run")
    return load(target)
