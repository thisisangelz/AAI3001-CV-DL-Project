"""Read-only sensitivity analysis of existing ChimpACT Cleanlab results.

Only this new diagnostic directory is writable. No recommendation is selected
from flag rates, and no probability calibration, relabelling or training occurs.
"""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import inspect
import itertools
import json
from pathlib import Path
import sys
import time
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "cleanlab_v1"
OOF = ROOT.parent / "full_oof_v1"
sys.path.insert(0, str(ORIGINAL))
import analyse_cleanlab as old  # Pure input/source validation only; never its writers/main.
import cleanlab
from cleanlab.multilabel_classification.filter import find_multilabel_issues_per_class
from cleanlab.count import get_confident_thresholds, compute_confident_joint, _reduce_issues
from cleanlab.filter import _keep_at_least_n_per_class
from cleanlab.internal.constants import CONFIDENT_THRESHOLDS_LOWER_BOUND, FLOATING_POINT_COMPARISON
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import sklearn
import torch

require, sha256, read_csv = old.require, old.sha256, old.read_csv
SCENARIOS = [(method, frac) for method in ("prune_by_noise_rate", "both") for frac in (1.0, .5, .25)]


def destination(relative):
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe diagnostic path")
    target = (ROOT / rel).resolve()
    require(target.is_relative_to(ROOT.resolve()) and target != ROOT.resolve(), "Output escapes diagnostic directory")
    require(not target.exists(), f"Refusing overwrite: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(name, value):
    with destination(name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_text(name, value):
    with destination(name).open("x", encoding="utf-8") as stream:
        stream.write(value)


def write_csv(name, rows):
    import csv
    require(bool(rows), f"Missing diagnostic rows: {name}")
    with destination(name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_npy(name, array):
    with destination(name).open("xb") as stream:
        np.save(stream, array, allow_pickle=False)


def scenario_id(method, fraction):
    return method + "_frac_" + str(fraction).replace(".", "p")


def binary_disagreement(targets, probabilities):
    """Exact installed Cleanlab final argmax/fuzzy-equality rule, diagnostic only."""
    return np.column_stack([~_reduce_issues(np.column_stack([1-probabilities[:, j], probabilities[:, j]]),
                                         targets[:, j].astype(int)) for j in range(targets.shape[1])])


def overlap(first, second):
    intersection, union = int((first & second).sum()), int((first | second).sum())
    return dict(a_count=int(first.sum()), b_count=int(second.sum()), intersection=intersection,
                union=union, a_only=int((first & ~second).sum()), b_only=int((second & ~first).sum()),
                jaccard=intersection/union if union else 1.0,
                fraction_a_retained=intersection/int(first.sum()) if first.any() else "")


def reliability(y, p, bins=10):
    """Fixed equal-width bins, including p=1 in the last bin; no calibration fit."""
    indices = np.minimum((p*bins).astype(int), bins-1)
    rows, ece = [], 0.0
    for b in range(bins):
        take = indices == b
        count = int(take.sum())
        mean_p = float(p[take].mean()) if count else ""
        prevalence = float(y[take].mean()) if count else ""
        gap = abs(mean_p-prevalence) if count else ""
        ece += count/len(y)*gap if count else 0
        rows.append(dict(bin_index=b, lower=b/bins, upper=(b+1)/bins,
                         upper_inclusive=b == bins-1, samples=count,
                         mean_probability=mean_p, label_prevalence=prevalence,
                         absolute_calibration_gap=gap))
    return float(ece), rows


def metrics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=np.float64)
    count, positives = len(y), int(y.sum())
    prevalence = float(y.mean())
    brier = float(np.mean((p-y)**2))
    reference = prevalence*(1-prevalence)
    # Only a temporary diagnostic copy is clipped for a defined logarithm.
    q = np.clip(p, 1e-15, 1-1e-15)
    logloss = float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))
    ece, bins = reliability(y, p)
    both = 0 < positives < count
    ap = float(average_precision_score(y, p)) if positives else ""
    result = dict(samples=count, positives=positives, negatives=count-positives,
                  label_prevalence=prevalence, mean_probability=float(p.mean()),
                  mean_probability_minus_prevalence=float(p.mean()-prevalence),
                  auroc=float(roc_auc_score(y, p)) if both else "",
                  average_precision=ap, ap_prevalence_lift=ap/prevalence if positives else "",
                  brier=brier, constant_prevalence_brier=reference,
                  brier_skill_vs_constant=1-brier/reference if both else "",
                  binary_log_loss=logloss, ece_10_equal_width=ece,
                  mean_probability_given_positive=float(p[y == 1].mean()) if positives else "",
                  mean_probability_given_absence=float(p[y == 0].mean()) if positives < count else "")
    for target_value, suffix in ((1, "given_positive"), (0, "given_absence")):
        subset = p[y == target_value]
        for quantile, label in ((0, "min"), (.1, "p10"), (.5, "median"), (.9, "p90"), (1, "max")):
            result[label+"_"+suffix] = float(np.quantile(subset, quantile)) if len(subset) else ""
    return result, bins


def confidence_evidence(targets, probabilities, names):
    labels = old.labels_from_targets(targets)
    thresholds = get_confident_thresholds(labels, probabilities, multi_label=True)
    joints = compute_confident_joint(labels, probabilities, multi_label=True)
    require(thresholds.shape == (23, 2) and joints.shape == (23, 2, 2), "Unexpected confidence API shapes")
    threshold_rows, joint_rows, quota_rows = [], [], []
    for j, name in enumerate(names):
        positive, negative = targets[:, j] == 1, targets[:, j] == 0
        expected_pos = max(CONFIDENT_THRESHOLDS_LOWER_BOUND, float(probabilities[positive, j].mean())) if positive.any() else 2.0
        expected_neg = max(CONFIDENT_THRESHOLDS_LOWER_BOUND, float((1-probabilities[negative, j]).mean())) if negative.any() else 2.0
        require(np.allclose(thresholds[j], [expected_neg, expected_pos], rtol=0, atol=1e-12), "Confidence mean formula differs")
        threshold_rows.append(dict(class_index=j, class_name=name, given_positive_count=int(positive.sum()),
                                   given_absence_count=int(negative.sum()),
                                   confident_positive_threshold=float(thresholds[j, 1]),
                                   confident_absence_threshold_on_1_minus_p=float(thresholds[j, 0]),
                                   confident_absence_equivalent_p_upper=1-float(thresholds[j, 0]),
                                   absent_positive_class_sentinel=not positive.any(),
                                   threshold_lower_bound=CONFIDENT_THRESHOLDS_LOWER_BOUND,
                                   confident_count_comparison_tolerance=1e-6))
        for a, b in itertools.product(range(2), repeat=2):
            joint_rows.append(dict(class_index=j, class_name=name, given_binary_label=a,
                                   confidently_inferred_binary_label=b, calibrated_confident_count=int(joints[j, a, b])))
        for fraction in (1.0, .5, .25):
            quotas = _keep_at_least_n_per_class(joints[j].T, 1, frac_noise=fraction)
            for given in (0, 1):
                quota_rows.append(dict(class_index=j, class_name=name, frac_noise=fraction, given_target=given,
                                       estimated_opposite_label_quota=int(quotas[1-given, given]),
                                       estimated_same_label_count=int(quotas[given, given]),
                                       min_examples_per_binary_class=1))
    write_csv("confidence_thresholds.csv", threshold_rows)
    write_csv("confident_joint_counts.csv", joint_rows)
    write_csv("estimated_pruning_quotas.csv", quota_rows)
    return thresholds


def evaluate_variants(targets, probabilities, mask, names):
    labels = old.labels_from_targets(targets)
    original_raw = np.load(ORIGINAL / "raw_issue_mask.npy", allow_pickle=False)
    original_eligible = np.load(ORIGINAL / "eligible_issue_mask.npy", allow_pickle=False)
    require(np.array_equal(original_eligible, original_raw & mask), "Original eligible mask mismatch")
    variants, summary_rows, per_class, warning_rows = {}, [], [], []
    disagreement = binary_disagreement(targets, probabilities)
    for method, fraction in SCENARIOS:
        identifier = scenario_id(method, fraction)
        print(f"Sensitivity: filter_by={method}, frac_noise={fraction}...", flush=True)
        kwargs = dict(old.FILTER_KWARGS, filter_by=method, frac_noise=fraction)
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            flags = find_multilabel_issues_per_class(labels, probabilities, **kwargs)
        warning_rows.extend(dict(scenario=identifier, category=r.category.__name__, message=str(r.message)) for r in records)
        require(flags.shape == targets.shape and flags.dtype == bool, "Variant flag shape/type mismatch")
        require(not (flags & ~disagreement).any(), "Flag contradicts installed final disagreement reduction")
        if method == "prune_by_noise_rate" and fraction == 1:
            require(np.array_equal(flags, original_raw), "Original default Cleanlab result does not reproduce exactly")
        eligible = flags & mask
        variants[identifier] = flags
        write_npy("variant_masks/"+identifier+".npy", flags)
        summary_rows.append(dict(scenario=identifier, filter_by=method, frac_noise=fraction,
                                 raw_flagged_samples=int(flags.any(1).sum()), raw_flag_rate=float(flags.any(1).mean()),
                                 eligible_flagged_samples=int(eligible.any(1).sum()), eligible_flag_rate=float(eligible.any(1).mean()),
                                 raw_flagged_pairs=int(flags.sum()), eligible_flagged_pairs=int(eligible.sum()),
                                 unsupported_flagged_pairs=int((flags & ~mask).sum()),
                                 eligible_given_positive_pairs=int((eligible & (targets == 1)).sum()),
                                 eligible_given_absence_pairs=int((eligible & (targets == 0)).sum())))
        for j, name in enumerate(names):
            row = dict(scenario=identifier, filter_by=method, frac_noise=fraction, class_index=j, class_name=name,
                       raw_flags=int(flags[:, j].sum()), eligible_flags=int(eligible[:, j].sum()),
                       eligible_pair_flag_rate=float(eligible[:, j].sum()/mask[:, j].sum()) if mask[:, j].any() else "",
                       unsupported_flags=int((flags[:, j] & ~mask[:, j]).sum()),
                       eligible_given_positive_flags=int((eligible[:, j] & (targets[:, j] == 1)).sum()),
                       eligible_given_absence_flags=int((eligible[:, j] & (targets[:, j] == 0)).sum()))
            for given in (0, 1):
                p = probabilities[(targets[:, j] == given) & flags[:, j], j]
                row[f"flagged_p_min_given_{given}"] = float(p.min()) if len(p) else ""
                row[f"flagged_p_max_given_{given}"] = float(p.max()) if len(p) else ""
            per_class.append(row)
        print(f"  eligible samples={summary_rows[-1]['eligible_flagged_samples']:,} "
              f"({summary_rows[-1]['eligible_flag_rate']:.2%}), pairs={int(eligible.sum()):,}", flush=True)
    overlap_rows, class_overlap = [], []
    for a, b in itertools.combinations(variants, 2):
        for scope in ("raw", "supported"):
            first, second = variants[a], variants[b]
            if scope == "supported":
                first, second = first & mask, second & mask
            for unit in ("sample", "class_sample_pair"):
                x, y = (first.any(1), second.any(1)) if unit == "sample" else (first, second)
                overlap_rows.append(dict(method_a=a, method_b=b, scope=scope, unit=unit, **overlap(x, y)))
            for j, name in enumerate(names):
                class_overlap.append(dict(method_a=a, method_b=b, scope=scope, class_index=j, class_name=name,
                                          **overlap(first[:, j], second[:, j])))
    write_csv("sensitivity_overall.csv", summary_rows)
    write_csv("sensitivity_by_class.csv", per_class)
    write_csv("method_overlap_overall.csv", overlap_rows)
    write_csv("method_overlap_by_class.csv", class_overlap)
    write_json("cleanlab_warnings.json", warning_rows)
    return variants, summary_rows, disagreement


def discrimination_and_calibration(targets, probabilities, mask, names, folds, statuses):
    metric_rows, bins, weights = [], [], []
    for fold in ("ALL", 0, 1, 2, 3):
        take = np.ones(len(targets), bool) if fold == "ALL" else folds == fold
        for j, name in enumerate(names):
            values, reliability_rows = metrics(targets[take, j], probabilities[take, j])
            status = "SUPPORTED" if mask[take, j].all() else "INSUFFICIENT_OOF_CLASS_SUPPORT" if fold == "ALL" else statuses[int(fold), j]
            metric_rows.append(dict(fold=fold, class_index=j, class_name=name, support_status=status,
                                    evidence_eligible=bool(mask[take, j].all()), **values))
            bins.extend(dict(fold=fold, class_index=j, class_name=name, support_status=status, **row) for row in reliability_rows)
    for fold in range(4):
        config = json.loads((OOF / f"fold_artifacts/fold_{fold}/config.json").read_text())
        weights.extend(dict(fold=fold, class_index=j, class_name=name, positive_weight=float(w),
                            support_status=statuses[fold, j]) for j, (name, w) in enumerate(zip(names, config["positive_weights"])))
    write_csv("oof_discrimination_calibration_by_class_and_fold.csv", metric_rows)
    write_csv("reliability_bins_by_class_and_fold.csv", bins)
    write_csv("fold_training_positive_weights.csv", weights)
    return metric_rows


def attribution(targets, probabilities, mask, names, flags, disagreement):
    eligible = flags & mask
    any_flag = eligible.any(1)
    order = sorted(range(23), key=lambda j: (-int(eligible[:, j].sum()), j))
    total = int(any_flag.sum())
    rows, cumulative = [], np.zeros(len(targets), bool)
    for rank, j in enumerate(order, 1):
        class_flags = eligible[:, j]
        prior = cumulative.copy()
        cumulative |= class_flags
        without = eligible.copy()
        without[:, j] = False
        rows.append(dict(pair_count_rank=rank, class_index=j, class_name=names[j],
                         eligible_flags=int(class_flags.sum()), fraction_all_eligible_pairs=float(class_flags.sum()/eligible.sum()),
                         exclusive_flagged_samples=int((class_flags & (eligible.sum(1) == 1)).sum()),
                         cumulative_class_union_samples=int(cumulative.sum()),
                         cumulative_fraction_of_flagged_samples=float(cumulative.sum()/total),
                         newly_covered_samples=int((cumulative & ~prior).sum()),
                         sample_union_without_this_class=int(without.any(1).sum())))
    write_csv("class_flag_attribution.csv", rows)
    multiplicity = eligible.sum(1)
    write_csv("supported_issue_multiplicity.csv", [dict(supported_flagged_class_count=k, samples=int((multiplicity == k).sum()),
              population_fraction=float((multiplicity == k).mean())) for k in range(17)])
    supported_disagreement = disagreement & mask
    summary = dict(eligible_flagged_samples=total, eligible_flagged_pairs=int(eligible.sum()),
                   eligible_pair_opportunities=int(mask.sum()), eligible_pair_flag_rate=float(eligible.sum()/mask.sum()),
                   supported_classes=int(mask[0].sum()), classes_with_any_eligible_flags=int(eligible.any(0).sum()),
                   supported_model_disagreement_samples=int(supported_disagreement.any(1).sum()),
                   supported_model_disagreement_sample_rate=float(supported_disagreement.any(1).mean()),
                   supported_model_disagreement_pairs=int(supported_disagreement.sum()),
                   fraction_disagreeing_pairs_flagged=float(eligible.sum()/supported_disagreement.sum()),
                   flagged_given_positive=int((eligible & (targets == 1)).sum()),
                   flagged_given_absence=int((eligible & (targets == 0)).sum()),
                   quality_ema_controls_flags=False, sample_flag_rule="any supported binary Cleanlab pair flag (OR)",
                   leading_classes=[names[j] for j in order[:3]],
                   top_three_pair_fraction=float(sum(eligible[:, j].sum() for j in order[:3])/eligible.sum()),
                   top_three_union=int(eligible[:, order[:3]].any(1).sum()),
                   union_after_removing_top_three=int(eligible[:, order[3:]].any(1).sum()))
    write_json("attribution_summary.json", summary)
    return summary, rows


def report(summary_rows, metric_rows, thresholds, attribution_summary, attribution_rows, variants, mask, evidence_count):
    supported = [r for r in metric_rows if r["fold"] == "ALL" and r["evidence_eligible"]]
    macro_auc = float(np.mean([r["auroc"] for r in supported]))
    macro_ap = float(np.mean([r["average_precision"] for r in supported]))
    median_lift = float(np.median([r["ap_prevalence_lift"] for r in supported]))
    macro_ece = float(np.mean([r["ece_10_equal_width"] for r in supported]))
    negative_brier_skill = sum(r["brier_skill_vs_constant"] < 0 for r in supported)
    lines = ["# ChimpACT Cleanlab threshold sensitivity diagnostic", "", "**PASS — diagnostic only; no replacement settings selected.**", "",
             "44,668 official-training samples; 23 native actions; 4 session-held-out heads; Cleanlab 2.9.0. "
             "All original analysis/OOF inputs passed hash and row/class alignment checks. The original default issue mask was reproduced bitwise.", "",
             "## Exact original filter and confidence thresholds", "",
             "The public multi-label find_multilabel_issues_per_class API reduces each native action j to a binary problem "
             "(given absence=0, given presence=1) using [1-p_j, p_j]. Original filter_by='prune_by_noise_rate', frac_noise=1.0, "
             "min_examples_per_class=1, confident_joint=None (estimated internally), num_to_remove_per_class=None, n_jobs=1, "
             "low_memory=False. No hand-picked p<0.1/p>0.9 rules or desired flag percentage were used.", "",
             "For each class j, the confident-presence threshold is mean(p_j | given target=1); "
             "the confident-absence threshold is mean(1-p_j | given target=0), not a common 0.5 cutoff. "
             f"Means are lower-clipped to {CONFIDENT_THRESHOLDS_LOWER_BOUND:g}; a missing binary label gets sentinel 2.0 "
             "(unreachable by a valid probability). Confident counting accepts q >= threshold - 1e-6; if both binary outcomes qualify, "
             "argmax resolves them; if neither qualifies the example is not confidently counted. All 23 exact threshold values "
             "are in confidence_thresholds.csv. These are counting thresholds, not final issue-score/deletion cutoffs.", "",
             "The confident joint is rescaled to observed given-label totals (count calibration, **not probability calibration**). "
             "Off-diagonal noise counts generate pruning quotas with at least one binary-class example retained. "
             "prune_by_noise_rate ranks contradictions by alternative-minus-given probability; frac_noise scales estimated "
             "off-diagonal counts before integer rounding/pruning. A final reduction clears flags when the model's binary argmax "
             "agrees with the given label, adding 1e-6 to the given-label probability for fuzzy equality. Thus approximately p=0.5 "
             "is an internal binary disagreement boundary, **not a newly selected threshold**. Estimated quotas and observed flagged "
             "probability ranges are saved; lowering frac_noise does not promise that the sample union is halved/quartered.", "",
             "## Requested sensitivity grid", "",
             "Both filters were run at frac_noise 1.0, 0.5 and 0.25 with everything else unchanged. Unsupported pairs remain diagnostic-only. "
             "'both' intersects prune_by_class and prune_by_noise_rate; it does not mean combining two independent models.", "",
             "| Filter | frac_noise | Raw samples | Eligible samples | Eligible rate | Eligible pairs | Unsupported pairs |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary_rows:
        lines.append(f"| {r['filter_by']} | {r['frac_noise']} | {r['raw_flagged_samples']:,} | {r['eligible_flagged_samples']:,} | "
                     f"{r['eligible_flag_rate']:.2%} | {r['eligible_flagged_pairs']:,} | {r['unsupported_flagged_pairs']} |")
    identical = [np.array_equal(variants[scenario_id("prune_by_noise_rate", f)], variants[scenario_id("both", f)]) for f in (1., .5, .25)]
    lines += ["", "| Scenario versus original default (eligible samples) | Intersection | Original-only | Scenario-only | Jaccard |",
              "|---|---:|---:|---:|---:|"]
    original = (variants[scenario_id("prune_by_noise_rate", 1.)] & mask).any(1)
    for scenario, flags in variants.items():
        if scenario == scenario_id("prune_by_noise_rate", 1.):
            continue
        values = overlap(original, (flags & mask).any(1))
        lines.append(f"| {scenario} | {values['intersection']:,} | {values['a_only']:,} | {values['b_only']:,} | {values['jaccard']:.4f} |")
    lines += ["", f"Same-frac full pair masks identical between filters: {identical}. "
              "In this one-vs-rest **binary** setting the self-confidence and alternative-margin orderings are monotone equivalents "
              "for each given polarity, with the same pruning quotas; absent tie/floating-point effects the masks coincide. "
              "The observed full-mask agreement, not an assumption of independent stricter evidence, is reported above. "
              "Pairwise sample/pair Jaccard, intersections and exclusive flags for all scenario pairs are in method_overlap_overall.csv; "
              "native-class overlaps are in method_overlap_by_class.csv. This is measured sensitivity, not a choice to adopt lower counts.", "",
              "## OOF discrimination, prevalence and calibration", "",
              f"Across the 16 supported native classes: macro AUROC={macro_auc:.4f}; macro AP={macro_ap:.4f}; "
              f"median AP/prevalence lift={median_lift:.2f}x; macro equal-width-10-bin ECE={macro_ece:.4f}. "
              f"{negative_brier_skill}/16 have worse Brier score than their diagnostic constant-prevalence reference. "
              "AUROC/AP describe separation against existing annotations, not verified ground truth. Constant-prevalence baselines use "
              "observed held-out labels only as descriptive references, never to fit or change predictions.", "",
              "| Supported class | Given prevalence | Mean score | AUROC | AP | AP / prevalence | ECE | Brier skill |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in supported:
        lines.append(f"| {r['class_name']} | {r['label_prevalence']:.2%} | {r['mean_probability']:.4f} | {r['auroc']:.4f} | "
                     f"{r['average_precision']:.4f} | {r['ap_prevalence_lift']:.2f} | {r['ece_10_equal_width']:.4f} | {r['brier_skill_vs_constant']:.3f} |")
    lines += ["", "All 23 classes and every producing fold are included in oof_discrimination_calibration_by_class_and_fold.csv. "
              "Undefined AUROC/AP are blank rather than fabricated. Unsupported classes remain marked evidence-ineligible. "
              "Calibration diagnostics include Brier/skill, binary log loss, reliability bins/ECE, average-score versus given prevalence, "
              "and positive/absent score quantiles. ECE binning is fixed for description only; no calibration model is fitted. "
              "Rare classes can have deceptively small ECE from almost-always-negative predictions. Weighted-BCE training weights "
              "(saved by fold) can shift sigmoid scores away from prevalence/posteriors; session/domain shift and noisy targets further "
              "limit calibration interpretation.", "",
              "## What drives 78.79%?", "",
              f"- Pair-level eligible issue rate is **{attribution_summary['eligible_pair_flag_rate']:.2%}** over "
              f"{attribution_summary['eligible_pair_opportunities']:,} supported sample/class opportunities, not 78.79%. "
              f"All {attribution_summary['classes_with_any_eligible_flags']} supported classes have some flags.",
              "- The largest contributors are " + ", ".join(attribution_summary["leading_classes"]) +
              f": together **{attribution_summary['top_three_pair_fraction']:.2%} of eligible pairs**, and their sample union covers "
              f"{attribution_summary['top_three_union']:,}/{attribution_summary['eligible_flagged_samples']:,} flagged samples. "
              f"Removing these three columns diagnostically still leaves {attribution_summary['union_after_removing_top_three']:,} flagged samples. "
              "This counterfactual is attribution only, not a proposal to ignore those classes.",
              f"- Existing supported model/given-label binary disagreement occurs in **{attribution_summary['supported_model_disagreement_samples']:,} "
              f"samples ({attribution_summary['supported_model_disagreement_sample_rate']:.2%})**. Cleanlab retains "
              f"{attribution_summary['fraction_disagreeing_pairs_flagged']:.2%} of those disagreeing pairs; it is not generating flags "
              "without underlying model disagreement. Disagreement cannot distinguish model error from annotation error.",
              f"- Given-absence flags ({attribution_summary['flagged_given_absence']:,}) exceed given-positive flags "
              f"({attribution_summary['flagged_given_positive']:,}). These are given-target polarities, not confirmed missing/wrong labels.",
              "- **The multi-label ANY-class (OR) rule expands many moderate class-specific rates into a large example union.** "
              "The exponential-moving-average quality score (alpha=0.8) ranks examples but **does not create the issue flags**. "
              "Thus the high rate reflects broad model/label disagreement, concentration in a few frequent behaviours, and the OR union—not "
              "proof that 78.79% of annotations are wrong. Supported_issue_multiplicity and leave-class-out/cumulative attribution quantify the expansion.", "",
              "## Preservation / conclusion", "",
              f"**PASS:** {evidence_count:,} protected source SHA-256 checks before/after; all original Cleanlab results, review fields, "
              "raw data, corrected labels, OOF predictions and features unchanged. Only this separate diagnostic directory was created. "
              "No retraining, recalibration, label edits, sample removal, replacement shortlist or filter/threshold selection. "
              "Sensitivity settings are not candidates selected to hit a desired flag percentage.\n\n"
              "Recommended next step: human-adjudicate a small temporal review sample, explicitly recording MODEL_ERROR versus "
              "confirmed label errors. High flags alone cannot justify dataset correction; model discrimination/calibration and session shift "
              "must be considered before any later approved methodology change.", ""]
    return "\n".join(lines)


def main():
    require(not (ROOT / "CLEANLAB_THRESHOLD_DIAGNOSTIC.md").exists(), "Diagnostic already exists; refusing overwrite")
    with destination("runtime.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(old.Tee(sys.stdout, log)), redirect_stderr(old.Tee(sys.stderr, log)):
            started = time.perf_counter()
            print("Loading original artifacts and validating OOF alignment...", flush=True)
            targets, probabilities, ids, rows, folds, sessions, names, mask, statuses, gate = old.validate_inputs()
            previous = json.loads((ORIGINAL / "cleanlab_provenance.json").read_text())
            require(cleanlab.__version__ == previous["cleanlab_version"] == "2.9.0", "Installed API/version changed; review before continuing")
            for relative, expected in previous["output_sha256"].items():
                require(sha256(ORIGINAL / relative) == expected, f"Original Cleanlab artifact hash mismatch: {relative}")
            evidence = json.loads((ORIGINAL / "installed_api_evidence.json").read_text())
            for item in evidence["inspected_functions"]:
                require(sha256(item["installed_source"]) == item["installed_source_sha256"], "Installed Cleanlab implementation changed")
            paths = set(old.protected_paths(rows)) | {p.resolve() for p in ORIGINAL.rglob("*") if p.is_file()}
            snapshot = old.snapshot_sources(sorted(paths))
            write_json("source_integrity_before.json", snapshot)
            write_json("input_integrity.json", gate)
            print("Inspecting data-derived confidence thresholds and count quotas...", flush=True)
            with warnings.catch_warnings(record=True) as confidence_warnings:
                warnings.simplefilter("always")
                thresholds = confidence_evidence(targets, probabilities, names)
            variants, summary_rows, disagreement = evaluate_variants(targets, probabilities, mask, names)
            print("Computing per-class/fold discrimination and calibration diagnostics...", flush=True)
            metric_rows = discrimination_and_calibration(targets, probabilities, mask, names, folds, statuses)
            baseline = variants[scenario_id("prune_by_noise_rate", 1.)]
            attribution_summary, attribution_rows = attribution(targets, probabilities, mask, names, baseline, disagreement)
            print("Verifying original Cleanlab/source artifacts remain unchanged...", flush=True)
            old.verify_sources(snapshot)
            write_json("source_integrity_after.json", dict(passed=True, protected_sha256_count=len(snapshot),
                        original_cleanlab_modified=False, labels_modified=False, oof_modified=False, features_modified=False,
                        threshold_or_filter_selected=False, calibration_fit=False, training_performed=False))
            write_text("CLEANLAB_THRESHOLD_DIAGNOSTIC.md", report(summary_rows, metric_rows, thresholds, attribution_summary,
                                                                  attribution_rows, variants, mask, len(snapshot)))
            functions = (find_multilabel_issues_per_class, get_confident_thresholds, compute_confident_joint,
                         _reduce_issues, _keep_at_least_n_per_class)
            output_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in ROOT.rglob("*") if p.is_file() and p.name != "runtime.log"}
            write_json("diagnostic_provenance.json", dict(completed_utc=datetime.now(timezone.utc).isoformat(),
                        python=sys.version, cleanlab=cleanlab.__version__, numpy=np.__version__, torch=str(torch.__version__),
                        sklearn=sklearn.__version__, sample_count=len(ids), native_class_names=names,
                        scenarios=[dict(filter_by=m, frac_noise=f) for m, f in SCENARIOS],
                        fixed_kwargs=old.FILTER_KWARGS, baseline_exact_reproduction=True,
                        inspected_apis=[dict(function=fn.__module__+"."+fn.__name__, signature=str(inspect.signature(fn)),
                                            source_file=inspect.getfile(fn), source_sha256=sha256(inspect.getfile(fn))) for fn in functions],
                        confidence_warnings=[str(w.message) for w in confidence_warnings],
                        source_integrity_pass=True, protected_source_count=len(snapshot), output_sha256=output_hashes,
                        calibration_bins="10 fixed equal-width bins; last includes p=1", calibration_fitted=False,
                        log_loss_epsilon=1e-15, threshold_selection_performed=False, chosen_method=None,
                        elapsed_seconds=time.perf_counter()-started, status="PASS"))
            print("PASS — sensitivity diagnostic only. Original results, labels and OOF probabilities unchanged.\nReport: "
                  + str(ROOT / "CLEANLAB_THRESHOLD_DIAGNOSTIC.md"), flush=True)


if __name__ == "__main__":
    main()
