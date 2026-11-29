"""Single-label evaluation for the v3 behaviour classifier (agreed with the single-label rule).

Every model, frozen-feature head or fine-tuned network, is scored with the same functions so
results are comparable across phases (README: Classifier v3 / dataset preparation):

- primary: **macro-F1** over the classes present in the split;
- also: macro-F1 over the *well-supported* classes, balanced accuracy, accuracy, per-class
  F1 / precision / recall, macro AP (one-vs-rest, from probabilities), confusion matrix;
- uncertainty: bootstrap over **chimp-tracks** (windows of one track are near-duplicates, and
  validation has only 3 recordings, so resampling windows would understate the spread);
- paired bootstrap: two models scored on the same resampled tracks, for "is A better than B".

All metrics are computed from confusion counts, so a bootstrap of 1,000 resamples takes well
under a second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

WELL_SUPPORTED_MIN_TRACKS = 5
WELL_SUPPORTED_MIN_RECORDINGS = 2


def class_support(labels: np.ndarray, tracks, recordings, class_names: list[str]) -> pd.DataFrame:
    """Windows, chimp-tracks and recordings per class, and whether the class is well supported.

    A class is well supported when it comes from at least 5 chimp-tracks and 2 recordings;
    otherwise its score depends on very few individuals and is treated as anecdotal.
    """

    labels = np.asarray(labels)
    frame = pd.DataFrame({"label": labels, "track": np.asarray(tracks), "recording": np.asarray(recordings)})
    frame = frame[frame.label >= 0]
    rows = []
    for k, name in enumerate(class_names):
        part = frame[frame.label == k]
        rows.append({"class": name, "windows": len(part), "tracks": part.track.nunique(),
                     "recordings": part.recording.nunique()})
    table = pd.DataFrame(rows).set_index("class")
    table["well_supported"] = ((table.tracks >= WELL_SUPPORTED_MIN_TRACKS)
                               & (table.recordings >= WELL_SUPPORTED_MIN_RECORDINGS))
    return table


def _per_group_counts(y_true, y_pred, groups, num_classes):
    """True positives, false positives, false negatives per (group, class), shape (G, K) each."""

    group_ids, group_index = np.unique(np.asarray(groups), return_inverse=True)
    shape = (len(group_ids), num_classes)
    tp, fp, fn = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    hit = y_true == y_pred
    np.add.at(tp, (group_index[hit], y_true[hit]), 1)
    np.add.at(fp, (group_index[~hit], y_pred[~hit]), 1)
    np.add.at(fn, (group_index[~hit], y_true[~hit]), 1)
    return tp, fp, fn


def _scores_from_counts(tp, fp, fn, class_mask=None):
    """Macro-F1, balanced accuracy and accuracy from counts (..., K); classes without support are skipped."""

    support = tp + fn
    present = support > 0
    if class_mask is not None:
        present = present & class_mask
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(present, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), np.nan)
        recall = np.where(present, tp / np.maximum(support, 1e-12), np.nan)
        macro_f1 = np.nanmean(f1, axis=-1)
        balanced_accuracy = np.nanmean(recall, axis=-1)
    accuracy = tp.sum(-1) / np.maximum(support.sum(-1), 1e-12)
    return macro_f1, balanced_accuracy, accuracy


def single_label_metrics(y_true, prob, class_names, *, well_supported=None) -> dict:
    """Headline metrics for one model on one split. ``prob`` is (N, K); prediction = argmax.

    Windows with label -1 (dropped by the single-label rule) are ignored.
    """

    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=np.float64)
    keep = y_true >= 0
    y_true, prob = y_true[keep], prob[keep]
    k = len(class_names)
    if prob.shape != (len(y_true), k):
        raise ValueError(f"prob has shape {prob.shape}, expected ({len(y_true)}, {k})")
    y_pred = prob.argmax(1)
    tp, fp, fn = (c[0] for c in _per_group_counts(y_true, y_pred, np.zeros(len(y_true)), k))
    macro_f1, balanced_accuracy, accuracy = _scores_from_counts(tp, fp, fn)
    out = {"macro_f1": float(macro_f1), "balanced_accuracy": float(balanced_accuracy), "accuracy": float(accuracy)}
    if well_supported is not None:
        out["macro_f1_well_supported"] = float(_scores_from_counts(tp, fp, fn, np.asarray(well_supported))[0])
    aps = [average_precision_score(y_true == c, prob[:, c]) for c in range(k) if (y_true == c).any()]
    out["macro_ap"] = float(np.mean(aps))
    return out


def per_class_table(y_true, prob, class_names) -> pd.DataFrame:
    """Support, precision, recall, F1 and AP for each class, plus the class most often predicted instead."""

    y_true, prob = np.asarray(y_true), np.asarray(prob)
    keep = y_true >= 0
    y_true, prob = y_true[keep], prob[keep]
    y_pred = prob.argmax(1)
    matrix = confusion_matrix(y_true, y_pred, len(class_names))
    rows = []
    for c, name in enumerate(class_names):
        tp, support, predicted = matrix[c, c], matrix[c].sum(), matrix[:, c].sum()
        errors = matrix[c].copy()
        errors[c] = 0
        rows.append({
            "class": name, "support": int(support), "predicted": int(predicted),
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else np.nan,
            "f1": 2 * tp / (support + predicted) if support else np.nan,
            "ap": average_precision_score(y_true == c, prob[:, c]) if support else np.nan,
            "most_confused_with": class_names[int(errors.argmax())] if errors.sum() else "",
            "share_to_that_class": errors.max() / support if support else np.nan,
        })
    return pd.DataFrame(rows).set_index("class")


def confusion_matrix(y_true, y_pred, num_classes) -> np.ndarray:
    """Counts, rows = true class, columns = predicted class."""

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def _bootstrap_weights(groups, n_boot, seed):
    """(n_boot, G) draw counts of each group: resampling G groups with replacement."""

    n_groups = len(np.unique(np.asarray(groups)))
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot).astype(np.float64)


def bootstrap_scores(y_true, prob, groups, num_classes, *, n_boot=1000, seed=0, class_mask=None) -> pd.DataFrame:
    """Macro-F1, balanced accuracy and accuracy on ``n_boot`` resamples of the groups (chimp-tracks)."""

    y_true, prob, groups = np.asarray(y_true), np.asarray(prob), np.asarray(groups)
    keep = y_true >= 0
    counts = _per_group_counts(y_true[keep], prob[keep].argmax(1), groups[keep], num_classes)
    weights = _bootstrap_weights(groups[keep], n_boot, seed)
    tp, fp, fn = (weights @ c for c in counts)
    macro_f1, balanced_accuracy, accuracy = _scores_from_counts(tp, fp, fn, class_mask)
    return pd.DataFrame({"macro_f1": macro_f1, "balanced_accuracy": balanced_accuracy, "accuracy": accuracy})


def bootstrap_interval(y_true, prob, groups, num_classes, *, metric="macro_f1", n_boot=1000, seed=0,
                       class_mask=None, level=0.95) -> tuple[float, float]:
    """Percentile interval of ``metric`` over chimp-track resamples."""

    values = bootstrap_scores(y_true, prob, groups, num_classes, n_boot=n_boot, seed=seed,
                              class_mask=class_mask)[metric].to_numpy()
    tail = (1 - level) / 2
    return float(np.nanquantile(values, tail)), float(np.nanquantile(values, 1 - tail))


def paired_bootstrap(y_true, prob_a, prob_b, groups, num_classes, *, metric="macro_f1", n_boot=1000, seed=0,
                     class_mask=None) -> dict:
    """Difference A - B on the same resampled chimp-tracks.

    Returns the observed difference, a 95% interval and the share of resamples in which A is
    better. If the interval contains 0, the two models are not reliably different.
    """

    y_true, groups = np.asarray(y_true), np.asarray(groups)
    a = bootstrap_scores(y_true, prob_a, groups, num_classes, n_boot=n_boot, seed=seed, class_mask=class_mask)[metric]
    b = bootstrap_scores(y_true, prob_b, groups, num_classes, n_boot=n_boot, seed=seed, class_mask=class_mask)[metric]
    difference = (a - b).to_numpy()
    full_a = _full_metric(y_true, prob_a, num_classes, metric, class_mask)
    full_b = _full_metric(y_true, prob_b, num_classes, metric, class_mask)
    return {"difference": full_a - full_b, "low": float(np.nanquantile(difference, 0.025)),
            "high": float(np.nanquantile(difference, 0.975)), "share_a_better": float(np.nanmean(difference > 0))}


def _full_metric(y_true, prob, num_classes, metric, class_mask):
    keep = np.asarray(y_true) >= 0
    counts = _per_group_counts(np.asarray(y_true)[keep], np.asarray(prob)[keep].argmax(1), np.zeros(keep.sum()), num_classes)
    names = ("macro_f1", "balanced_accuracy", "accuracy")
    return float(_scores_from_counts(*(c[0] for c in counts), class_mask)[names.index(metric)])


def evaluate_and_review(y_true, prob, groups, class_names, *, well_supported=None, n_boot=1000, seed=0) -> dict:
    """Everything reported for one model on one split, in one call.

    Returns a dict with ``metrics`` (headline numbers plus the 95% chimp-track bootstrap interval of
    macro-F1), ``per_class`` (table) and ``confusion`` (counts, rows = true class).
    """

    metrics = single_label_metrics(y_true, prob, class_names, well_supported=well_supported)
    low, high = bootstrap_interval(y_true, prob, groups, len(class_names), n_boot=n_boot, seed=seed)
    metrics.update({"macro_f1_low": low, "macro_f1_high": high})
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    keep = y_true >= 0
    return {"metrics": metrics, "per_class": per_class_table(y_true, prob, class_names),
            "confusion": confusion_matrix(y_true[keep], prob[keep].argmax(1), len(class_names))}


def plot_confusion(ax, confusion, class_names, *, title="", well_supported=None):
    """Row-normalised confusion matrix (share of each true class), counts kept in the cells' shading only."""

    rows = confusion.sum(1, keepdims=True)
    share = np.divide(confusion, rows, out=np.zeros(confusion.shape, dtype=float), where=rows > 0)
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    labels = [f"{n}{'' if well_supported is None or well_supported[i] else ' *'}" for i, n in enumerate(class_names)]
    ax.set_xticks(range(len(class_names)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(class_names)), [f"{l} ({round(r)})" for l, r in zip(labels, rows[:, 0])], fontsize=7)
    for (i, j), value in np.ndenumerate(share):
        if value >= 0.05:
            ax.text(j, i, f"{value:.2f}"[1:] if value < 0.995 else "1", ha="center", va="center", fontsize=5.5,
                    color="white" if value > 0.55 else "#0b0b0b")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (windows)")
    ax.set_title(title, fontsize=9)
    return image
