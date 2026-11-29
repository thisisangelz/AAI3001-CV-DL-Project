"""Example images and the per-clip check for the README's classifier section, from saved predictions.

    python tools/build_classifier_examples.py [--drive PATH]

Inputs (nothing is retrained or re-run on a GPU):
- ``--drive`` (or CLASSIFIER_V3_DRIVE): ``ChimpACT_release_v1/classifier_v3_phase_a/full`` on the team Drive, for
  the saved predictions: out-of-fold predictions of CV partition 1 (frozen PriVi + logreg in
  ``cv_recordings/runs/privi``, fine-tuned VideoMAE-B in ``finetune/videomae_b/fold*/heldout_predictions.npz``)
  for the 19 train + validation recordings, and the final models' test predictions
  (``final_test/final_test_predictions.npz``) for the 4 test recordings.
- the v3 window manifest in ``notebooks/work/privi_v3_phase_a_artifacts/manifest`` and the ChimpACT videos in
  ``data/ChimpACT_release_v1/videos_full`` (for the frames drawn in the images).

Every prediction is smoothed exactly as the app does (``UI/v3_classifier.py::smooth_results``: per chimp-track,
a centred average of the 16 probabilities over 8.4 s), then compared with the single-label annotation.

Outputs: ``docs/readme_assets/classifier/cls_example_*.png`` and
``docs/classifier_review/evidence/c09_clip_scores.csv`` / ``c09_behaviour_coverage.csv``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from video_pipeline.v3_windows import load_v3_manifest, single_label_targets  # noqa: E402

ASSETS = ROOT / "docs" / "readme_assets" / "classifier"
EVIDENCE = ROOT / "docs" / "classifier_review" / "evidence"
VIDEOS = ROOT / "data" / "ChimpACT_release_v1" / "videos_full"
DEFAULT_DRIVE = "G:/.shortcut-targets-by-id/1Qm9dJOVccftFInVpIylO_t8O-o1ab7z_/ChimpACT_release_v1/classifier_v3_phase_a/full"
WINDOW_SECONDS = 8.4          # the app's default smoothing_seconds
GOOD, OK = 0.60, 0.40         # share of a clip's chimp-moments right: good >= 60%, OK 40-60%, poor < 40%

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
RIGHT, WRONG = "#2e8b57", "#c0392b"
# one fixed colour per behaviour (class order of the manifest), shared by every example figure
BEHAVIOUR_COLOURS = ["#1f77b4", "#ff7f0e", "#aec7e8", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896",
                     "#9467bd", "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#17becf"]
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})


def smooth(probs, times, tracks, window_seconds=WINDOW_SECONDS):
    """Same as UI/v3_classifier.py::smooth_results: per track, centred average over +-(window - 0.4)/2 s."""
    half = (window_seconds - 0.4) / 2 + 1e-6
    out = np.empty_like(probs)
    for track in np.unique(tracks):
        idx = np.flatnonzero(tracks == track)
        idx = idx[np.argsort(times[idx], kind="stable")]
        t, p = times[idx], probs[idx]
        cumulative = np.vstack([np.zeros((1, p.shape[1])), np.cumsum(p, axis=0)])
        lo = np.searchsorted(t, t - half, side="left")
        hi = np.searchsorted(t, t + half, side="right")
        out[idx] = (cumulative[hi] - cumulative[lo]) / (hi - lo)[:, None]
    return out


def load_predictions(drive: Path):
    windows, videos, meta = load_v3_manifest(ROOT / "notebooks/work/privi_v3_phase_a_artifacts/manifest")
    names = meta["class_names"]
    labels = {}
    for split in ("train", "validation", "test"):
        part = windows[windows.split == split]
        labels.update(zip(part.window_uid, single_label_targets(part, names, mutual_grooming="drop")[0]))
    windows["label"] = windows.window_uid.map(labels).astype(int)
    windows["time"] = [a * videos[v]["fps_den"] / videos[v]["fps_num"] for a, v in zip(windows.anchor_frame, windows.video_file)]

    # train + validation: out-of-fold predictions of CV partition 1 (the pool order of the CV notebook)
    pool = pd.concat([windows[windows.split == s] for s in ("train", "validation")], ignore_index=True)
    cv = json.loads((drive / "cv_recordings/cv_config.json").read_text())
    setting = pd.read_csv(drive / "cv_recordings/cv_results.csv").query("backbone == 'privi' and head == 'logreg'")["setting"].iloc[0]
    c_index = [f"C={c}" for c in cv["heads"]["logreg"]["C_grid"]].index(setting)
    privi, combo = {}, {}
    for fold in (1, 2, 3, 4):
        with np.load(drive / f"cv_recordings/runs/privi/logreg_r1_f{fold}.npz") as z:
            p_index, p_probs = z["index"], z["probs"][c_index].astype(np.float64)
        with np.load(drive / f"finetune/videomae_b/fold{fold}/heldout_predictions.npz") as z:
            v_order = {w: i for i, w in enumerate(z["index"])}
            v_probs = z["probs"].astype(np.float64)[[v_order[w] for w in p_index]]
        uids = pool.window_uid.to_numpy()[p_index]
        privi.update(zip(uids, p_probs)), combo.update(zip(uids, 0.5 * p_probs + 0.5 * v_probs))
    # test: the final models (trained on all 19 recordings)
    with np.load(drive / "final_test/final_test_predictions.npz", allow_pickle=True) as z:
        privi.update(zip(z["window_uids"], z["frozen_privi_logreg"].astype(np.float64)))
        combo.update(zip(z["window_uids"], z["combination_privi_fine_tuned_videomae_b"].astype(np.float64)))

    scored = windows[windows.window_uid.isin(privi.keys())].reset_index(drop=True)
    times, tracks = scored.time.to_numpy(), scored.track_uid.to_numpy()
    for name, store in (("privi", privi), ("combination", combo)):
        probs = np.stack([store[w] for w in scored.window_uid])
        scored[f"{name}_raw"] = probs.argmax(1)
        scored[f"{name}_smoothed"] = smooth(probs, times, tracks).argmax(1)
    return scored, names


def clip_scores(scored, names):
    labelled = scored[scored.label >= 0]
    rows = []
    for video, g in labelled.groupby("video_file"):
        row = {"video_file": video, "split": g.split.iloc[0], "chimp_tracks": g.track_uid.nunique(), "windows": len(g),
               "behaviours": "; ".join(sorted({names[i] for i in g.label}))}
        for model in ("privi", "combination"):
            row[f"{model}_share_right"] = round(float((g[f"{model}_smoothed"] == g.label).mean()), 4)
        share = row["combination_share_right"]
        row["verdict"] = "good" if share >= GOOD else "ok" if share >= OK else "poor"
        rows.append(row)
    clips = pd.DataFrame(rows).sort_values(["split", "video_file"])
    clips.to_csv(EVIDENCE / "c09_clip_scores.csv", index=False)

    # per behaviour: is there a clip where the combination gets most of that behaviour's moments right?
    cover = []
    for k, name in enumerate(names):
        best = None
        for video, g in labelled[labelled.label == k].groupby("video_file"):
            if len(g) >= 5:
                recall = float((g.combination_smoothed == k).mean())
                if best is None or recall > best[1]:
                    best = (video, recall, len(g))
        cover.append({"behaviour": name, "best_clip": best[0] if best else "", "best_clip_recall": round(best[1], 4) if best else np.nan,
                      "windows_in_that_clip": best[2] if best else 0, "has_clip_with_recall_ge_60pct": bool(best and best[1] >= GOOD)})
    pd.DataFrame(cover).to_csv(EVIDENCE / "c09_behaviour_coverage.csv", index=False)
    summary = clips.groupby(["verdict", "split"]).size().unstack(fill_value=0)
    print(summary, "\n", pd.DataFrame(cover)[["behaviour", "best_clip_recall"]].to_string(index=False))
    return clips


def read_frame(video, index):
    cap = cv2.VideoCapture(str(VIDEOS / video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    assert ok, f"cannot read frame {index} of {video}"
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def overlay(scored, names, video, frame, model, path, title, focus_tracks=None, crop=None):
    rows = scored[(scored.video_file == video) & (scored.anchor_frame == frame) & (scored.label >= 0)]
    if focus_tracks is not None:
        rows = rows[rows.track_uid.isin(focus_tracks)]
    image = read_frame(video, frame)
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * image.shape[0] / image.shape[1] if crop is None else 5.2))
    ax.imshow(image); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for _, r in rows.sort_values("crop_xyxy", key=lambda c: c.map(lambda b: -(b[2] - b[0]))).iterrows():
        x0, y0, x1, y1 = r.crop_xyxy
        pred, true = int(r[f"{model}_smoothed"]), int(r.label)
        colour = RIGHT if pred == true else WRONG
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=2))
        text = f"{names[pred]} ✓" if pred == true else f"{names[pred]} ✗\ntrue: {names[true]}"
        ax.text(x0 + 2, y0 + 2, text, va="top", ha="left", fontsize=8, color="white", fontweight="bold",
                bbox=dict(facecolor=colour, edgecolor="none", pad=1.5))
    if crop:
        ax.set_xlim(crop[0], crop[2]); ax.set_ylim(crop[3], crop[1])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / path, dpi=140)
    plt.close(fig)
    print("saved", path, len(rows), "chimps")


def timeline(scored, names, video, model, path):
    g = scored[(scored.video_file == video) & (scored.label >= 0)].sort_values("time")
    tracks = list(dict.fromkeys(g.sort_values(["time"]).track_uid))
    present = sorted(set(g.label) | set(g[f"{model}_smoothed"]))
    colour = dict(enumerate(BEHAVIOUR_COLOURS))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(tracks) + 1.9))
    step = 0.4
    for i, track in enumerate(tracks):
        t = g[g.track_uid == track]
        y = len(tracks) - 1 - i
        for _, r in t.iterrows():
            ax.add_patch(Rectangle((r.time - step / 2, y + 0.04), step, 0.4, color=colour[int(r[f"{model}_smoothed"])], linewidth=0))
            ax.add_patch(Rectangle((r.time - step / 2, y - 0.42), step, 0.4, color=colour[int(r.label)], linewidth=0))
    ax.set_yticks(range(len(tracks)), [f"chimp {len(tracks) - i}" for i in range(len(tracks))])
    ax.set_xlim(g.time.min() - 0.3, g.time.max() + 0.3); ax.set_ylim(-0.6, len(tracks) - 0.4)
    ax.set_xlabel("seconds"); ax.tick_params(axis="y", length=0)
    ax.set_title("Per-chimp timeline: top bar = prediction (8.4 s smoothing), bottom bar = annotation")
    ax.legend(handles=[Patch(color=colour[k], label=names[k]) for k in present], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ASSETS / path, dpi=140)
    plt.close(fig)
    print("saved", path, len(tracks), "tracks")


def smoothing_strip(scored, names, path):
    # a long test track (>= 30 s) that flickers a lot without smoothing and that smoothing gets mostly right:
    # chosen to show the mechanism, not to estimate how often smoothing helps (that is in the README tables)
    test = scored[(scored.split == "test") & (scored.label >= 0)]
    best = None
    for track, g in test.groupby("track_uid"):
        g = g.sort_values("time")
        if g.time.max() - g.time.min() < 30 or (g.privi_smoothed == g.label).mean() < 0.6:
            continue
        switches = int((g.privi_raw.to_numpy()[1:] != g.privi_raw.to_numpy()[:-1]).sum())
        if best is None or switches > best[1]:
            best = (track, switches)
    g = test[test.track_uid == best[0]].sort_values("time")
    present = sorted(set(g.label) | set(g.privi_raw) | set(g.privi_smoothed))
    colour = dict(enumerate(BEHAVIOUR_COLOURS))
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for y, column, name in ((2, "privi_raw", "no smoothing"), (1, "privi_smoothed", "8.4 s smoothing"), (0, "label", "annotation")):
        for _, r in g.iterrows():
            ax.add_patch(Rectangle((r.time - 0.2, y - 0.35), 0.4, 0.7, color=colour[int(r[column])], linewidth=0))
    ax.set_yticks([2, 1, 0], ["no smoothing", "8.4 s smoothing", "annotation"]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(g.time.min() - 0.3, g.time.max() + 0.3); ax.set_ylim(-0.5, 2.5); ax.set_xlabel("seconds")
    raw = int((g.privi_raw.to_numpy()[1:] != g.privi_raw.to_numpy()[:-1]).sum())
    smoothed = int((g.privi_smoothed.to_numpy()[1:] != g.privi_smoothed.to_numpy()[:-1]).sum())
    ax.set_title(f"One test chimp, frozen PriVi + logreg: {raw} label changes without smoothing, {smoothed} with")
    ax.legend(handles=[Patch(color=colour[k], label=names[k]) for k in present], loc="upper center",
              bbox_to_anchor=(0.5, -0.32), ncol=len(present), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ASSETS / path, dpi=140)
    plt.close(fig)
    print("saved", path, best[0], raw, "->", smoothed, "right raw/smoothed:",
          round(float((g.privi_raw == g.label).mean()), 3), round(float((g.privi_smoothed == g.label).mean()), 3))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive", default=os.environ.get("CLASSIFIER_V3_DRIVE", DEFAULT_DRIVE))
    drive = Path(parser.parse_args(argv).drive)
    ASSETS.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    scored, names = load_predictions(drive)
    clip_scores(scored, names)

    test = scored[(scored.split == "test") & (scored.label >= 0)]
    # crowded scene: the test frame with the most annotated chimps (middle of the clip on ties)
    counts = test.groupby(["video_file", "anchor_frame"]).size()
    video = counts.idxmax()[0]
    frames = counts[video][counts[video] == counts.max()].index.to_numpy()
    frame = int(frames[len(frames) // 2])
    overlay(scored, names, video, frame, "privi", "cls_example_crowded.png",
            f"Crowded test frame, PriVi + logreg with 8.4 s smoothing ({counts.max()} chimps)")
    timeline(scored, names, video, "privi", "cls_example_timeline.png")

    # failure: the grooming pair in the test video discussed in the README
    groom = "Azibo_ObsChimp_2017_06_14_c_clip_18000_19000.mp4"
    g = test[test.video_file == groom]
    both = g.groupby("anchor_frame").label.agg(lambda s: {names.index("grooming"), names.index("being groomed")} <= set(s))
    frame = int(both[both].index[len(both[both]) // 2])
    overlay(scored, names, groom, frame, "privi", "cls_example_grooming.png",
            "Grooming pair on test: both chimps read as another behaviour")
    smoothing_strip(scored, names, "cls_example_smoothing.png")


if __name__ == "__main__":
    main()
