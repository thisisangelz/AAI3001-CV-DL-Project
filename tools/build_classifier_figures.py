"""Charts and diagrams for the README's classifier section, written to docs/readme_assets/classifier/.

    python tools/build_classifier_figures.py

- Result charts read only committed tables: docs/classifier_review/evidence/ (copied from the team Drive by
  tools/collect_classifier_evidence.py) and notebooks/work/v3_temporal_smoothing/.
- The pre-v3 head chart uses the phase B summary table printed in privi_classifier_comparison_phase_b.ipynb
  (post_hurdle branch); its values are listed below.
- The clip figure needs the ChimpACT videos in data/ChimpACT_release_v1/videos_full (skipped otherwise).
- The diagrams (cls_*.drawio) are exported with the draw.io desktop CLI when it is installed (DRAWIO or PATH).
Example frames and per-clip scores come from tools/build_classifier_examples.py.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "readme_assets" / "classifier"
EV = ROOT / "docs" / "classifier_review" / "evidence"
SMOOTHING = ROOT / "notebooks" / "work" / "v3_temporal_smoothing"

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})
NAMES = {"privi": "PriVi ViT-L", "vjepa_vitl": "V-JEPA ViT-L", "videomae_b": "VideoMAE-B", "mvit_v2_s": "MViT-v2-S",
         "x3d_m": "X3D-M", "dinov2_vitb14": "DINOv2 ViT-B/14", "r2plus1d_18": "R(2+1)D-18",
         "mobilenet_v3_large": "MobileNetV3-L"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def dumbbell(ax, labels, a, b, a_name, b_name, fmt="{:.2f}", gap=0.006):
    y = np.arange(len(labels))[::-1]
    for yi, ai, bi in zip(y, a, b):
        ax.plot([ai, bi], [yi, yi], color=AXIS, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(a, y, s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3, label=a_name)
    ax.scatter(b, y, s=64, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3, label=b_name)
    for yi, ai, bi in zip(y, a, b):
        ax.text(max(ai, bi) + gap, yi, f"{fmt.format(ai)} → {fmt.format(bi)}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", fontsize=9)


def prev3_heads():
    # Phase A + B summary in privi_classifier_comparison_phase_b.ipynb (post_hurdle): well-supported macro AP,
    # mean of 3 seeds, validation (718 clips) and test (697 clips), fixed labels.
    ab = [("Temporal Transformer, shuffled", .420, .380), ("Temporal Transformer", .420, .395),
          ("Ensemble (linear + attentive)", .406, .345), ("Temporal 1D CNN", .401, .398),
          ("Logistic regression", .396, .354), ("Linear, mean+max", .378, .378), ("MLP, mean+max", .368, .328),
          ("MLP", .366, .375), ("Attentive head", .363, .293), ("Logistic regression, mean+max", .356, .353),
          ("Linear (baseline)", .355, .343), ("MLP, max", .346, .351), ("Linear, max", .345, .361),
          ("kNN", .334, .314), ("Logistic regression, max", .332, .330), ("LightGBM", .310, .338)]
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    dumbbell(ax, [r[0] for r in ab], [r[1] for r in ab], [r[2] for r in ab], "validation (718 clips)", "test (697 clips)")
    ax.set_xlabel("Macro AP, well-supported behaviours (mean of 3 seeds)"); ax.set_xlim(0.27, 0.47)
    ax.set_title("Pre-v3 heads on frozen PriVi features: validation and test disagree")
    save(fig, "cls_prev3_heads.png")


def results():
    cvr = pd.read_csv(EV / "c03_cv_results.csv", index_col=0)
    # CV leaderboard (best head per backbone)
    best = cvr.sort_values("macro_f1", ascending=False).groupby("backbone").head(1).sort_values("macro_f1", ascending=False)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(best))[::-1]
    for yi, (_, r) in zip(y, best.iterrows()):
        c = BLUE if r.backbone == "privi" else MUTED
        ax.plot([r.low, r.high], [yi, yi], color=c, lw=2, solid_capstyle="round", alpha=0.9)
        ax.scatter([r.macro_f1], [yi], s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(r.high + 0.004, yi, f"{r.macro_f1:.3f}  ({r['head']})", va="center", fontsize=9,
                color=INK if r.backbone == "privi" else INK2)
    ax.set_yticks(y, [NAMES[b] for b in best.backbone]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cross-validated macro-F1 over 19 recordings (dot) with 95% interval over recordings (line)")
    ax.set_xlim(0.09, 0.36); ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.set_title("Frozen backbones, best head each (3 × 4-fold CV over recordings)")
    save(fig, "cls_cv_leaderboard.png")

    # accuracy vs cost
    sl = pd.read_csv(EV / "c03_cv_shortlist.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for _, r in sl.iterrows():
        f1 = float(r["CV macro-F1"].split()[0]); ms = r["GPU ms per clip"]
        c = BLUE if r.backbone == "privi" else MUTED
        ax.scatter(ms, f1, s=80, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
        dx, ha = (3, "left") if r.backbone not in ("vjepa_vitl", "privi") else (-3, "right")
        ax.text(ms + dx, f1 + 0.003, NAMES[r.backbone], fontsize=9, ha=ha, color=INK if r.backbone == "privi" else INK2)
    ax.set_xlabel("GPU time per chimp clip, T4 (ms)"); ax.set_ylabel("CV macro-F1 (best head)")
    ax.set_xlim(0, 110); ax.set_ylim(0.13, 0.27); ax.grid(True); ax.set_axisbelow(True)
    ax.set_title("Accuracy vs cost of the frozen backbones")
    save(fig, "cls_accuracy_vs_cost.png")

    # fine-tuning vs frozen (CV partition 1, pooled held-out folds)
    ft = pd.read_csv(EV / "c05_finetune_summary.csv").set_index("backbone").loc["videomae_b"]
    comb = pd.read_csv(EV / "c05_combination_results.csv").set_index("model")["macro-F1"]
    bars = [("Frozen VideoMAE-B\n+ logreg", ft["frozen same backbone macro-F1"], MUTED),
            ("Fine-tuned\nVideoMAE-B", comb["fine-tuned VideoMAE-B"], ORANGE),
            ("Frozen PriVi\n+ logreg", comb["frozen PriVi + logreg"], BLUE),
            ("Average of\nPriVi + fine-tuned", comb["combination (average)"], AQUA)]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], width=0.56, color=[b[2] for b in bars], edgecolor=SURFACE, linewidth=2)
    for xi, b in zip(x, bars):
        ax.text(xi, b[1] + 0.004, f"{b[1]:.3f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [b[0] for b in bars]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.30); ax.set_ylabel("Macro-F1, held-out folds (19 recordings)")
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.set_title("Fine-tuning helps VideoMAE-B, but does not pass frozen PriVi")
    save(fig, "cls_finetune_vs_frozen.png")

    # CV vs final test
    test = pd.read_csv(EV / "c07_final_test_results.csv", index_col=0)["macro-F1"]
    logreg = cvr[cvr["head"] == "logreg"].set_index("backbone")["macro_f1"]
    rows = [("Frozen PriVi + logreg (app default)", logreg["privi"], test["frozen privi + logreg"]),
            ("PriVi + fine-tuned VideoMAE-B (average)*", comb["combination (average)"], test["combination (PriVi + fine-tuned VideoMAE-B)"]),
            ("Fine-tuned VideoMAE-B*", comb["fine-tuned VideoMAE-B"], test["fine-tuned videomae_b"])]
    rows += [(f"Frozen {NAMES[b]} + logreg" + (" (app fast)" if b == "mobilenet_v3_large" else ""), logreg[b],
              test[f"frozen {b} + logreg"])
             for b in ("vjepa_vitl", "mvit_v2_s", "videomae_b", "x3d_m", "dinov2_vitb14", "r2plus1d_18", "mobilenet_v3_large")]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    dumbbell(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], "cross-validation (19 recordings)",
             "test, final models (4 recordings)", fmt="{:.3f}")
    ax.set_xlim(0.10, 0.33); ax.set_xlabel("Macro-F1, no smoothing")
    ax.set_title("Cross-validation vs the test recordings")
    fig.text(0.01, 0.005, "* CV on partition 1 only (the fine-tuning folds); frozen rows average 3 partitions.", fontsize=8, color=MUTED)
    save(fig, "cls_cv_vs_test.png")

    # per behaviour, PriVi: CV vs test
    cvpc = pd.read_csv(EV / "c03_cv_per_class_f1.csv", index_col=0).loc["privi + logreg"]
    tpc = pd.read_csv(EV / "c07_final_test_per_class.csv", index_col=0)
    order = cvpc.sort_values(ascending=False).index.tolist()
    labels = [f"{c}{'' if tpc.loc[c, 'well supported'] else ' †'}" for c in order]
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    dumbbell(ax, labels, cvpc[order].to_numpy(), tpc.loc[order, "frozen privi + logreg"].to_numpy(),
             "cross-validation", "test (final model)", gap=0.018)
    ax.set_xlim(-0.02, 0.8); ax.set_xlabel("F1, frozen PriVi + logistic regression, no smoothing")
    ax.set_title("Per behaviour: social behaviours collapse on the test recordings")
    fig.text(0.01, 0.005, "† fewer than 5 chimp-tracks or 2 recordings in test: anecdotal.", fontsize=8, color=MUTED)
    save(fig, "cls_per_behaviour_cv_vs_test.png")

    # smoothing curve (CV partition 1, out-of-fold)
    curve = pd.read_csv(SMOOTHING / "smoothing_curve.csv")
    import json
    true_rate = json.loads((SMOOTHING / "smoothing_config.json").read_text())["annotation_switches_per_chimp_minute"]
    colours = {"frozen PriVi + logreg": BLUE, "fine-tuned VideoMAE-B": ORANGE, "combination (average)": AQUA}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for name, g in curve.groupby("model"):
        left.plot(g["window (s)"], g["macro-F1"], "o-", color=colours[name], label=name, ms=4, lw=2)
        right.plot(g["window (s)"], g["switches / chimp-minute"], "o-", color=colours[name], label=name, ms=4, lw=2)
    right.axhline(true_rate, color=INK2, linestyle="--", linewidth=1, label=f"annotations ({true_rate:.1f})")
    for ax in (left, right):
        ax.axvline(8.4, color=AXIS, lw=1); ax.grid(True); ax.set_axisbelow(True)
        ax.set_xlabel("smoothing window (s); 0.4 = none")
    left.set_ylabel("CV macro-F1 (19 recordings)"); right.set_ylabel("label changes per chimp-minute")
    right.set_yscale("log")
    right.set_yticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"]); right.minorticks_off()
    left.set_title("Correctness"); right.set_title("Flicker")
    left.legend(fontsize=8, loc="center right"); right.legend(fontsize=8)
    save(fig, "cls_smoothing_curve.png")


def clips():
    sys.path[:0] = [str(ROOT / "UI"), str(ROOT / "notebooks")]
    pkg = types.ModuleType("video_pipeline"); pkg.__path__ = [str(ROOT / "notebooks/video_pipeline")]
    sys.modules.setdefault("video_pipeline", pkg)
    import v3_classifier as v3
    from video_pipeline.v3_windows import load_v3_manifest, single_label_targets
    w, _, meta = load_v3_manifest(ROOT / "notebooks/work/privi_v3_phase_a_artifacts/manifest")
    C = meta["class_names"]
    val = w[w.split == "validation"].reset_index(drop=True)
    y = single_label_targets(val, C, mutual_grooming="drop")[0]
    picks = [int(np.flatnonzero(y == C.index(n))[len(np.flatnonzero(y == C.index(n))) // 3]) for n in ("moving", "grooming", "eating")]
    fig, axes = plt.subplots(len(picks), 6, figsize=(10, 1.95 * len(picks) + 0.4))
    for row, i in zip(axes, picks):
        r = val.iloc[i]
        clip = dict(v3.iter_clips(ROOT / "data/ChimpACT_release_v1/videos_full" / r.video_file,
                                  [(r.window_uid, list(r.sample_indices), list(r.crop_xyxy))]))[r.window_uid]
        for ax, slot in zip(row, (0, 3, 6, 8, 11, 15)):
            ax.imshow(clip[slot]); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"frame {slot + 1}" + (" (labelled)" if slot == 8 else ""), fontsize=8, color=INK2,
                         loc="center", fontweight="normal")
        row[0].set_ylabel(C[y[i]], fontsize=10, color=INK)
    fig.suptitle("What the classifier sees: one chimp, 16 frames over 0.8 s, one fixed crop (6 of 16 frames shown)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    save(fig, "cls_clip_frames.png")


def find_drawio():
    candidates = [os.environ.get("DRAWIO"), shutil.which("draw.io"), shutil.which("drawio"),
                  os.path.expandvars(r"%ProgramFiles%\draw.io\draw.io.exe"),
                  os.path.expandvars(r"%LOCALAPPDATA%\Programs\draw.io\draw.io.exe"),
                  "/Applications/draw.io.app/Contents/MacOS/draw.io"]
    return next((c for c in candidates if c and Path(c).exists()), None)


def diagrams():
    drawio = find_drawio()
    if not drawio:
        print("diagrams skipped (draw.io desktop not found); existing PNGs kept")
        return
    for src in sorted(OUT.glob("*.drawio")):
        subprocess.run([drawio, "--export", "--format", "png", "--scale", "2", "--border", "16",
                        "--output", str(src.with_suffix(".png")), str(src)], check=True, capture_output=True)
        print("exported", src.with_suffix(".png").name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prev3_heads()
    results()
    if (ROOT / "data/ChimpACT_release_v1/videos_full").exists():
        clips()
    else:
        print("clip figure skipped (no local ChimpACT videos); existing PNG kept")
    diagrams()


if __name__ == "__main__":
    main()
