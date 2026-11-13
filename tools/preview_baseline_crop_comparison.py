"""Compare section-15.2 frames with seeded native baseline augmentation (CPU only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/work/augmentation_comparison"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "notebooks"))


def main():
    print("Loading CPU augmentation libraries; no model or training is started.", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    import torch
    from rfdetr.datasets.coco import build_roboflow_from_coco
    from rfdetr.datasets._torchvision import RandomSelect, RandomHorizontalFlip
    from video_pipeline import rfdetr_context_crop as crop
    from video_pipeline import rfdetr_merged_data as data

    torch.set_num_threads(2)
    artifact = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts"
    current = artifact / "merged512_v3_contextcrop20_v1"
    baseline = artifact / "merged512_v3_draw75_v1"
    config = json.loads((current / "run_config.json").read_text())
    saved = json.loads((baseline / "models/rfdetr_small/training_config.json").read_text())
    train = data.load_manifest(current / "frame_manifest.csv")
    train = train.loc[train.split.eq("train")].reset_index(drop=True)

    # Identical source/block ordering, frame shuffle, seed and forced crop as policy_preview.
    examples = []
    for source, pool in train.groupby("source_id", sort=True):
        used = set()
        for row in pool.sample(frac=1, random_state=config["seed"]).itertuples():
            if row.component_uid in used:
                continue
            decision = crop.choose_crop(row.gt_boxes, row.width, row.height, config["crop_policy"],
                crop._seed(config["seed"], 0, 0, row.sample_id, "preview"), force=True)
            if decision["applied"]:
                examples.append((row, decision))
                used.add(row.component_uid)
            if len(used) == 3:
                break
    assert len(examples) == 6

    args = SimpleNamespace(**{**saved["model_config"], **saved["train_config"]})
    native = build_roboflow_from_coco("train", args, 512)
    assert native.ids == list(range(1, len(train) + 1))
    selector = native._transforms.transforms[0]
    assert isinstance(selector, RandomSelect)
    log = {}

    class RecordBranch:
        def __init__(self, transform, name):
            self.transform, self.name = transform, name

        def __call__(self, image, target):
            log["branch"] = self.name
            return self.transform(image, target)

    class RecordFlip:
        def __init__(self, transform):
            self.transform = transform

        def __call__(self, image, target):
            state = torch.get_rng_state()
            log["horizontal_flip"] = bool(torch.rand(()) < self.transform.p)
            torch.set_rng_state(state)
            return self.transform(image, target)

    selector.transform1 = RecordBranch(selector.transform1, "Full-frame resize")
    selector.transform2 = RecordBranch(selector.transform2, "Random crop + resize")
    for i, transform in enumerate(native._transforms.transforms):
        if isinstance(transform, RandomHorizontalFlip):
            native._transforms.transforms[i] = RecordFlip(transform)

    fig, axes = plt.subplots(6, 3, figsize=(18, 21.6), squeeze=False, layout="constrained")
    manifest = []
    normalizer = native._transforms.transforms[-1]
    mean = torch.tensor(normalizer._normalize.mean).reshape(3, 1, 1)
    std = torch.tensor(normalizer._normalize.std).reshape(3, 1, 1)

    def panel(ax, image, boxes):
        ax.imshow(image)
        for x, y, x2, y2 in boxes:
            ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor="lime", lw=1.3))
        ax.axis("off")

    for i, ((row, decision), (left, middle, right)) in enumerate(zip(examples, axes)):
        image = Image.open(row.image_path).convert("RGB")
        target = {"boxes": torch.tensor(row.gt_boxes, dtype=torch.float32),
                  "labels": torch.zeros(len(row.gt_boxes), dtype=torch.int64)}
        cropped, target2 = crop.crop_image_target(image, target, decision["roi"])
        panel(left, image, row.gt_boxes)
        x, y, w, h = decision["roi"]
        left.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="orange", lw=2))
        left.set_title(f"Original: {row.source_id}\n{row.native_video_id[:38]} / f{row.centre_frame}", fontsize=10)
        panel(middle, cropped, target2["boxes"].tolist())
        middle.set_title(f"Targeted crop: retain {decision['retained']}/{len(row.gt_boxes)} whole boxes\nSame 15.2 crop, before final resize / flip", fontsize=10)

        seed = crop._seed(config["seed"], 0, i, row.sample_id, "baseline_comparison")
        log.clear()
        with crop.augmentation_rng(seed):
            augmented, augmented_target = native[row.Index]
        assert augmented.shape == (3, 512, 512)
        assert augmented_target["image_id"].item() == row.Index + 1
        rgb = (augmented.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        b = augmented_target["boxes"].cpu()
        xyxy = torch.cat([b[:, :2] - b[:, 2:]/2, b[:, :2] + b[:, 2:]/2], dim=1) * 512
        assert torch.isfinite(xyxy).all() and (xyxy >= -0.01).all() and (xyxy <= 512.01).all()
        panel(right, rgb, xyxy.tolist())
        flip = "horizontal flip" if log["horizontal_flip"] else "no flip"
        right.set_title(f"Baseline: {log['branch']}; {flip}\n512 x 512; {len(b)}/{len(row.gt_boxes)} labels retained (clipping allowed)", fontsize=10)
        entry = dict(sample_id=row.sample_id, source_id=row.source_id,
            native_video_id=row.native_video_id, frame=int(row.centre_frame),
            train_index=int(row.Index), targeted_roi=decision["roi"], seed=seed,
            baseline_retained=len(b), baseline_boxes_xyxy=xyxy.tolist(), **log)
        manifest.append(entry)
        print(f"Row {i+1}: {row.source_id} / f{row.centre_frame}: {log}", flush=True)

    fig.suptitle("Same six frames: original | section 15.2 targeted crop | baseline native training view\n"
        "Green = ground-truth labels; orange = targeted window. Baseline is one seeded example per frame, not a historical replay.\n"
        "Targeted crops are forced for illustration; baseline branches/flips are sampled normally. Normalisation reversed for display.",
        fontsize=13)
    path = OUT / "section15_2_with_baseline_augmentation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    (OUT / "section15_2_with_baseline_augmentation.json").write_text(json.dumps({
        "historical_replay": False, "baseline_config": str(baseline / "models/rfdetr_small/training_config.json"),
        "baseline_draft_size": native._draft_size, "rows": manifest}, indent=2), encoding="utf-8")
    print("Saved:", path, flush=True)


if __name__ == "__main__":
    main()
