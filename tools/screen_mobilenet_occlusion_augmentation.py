"""Small TRAIN-only frozen-model sensitivity screen, never a training trial.

Procedural patches are deliberately labelled prototypes, not realistic new zoo
images. Box area covered is not animal visibility. No masks/copy-paste are faked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import mobilenet_sampling_experiment as lean

VARIANTS = ("unchanged", "wood_patch_10", "wood_patch_20",
            "leaf_patches_10", "leaf_patches_20", "dappled_shadow")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def geometry(row):
    boxes = np.asarray(row.gt_boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 1:
        return "single"
    overlap = box_iou(torch.tensor(boxes), torch.tensor(boxes)).numpy()
    np.fill_diagonal(overlap, 0)
    return "box_overlap_proxy" if overlap.max() > .05 else "separated_multi"


def pick(rows):
    rows = rows.loc[rows.num_chimps.gt(0)].copy()
    rows["condition"] = [geometry(r) for r in rows.itertuples()]
    rng = np.random.default_rng(214)
    rows["shuffle"] = rng.random(len(rows))
    selected = []
    # Stratified, recording-round-robin sample selected before model predictions.
    for _, group in rows.groupby(["source_id", "condition"], sort=True):
        group = group.sort_values("shuffle")
        queues = [g.index.tolist() for _, g in group.groupby("recording_group", sort=True)]
        rng.shuffle(queues)
        chosen = []
        while len(chosen) < 8 and any(queues):
            for queue in queues:
                if queue and len(chosen) < 8:
                    chosen.append(queue.pop())
        selected.extend(chosen)
    return rows.loc[selected].reset_index(drop=True)


def augment(image, boxes, name, seed):
    """One internal patch per eligible image; keep all GT-coordinate extrema clear.

    Interior safeguards limit invalid supervision, but cannot certify body extent
    or pre-existing physical occlusion without foreground/visibility annotations.
    """
    if name == "unchanged":
        return image.copy(), dict(applied=False, focus=-1, box_area_covered=0.)
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    if name == "dappled_shadow":
        yy, xx = np.mgrid[:h, :w]
        field = np.zeros((h, w), dtype=np.float32)
        for _ in range(7):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            sx, sy = rng.uniform(25, 100), rng.uniform(25, 100)
            field += np.exp(-.5 * (((xx-cx)/sx)**2 + ((yy-cy)/sy)**2))
        field = np.clip(field, 0, 1)
        result = np.uint8(np.clip(image.astype(float) * (1-.35*field[..., None]), 0, 255))
        return result, dict(applied=True, focus=-1, box_area_covered=0.)
    wh = boxes[:, 2:] - boxes[:, :2]
    eligible = np.where((wh.min(1) >= 45) & (wh.prod(1) >= 4000))[0]
    if not len(eligible):
        return image.copy(), dict(applied=False, focus=-1, box_area_covered=0.)
    focus = int(eligible[rng.integers(len(eligible))])
    x1, y1, x2, y2 = boxes[focus]
    bw, bh = x2-x1, y2-y1
    fraction = int(name.rsplit("_", 1)[1]) / 100
    mask_image = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask_image)
    if name.startswith("wood"):
        # Shared location/orientation for mild and moderate variants.
        cy = float(rng.uniform(y1+.35*bh, y1+.65*bh))
        thickness = fraction*bh/.75
        draw.rectangle((int(x1+.125*bw), int(cy-thickness/2),
                        int(x2-.125*bw), int(cy+thickness/2)), fill=255)
    else:
        # Scatter ellipse-shaped foliage, inside the original box rather than
        # altering its extent. These are synthetic foliage-coloured cutouts.
        count = 14
        radius = (fraction*bw*bh/(count*np.pi))**.5
        for _ in range(count):
            cx = float(rng.uniform(x1+.25*bw, x2-.25*bw))
            cy = float(rng.uniform(y1+.25*bh, y2-.25*bh))
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), fill=255)
    mask = np.array(mask_image) > 0
    # Protect narrow extrema bands for EVERY GT, including nearby animals.
    for a, b, c, d in boxes:
        a, b, c, d = np.clip(np.rint([a, b, c, d]), 0, 512).astype(int)
        pad = 3
        mask[max(0, b-pad):min(h, b+pad), max(0, a):min(w, c)] = False
        mask[max(0, d-pad):min(h, d+pad), max(0, a):min(w, c)] = False
        mask[max(0, b):min(h, d), max(0, a-pad):min(w, a+pad)] = False
        mask[max(0, b):min(h, d), max(0, c-pad):min(w, c+pad)] = False
    colour = np.array([99, 75, 50] if name.startswith("wood") else [64, 89, 41])
    noise = rng.normal(0, 11, (h, w, 1))
    texture = np.uint8(np.clip(colour+noise, 0, 255))
    result = np.where(mask[..., None], texture, image).astype(np.uint8)
    a, b, c, d = np.clip(np.rint([x1, y1, x2, y2]), 0, 512).astype(int)
    covered = float(mask[b:d, a:c].sum() / max(1, (c-a)*(d-b)))
    return result, dict(applied=bool(mask.any()), focus=focus, box_area_covered=covered)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    started = time.perf_counter()
    run = Path(read(ROOT / "notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/LATEST.json")["directory"])
    identity = read(run / "identity.json")
    rows = pick(bench.data.load_manifest(run / "inputs/train.csv"))
    assert set(rows.split) == {"train"} and len(rows) <= 48
    control = ROOT / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt"
    assert bench.rf.file_hash(control) == identity["control_sha256"]
    token = hashlib.sha256((bench.rf.file_hash(__file__)+str(time.time_ns())).encode()).hexdigest()[:12]
    output = ROOT / "notebooks/work/mobilenet_augmentation_feasibility" / token
    output.mkdir(parents=True)
    bench.environment(output, seed=42)
    rows.drop(columns=["gt_boxes", "gt_chimp_ids", "instance_uids"]).to_csv(output / "selected_training_frames.csv", index=False)
    dataset = bench.Frames(rows, 512)
    images, targets = [], []
    ledger = read(ROOT / identity["dataset_pin"]["reference"] / "data/image_index.json")
    for i, row in rows.iterrows():
        assert bench.rf.file_hash(row.image_path) == ledger[row.sample_id]
        im, gt, _ = dataset[i]
        images.append(np.uint8(np.rint(im.permute(1, 2, 0).numpy()*255)))
        targets.append(gt.numpy())
    print("SCREEN", len(rows), "TRAIN-only images; zero optimizer updates", output, flush=True)
    adapter = bench.Adapter("fasterrcnn_mobile", identity["config"], pretrained=False, device="cuda")
    saved = torch.load(control, map_location="cpu", weights_only=False)
    adapter.model.load_state_dict(saved["model"], strict=True)
    adapter.predict(torch.zeros(4, 3, 512, 512))  # warmup excluded from timing
    all_records, metadata, timing, summaries = {}, [], [], []
    for variant in VARIANTS:
        arrays, infos = [], []
        before = time.perf_counter()
        for i, image in enumerate(images):
            aug, info = augment(image, targets[i], variant, 147+i)
            arrays.append(aug); infos.append(info)
        augmentation_seconds = time.perf_counter()-before
        before = time.perf_counter(); records = []
        for first in range(0, len(rows), 4):
            batch = torch.from_numpy(np.stack(arrays[first:first+4])).permute(0, 3, 1, 2).float()/255
            predictions = adapter.predict(batch)
            for offset, (boxes, scores) in enumerate(predictions):
                i = first+offset; row = rows.iloc[i]
                records.append(dict(sample_id=row.sample_id, source_id=row.source_id, width=512, height=512,
                    gt_boxes=targets[i].tolist(), pred_boxes=boxes, scores=scores))
                metadata.append(dict(variant=variant, sample_id=row.sample_id, source_id=row.source_id,
                    condition=row.condition, **infos[i]))
        inference_seconds = time.perf_counter()-before
        table = lean.score(records); table["variant"] = variant
        summaries.append(table)
        all_records[variant] = records
        timing.append(dict(variant=variant, images=len(rows), augmentation_seconds=augmentation_seconds,
            augmentation_ms_per_image=1000*augmentation_seconds/len(rows), inference_seconds=inference_seconds))
        print(variant, table.loc[table.source.eq("source_macro"), ["AP50_95", "AP50"]].round(2).to_dict("records"), flush=True)
    pd.concat(summaries).to_csv(output / "frozen_sensitivity.csv", index=False)
    pd.DataFrame(timing).to_csv(output / "processing_cost.csv", index=False)
    pd.DataFrame(metadata).to_csv(output / "transformation_metadata.csv", index=False)
    (output / "predictions.json").write_text(json.dumps(all_records), encoding="utf-8")
    # Every image is available to review; no outcome-selected successes.
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for source in sorted(rows.source_id.unique()):
        indices = [int(rows.loc[rows.source_id.eq(source) & rows.condition.eq(condition)].index[0])
                   for condition in ("single", "separated_multi", "box_overlap_proxy")]
        fig, axes = plt.subplots(3, 4, figsize=(13, 10))
        shown = ("unchanged", "wood_patch_20", "leaf_patches_20", "dappled_shadow")
        for rowno, i in enumerate(indices):
            for col, variant in enumerate(shown):
                image, info = augment(images[i], targets[i], variant, 147+i)
                ax = axes[rowno, col]; ax.imshow(image); ax.axis("off")
                for b in targets[i]:
                    ax.add_patch(Rectangle(b[:2], b[2]-b[0], b[3]-b[1], fill=False, edgecolor="cyan", linewidth=1))
                for b, s in zip(all_records[variant][i]["pred_boxes"], all_records[variant][i]["scores"]):
                    if s >= .5:
                        ax.add_patch(Rectangle(b[:2], b[2]-b[0], b[3]-b[1], fill=False, edgecolor="magenta", linewidth=1))
                ax.set_title(variant.replace("_", " ")+f"\n{rows.iloc[i].condition}; cover {info['box_area_covered']:.0%}", fontsize=9)
        fig.suptitle(source+" — TRAIN prototypes: cyan GT, magenta predictions at score .5\nBox overlap is a proxy; coverage is box area, not animal visibility", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(output / (source+"_preview.png"), dpi=130); plt.close(fig)
    result = dict(directory=str(output), frames=len(rows), source_counts=rows.groupby("source_id").size().to_dict(),
        groups=rows.recording_group.nunique(), components=rows.component_uid.nunique(),
        checkpoint_sha256=identity["control_sha256"], optimizer_updates=0, train_only=True,
        variants=list(VARIANTS), total_seconds=time.perf_counter()-started,
        limitations=["Frozen-model sensitivity does NOT predict improvement after augmentation training.",
            "Small condition-stratified TRAIN sample, not held-out performance or a population estimate.",
            "Wood/foliage are procedural patch prototypes, not verified realistic logs/vegetation.",
            "Box-overlap proxies are not manually verified physical occlusion labels.",
            "Box-area mask coverage is NOT visible animal fraction; existing occlusion is unknown.",
            "Copy-paste was not tested: current input records lack checked foreground masks.",
            "Inference/CPU transform timing is a screen, not a full training-loader benchmark."])
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
