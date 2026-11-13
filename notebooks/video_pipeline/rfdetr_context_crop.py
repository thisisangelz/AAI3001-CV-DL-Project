"""Recording-holdout crop ablation with native RF-DETR training and epoch recovery.

Only this experiment's training dataset is adapted. Frozen labels, original
helpers, validation preprocessing and the baseline artifacts are never edited.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from . import rfdetr_baseline as rf, rfdetr_merged as merged, rfdetr_merged_data as data
from .pilot import rf_pilot_callback


DEFAULT_POLICY = dict(version=1, probability=.20, resolution=512, small_short_side=64.,
                      overlap_fraction=.30, margin_min=.15, margin_max=.35,
                      min_side_fraction=.25, max_area_fraction=.75, attempts=12)
REASONS = ["not_selected", "no_candidate", "no_safe_crop", "applied"]
TRACE_COLUMNS = ["epoch", "draw", "train_index", "selected", "applied", "retained", "reason", "x", "y", "width", "height"]


def validate_policy(policy):
    if (set(policy) != set(DEFAULT_POLICY) or policy["version"] != 1 or policy["resolution"] != 512
            or not 0 < policy["probability"] <= 1 or not 0 < policy["overlap_fraction"] <= 1
            or not 0 <= policy["margin_min"] <= policy["margin_max"] <= 1
            or not 0 < policy["min_side_fraction"] < 1 or not 0 < policy["max_area_fraction"] < 1
            or policy["attempts"] < 1 or int(policy["attempts"]) != policy["attempts"]
            or policy["small_short_side"] <= 0):
        raise ValueError("Invalid crop policy; use a separate experiment for a changed policy")


def _seed(seed, epoch, draw, sample_id, purpose):
    text = json.dumps([int(seed), int(epoch), int(draw), str(sample_id), purpose])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (2**32 - 1)


def groups(boxes, fraction):
    """Connected box-overlap groups; this is geometry, not an occlusion/age label."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    n = len(b)
    if not n: return []
    areas = (b[:, 2:] - b[:, :2]).prod(1)
    if not np.isfinite(b).all() or (areas <= 0).any(): raise ValueError("Invalid frozen boxes")
    inter = np.maximum(0, np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2])).prod(2)
    links = inter / np.minimum(areas[:, None], areas[None, :]) >= fraction
    remaining, result = set(range(n)), []
    while remaining:
        component, todo = set(), [min(remaining)]
        while todo:
            i = todo.pop()
            if i in component: continue
            component.add(i); remaining.discard(i)
            todo.extend(j for j in sorted(remaining) if links[i, j])
        result.append(sorted(component))
    return result


def crop_membership(boxes, roi):
    """Reject any new partial animal box; retain complete boxes or exclude them entirely."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x, y, w, h = roi
    inside = (b[:, 0] >= x - 1e-5) & (b[:, 1] >= y - 1e-5) & (b[:, 2] <= x+w+1e-5) & (b[:, 3] <= y+h+1e-5)
    intersects = (b[:, 2] > x + 1e-5) & (b[:, 3] > y + 1e-5) & (b[:, 0] < x+w-1e-5) & (b[:, 1] < y+h-1e-5)
    return inside, bool(np.any(intersects & ~inside))


def choose_crop(boxes, width, height, policy, seed, *, force=False):
    validate_policy(policy)
    rng = random.Random(int(seed))
    selected = force or rng.random() < policy["probability"]
    result = dict(selected=bool(selected), applied=False, reason="not_selected", roi=None, retained=len(boxes))
    if not selected: return result
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    sizes = np.minimum((b[:, 2]-b[:, 0]) * 512/width, (b[:, 3]-b[:, 1]) * 512/height)
    candidates = [g for g in groups(b, policy["overlap_fraction"])
                  if len(g) > 1 or any(sizes[i] < policy["small_short_side"] for i in g)]
    result["reason"] = "no_candidate" if not candidates else "no_safe_crop"
    for _ in range(policy["attempts"] if candidates else 0):
        group = rng.choice(candidates)
        lo, hi = b[group, :2].min(0), b[group, 2:].max(0)
        margin = rng.uniform(policy["margin_min"], policy["margin_max"])
        cw = math.ceil(max((hi[0]-lo[0]) * (1+2*margin),
                           (hi[1]-lo[1]) * (1+2*margin) * width/height,
                           width * policy["min_side_fraction"]))
        ch = math.ceil(cw * height/width)
        if cw > width or ch > height or cw*ch > width*height*policy["max_area_fraction"]: continue
        xmin, xmax = max(0, math.ceil(hi[0]-cw)), min(math.floor(lo[0]), width-cw)
        ymin, ymax = max(0, math.ceil(hi[1]-ch)), min(math.floor(lo[1]), height-ch)
        if xmin > xmax or ymin > ymax: continue
        roi = [rng.randint(xmin, xmax), rng.randint(ymin, ymax), cw, ch]
        keep, partial = crop_membership(b, roi)
        if partial or not all(keep[i] for i in group): continue
        return dict(selected=True, applied=True, reason="applied", roi=roi, retained=int(keep.sum()))
    return result


def crop_image_target(image, target, roi):
    """Native absolute-xyxy target, before flip/resize/normalisation; preserve image ID."""
    x, y, width, height = roi
    boxes = target["boxes"]
    keep, partial = crop_membership(boxes.detach().cpu().numpy(), roi)
    if partial or not keep.any(): raise ValueError("Crop would truncate an annotation or remove every animal")
    keep = torch.as_tensor(keep, device=boxes.device)
    out = target.copy()
    n = len(boxes)
    for key in ["labels", "area", "iscrowd"]:
        if key in out:
            if len(out[key]) != n: raise ValueError("Misaligned per-instance target fields")
            out[key] = out[key][keep].clone()
    if "masks" in out or "keypoints" in out: raise ValueError("This ablation is box-only")
    out["boxes"] = boxes[keep].clone() - boxes.new_tensor([x, y, x, y])
    out["area"] = (out["boxes"][:, 2:] - out["boxes"][:, :2]).prod(1)
    out["size"] = torch.tensor([height, width])
    return image.crop((x, y, x+width, y+height)), out


class TargetTransform:
    def __init__(self, native, roi):
        from rfdetr.datasets._torchvision import Compose, RandomSelect, Resize
        if not isinstance(native, Compose) or not isinstance(native.transforms[0], RandomSelect):
            raise ValueError("Expected the pinned torchvision resize/crop branch; refusing a different backend")
        self.roi = roi
        self.tail = Compose([Resize((512, 512)), *native.transforms[1:]])

    def __call__(self, image, target):
        image, target = crop_image_target(image, target, self.roi)
        return self.tail(image, target)


@contextmanager
def augmentation_rng(seed):
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])


class CropDataset:
    """Single-worker native dataset adapter. Sampler keys include epoch and draw index."""
    def __init__(self, native, rows, policy, seed):
        self.native, self.rows, self.policy, self.seed = native, rows.reset_index(drop=True), policy, seed
        if not hasattr(native, "_draft_size") or not hasattr(native, "_transforms"):
            raise ValueError("Expected pinned native CocoDetection")
        if list(native.ids) != list(range(1, len(rows)+1)): raise ValueError("Native COCO order differs")
        TargetTransform(native._transforms, [0, 0, 1, 1])  # Check transform layout even if no crop is applied.

    def __len__(self): return len(self.rows)

    def __getitem__(self, key):
        epoch, draw, index = (int(i) for i in key)
        row = self.rows.iloc[index]
        decision = choose_crop(row.gt_boxes, row.width, row.height, self.policy,
                               _seed(self.seed, epoch, draw, row.sample_id, "crop"))
        transform, draft = self.native._transforms, self.native._draft_size
        try:
            if decision["applied"]:
                # The baseline may use JPEG draft decoding. Zoomed views need the original detail.
                self.native._draft_size = None
                self.native._transforms = TargetTransform(transform, decision["roi"])
            with augmentation_rng(_seed(self.seed, epoch, draw, row.sample_id, "native")):
                image, target = self.native[index]
        finally:
            self.native._transforms, self.native._draft_size = transform, draft
        target = target.copy()
        target["crop_trace"] = torch.tensor([epoch+1, draw, index, int(decision["selected"]),
            int(decision["applied"]), decision["retained"], REASONS.index(decision["reason"]),
            *(decision["roi"] or [0, 0, 0, 0])], dtype=torch.int64)
        return image, target


def configure(root, baseline_name="merged512_v3_draw75_v1", name="merged512_v3_contextcrop20_v1", *, policy=None):
    root = Path(root).resolve()
    baseline = merged.artifact_dir(root, baseline_name)
    directory = merged.artifact_dir(root, name)
    if directory == baseline: raise ValueError("Use a separate crop experiment")
    policy = deepcopy(policy or DEFAULT_POLICY); validate_policy(policy)
    _, rows, identity, original = data.load_frozen_dataset(root, baseline)
    if original["resolution"] != 512 or original["sampler"]["epoch_draws"] != 15264:
        raise ValueError("Expected the current frozen 512 baseline")
    if merged.implementation_identity() != original["code"]: raise ValueError("Baseline helper versions changed")
    if {**rf.versions(), "av": importlib.metadata.version("av")} != original["versions"]:
        raise ValueError("Use the pinned cvdl environment")
    pretrained = root / "notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/library_cache/rfdetr/rf-detr-small.pth"
    if rf.file_hash(pretrained) != original["initialization_sha256"]: raise ValueError("Generic initialization changed")
    config = deepcopy(original)
    config.update(experiment=name, crop_policy=policy,
                  crop_implementation=rf.file_hash(__file__),
                  baseline_experiment=dict(name=baseline_name, config_sha256=rf.file_hash(baseline / "run_config.json")),
                  review_notes={"P3": "User confirms chimps are visible at frame 17; earlier frames are not newly adjudicated here.",
                                "G2": "User reviewed G2 and considers it fine.",
                                "labels": "Retain frozen native annotations; these notes do not edit or certify annotations."})
    config["recipe"]["epochs"] = 30
    config["stopping"].update(max_epochs=30, first_eligible_epoch=6, patience=5)
    rf.guard_config(directory / "run_config.json", config)
    rf.guard_config(directory / "dataset_identity.json", identity)
    manifest = directory / "frame_manifest.csv"
    if manifest.exists():
        if rf.file_hash(manifest) != rf.file_hash(baseline / "frame_manifest.csv"):
            raise ValueError("Crop experiment's frozen frame manifest changed")
    else:
        manifest.write_bytes((baseline / "frame_manifest.csv").read_bytes())
    rf.atomic_json({"frames": rf.file_hash(manifest), "dataset": config["dataset"]}, directory / "manifest_integrity.json")
    for folder in ["data", "figures", "metrics", "predictions", "sampling", "crop_audit", "models/rfdetr_small"]:
        (directory / folder).mkdir(parents=True, exist_ok=True)
    rf.atomic_json(config["review_notes"], directory / "review_notes.json")
    return directory, config, rows, pretrained


def prepare_export(directory, config, rows):
    root = next(p for p in Path(directory).resolve().parents if (p / "notebooks/video_pipeline").is_dir())
    baseline = merged.artifact_dir(root, config["baseline_experiment"]["name"])
    data.reuse_frozen_export(rows, directory, config["dataset"], baseline)


def policy_preview(rows, policy, seed, destination, *, draws=512):
    """CPU geometry previews and estimated application rate, without changing labels."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    indices = merged.epoch_sample_indices(merged.sampler_weights(rows), draws, seed, 0)
    sample = []
    for draw, index in enumerate(indices):
        row = train.iloc[index]
        d = choose_crop(row.gt_boxes, row.width, row.height, policy, _seed(seed, 0, draw, row.sample_id, "crop"))
        sample.append(dict(source_id=row.source_id, selected=d["selected"], applied=d["applied"], reason=d["reason"]))
    sample = pd.DataFrame(sample)
    rates = sample.groupby("source_id").agg(draws=("applied", "size"), selected=("selected", "sum"), applied=("applied", "sum"))
    rates["applied_fraction"] = rates.applied / rates.draws
    rates.to_csv(destination / "preview_application_rates.csv")
    examples = []
    for source, pool in train.groupby("source_id", sort=True):
        used = set()
        for row in pool.sample(frac=1, random_state=seed).itertuples():
            if row.component_uid in used: continue
            d = choose_crop(row.gt_boxes, row.width, row.height, policy, _seed(seed, 0, 0, row.sample_id, "preview"), force=True)
            if d["applied"]:
                examples.append((row, d)); used.add(row.component_uid)
            if len(used) == 3: break
    if not examples: raise ValueError("No safe crops found; inspect the policy before training")
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 3.6*len(examples)), squeeze=False, constrained_layout=True)
    for (row, d), (left, right) in zip(examples, axes):
        image = Image.open(row.image_path).convert("RGB")
        target = {"boxes": torch.tensor(row.gt_boxes, dtype=torch.float32), "labels": torch.zeros(len(row.gt_boxes), dtype=torch.int64)}
        cropped, target2 = crop_image_target(image, target, d["roi"])
        for ax, im, boxes in [(left, image, row.gt_boxes), (right, cropped, target2["boxes"].tolist())]:
            ax.imshow(im)
            for x, y, x2, y2 in boxes:
                ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor="lime", lw=1.3))
            ax.axis("off")
        x, y, w, h = d["roi"]
        left.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="orange", lw=2))
        left.set_title(f"{row.source_id}: {row.native_video_id[:38]} / f{row.centre_frame}", fontsize=9)
        right.set_title(f"Retain {d['retained']}/{len(row.gt_boxes)} complete boxes; then resize to 512", fontsize=9)
    fig.suptitle("Forced safe-crop geometry examples, before native flip/normalisation; actual training attempts are probabilistic", fontsize=11)
    path = destination / "context_crop_preflight.png"; fig.savefig(path, dpi=130); plt.close(fig)
    return rates.reset_index(), path


def crop_audit_callback(rows, run, config):
    from pytorch_lightning import Callback
    pool = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    policy = config["crop_policy"]
    destination = run.directory.parent.parent / "crop_audit"

    class CropAudit(Callback):
        def __init__(self): self.history = []; self.completed_epochs = 0

        def state_dict(self):
            return {"policy": policy, "history": deepcopy(self.history), "completed_epochs": self.completed_epochs}

        def load_state_dict(self, state):
            if state["policy"] != policy: raise ValueError("Checkpoint crop policy changed")
            self.history = deepcopy(state["history"]); self.completed_epochs = state["completed_epochs"]

        def on_train_start(self, trainer, module):
            if self.completed_epochs != run.progress.completed_epochs: raise ValueError("Crop audit and recovery history disagree")
            self.write_sidecars()

        def on_train_epoch_start(self, trainer, module): self.traces = []

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.traces.extend(torch.stack([t["crop_trace"] for t in batch[1]]).detach().cpu().tolist())

        def on_train_epoch_end(self, trainer, module):
            epoch = trainer.current_epoch + 1
            expected = merged.epoch_sample_indices(merged.sampler_weights(rows), config["sampler"]["epoch_draws"], config["seed"], epoch-1)
            if ([r[0] for r in self.traces] != [epoch]*len(expected)
                    or [r[1] for r in self.traces] != list(range(len(expected)))
                    or [r[2] for r in self.traces] != expected): raise ValueError("Actual crop draws differ from frozen sampler")
            table = pd.DataFrame(self.traces, columns=TRACE_COLUMNS)
            table["source_id"] = [pool.iloc[i].source_id for i in expected]
            summaries = []
            for source, group in table.groupby("source_id", sort=True):
                summaries.append(dict(epoch=epoch, source_id=source, draws=len(group), selected=int(group.selected.sum()),
                                      applied=int(group.applied.sum()), applied_fraction=float(group.applied.mean())))
            self.history.append(dict(epoch=epoch, trace_sha256=rf.digest(self.traces), summaries=summaries))
            self.completed_epochs = epoch
            run.source_metrics = {**getattr(run, "source_metrics", {}), **{
                f"{r['source_id']}_crop_fraction": r["applied_fraction"] for r in summaries}}

        def write_sidecars(self):
            if self.completed_epochs != run.progress.completed_epochs: raise ValueError("Refusing uncommitted crop ledger")
            summary = [r for h in self.history for r in h["summaries"]]
            rf.atomic_write(destination / "application_by_epoch.csv", lambda p: pd.DataFrame(summary).to_csv(p, index=False))
            for entry in self.history:
                target = destination / f"epoch_{entry['epoch']:04d}.csv"
                if target.exists(): continue
                epoch = entry["epoch"]
                indices = merged.epoch_sample_indices(merged.sampler_weights(rows), config["sampler"]["epoch_draws"], config["seed"], epoch-1)
                trace = []
                for draw, index in enumerate(indices):
                    row = pool.iloc[index]
                    d = choose_crop(row.gt_boxes, row.width, row.height, policy, _seed(config["seed"], epoch-1, draw, row.sample_id, "crop"))
                    trace.append([epoch, draw, index, int(d["selected"]), int(d["applied"]), d["retained"], REASONS.index(d["reason"]), *(d["roi"] or [0,0,0,0])])
                if rf.digest(trace) != entry["trace_sha256"]: raise ValueError("Cannot reproduce committed crop geometry")
                table = pd.DataFrame(trace, columns=TRACE_COLUMNS)
                table["sample_id"] = [pool.iloc[i].sample_id for i in indices]
                table["source_id"] = [pool.iloc[i].source_id for i in indices]
                rf.atomic_write(target, lambda p: table.to_csv(p, index=False))

    return CropAudit()


def request_stop(directory):
    marker = Path(directory) / "STOP_AFTER_EPOCH"
    marker.write_text("Stop after validation and the next completed-epoch checkpoint.\n", encoding="utf-8")
    return marker


def train(run, rows, directory, pretrained, *, session_hours=None, stop_after_epoch=None):
    """Native training; exact completed-epoch recovery, with clean session stops."""
    from rfdetr import RFDETRSmall
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from rfdetr.training.callbacks.best_model import BestModelCallback
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, Sampler
    directory, config = Path(directory), run.identity
    if not torch.cuda.is_available(): raise RuntimeError("Use the CUDA cvdl kernel")
    if config["crop_implementation"] != rf.file_hash(__file__): raise ValueError("Crop helper changed; use a new experiment")
    if {**rf.versions(), "av": importlib.metadata.version("av")} != config["versions"]: raise ValueError("Environment changed")
    if rf.file_hash(pretrained) != config["initialization_sha256"]: raise ValueError("Initialization changed")
    merged.verify_snapshot(rows, directory, config)
    action, state = run.inspect(); del state
    print("Training action:", action)
    if action == "reuse": return
    if session_hours is not None and session_hours <= 0: raise ValueError("Session hours must be positive")
    if stop_after_epoch is not None and stop_after_epoch <= run.progress.completed_epochs:
        raise ValueError("Stop epoch must be later than the last completed epoch")
    marker = directory / "STOP_AFTER_EPOCH"
    if marker.exists():
        print("A clean-stop request is still present. Remove it with the new control cell before resuming.")
        return
    merged.configure_environment(directory, config["seed"])
    detector = RFDETRSmall(device="cuda", resolution=512, pretrain_weights=str(pretrained))
    detector._align_num_classes_from_dataset(str(directory / "data/coco"))
    mc = detector.model_config
    tc = detector.get_train_config(dataset_dir=str(directory / "data/coco"), output_dir=str(run.directory),
        seed=config["seed"], resume=str(run.latest) if action == "resume" else None, **config["recipe"])
    if mc.freeze_encoder or mc.resolution != 512 or mc.num_classes != 1: raise ValueError("Unexpected model architecture")
    del detector; gc.collect(); torch.cuda.empty_cache()
    resolved = tc.model_dump(mode="json"); resolved.pop("resume", None)
    run.resolved({"train_config": resolved, "model_config": mc.model_dump(mode="json"), "crop_policy": config["crop_policy"],
                  "metric": run.metric, "weights": run.weights})
    rf.atomic_json({"train_config": resolved, "model_config": mc.model_dump(mode="json")}, run.directory / "training_config.json")
    pool = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    weights = merged.sampler_weights(rows, config["sampler"]["balance"])

    class DrawSampler(Sampler):
        def __init__(self, owner): self.owner = owner
        def __len__(self): return config["sampler"]["epoch_draws"]
        def __iter__(self):
            epoch = self.owner.trainer.current_epoch
            indices = merged.epoch_sample_indices(weights, len(self), config["seed"], epoch)
            return iter((epoch, draw, index) for draw, index in enumerate(indices))

    class CropData(RFDETRDataModule):
        def train_dataloader(self):
            base = super().train_dataloader()
            dataset = self._require_dataset(self._dataset_train, "fit")
            if len(dataset) != len(pool): raise ValueError("Native pool length changed")
            wrapper = CropDataset(dataset, pool, config["crop_policy"], config["seed"])
            return DataLoader(wrapper, batch_size=config["recipe"]["batch_size"], sampler=DrawSampler(self),
                              num_workers=0, collate_fn=base.collate_fn, pin_memory=base.pin_memory, drop_last=True)

    coverage = merged.sampling_coverage_callback(rows, run, config)
    audit = crop_audit_callback(rows, run, config)
    started = time.monotonic()

    class CropCheckpoint(type(rf_pilot_callback(run))):
        def on_train_epoch_end(self, trainer, module):
            super().on_train_epoch_end(trainer, module)
            # Publish only after the full checkpoint contains both audited callback states.
            coverage.write_sidecars(); audit.write_sidecars()
            merged.update_estimate(run)
            stop = (marker.exists() or (session_hours is not None and time.monotonic()-started >= session_hours*3600)
                    or (stop_after_epoch is not None and run.progress.completed_epochs >= stop_after_epoch))
            if stop and not run.progress.finished:
                trainer.should_stop = True
                print("Clean session stop: full epoch checkpoint saved. Rerun this section to resume.")

    module = RFDETRModelModule(mc, tc)
    if not all(p.requires_grad for p in module.model.parameters()): raise ValueError("This experiment requires a fully trainable model")
    dm = CropData(mc, tc)
    trainer = build_trainer(tc, mc, accelerator="gpu", devices=1)
    trainer.callbacks = [c for c in trainer.callbacks if not isinstance(c, (ModelCheckpoint, BestModelCallback))]
    trainer.callbacks += [merged.source_macro_callback(rows, run, config["evaluation"]), coverage, audit, CropCheckpoint()]
    try:
        trainer.fit(module, dm, ckpt_path=str(run.latest) if action == "resume" else None, weights_only=False)
    finally:
        del trainer, dm, module; gc.collect(); torch.cuda.empty_cache()


def status(directory, config):
    run = merged.make_run(Path(directory) / "models/rfdetr_small", config)
    action, state = run.inspect(); del state
    print("Recovery state:", action, "| committed epochs:", run.progress.completed_epochs,
          "| selected epoch:", run.progress.best_epoch, "| stopping reason:", run.progress.reason)
    return run


def smoke_check(root, config, rows, pretrained):
    """Two short native epochs, with a real stop/reload between them; separate artifacts."""
    parts = []
    for (source, split), pool in rows.groupby(["source_id", "split"], sort=True):
        if split == "train":
            eligible = []
            for row in pool.itertuples():
                if choose_crop(row.gt_boxes, row.width, row.height, config["crop_policy"], 42, force=True)["applied"]:
                    eligible.append(row.Index)
                if len(eligible) == 4: break
            part = pd.concat([pool.loc[eligible], pool.head(8)]).drop_duplicates("sample_id").head(8)
        else:
            part = pool.head(4)
        parts.append(part)
    chosen = pd.concat(parts).sort_values(["split", "source_id", "video_id", "centre_frame"]).reset_index(drop=True)
    directory = merged.artifact_dir(root, config["experiment"] + "_smoke")
    cfg = deepcopy(config); cfg["experiment"] += "_smoke"
    identity = cfg["dataset_identity"]
    identity["selected_frames_sha256"] = rf.digest(chosen.drop(columns=["image_path", "video_path"]).to_dict("records"))
    identity["smoke_only"] = True
    cfg["dataset"] = identity["dataset_signature"] = rf.digest(identity)
    cfg["sampler"]["epoch_draws"] = 32
    cfg["recipe"]["epochs"] = cfg["stopping"]["max_epochs"] = 2
    # Keep early stopping ineligible in this interface test: both epochs must execute.
    cfg["stopping"]["first_eligible_epoch"] = 6
    rf.guard_config(directory / "run_config.json", cfg)
    manifest = directory / "frame_manifest.csv"
    if not manifest.exists(): data.save_manifest(chosen, manifest)
    chosen = data.load_manifest(manifest)
    if rf.digest(chosen.drop(columns=["image_path", "video_path"]).to_dict("records")) != identity["selected_frames_sha256"]:
        raise ValueError("Smoke manifest changed")
    rf.atomic_json({"frames": rf.file_hash(manifest), "dataset": cfg["dataset"]}, directory / "manifest_integrity.json")
    for folder in ["data", "crop_audit", "sampling", "models/rfdetr_small"]:
        (directory / folder).mkdir(parents=True, exist_ok=True)
    rf.guard_config(directory / "data/export_identity.json", {"dataset": cfg["dataset"], "jpeg_quality": 95, "format": 1})
    rf.atomic_json({r.sample_id: rf.file_hash(r.image_path) for r in chosen.itertuples()}, directory / "data/image_index.json")
    for folder, split in [("train", "train"), ("valid", "val"), ("test", "val")]:
        target = directory / "data/coco" / folder
        records = chosen.loc[chosen.split.eq(split)].to_dict("records")
        for record in records: record["file_name"] = Path(os.path.relpath(record["image_path"], target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records), target / "_annotations.coco.json")
    run = merged.make_run(directory / "models/rfdetr_small", cfg)
    action, state = run.inspect(); del state
    if action == "fresh":
        train(run, chosen, directory, pretrained, stop_after_epoch=1)
    run = merged.make_run(directory / "models/rfdetr_small", cfg)
    action, state = run.inspect()
    if run.progress.completed_epochs == 1 and action != "resume": raise RuntimeError("Clean stop cannot resume")
    del state
    if action != "reuse": train(run, chosen, directory, pretrained)
    action, state = run.inspect()
    required = {"optimizer_states", "lr_schedulers", "callbacks", "loops", "pilot", "rng"}
    audits = [s for s in state["callbacks"].values() if isinstance(s, dict) and "policy" in s]
    coverage = [s for s in state["callbacks"].values() if isinstance(s, dict) and "pool_signature" in s]
    if (action != "reuse" or run.progress.completed_epochs != 2 or not required <= set(state)
            or len(audits) != 1 or audits[0]["completed_epochs"] != 2
            or len(coverage) != 1 or coverage[0]["completed_epochs"] != 2 or sum(coverage[0]["counts"]) != 64):
        raise RuntimeError("Smoke recovery lost committed training/audit state")
    if not any(s["applied"] for h in audits[0]["history"] for s in h["summaries"]):
        raise RuntimeError("Smoke never exercised a targeted crop")
    del state
    from rfdetr import RFDETRSmall
    model = RFDETRSmall.from_checkpoint(str(run.best), trust_checkpoint=True, device="cuda")
    try: model.predict(merged._smoke_image(chosen), threshold=.01)
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()
    result = dict(status="passed", completed_epochs=2, stopped_and_resumed=True,
                  optimizer_scheduler_ema_rng_coverage_crop_audit=True, best_ema_reload=True)
    rf.atomic_json(result, directory / "smoke_result.json")
    print("PASS: crop training, epoch stop/resume, full recovery ledgers and selected EMA reload.")
    return directory


def evaluate(config, rows, directory, *, run=False, refresh=False):
    """Same frozen validation frames, new selected EMA versus the matched 512 baseline."""
    directory = Path(directory)
    root = next(p for p in directory.resolve().parents if (p / "notebooks/video_pipeline").is_dir())
    baseline = merged.artifact_dir(root, config["baseline_experiment"]["name"])
    if rf.file_hash(baseline / "run_config.json") != config["baseline_experiment"]["config_sha256"]:
        raise ValueError("Baseline experiment identity changed")
    validation = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    provenance = dict(dataset=config["dataset"], code=config["code"], versions=config["versions"],
                      scope="all frozen validation frames; sources reported separately",
                      comparison_role="current_v3_experiment")
    settings = {k: config["evaluation"][k] for k in ("min_score", "max_detections")}
    # Exact original cache identity. Never regenerate or overwrite the baseline predictions here.
    original = rf.cached_validation("merged_512", baseline / "models/rfdetr_small/checkpoint_best_total.pth",
        validation, baseline / "predictions", provenance, run=False, **settings)
    candidate = rf.cached_validation("contextcrop_512", directory / "models/rfdetr_small/checkpoint_best_total.pth",
        validation, directory / "predictions", {**provenance, "crop_policy": config["crop_policy"],
        "crop_implementation": config["crop_implementation"]}, run=run, refresh=refresh, **settings)
    predictions = {name: records for name, records in [("baseline_512", original), ("contextcrop_512", candidate)] if records is not None}
    table = merged.reports(predictions, validation, directory / "metrics", config["evaluation"]["operating_confidence"])
    if not table.empty:
        table["comparison_role"] = table.model.map({"baseline_512": "matched_512_baseline", "contextcrop_512": "crop_candidate"})
        table["matched_v3_control"] = True
        table["comparison_note"] = "Same frozen v3 pool/splits and recipe; crop training augmentation differs; separate selected EMA checkpoints"
        table.to_csv(directory / "metrics/validation_detectors.csv", index=False)
    return predictions, table
