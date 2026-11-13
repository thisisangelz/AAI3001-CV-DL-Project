"""RF-DETR training/evaluation for versioned merged detector datasets.

Reuse the established COCO metrics, prediction cache, viewer schema and full
epoch recovery. Keep this adapter separate so old experiment hashes stay valid.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from . import rfdetr_baseline as rf
from . import rfdetr_merged_data as data
from .pilot import PilotRun, rf_pilot_callback
from .rfdetr_resolution import update_estimate


METRIC = "val/ema_source_macro_AP50_95"
ARTIFACT_FOLDER = "notebooks/work/chimp_rfdetr_merged_training_artifacts"


def artifact_dir(project_root, name):
    if not name or any(not (c.isalnum() or c in "_-") for c in name):
        raise ValueError("Use an experiment name containing letters, digits, '_' or '-'")
    base = Path(project_root).resolve() / ARTIFACT_FOLDER
    return data.within(base / name, base)


def configure_environment(directory, seed=42):
    directory = Path(directory).resolve()
    library = directory / "library_cache"
    os.environ.update(RF_HOME=str(library / "rfdetr"), HF_HOME=str(library / "huggingface"),
        MPLCONFIGDIR=str(library / "matplotlib"), YOLO_CONFIG_DIR=str(library / "ultralytics"),
        WANDB_MODE="disabled", HF_HUB_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    library.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(library / "torch"))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Installed CUDA cumsum rejects strict determinism; do not promise fresh-run bit identity.
    torch.use_deterministic_algorithms(False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def implementation_identity():
    return {**rf.code_identity(), **{name: rf.file_hash(Path(__file__).with_name(name + ".py"))
        for name in ("rfdetr_merged", "rfdetr_merged_data", "rfdetr_resolution")}}


def configure(project_root, name, build, rows, dataset_identity, pretrained, reference_dir,
              *, seed=42, balance="source", recipe_overrides=None, stopping_overrides=None,
              resolution=640, draw_fraction=1.0, baseline_epoch_draws=None, sampling_reference=None):
    root = Path(project_root).resolve()
    data.require_v3(build)
    if dataset_identity.get("schema_version") != 3 or dataset_identity.get("recording_unit") != "split_assignments.component_uid":
        raise ValueError("Configure a fresh v3 component-aware dataset before training")
    directory = artifact_dir(root, name)
    configure_environment(directory, seed)
    reference = json.loads((Path(reference_dir) / "run_config.json").read_text())
    if reference["resolution"] != 640:
        raise ValueError("Reference must be the completed ChimpACT 640 experiment")
    if not Path(pretrained).is_file() or rf.file_hash(pretrained) != reference["initialization_sha256"]:
        raise ValueError("Use the SAME original released pretrained initialization as the ChimpACT 640 run")
    if balance not in {"source", "source_recording"}:
        raise ValueError("Balance must be source or source_recording")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution <= 0 or resolution % 32:
        raise ValueError("RF-DETR Small resolution must be a positive multiple of 32")
    recipe = deepcopy(reference["recipe"])
    recipe.update(num_workers=0, run_test=False, eval_base_model=False, eval_interval=1,
                  num_sanity_val_steps=0)
    recipe.update(recipe_overrides or {})
    if recipe["run_test"] or not recipe["use_ema"] or recipe.get("eval_base_model"):
        raise ValueError("This development experiment requires EMA validation and run_test=False")
    if recipe["num_workers"] != 0 or recipe["eval_interval"] != 1:
        raise ValueError("Epoch recovery/source scoring require num_workers=0 and evaluation each epoch")
    stop = deepcopy(reference["stopping"]); stop.update(stopping_overrides or {})
    if stop["max_epochs"] != recipe["epochs"]:
        raise ValueError("Stopping and native epoch budgets disagree")
    if not 1 <= stop["first_eligible_epoch"] <= stop["max_epochs"] or stop["patience"] < 1:
        raise ValueError("Invalid early-stopping epoch/patience")
    baseline_draws = aligned_draws(rows, recipe) if baseline_epoch_draws is None else baseline_epoch_draws
    draws = reduced_draws(baseline_draws, draw_fraction, recipe)
    versions = {**rf.versions(), "av": importlib.metadata.version("av")}
    if versions["rfdetr"] != "1.11.2":
        raise RuntimeError("Use the existing pinned rfdetr==1.11.2 cvdl environment")
    reference_policy = data.historical_reference_policy(rows, reference_dir)
    config = {"experiment": name, "resolution": resolution, "seed": seed,
        "merged_build": Path(build).resolve().relative_to(root).as_posix(),
        "dataset": dataset_identity["dataset_signature"], "dataset_identity": dataset_identity,
        "media_locations": {v: p for v,p in sorted(zip(rows.video_id, rows.video_path))},
        "reference_config_sha256": rf.file_hash(Path(reference_dir) / "run_config.json"),
        "historical_reference": reference_policy,
        "initialization_sha256": rf.file_hash(pretrained), "recipe": recipe, "stopping": stop,
        "sampler": {"balance": balance, "replacement": True, "epoch_draws": draws,
                    "baseline_epoch_draws": baseline_draws, "draw_fraction": draw_fraction,
                    "actual_draw_fraction": draws / baseline_draws,
                    "training_pool_frames": int(rows.split.eq("train").sum()),
                    "reference": sampling_reference,
                    "coverage": "actual ordered training image IDs; checkpoint-authoritative cumulative counts",
                    "seed_rule": "seed + native zero-based epoch; single GPU"},
        "selection_metric": METRIC, "versions": versions, "code": implementation_identity(),
        "evaluation": {"min_score": .01, "max_detections": 100, "operating_confidence": .5},
        "reproducibility": "Frozen inputs, seeded epoch sampler, full epoch recovery; fresh CUDA bit identity not guaranteed"}
    rf.guard_config(directory / "run_config.json", config)
    rf.guard_config(directory / "dataset_identity.json", dataset_identity)
    for folder in ("data", "models/rfdetr_small", "predictions", "metrics", "figures", "viewer_exports"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    manifest = directory / "frame_manifest.csv"
    if manifest.exists():
        old = data.load_manifest(manifest)
        if rf.digest(old.to_dict("records")) != rf.digest(rows.to_dict("records")):
            # CSV float parsing can round decimal PTS; compare serialized bytes instead.
            from io import StringIO
            copy = rows.copy()
            for column in data.ARRAY_COLUMNS:
                copy[column] = copy[column].map(json.dumps)
            if manifest.read_text() != copy.to_csv(index=False, lineterminator="\n"):
                raise ValueError("Saved frame manifest differs; choose a new experiment")
    else:
        data.save_manifest(rows, manifest)
    rf.atomic_json({"frames": rf.file_hash(manifest), "dataset": config["dataset"]}, directory / "manifest_integrity.json")
    data.frame_counts(rows).to_csv(directory / "data_counts.csv", index=False)
    rf.atomic_json(reference_policy, directory / "historical_reference_policy.json")
    pd.DataFrame(reference_policy["validation_exposure"]).to_csv(directory / "historical_reference_exposure.csv", index=False)
    report = json.loads((Path(build) / "reports/summary.json").read_text())
    rf.atomic_json({"annotation_policy": dataset_identity["annotation_policy"],
        "manual_approvals_preserved": True, "source_review_status": report["release_status"],
        "panaf_event_screening_complete": report["panaf_event_screening_complete"],
        "independent_recording_unit": "split_assignments.component_uid",
        "held_out_test_used": False, "native_annotations_are_not_new_human_reviews": True}, directory / "data_policy.json")
    return directory, config


def aligned_draws(rows, recipe):
    batch = int(recipe["batch_size"]) * int(recipe["grad_accum_steps"])
    return max(batch * 4, math.ceil(int(rows.split.eq("train").sum()) / batch) * batch)


def reduced_draws(baseline, fraction, recipe):
    """Reduce the draw budget, never the pool; round up to full optimizer steps."""
    effective = int(recipe["batch_size"]) * int(recipe["grad_accum_steps"])
    if not isinstance(baseline, int) or isinstance(baseline, bool) or baseline < effective or baseline % effective:
        raise ValueError("Baseline draw budget must contain complete effective batches")
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Draw fraction must be in (0, 1]")
    return max(effective, math.ceil(baseline * fraction / effective) * effective)


def sampler_weights(rows, balance="source"):
    """Equal source probability; optional equal recordings within each source."""
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    if balance == "source":
        weights = 1. / train.groupby("source_id")["sample_id"].transform("size").to_numpy(float)
    elif balance == "source_recording":
        if "component_uid" not in train:
            raise ValueError("Recording balancing requires v3 component_uid")
        groups = train.groupby("source_id")["component_uid"].transform("nunique").to_numpy(float)
        counts = train.groupby(["source_id", "component_uid"])["sample_id"].transform("size").to_numpy(float)
        weights = 1. / (groups * counts)
    else:
        raise ValueError("Unknown balance policy")
    return weights / weights.sum()


def epoch_sample_indices(weights, count, seed, epoch):
    generator = torch.Generator().manual_seed(int(seed) + int(epoch))
    return torch.multinomial(torch.as_tensor(weights, dtype=torch.double), int(count),
                             replacement=True, generator=generator).tolist()


def sampling_coverage_callback(rows, run, config):
    """Audit images actually consumed, with cumulative coverage restored from checkpoints."""
    from pytorch_lightning import Callback
    pool = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    mapping = pool[["sample_id", "source_id", "video_id", "component_uid"]].copy()
    mapping.index.name = "train_index"
    pool_signature = rf.digest(mapping.to_dict("records"))
    weights = sampler_weights(rows, config["sampler"]["balance"])
    destination = run.directory.parent.parent / "sampling"
    columns = ["epoch", "source_id", "pool_frames", "draws", "draws_cumulative",
        "expected_source_probability", "unique_frames_epoch", "new_frames_this_epoch",
        "unique_frames_cumulative", "cumulative_fraction", "unseen_frames", "pool_videos",
        "videos_seen_cumulative", "pool_components", "components_seen_cumulative",
        "epoch_seed", "sequence_sha256"]

    class SamplingCoverage(Callback):
        def __init__(self):
            self.counts = np.zeros(len(pool), dtype=np.int64)
            self.history = []
            self.completed_epochs = 0

        def state_dict(self):
            return {"pool_signature": pool_signature, "counts": self.counts.tolist(),
                    "history": deepcopy(self.history), "completed_epochs": self.completed_epochs}

        def load_state_dict(self, state):
            counts = np.asarray(state["counts"], dtype=np.int64)
            epochs = int(state["completed_epochs"])
            sources = sorted(pool.source_id.unique())
            expected = [(e, s) for e in range(1, epochs + 1) for s in sources]
            if (state["pool_signature"] != pool_signature or counts.shape != (len(pool),)
                    or (counts < 0).any() or counts.sum() != epochs * config["sampler"]["epoch_draws"]
                    or [(r["epoch"], r["source_id"]) for r in state["history"]] != expected):
                raise ValueError("Sampling coverage does not match the frozen pool/committed epochs")
            self.counts, self.history, self.completed_epochs = counts.copy(), deepcopy(state["history"]), epochs

        def on_train_start(self, trainer, module):
            if self.completed_epochs != run.progress.completed_epochs:
                raise ValueError("Checkpoint sampling coverage and training progress disagree")
            self.write_sidecars()

        def on_train_epoch_start(self, trainer, module):
            if trainer.current_epoch != self.completed_epochs:
                raise ValueError("Sampling coverage requires contiguous completed epochs")
            self.expected = epoch_sample_indices(weights, config["sampler"]["epoch_draws"],
                                                 config["seed"], trainer.current_epoch)
            self.seen = []

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            ids = torch.stack([t["image_id"].reshape(()) for t in batch[1]]).detach().cpu().tolist()
            self.seen.extend(int(i) - 1 for i in ids)

        def on_train_epoch_end(self, trainer, module):
            if self.seen != self.expected:
                raise ValueError("Consumed training image sequence differs from the reproducible sampler")
            epoch = trainer.current_epoch + 1
            before = self.counts > 0
            drawn = np.bincount(self.seen, minlength=len(pool))
            self.counts += drawn
            sequence_hash = rf.digest(self.seen)
            for source in sorted(pool.source_id.unique()):
                mask = pool.source_id.eq(source).to_numpy()
                available = pool.loc[mask]
                covered = pool.loc[mask & (self.counts > 0)]
                self.history.append(dict(epoch=epoch, source_id=source, pool_frames=int(mask.sum()),
                    draws=int(drawn[mask].sum()), draws_cumulative=int(self.counts[mask].sum()),
                    expected_source_probability=float(weights[mask].sum()),
                    unique_frames_epoch=int((drawn[mask] > 0).sum()),
                    new_frames_this_epoch=int((mask & ~before & (drawn > 0)).sum()),
                    unique_frames_cumulative=len(covered), cumulative_fraction=len(covered) / len(available),
                    unseen_frames=len(available) - len(covered), pool_videos=available.video_id.nunique(),
                    videos_seen_cumulative=covered.video_id.nunique(),
                    pool_components=available.component_uid.nunique(),
                    components_seen_cumulative=covered.component_uid.nunique(),
                    epoch_seed=int(config["seed"]) + trainer.current_epoch, sequence_sha256=sequence_hash))
            self.completed_epochs = epoch
            run.source_metrics = {**getattr(run, "source_metrics", {}), **{
                f"{r['source_id']}_train_coverage": r["cumulative_fraction"]
                for r in self.history if r["epoch"] == epoch}}

        def write_sidecars(self):
            # Called on resume and AFTER the full epoch checkpoint is committed.
            if self.completed_epochs != run.progress.completed_epochs:
                raise ValueError("Refusing to publish uncommitted sampling coverage")
            destination.mkdir(parents=True, exist_ok=True)
            rf.atomic_write(destination / "training_pool.csv", lambda p: mapping.to_csv(p, index=True))
            rf.atomic_write(destination / "coverage_by_epoch.csv", lambda p:
                pd.DataFrame(self.history, columns=columns).to_csv(p, index=False))
            per_sample = mapping.assign(draws_cumulative=self.counts, seen=self.counts > 0)
            rf.atomic_write(destination / "coverage_by_sample.csv", lambda p: per_sample.to_csv(p, index=True))
            for epoch in range(1, self.completed_epochs + 1):
                sequence = epoch_sample_indices(weights, config["sampler"]["epoch_draws"], config["seed"], epoch - 1)
                rf.guard_config(destination / f"epoch_{epoch:04d}.json", {
                    "epoch": epoch, "seed": int(config["seed"]) + epoch - 1,
                    "pool_signature": pool_signature, "sequence_sha256": rf.digest(sequence),
                    "train_indices": sequence})
            rf.atomic_json({"completed_epochs": self.completed_epochs, "pool_signature": pool_signature,
                "authority": "full last.ckpt callback state; interrupted epochs do not count"},
                destination / "coverage_status.json")

    return SamplingCoverage()


class MergedRun(PilotRun):
    def record(self, epoch, ap, row):
        return super().record(epoch, ap, {**row, **getattr(self, "source_metrics", {})})


def make_run(directory, config):
    directory = Path(directory)
    return MergedRun(f"RF-DETR Small {config['resolution']} merged", directory / "checkpoint_best_total.pth",
        directory / "last.ckpt", config, config["stopping"], METRIC, "EMA")


def verify_snapshot(rows, directory, config):
    directory = Path(directory)
    if implementation_identity() != config["code"]:
        raise ValueError("Training helper changed; reload and use a new experiment")
    identity = json.loads((directory / "manifest_integrity.json").read_text())
    if rf.file_hash(directory / "frame_manifest.csv") != identity["frames"]:
        raise ValueError("Frozen frame manifest was edited")
    current = rows.drop(columns=["image_path", "video_path"]).to_dict("records")
    if rf.digest(current) != config["dataset_identity"]["selected_frames_sha256"]:
        raise ValueError("In-memory boxes/frame selection differ from the frozen dataset")
    rf.validate_export(rows, directory / "data", config["dataset"])


def source_macro_callback(rows, run, settings):
    """Score the SAME EMA validation outputs per source; no extra GPU forward."""
    from pytorch_lightning import Callback
    validation = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    by_id = {i + 1: r for i,r in enumerate(validation.to_dict("records"))}
    sources = sorted(validation.source_id.unique())

    class SourceMacro(Callback):
        def on_validation_epoch_start(self, trainer, module):
            if module._resolve_eval_model() is module.model:
                raise RuntimeError("Source-macro checkpoint selection requires actual EMA predictions")
            self.records = {}

        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            for target, prediction in zip(outputs["targets"], outputs["results"], strict=True):
                image_id = int(target["image_id"].item())
                if image_id not in by_id or image_id in self.records:
                    raise ValueError("Unexpected/duplicate validation COCO image ID")
                row = by_id[image_id]
                if tuple(int(x) for x in target["orig_size"].tolist()) != (row["height"], row["width"]):
                    raise ValueError("Validation COCO/image dimensions disagree")
                boxes = prediction["boxes"].detach().float().cpu().numpy()
                scores = prediction["scores"].detach().float().cpu().numpy()
                labels = prediction["labels"].detach().cpu().numpy()
                keep = (labels == 0) & np.isfinite(scores) & (scores >= settings["min_score"])
                boxes, scores = boxes[keep], scores[keep]
                boxes[:,[0,2]] = boxes[:,[0,2]].clip(0, row["width"])
                boxes[:,[1,3]] = boxes[:,[1,3]].clip(0, row["height"])
                valid = np.isfinite(boxes).all(1) & (boxes[:,2:] > boxes[:,:2]).all(1)
                order = np.argsort(-scores[valid], kind="stable")[:settings["max_detections"]]
                self.records[image_id] = {"source_id": row["source_id"], "width": row["width"], "height": row["height"],
                    "sample_id": row["sample_id"], "gt_boxes": row["gt_boxes"],
                    "pred_boxes": boxes[valid][order].tolist(), "scores": scores[valid][order].tolist()}

        def on_validation_epoch_end(self, trainer, module):
            if set(self.records) != set(by_id):
                raise ValueError("Source-macro score requires complete validation coverage")
            metrics = {source: rf.detection_ap([self.records[k] for k in sorted(self.records)
                       if self.records[k]["source_id"] == source]) for source in sources}
            macro = float(np.mean([m["AP50_95"] for m in metrics.values()]))
            module.log(METRIC, macro, prog_bar=True, on_epoch=True, on_step=False)
            trainer.callback_metrics[METRIC] = torch.tensor(macro)
            run.source_metrics = {f"{s}_{k}": float(v) for s,m in metrics.items() for k,v in m.items()}
            print("\nEMA source AP50:95:", {s: round(m["AP50_95"],4) for s,m in metrics.items()}, "macro:", round(macro,4))
            self.records.clear()
    return SourceMacro()


def train(run, rows, directory, pretrained, device="cuda"):
    directory, config = Path(directory), run.identity
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA cvdl kernel for training")
    if {**rf.versions(), "av": importlib.metadata.version("av")} != config["versions"]:
        raise ValueError("Dependencies differ from the frozen experiment")
    if rf.file_hash(pretrained) != config["initialization_sha256"]:
        raise ValueError("Pretrained initialization changed")
    verify_snapshot(rows, directory, config)
    action, payload = run.inspect(); del payload
    print("Training action:", action, "| selection:", run.metric)
    update_estimate(run)
    if action == "reuse":
        return
    configure_environment(directory, config["seed"])
    from rfdetr import RFDETRSmall
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from rfdetr.training.callbacks.best_model import BestModelCallback
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, Sampler
    detector = RFDETRSmall(device=device, resolution=config["resolution"], pretrain_weights=str(pretrained))
    detector._align_num_classes_from_dataset(str(directory / "data/coco"))
    model_config = detector.model_config
    train_config = detector.get_train_config(dataset_dir=str(directory / "data/coco"),
        output_dir=str(run.directory), seed=config["seed"],
        resume=str(run.latest) if action == "resume" else None, **config["recipe"])
    if model_config.resolution != config["resolution"] or model_config.num_classes != 1:
        raise ValueError("Model must retain configured resolution and one chimpanzee class")
    del detector; gc.collect(); torch.cuda.empty_cache()
    resolved = train_config.model_dump(mode="json"); resolved.pop("resume", None)
    run.resolved({"train_config": resolved, "model_config": model_config.model_dump(mode="json"),
                  "metric": run.metric, "weights": run.weights})
    rf.atomic_json({"train_config": resolved, "model_config": model_config.model_dump(mode="json")}, run.directory / "training_config.json")
    weights = sampler_weights(rows, config["sampler"]["balance"])

    class EpochSampler(Sampler):
        def __init__(self, owner): self.owner = owner
        def __len__(self): return config["sampler"]["epoch_draws"]
        def __iter__(self):
            return iter(epoch_sample_indices(weights, len(self), config["seed"], self.owner.trainer.current_epoch))

    class BalancedData(RFDETRDataModule):
        def train_dataloader(self):
            base = super().train_dataloader()
            dataset = self._require_dataset(self._dataset_train, "fit")
            if len(dataset) != len(weights):
                raise ValueError("Native training dataset order/count differs from the frozen COCO export")
            if hasattr(dataset, "ids") and list(dataset.ids) != list(range(1, len(weights) + 1)):
                raise ValueError("Native dataset reordered the COCO images; sampler weights would be misaligned")
            return DataLoader(dataset, batch_size=config["recipe"]["batch_size"], sampler=EpochSampler(self),
                num_workers=0, collate_fn=base.collate_fn, pin_memory=base.pin_memory, drop_last=True)

    class MergedCheckpoint(type(rf_pilot_callback(run))):
        def on_train_epoch_end(self, trainer, module):
            super().on_train_epoch_end(trainer, module)
            coverage.write_sidecars()
            update_estimate(run)

    native_csv = run.directory / "metrics.csv"
    if action == "resume" and native_csv.exists():
        native = pd.read_csv(native_csv)
        native.loc[native.epoch < run.progress.completed_epochs].to_csv(native_csv, index=False)
    module = RFDETRModelModule(model_config, train_config)
    datamodule = BalancedData(model_config, train_config)
    trainer = build_trainer(train_config, model_config, accelerator="gpu", devices=1)
    coverage = sampling_coverage_callback(rows, run, config)
    # Native BestModelCallback selects pooled AP and could overwrite our macro-selected file.
    trainer.callbacks = [c for c in trainer.callbacks if not isinstance(c, (ModelCheckpoint, BestModelCallback))]
    trainer.callbacks += [source_macro_callback(rows, run, config["evaluation"]), coverage, MergedCheckpoint()]
    try:
        trainer.fit(module, datamodule, ckpt_path=str(run.latest) if action == "resume" else None, weights_only=False)
    finally:
        del trainer, module, datamodule; gc.collect(); torch.cuda.empty_cache()


def show_training(run, path):
    history = rf.show_training(run, path)
    if not history.empty:
        update_estimate(run)
    return history


def reports(predictions, rows, destination, threshold=.5, historical_policy=None):
    """Per-source primary metrics; pooled/macro distinguished; exact error navigation."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    lookup = rows.set_index("sample_id")
    results, errors, per_video = [], [], []
    for name, records in predictions.items():
        if [r["sample_id"] for r in records] != rows.sample_id.tolist():
            raise ValueError("All models must cover the exact same ordered validation frames")
        enriched = [{**r, "source_id": lookup.loc[r["sample_id"], "source_id"]} for r in records]
        source_scores = []
        for source in sorted(rows.source_id.unique()):
            subset = [r for r in enriched if r["source_id"] == source]
            score = rf.detector_report({name: subset}, threshold).iloc[0].to_dict()
            results.append({**score, "scope": source}); source_scores.append(score)
        results.append({**rf.detector_report({name: enriched}, threshold).iloc[0].to_dict(), "scope": "pooled"})
        results.append({"model": name, "scope": "source_macro", "frames": len(records),
            **{k: float(np.mean([s[k] for s in source_scores])) for k in ("AP50_95", "AP50", "AP75")}})
        for r in enriched:
            count = rf.detection_counts([r], threshold)
            errors.append({"model": name, "source_id": r["source_id"], "sample_id": r["sample_id"],
                "video_id": r["video_id"], "recording_group": r["recording_group"],
                "component_uid": lookup.loc[r["sample_id"], "component_uid"],
                "comparison_role": "historical_reference" if name == "chimpact_640" else "current_v3_experiment",
                "frame": r["frame"], "timestamp_seconds": float(lookup.loc[r["sample_id"], "timestamp_seconds"]),
                **{k: count[k] for k in ("TP", "FP", "FN")}, "severity": 3 * count["FN"] + 2 * count["FP"]})
        for video in sorted({r["video_id"] for r in enriched}):
            subset = [r for r in enriched if r["video_id"] == video]
            counts = rf.detection_counts(subset, threshold)
            ap = rf.detection_ap(subset) if any(r["gt_boxes"] for r in subset) else {"AP50_95": None, "AP50": None}
            per_video.append({"model": name, "video_id": video, "source_id": subset[0]["source_id"],
                "component_uid": lookup.loc[subset[0]["sample_id"], "component_uid"],
                "comparison_role": "historical_reference" if name == "chimpact_640" else "current_v3_experiment",
                "frames": len(subset), **counts, **ap})
    exposure = (historical_policy or {}).get("validation_exposure", [])
    for row in results:
        historical = row["model"] == "chimpact_640"
        row["comparison_role"] = "historical_reference" if historical else "current_v3_experiment"
        row["matched_v3_control"] = False
        row["comparison_note"] = "Historical reference; prior exposure/protocols prevent a matched-control claim" if historical else "Current v3 validation experiment"
        selected = [r for r in exposure if row["scope"] in (r["source_id"], "pooled", "source_macro")]
        for field in ("reference_train_seen_frames", "reference_prior_val_seen_frames"):
            row[field] = (sum(r[field] for r in selected) if selected and all(r[field] is not None for r in selected) else None) if historical else 0
    table = pd.DataFrame(results)
    if results:
        table.to_csv(destination / "validation_detectors.csv", index=False)
        pd.DataFrame(errors).sort_values(["severity", "model", "sample_id"], ascending=[False,True,True]).to_csv(destination / "frame_errors.csv", index=False)
        pd.DataFrame(per_video).to_csv(destination / "per_video.csv", index=False)
    return table


def evaluate(config, rows, directory, checkpoint, reference_checkpoint, *, device="cuda",
             run=False, run_reference=False, refresh=False):
    directory = Path(directory)
    validation = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    provenance = {"dataset": config["dataset"], "code": config["code"], "versions": config["versions"],
                  "scope": "all frozen validation frames; sources reported separately"}
    predictions, status = {}, []
    for name, weights, enabled in (("chimpact_640", reference_checkpoint, run_reference), (f"merged_{config['resolution']}", checkpoint, run)):
        role = "historical_reference" if name == "chimpact_640" else "current_v3_experiment"
        model_provenance = {**provenance, "comparison_role": role}
        if name == "chimpact_640":
            if Path(weights).resolve() != Path(config["historical_reference"]["checkpoint_path"]).resolve():
                raise ValueError("Historical reference differs from the frozen experiment")
            model_provenance["historical_reference"] = config["historical_reference"]
        records = rf.cached_validation(name, weights, validation, directory / "predictions", model_provenance,
            device=device, run=enabled, refresh=refresh, **{k: config["evaluation"][k] for k in ("min_score", "max_detections")})
        if records is not None:
            predictions[name] = records
        status.append({"model": name, "comparison_role": role,
                       "status": "cached/evaluated" if records is not None else "pending"})
    status = pd.DataFrame(status); status.to_csv(directory / "metrics/evaluation_status.csv", index=False)
    table = reports(predictions, validation, directory / "metrics", config["evaluation"]["operating_confidence"], config["historical_reference"])
    return predictions, table, status


def smoke_check(project_root, config, rows, directory, pretrained, reference_dir):
    """Isolated real CUDA interface check: both sources, empties and full recovery."""
    parts = []
    for (_, _), pool in rows.groupby(["source_id", "split"], sort=True):
        n = 8 if pool.iloc[0].split == "train" else 4
        candidates = pd.concat([pool.loc[pool.num_chimps.eq(0)].head(1), pool.head(n)])
        parts.append(candidates.drop_duplicates("sample_id").head(n))
    chosen = pd.concat(parts).sort_values(["split", "source_id", "video_id", "centre_frame"]).reset_index(drop=True)
    # A separate named run under this notebook's artifact root; never modify the full run.
    name = config["experiment"] + "_smoke"
    smoke_dir = artifact_dir(project_root, name)
    chosen["image_path"] = [str(smoke_dir / "data/images" / (s + ".jpg")) for s in chosen.sample_id]
    identity = deepcopy(config["dataset_identity"])
    identity["selected_frames_sha256"] = rf.digest(chosen.drop(columns=["image_path", "video_path"]).to_dict("records"))
    identity["smoke_only"] = True; identity["dataset_signature"] = rf.digest(identity)
    smoke_dir, smoke_config = configure(project_root, name, Path(project_root) / config["merged_build"], chosen,
        identity, pretrained, reference_dir, seed=config["seed"], balance=config["sampler"]["balance"],
        recipe_overrides={**config["recipe"], "epochs": 1}, resolution=config["resolution"],
        stopping_overrides={"max_epochs": 1, "first_eligible_epoch": 1, "patience": 1})
    data.export_data(chosen, smoke_dir, smoke_config["dataset"])
    smoke_run = make_run(smoke_dir / "models/rfdetr_small", smoke_config)
    train(smoke_run, chosen, smoke_dir, pretrained)
    action, state = smoke_run.inspect()
    if action != "reuse" or not {"optimizer_states", "lr_schedulers", "callbacks", "loops", "pilot", "rng"} <= set(state):
        raise RuntimeError("Smoke did not save complete training recovery")
    coverage = [s for s in state["callbacks"].values() if isinstance(s, dict) and "pool_signature" in s]
    if (len(coverage) != 1 or coverage[0]["completed_epochs"] != 1
            or sum(coverage[0]["counts"]) != smoke_config["sampler"]["epoch_draws"]):
        raise RuntimeError("Smoke checkpoint lost committed sampling coverage")
    del state
    from rfdetr import RFDETRSmall
    model = RFDETRSmall.from_checkpoint(str(smoke_run.best), trust_checkpoint=True, device="cuda")
    try:
        if model.model_config.resolution != config["resolution"] or model.model_config.num_classes != 1:
            raise RuntimeError("Reload lost resolution/class mapping")
        model.predict(_smoke_image(chosen), threshold=.01)
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()
    print(f"PASS: real merged CUDA smoke, source-macro EMA checkpoint, full recovery and native-{config['resolution']} reload")
    return smoke_dir


def _smoke_image(rows):
    from PIL import Image
    with Image.open(rows.loc[rows.split.eq("val")].iloc[0].image_path) as image:
        return image.convert("RGB")
