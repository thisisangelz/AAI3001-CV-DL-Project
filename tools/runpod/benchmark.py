"""Bounded v3 speed benchmark and real epoch-boundary recovery test.

Never trains the production experiment. Uses two subset epochs (one before and
one after recovery), then estimates the full budget from steady batch timings.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notebooks"))


def main():
    import numpy as np
    import pandas as pd
    import torch
    from pytorch_lightning import Callback
    import rfdetr.training as native
    from video_pipeline import rfdetr_baseline as rf
    from video_pipeline import rfdetr_merged as training
    from video_pipeline import rfdetr_merged_data as data

    full_dir = training.artifact_dir(ROOT, "merged640_v3_runpod_v1")
    full = json.loads((full_dir / "run_config.json").read_text())
    original_config_hash = rf.file_hash(full_dir / "run_config.json")
    assert full["recipe"]["epochs"] == 30
    assert not list((full_dir / "models").rglob("*.ckpt"))
    assert not list((full_dir / "models").rglob("*.pth"))
    bundle = json.loads((ROOT / "bundle_manifest.json").read_text())
    build = ROOT / full["merged_build"]
    frames, identity = data.select_frames(ROOT, build, full_dir,
        sources=tuple(full["dataset_identity"]["sources"]),
        panaf_train_gap_seconds=.4, annotation_policy="native_benchmark")
    assert identity["dataset_signature"] == full["dataset"]

    # Preserve the actual validation source proportions and the training sampler's
    # equal source probabilities. Spread samples over distinct videos in each pool.
    targets = {("chimpact", "train"): 512, ("panaf500_chimp", "train"): 512}
    n_ca_val = round(1024 * int((frames.split.eq("val") & frames.source_id.eq("chimpact")).sum()) /
                     int(frames.split.eq("val").sum()))
    targets.update({("chimpact", "val"): n_ca_val, ("panaf500_chimp", "val"): 1024-n_ca_val})
    parts = []
    for index, ((source, split), target) in enumerate(sorted(targets.items())):
        population = frames.loc[frames.source_id.eq(source) & frames.split.eq(split)]
        candidates = pd.Series(sorted(population.video_id.unique())).sample(frac=1, random_state=42+index).tolist()
        count = min(12, len(candidates))
        empty_count = int(round(target * population.num_chimps.eq(0).mean()))
        while True:
            pool = population.loc[population.video_id.isin(candidates[:count])]
            if int(pool.num_chimps.eq(0).sum()) >= empty_count and int(pool.num_chimps.gt(0).sum()) >= target-empty_count:
                break
            count += 1
            if count > len(candidates):
                raise ValueError("Source cannot support the requested benchmark subset")
        # Match each source's explicit-empty proportion, which affects loss/metrics.
        chosen = pd.concat([
            pool.loc[pool.num_chimps.eq(0)].sample(n=empty_count, random_state=142+index),
            pool.loc[pool.num_chimps.gt(0)].sample(n=target-empty_count, random_state=242+index)])
        parts.append(chosen)
    rows = pd.concat(parts).sort_values(["split", "source_id", "video_id", "centre_frame"]).reset_index(drop=True)
    name = "merged640_v3_runpod_v1_speed_v1"
    directory = training.artifact_dir(ROOT, name)
    rows["image_path"] = [str(directory / "data/images" / (s + ".jpg")) for s in rows.sample_id]
    small_identity = deepcopy(identity)
    small_identity["selected_frames_sha256"] = rf.digest(rows.drop(columns=["image_path", "video_path"]).to_dict("records"))
    small_identity["benchmark_only"] = {"train_frames": 1024, "validation_frames": 1024,
        "maximum_epochs": 2, "selection_seed": 42, "minimum_videos_per_source_split": 12}
    small_identity["dataset_signature"] = rf.digest(small_identity)
    pretrained, reference = ROOT / bundle["pretrained"], ROOT / bundle["historical_reference"]
    directory, config = training.configure(ROOT, name, build, rows, small_identity, pretrained,
        reference, seed=42, balance="source", recipe_overrides={"epochs": 2},
        stopping_overrides={"max_epochs": 2, "first_eligible_epoch": 2, "patience": 2})
    assert config["recipe"]["epochs"] == config["stopping"]["max_epochs"] == 2
    assert config["sampler"]["epoch_draws"] == 1024
    assert config["recipe"]["num_workers"] == 0
    assert set(rows.split) == {"train", "val"} and len(rows) == 2048
    if (directory / "models/rfdetr_small/last.ckpt").exists():
        raise RuntimeError("Benchmark already has state; inspect its report rather than rerunning it")
    data.frame_counts(rows).to_csv(directory / "benchmark_counts.csv", index=False)
    print("BENCHMARK_SELECTION", data.frame_counts(rows).to_json(orient="records"), flush=True)
    started = time.perf_counter()
    data.export_data(rows, directory, config["dataset"])
    export_seconds = time.perf_counter()-started
    run = training.make_run(directory / "models/rfdetr_small", config)
    records, checkpoints, fit_walls = [], [], []
    original_factory = native.build_trainer
    original_checkpoint = training.rf_pilot_callback

    class Timing(Callback):
        def on_train_epoch_start(self, trainer, module):
            torch.cuda.synchronize()
            self.record = {"epoch": trainer.current_epoch+1, "train_intervals": [], "val_intervals": []}
            self.start = self.previous = time.perf_counter()
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.record["train_intervals"].append(now-self.previous)
            self.previous = now
        def on_validation_start(self, trainer, module):
            torch.cuda.synchronize()
            self.val_start = self.previous = time.perf_counter()
            self.record["train_seconds"] = self.val_start-self.start
        def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.record["val_intervals"].append(now-self.previous)
            self.previous = now
        def on_validation_end(self, trainer, module):
            torch.cuda.synchronize()
            self.record["val_seconds"] = time.perf_counter()-self.val_start
            self.record["global_step"] = trainer.global_step
            records.append(self.record)
            rf.atomic_json(records, directory / "batch_timings.json")

    def timed_checkpoint(owner):
        base = type(original_checkpoint(owner))
        class TimedCheckpoint(base):
            def on_train_epoch_end(self, trainer, module):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                super().on_train_epoch_end(trainer, module)
                checkpoints.append({"epoch": trainer.current_epoch+1, "seconds": time.perf_counter()-tick})
        return TimedCheckpoint()

    # Keep the frozen two-epoch config identical across the two actual training
    # invocations; cap only the first trainer session at the first epoch boundary.
    phase = [1]
    def timed_factory(*args, **kwargs):
        trainer = original_factory(*args, **kwargs)
        trainer.callbacks.append(Timing())
        trainer.fit_loop.max_epochs = phase[0]
        return trainer

    torch.cuda.reset_peak_memory_stats()
    with patch.object(native, "build_trainer", timed_factory), patch.object(training, "rf_pilot_callback", timed_checkpoint):
        tick = time.perf_counter()
        training.train(run, rows, directory, pretrained)
        fit_walls.append(time.perf_counter()-tick)
        resumed = training.make_run(directory / "models/rfdetr_small", config)
        action, checkpoint = resumed.inspect()
        required = {"optimizer_states", "lr_schedulers", "callbacks", "loops", "pilot", "rng"}
        assert action == "resume" and resumed.progress.completed_epochs == 1
        assert required <= set(checkpoint) and int(checkpoint["global_step"]) == 64
        del checkpoint
        gc.collect()
        phase[0] = 2
        tick = time.perf_counter()
        training.train(resumed, rows, directory, pretrained)
        fit_walls.append(time.perf_counter()-tick)
    done = training.make_run(directory / "models/rfdetr_small", config)
    action, checkpoint = done.inspect()
    assert action == "reuse" and done.progress.completed_epochs == 2
    assert int(checkpoint["global_step"]) == 128
    assert [r["epoch"] for r in done.history] == [1, 2]
    del checkpoint
    assert [r["epoch"] for r in records] == [1, 2]

    train_batches = math.ceil(full["sampler"]["epoch_draws"]/full["recipe"]["batch_size"])
    val_batches = math.ceil(int(frames.split.eq("val").sum())/full["recipe"]["batch_size"])
    # Discard the first 32 train microbatches of each session to remove cold-start
    # effects. Timings include data loading, augmentation, optimizer steps and EMA.
    steady = np.array([x for r in records for x in r["train_intervals"][32:]])
    train_per_batch = float(steady.mean())
    val_per_batch = float(np.mean([np.mean(r["val_intervals"][8:]) for r in records]))
    metrics_overhead = float(np.mean([r["val_seconds"]-sum(r["val_intervals"]) for r in records]))
    checkpoint_seconds = float(np.mean([r["seconds"] for r in checkpoints]))
    full_train_seconds = train_per_batch*train_batches
    # Scale full validation including CPU COCO scoring; record its contribution
    # explicitly because extrapolating a tiny validation set can be optimistic.
    full_val_seconds = val_per_batch*val_batches + metrics_overhead*(val_batches/512)
    epoch_seconds = full_train_seconds+full_val_seconds+checkpoint_seconds
    other_seconds = max(0., sum(fit_walls)-sum(r["train_seconds"]+r["val_seconds"] for r in records)-sum(r["seconds"] for r in checkpoints))
    startup_seconds = other_seconds/2
    hours = (30*epoch_seconds+startup_seconds)/3600
    full_config_unchanged = rf.file_hash(full_dir / "run_config.json") == original_config_hash
    production_unstarted = not list((full_dir / "models").rglob("*.ckpt")) and not list((full_dir / "models").rglob("*.pth"))
    assert full_config_unchanged and production_unstarted
    report = {"benchmark_experiment": name, "production_experiment": full["experiment"],
        "benchmark_script_sha256": rf.file_hash(__file__), "dataset_signature": full["dataset"],
        "source_build": build.name, "gpu": torch.cuda.get_device_name(0),
        "recipe": config["recipe"], "counts": data.frame_counts(rows).to_dict("records"),
        "subset_export_seconds": export_seconds, "benchmark_fit_wall_seconds": fit_walls,
        "epoch_timings": [{k:v for k,v in r.items() if not k.endswith("intervals")} for r in records],
        "steady_train_microbatches": len(steady), "steady_train_seconds_per_microbatch": train_per_batch,
        "steady_train_images_per_second": 2/train_per_batch,
        "steady_validation_seconds_per_batch": val_per_batch, "subset_validation_metrics_seconds": metrics_overhead,
        "checkpoint_seconds_per_epoch": checkpoint_seconds, "peak_allocated_vram_gib": torch.cuda.max_memory_allocated()/2**30,
        "full_train_microbatches_per_epoch": train_batches, "full_validation_batches_per_epoch": val_batches,
        "estimated_train_minutes_per_epoch": full_train_seconds/60,
        "estimated_validation_minutes_per_epoch": full_val_seconds/60,
        "estimated_minutes_per_epoch": epoch_seconds/60, "estimated_30_epoch_hours": hours,
        "planning_range_hours": [hours*.75, hours*1.35],
        "range_is_planning_allowance_not_statistical_confidence_interval": True,
        "full_data_jpeg_export_not_included_in_training_estimate": True,
        "other_exclusions": "idle time, downloads, final standalone evaluation, interrupted work; early stopping may shorten the 30-epoch maximum",
        "limitations": "Two short subset epochs; full validation COCO scoring and CPU/disk contention can scale differently",
        "actual_checkpoint_resume_passed": True, "final_benchmark_optimizer_steps": 128,
        "production_config_unchanged": full_config_unchanged, "full_30_epoch_training_started": not production_unstarted}
    rf.atomic_json(report, directory / "speed_report.json")
    rf.atomic_json(report, full_dir / "environment/speed_report.json")
    print("BENCHMARK_COMPLETE", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
