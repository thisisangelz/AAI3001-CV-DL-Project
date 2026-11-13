"""Bounded, isolated native-training speed comparison; never saves trained weights.

Preparation and reporting are CPU-only. Each timed trial is a fresh subprocess
starting from the same selected EMA checkpoint, with new disposable optimizer/EMA
state. Only the input embeddings and a contiguous early encoder prefix differ.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import rfdetr_baseline as rf
from . import rfdetr_merged_data as data


PROTOCOL = "native_prefix_freeze_timing_v1"


@dataclass
class BenchmarkPlan:
    directory: Path
    root: Path
    run_dir: Path
    settings: dict
    trials: list[dict]
    workload: pd.DataFrame
    history: dict
    protected: dict


def _monitor_module(root):
    """Reuse the earlier laptop probe's comfort limits and telemetry, in workers only."""
    path = Path(root) / "tools/local_batch_probe.py"
    spec = importlib.util.spec_from_file_location("_freeze_probe_monitor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path):
    return rf.file_hash(Path(path))


def trial_order(repeats, seed):
    result = []
    for repeat in range(repeats):
        variants = ["unfrozen", "frozen_prefix"] if repeat % 2 == 0 else ["frozen_prefix", "unfrozen"]
        for variant in variants:
            result.append(dict(label=f"pair{repeat + 1}_{variant}", variant=variant,
                               pair=repeat + 1, seed=seed + repeat))
    return result


def prepare(run_dir, *, freeze_blocks=2, warmup_updates=4, measured_updates=16,
            repeats=1, seed=42, max_total_seconds=600, max_trial_seconds=180):
    """Pin real training inputs and the benchmark plan, without allocating GPU memory."""
    for key, value, lo, hi in [("freeze_blocks", freeze_blocks, 1, 4),
                              ("warmup_updates", warmup_updates, 2, 32),
                              ("measured_updates", measured_updates, 4, 96),
                              ("repeats", repeats, 1, 3),
                              ("max_total_seconds", max_total_seconds, 60, 1200),
                              ("max_trial_seconds", max_trial_seconds, 30, 300)]:
        if int(value) != value or not lo <= value <= hi:
            raise ValueError(f"{key} must be an integer in {lo}..{hi}")
    run_dir = Path(run_dir).resolve()
    root = next(p for p in run_dir.parents if (p / "notebooks/video_pipeline").is_dir())
    config = json.loads((run_dir / "run_config.json").read_text())
    native_path = run_dir / "models/rfdetr_small/training_config.json"
    native = json.loads(native_path.read_text())
    integrity = json.loads((run_dir / "manifest_integrity.json").read_text())
    if (_sha(run_dir / "frame_manifest.csv") != integrity["frames"]
            or integrity["dataset"] != config["dataset"]
            or config["dataset_identity"]["schema_version"] != 3):
        raise ValueError("Expected the intact frozen v3 training pool")
    status = json.loads((run_dir / "models/rfdetr_small/pilot_status.json").read_text())
    epoch = status["progress"]["best_epoch"]
    if epoch != 12 or status.get("best_file", {}).get("epoch") != 12 or status.get("validation_weights") != "EMA":
        raise ValueError("This benchmark expects the selected epoch-12 EMA baseline")
    mc, tc = native["model_config"], native["train_config"]
    if (mc["encoder"] != "dinov2_windowed_small" or mc["resolution"] != 512
            or mc.get("freeze_encoder") or mc.get("backbone_lora") or mc.get("compile")
            or mc.get("cuda_graphs") or tc.get("num_workers") != 0 or tc.get("aug_config") is not None
            or tc["batch_size"] != 4 or tc["grad_accum_steps"] != 4 or not tc["use_ema"]):
        raise ValueError("Expected the current native 512, batch-4/accum-4, CPU-augmentation recipe")
    versions = {**rf.versions()}
    for key in ["torch", "torchvision", "rfdetr", "pytorch-lightning", "Pillow"]:
        if versions[key] != config["versions"][key]:
            raise ValueError(f"Use the saved cvdl environment: {key} differs")
    frames = data.load_manifest(run_dir / "frame_manifest.csv")
    if (set(frames.split) != {"train", "val"} or frames.sample_id.duplicated().any()
            or (frames.groupby("component_uid").split.nunique() != 1).any()
            or rf.digest(frames.drop(columns=["image_path", "video_path"]).to_dict("records"))
            != config["dataset_identity"]["selected_frames_sha256"]):
        raise ValueError("Frozen frame/box/split identity mismatch")
    train = frames.loc[frames.split.eq("train")].reset_index(drop=True)
    sequence_path = run_dir / f"sampling/epoch_{epoch:04d}.json"
    sequence = json.loads(sequence_path.read_text())
    total_updates = warmup_updates + measured_updates
    count = total_updates * tc["batch_size"] * tc["grad_accum_steps"]
    all_indices = sequence["train_indices"]
    if rf.digest(all_indices) != sequence["sequence_sha256"] or count > len(all_indices):
        raise ValueError("Saved sampling sequence mismatch or benchmark too long")
    indices = all_indices[:count]
    chosen = train.iloc[indices].copy().reset_index(drop=True)
    chosen.insert(0, "draw_position", range(count))
    image_index = json.loads((run_dir / "data/image_index.json").read_text())
    print(f"Verifying {chosen.sample_id.nunique():,} selected training JPEGs; no GPU work yet.")
    for row in tqdm(chosen.drop_duplicates("sample_id").itertuples(), total=chosen.sample_id.nunique(), desc="Benchmark inputs"):
        if _sha(row.image_path) != image_index.get(row.sample_id):
            raise ValueError(f"Selected image missing or changed: {row.sample_id}")
    coco = run_dir / "data/coco/train/_annotations.coco.json"
    native_coco = json.loads(coco.read_text())
    if (len(native_coco["images"]) != len(train)
            or [x["id"] for x in native_coco["images"]] != list(range(1, len(train) + 1))):
        raise ValueError("Training COCO indices differ from the frozen pool")
    # Compare annotations and file identities as well as the image count/order.
    expected = rf.coco_annotations(train.to_dict("records"))
    for actual, row in zip(native_coco["images"], train.itertuples(), strict=True):
        if ((coco.parent / actual["file_name"]).resolve() != Path(row.image_path).resolve()
                or actual["width"] != row.width or actual["height"] != row.height):
            raise ValueError("Training COCO points to different pixels")
    if native_coco["annotations"] != expected["annotations"]:
        raise ValueError("Training COCO boxes differ from frozen native annotations")
    history = pd.read_csv(run_dir / "models/rfdetr_small/pilot_history.csv")
    stable = history.loc[history.epoch.ge(5)]
    historical = dict(stable_train_seconds=float(stable.train_seconds.median()),
                      stable_validation_seconds=float(stable.val_seconds.median()),
                      epoch_draws=int(config["sampler"]["epoch_draws"]),
                      optimizer_steps_per_epoch=int(config["sampler"]["epoch_draws"] // 16),
                      actual_completed_epochs=int(history.epoch.max()),
                      actual_recorded_hours=float((history.train_seconds + history.val_seconds).sum() / 3600))
    protected_paths = [run_dir / "run_config.json", run_dir / "frame_manifest.csv", native_path,
                       run_dir / "models/rfdetr_small/checkpoint_best_total.pth",
                       run_dir / "models/rfdetr_small/last.ckpt", run_dir / "models/rfdetr_small/pilot_history.csv",
                       run_dir / "models/rfdetr_small/pilot_status.json", coco, sequence_path]
    protected = {str(p): _sha(p) for p in protected_paths}
    settings = dict(protocol=PROTOCOL, freeze_blocks=int(freeze_blocks), warmup_updates=int(warmup_updates),
                    measured_updates=int(measured_updates), repeats=int(repeats), seed=int(seed),
                    max_total_seconds=int(max_total_seconds), max_trial_seconds=int(max_trial_seconds),
                    batch_size=4, accumulation=4, effective_batch=16, resolution=512,
                    dataset=config["dataset"], checkpoint_sha256=protected[str(run_dir / "models/rfdetr_small/checkpoint_best_total.pth")],
                    draw_indices=indices, ordered_draw_identity=rf.digest(chosen.sample_id.tolist()),
                    pixels=rf.digest({s: image_index[s] for s in chosen.sample_id}),
                    helper_sha256=_sha(__file__), monitor_sha256=_sha(root / "tools/local_batch_probe.py"),
                    versions={k: versions[k] for k in ["torch", "torchvision", "rfdetr", "pytorch-lightning"]})
    directory = run_dir / "diagnostics/freeze_speed" / rf.digest(settings)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    trial_plan = trial_order(repeats, seed)
    payload = dict(run_dir=str(run_dir), root=str(root), settings=settings, history=historical,
                   protected=protected, trials=trial_plan)
    rf.guard_config(directory / "plan.json", payload)
    data.save_manifest(chosen, directory / "ordered_training_draws.csv")
    workload = chosen.groupby("source_id").agg(draws=("sample_id", "size"), unique_frames=("sample_id", "nunique"),
                                               blocks=("component_uid", "nunique"), mean_chimps=("num_chimps", "mean"),
                                               max_chimps=("num_chimps", "max")).reset_index()
    workload.to_csv(directory / "workload.csv", index=False)
    return BenchmarkPlan(directory, root, run_dir, settings, trial_plan, workload, historical, protected)


def freeze_prefix(model, blocks):
    """Freeze the entire contiguous input prefix before constructing the optimizer."""
    encoder = model.backbone[0].encoder.encoder
    layers = encoder.encoder.layer
    if len(layers) != 12 or not 0 <= blocks <= 4:
        raise ValueError("Expected twelve DINOv2 blocks and a small prefix")
    frozen = []
    if blocks:
        modules = [encoder.embeddings, *list(layers[:blocks])]
        for module in modules:
            for parameter in module.parameters(): parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: frozen.append(name)
    if blocks and not frozen:
        raise ValueError("No parameters were frozen")
    if not all(p.requires_grad for layer in layers[blocks:] for p in layer.parameters()):
        raise ValueError("Later encoder layers must remain trainable")
    for component in [model.backbone[0].projector, model.transformer, model.class_embed, model.bbox_embed]:
        if not all(p.requires_grad for p in component.parameters()):
            raise ValueError("Detection components must remain trainable")
    return dict(total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                frozen_parameter_names=frozen)


def _tensor_fingerprint(named):
    digest = hashlib.sha256()
    for name, tensor in named:
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def draw_rng(seed):
    """Lock CPU augmentation randomness per draw without changing the model RNG."""
    import torch
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(seed); np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state); torch.set_rng_state(torch_state)


class ReplayDraws:
    def __init__(self, dataset, indices, seed):
        self.dataset, self.indices, self.seed = dataset, indices, seed
        self.signatures = {}

    def __len__(self): return len(self.indices)

    def __getitem__(self, position):
        with draw_rng(self.seed * 1000003 + position):
            image, target = self.dataset[self.indices[position]]
        # A few transformed-image fingerprints verify the replay without hashing every image in timed work.
        if position in {0, len(self.indices) // 2, len(self.indices) - 1}:
            self.signatures[str(position)] = _tensor_fingerprint([("image", image), ("boxes", target["boxes"])])
        return image, target


def _native_module(native, train_config, checkpoint_copy, *, device="cuda"):
    """Use the native module/criterion, loading an exact local state into the trial only."""
    import torch
    from rfdetr.config import ModelConfig
    import rfdetr.training.module_model as native_module
    model_dict = dict(native["model_config"])
    model_dict.update(pretrain_weights=str(checkpoint_copy), device=device, freeze_encoder=False)
    mc = ModelConfig.model_validate(model_dict)
    payload = torch.load(checkpoint_copy, map_location="cpu", weights_only=False)
    state = payload.get("model")
    if state is None: raise ValueError("Expected a native model-state EMA .pth checkpoint")
    # Avoid the generic loader's download/re-download fallback touching any source path.
    def load_exact(model, config):
        model.load_state_dict(state, strict=True)
    with patch.object(native_module, "load_pretrain_weights", load_exact):
        module = native_module.RFDETRModelModule(mc, train_config)
    del payload, state
    return module, mc


def _publish(path, value):
    rf.atomic_json(value, path)


def run_trial(directory, label):
    """Worker entry point. All CUDA state and weight changes end with this process."""
    import torch
    from pytorch_lightning import Callback
    from torch.utils.data import DataLoader
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, build_trainer
    from rfdetr.training.callbacks.ema import RFDETREMACallback
    from . import rfdetr_merged as training

    directory = Path(directory).resolve()
    payload = json.loads((directory / "plan.json").read_text())
    settings, run_dir, root = payload["settings"], Path(payload["run_dir"]), Path(payload["root"])
    trial = next(t for t in payload["trials"] if t["label"] == label)
    dest = directory / label
    dest.mkdir(exist_ok=True)
    progress_path = dest / "progress.json"
    result = dict(**trial, status="running", optimizer_updates_completed=0)
    _publish(progress_path, {**result, "stage": "loading"})
    monitor_api = _monitor_module(root)
    monitor = None
    checkpoint_copy = dest / "temporary_initial_weights.pth"
    try:
        if settings["helper_sha256"] != _sha(__file__) or settings["monitor_sha256"] != _sha(root / "tools/local_batch_probe.py"):
            raise ValueError("Benchmark implementation changed after preparation")
        if not torch.cuda.is_available(): raise RuntimeError("Use the cvdl CUDA kernel")
        if monitor_api.ac_power() is False: raise RuntimeError("Connect AC power for a meaningful laptop speed comparison")
        torch.cuda.set_per_process_memory_fraction(monitor_api.ALLOCATOR_FRACTION, 0)
        monitor = monitor_api.Monitor(); monitor.start(); monitor.check()
        result.update(gpu_name=monitor.latest["name"], gpu_total_mib=monitor.latest["total_mib"])
        training.configure_environment(dest, trial["seed"])
        checkpoint = run_dir / "models/rfdetr_small/checkpoint_best_total.pth"
        if _sha(checkpoint) != settings["checkpoint_sha256"]: raise ValueError("Selected source weights changed")
        shutil.copyfile(checkpoint, checkpoint_copy)
        native = json.loads((run_dir / "models/rfdetr_small/training_config.json").read_text())
        cfg = dict(native["train_config"])
        cfg.update(dataset_dir=str(run_dir / "data/coco"), output_dir=str(dest), epochs=1,
                   seed=trial["seed"], resume=None, run_test=False, early_stopping=False,
                   tensorboard=False, wandb=False, progress_bar=None, num_sanity_val_steps=0)
        tc = TrainConfig.model_validate(cfg)
        module, mc = _native_module(native, tc, checkpoint_copy)
        checkpoint_copy.unlink()
        result["initial_model_tensor_sha256"] = _tensor_fingerprint(module.model.named_parameters())
        blocks = settings["freeze_blocks"] if trial["variant"] == "frozen_prefix" else 0
        result.update(freeze_prefix(module.model, blocks))
        frozen_names = set(result["frozen_parameter_names"])
        frozen_before = _tensor_fingerprint((n, p) for n, p in module.model.named_parameters() if n in frozen_names)
        prefix_grad_status = []
        hook = None
        if blocks:
            def prefix_hook(owner, args, output):
                value = output[0] if isinstance(output, (tuple, list)) else output
                prefix_grad_status.append(bool(value.requires_grad))
            hook = module.model.backbone[0].encoder.encoder.encoder.layer[blocks - 1].register_forward_hook(prefix_hook)
        replay = None

        class ReplayData(RFDETRDataModule):
            def train_dataloader(self):
                nonlocal replay
                base = super().train_dataloader()
                dataset = self._require_dataset(self._dataset_train, "fit")
                if len(dataset) != len(json.loads((run_dir / "data/coco/train/_annotations.coco.json").read_text())["images"]):
                    raise ValueError("Native training dataset differs from saved pool")
                replay = ReplayDraws(dataset, settings["draw_indices"], trial["seed"])
                return DataLoader(replay, batch_size=4, shuffle=False, num_workers=0,
                                  collate_fn=base.collate_fn, pin_memory=base.pin_memory, drop_last=True)

        class Timing(Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                self.started = self.previous = time.perf_counter()
                self.last_step = 0; self.durations = []; self.backward_checks = 0

            def on_after_backward(self, trainer, pl_module):
                if any(p.grad is not None for n, p in pl_module.model.named_parameters() if n in frozen_names):
                    raise ValueError("Frozen parameters unexpectedly received gradients")
                if not any(p.grad is not None for p in pl_module.model.class_embed.parameters()):
                    raise ValueError("Detection head is not learning in the benchmark")
                self.backward_checks += 1

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                step = int(trainer.global_step)
                if step <= self.last_step: return
                torch.cuda.synchronize(); now = time.perf_counter()
                if step > settings["warmup_updates"]: self.durations.append(now - self.previous)
                self.previous = now; self.last_step = step
                monitor.check()
                if now - self.started > settings["max_trial_seconds"]:
                    raise RuntimeError("Per-trial training time bound reached")
                result.update(optimizer_updates_completed=step, measured_step_seconds=self.durations,
                              train_elapsed_seconds=now - self.started, backward_checks=self.backward_checks)
                _publish(progress_path, {**result, "stage": "warmup" if step <= settings["warmup_updates"] else "measuring"})

            def on_train_epoch_end(self, trainer, pl_module):
                # Check the live parameters before EMA's on_train_end swaps averaged values in.
                # EMA arithmetic can round even unchanged frozen values by an ULP.
                frozen_after = _tensor_fingerprint((n, p) for n, p in pl_module.model.named_parameters() if n in frozen_names)
                if frozen_after != frozen_before: raise ValueError("Frozen live weights changed")
                result["frozen_weights_unchanged"] = True

        timer = Timing()
        ema = RFDETREMACallback(decay=tc.ema_decay, tau=tc.ema_tau, update_interval_steps=tc.ema_update_interval)
        trainer = build_trainer(tc, mc, accelerator="gpu", devices=1, include_training_callbacks=False,
                                callbacks=[ema, timer], logger=False, enable_checkpointing=False,
                                enable_progress_bar=False, enable_model_summary=False,
                                max_steps=settings["warmup_updates"] + settings["measured_updates"],
                                limit_train_batches=(settings["warmup_updates"] + settings["measured_updates"]) * 4,
                                limit_val_batches=0, num_sanity_val_steps=0)
        try:
            trainer.fit(module, ReplayData(mc, tc))
        finally:
            if hook is not None: hook.remove()
        if (len(timer.durations) != settings["measured_updates"]
                or result["optimizer_updates_completed"] != settings["warmup_updates"] + settings["measured_updates"]):
            raise ValueError("Trial did not complete the required optimizer updates")
        if not result.get("frozen_weights_unchanged"): raise ValueError("Frozen-weight integrity check did not execute")
        if blocks and (not prefix_grad_status or any(prefix_grad_status)):
            raise ValueError("Frozen prefix still required backward computation")
        result.update(status="completed", transformed_sample_fingerprints=replay.signatures,
                      frozen_weights_unchanged=True, frozen_prefix_output_requires_grad=any(prefix_grad_status),
                      mean_update_seconds=float(np.mean(timer.durations)), median_update_seconds=float(np.median(timer.durations)),
                      measured_updates=len(timer.durations), precision=str(trainer.precision),
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        del trainer, module
    except BaseException as error:
        result.update(status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
                      reason=f"{type(error).__name__}: {error}")
    finally:
        if checkpoint_copy.is_file(): checkpoint_copy.unlink()
        if monitor is not None:
            monitor.close()
            _publish(dest / "gpu_telemetry.json", monitor.rows)
            temperatures = [r["temperature_c"] for r in monitor.rows if r["temperature_c"] is not None]
            result["max_temperature_c"] = max(temperatures) if temperatures else None
        _publish(dest / "result.json", result)
        _publish(progress_path, {**result, "stage": result["status"]})
        gc.collect()
    print(json.dumps({k: v for k, v in result.items() if k not in ["frozen_parameter_names", "measured_step_seconds"]}), flush=True)
    return result


def _stop_own_process(process):
    if process.poll() is None:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=5)


def run(plan, *, enabled=False, force=False):
    """Parent driver with live progress, a total deadline and cleanup on interruption."""
    existing = plan.directory / "benchmark_report.json"
    if existing.is_file() and not force and (json.loads(existing.read_text())["status"] == "completed" or not enabled):
        print("Reusing the saved benchmark. Set FORCE_FREEZE_BENCHMARK=True for a fresh timing run.")
        return json.loads(existing.read_text())
    if not enabled:
        print("Set RUN_FREEZE_BENCHMARK=True in section 14 to start the bounded GPU comparison.")
        return None
    if _sha(__file__) != plan.settings["helper_sha256"]:
        raise ValueError("Benchmark code changed; rerun preparation")
    if not all(_sha(path) == digest for path, digest in plan.protected.items()):
        raise ValueError("Production inputs changed after preparation; rerun preparation")
    monitor_api = _monitor_module(plan.root)
    if monitor_api.ac_power() is False: raise RuntimeError("Connect AC power before this laptop timing comparison")
    started = time.monotonic(); results = []; reason = None
    budget = plan.settings["max_total_seconds"]
    total_updates = plan.settings["warmup_updates"] + plan.settings["measured_updates"]
    with tqdm(total=len(plan.trials) * total_updates, desc="Freeze benchmark: optimizer updates",
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} updates [{elapsed}] {postfix}") as bar:
        try:
            for trial in plan.trials:
                trial_dir = plan.directory / trial["label"]
                trial_dir.mkdir(exist_ok=True)
                result_path = trial_dir / "result.json"
                if result_path.is_file() and not force:
                    result = json.loads(result_path.read_text())
                    if result["status"] == "completed":
                        results.append(result); bar.update(total_updates); continue
                # A reused benchmark summary is preferred. A fresh run keeps logs and results together.
                cooldown_start = time.monotonic()
                while True:
                    reading = monitor_api.gpu_read()
                    if reading["temperature_c"] is None: raise RuntimeError("GPU temperature unavailable")
                    if reading["temperature_c"] <= monitor_api.COOLDOWN_START_C: break
                    bar.set_postfix(stage="cooling", temperature=reading["temperature_c"])
                    if time.monotonic() - cooldown_start > 45: raise RuntimeError("GPU did not cool within the bounded wait")
                    if time.monotonic() - started >= budget: raise TimeoutError("Total benchmark time bound reached")
                    time.sleep(1)
                if time.monotonic() - started >= budget: raise TimeoutError("Total benchmark time bound reached")
                # Remove only stale metadata for this explicitly requested fresh trial, not any model artifacts.
                for name in ["progress.json", "result.json"]:
                    (trial_dir / name).unlink(missing_ok=True)
                command = [sys.executable, "-u", "-m", "video_pipeline.rfdetr_freeze_benchmark", "--trial",
                           str(plan.directory), "--label", trial["label"]]
                environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
                credited = 0
                with (trial_dir / "trial.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=plan.root / "notebooks", stdout=log,
                                               stderr=subprocess.STDOUT, env=environment,
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    try:
                        while process.poll() is None:
                            if time.monotonic() - started >= budget: raise TimeoutError("Total benchmark time bound reached")
                            progress = trial_dir / "progress.json"
                            if progress.is_file():
                                p = json.loads(progress.read_text())
                                done = int(p.get("optimizer_updates_completed", 0))
                                if done > credited: bar.update(done - credited); credited = done
                                bar.set_postfix(trial=trial["label"], stage=p.get("stage", "loading"))
                            time.sleep(.5)
                    finally:
                        _stop_own_process(process)
                        (trial_dir / "temporary_initial_weights.pth").unlink(missing_ok=True)
                if not result_path.is_file():
                    raise RuntimeError(f"Worker did not produce a result; inspect {trial_dir / 'trial.log'}")
                result = json.loads(result_path.read_text()); results.append(result)
                completed = int(result.get("optimizer_updates_completed", 0))
                if completed > credited: bar.update(completed - credited)
                if result["status"] != "completed":
                    reason = result.get("reason", "Trial did not complete"); break
        except KeyboardInterrupt:
            reason = "Interrupted by user; own worker stopped. Completed trials remain cached."
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
    unchanged = all(_sha(path) == digest for path, digest in plan.protected.items())
    if not unchanged: raise ValueError("A protected production artifact changed during the benchmark")
    report = dict(protocol=PROTOCOL, status="completed" if len(results) == len(plan.trials)
                  and all(r["status"] == "completed" for r in results) else "partial",
                  reason=reason, trials=results, wall_seconds=time.monotonic() - started,
                  protected_files_unchanged=True, trained_weights_saved=False,
                  note="Current native augmentation only. No new targeted crop policy, validation inference or accuracy assessment.")
    _publish(existing, report)
    print("Benchmark status:", report["status"], "| elapsed minutes this invocation:", round(report["wall_seconds"] / 60, 2))
    if reason: print(reason)
    return report


def summarise(plan, report, *, estimate_epochs=17):
    """Project training and train+validation time; repeated ranges are not confidence intervals."""
    if int(estimate_epochs) != estimate_epochs or estimate_epochs < 1:
        raise ValueError("estimate_epochs must be a positive integer")
    good = [r for r in report["trials"] if r["status"] == "completed"]
    pairs, completed = [], pd.DataFrame(good)
    for pair in sorted({r["pair"] for r in good}):
        group = {r["variant"]: r for r in good if r["pair"] == pair}
        if set(group) != {"unfrozen", "frozen_prefix"}: continue
        a, b = group["unfrozen"], group["frozen_prefix"]
        if (a["initial_model_tensor_sha256"] != b["initial_model_tensor_sha256"]
                or a["transformed_sample_fingerprints"] != b["transformed_sample_fingerprints"]):
            raise ValueError("Paired trials used different weights or transformed batches")
        pairs.append(dict(pair=pair, frozen_to_unfrozen_time_ratio=b["mean_update_seconds"] / a["mean_update_seconds"],
                          training_time_reduction_percent=100 * (1 - b["mean_update_seconds"] / a["mean_update_seconds"])))
    paired = pd.DataFrame(pairs)
    rows = []
    hist = plan.history
    baseline_times = [r["mean_update_seconds"] for r in good if r["variant"] == "unfrozen"]
    reference = float(np.median(baseline_times)) if baseline_times else np.nan
    for variant in ["unfrozen", "frozen_prefix"]:
        group = [r for r in good if r["variant"] == variant]
        if not group: continue
        mean_seconds = float(np.median([r["mean_update_seconds"] for r in group]))
        ratio = mean_seconds / reference
        calibrated_train = hist["stable_train_seconds"] * ratio
        epoch = calibrated_train + hist["stable_validation_seconds"]
        baseline_epoch = hist["stable_train_seconds"] + hist["stable_validation_seconds"]
        rows.append(dict(variant=variant, completed_repeats=len(group), seconds_per_optimizer_update=mean_seconds,
                         measured_images_per_second=16 / mean_seconds,
                         direct_train_minutes_per_epoch=hist["optimizer_steps_per_epoch"] * mean_seconds / 60,
                         calibrated_train_minutes_per_epoch=calibrated_train / 60,
                         unchanged_validation_minutes_per_epoch=hist["stable_validation_seconds"] / 60,
                         calibrated_total_minutes_per_epoch=epoch / 60,
                         estimated_epochs=int(estimate_epochs), estimated_steady_hours=epoch * estimate_epochs / 3600,
                         training_time_reduction_percent=100 * (1 - ratio),
                         whole_epoch_time_reduction_percent=100 * (1 - epoch / baseline_epoch),
                         max_peak_allocated_mib=max(r["peak_allocated_mib"] for r in group),
                         trainable_parameters=group[0]["trainable_parameters"],
                         frozen_parameters=group[0]["frozen_parameters"]))
    summary = pd.DataFrame(rows)
    if good:
        completed.drop(columns=[c for c in ["frozen_parameter_names", "measured_step_seconds", "transformed_sample_fingerprints"] if c in completed]).to_csv(plan.directory / "trial_summary.csv", index=False)
    summary.to_csv(plan.directory / "epoch_estimates.csv", index=False)
    paired.to_csv(plan.directory / "paired_speed_changes.csv", index=False)
    notes = ["Estimates measure speed, not validation quality or whether freezing reduces overfitting.",
             "Direct projection scales measured optimizer-update time by the saved 954 updates per epoch.",
             "Calibrated projection applies the measured speed ratio to historical stable training time, then adds unchanged historical validation time.",
             "Startup, checkpoint writing, long-run thermal behaviour and early-stopping epoch count are not predicted.",
             "The test uses the current native augmentation. New targeted crops could change preprocessing time.",
             "Repeated trials provide a variability check, not a statistical confidence interval.",
             "Historical calibration assumes the same laptop and comparable power/background-workload conditions."]
    if len(pairs) == 1:
        notes.append("One paired trial is a quick screen only. Repeat in opposite order before relying on a small speed difference.")
    if baseline_times:
        direct_to_historical = reference * hist["optimizer_steps_per_epoch"] / hist["stable_train_seconds"]
        if not .75 <= direct_to_historical <= 1.33:
            notes.append(f"The unfrozen direct projection is {direct_to_historical:.2f}x historical stable training time. Current short-test conditions differ substantially; treat absolute and calibrated forecasts cautiously.")
    if len(pairs) < plan.settings["repeats"]: notes.append("Some pairs are incomplete; speed evidence is limited.")
    if len(pairs) >= 2 and min(paired.training_time_reduction_percent) < 0 < max(paired.training_time_reduction_percent):
        notes.append("The paired changes disagree in direction; a speed advantage is not established.")
    (plan.directory / "interpretation.txt").write_text("\n".join(notes), encoding="utf-8")
    return {"summary": summary, "paired": paired, "trials": completed, "notes": notes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    result = run_trial(args.trial, args.label)
    raise SystemExit(0 if result["status"] == "completed" else 1)
