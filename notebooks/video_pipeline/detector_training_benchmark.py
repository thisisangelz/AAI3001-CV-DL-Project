"""Disposable training-throughput trials; no training checkpoint is ever saved.

Uses the existing audited adapters without changing their pinned implementation.
Each repetition reloads selected weights, builds a fresh optimizer, warms it up,
then times complete effective-batch updates including image loading/preprocessing.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import gc
import json
import platform
from pathlib import Path
import socket
import statistics
import time
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import detector_benchmark as bench, detector_compat as compat

PROFILES = {"short": 50, "long": 100}
PROTOCOL = "selected_weights_fresh_optimizer_square_flip_native_loss_no_ema_v1"
LOADED_SHA = bench.rf.file_hash(__file__)


def _now():
    return datetime.now(timezone.utc).isoformat()


def prepare(sources, rows, pin, config, output_root, *, profile="short",
            repeats=3, warmup=10, run_name="local_gpu_v1", device="cuda"):
    """Audit inputs and return a plan. Does not create files or build models."""
    bench.require(bench.rf.file_hash(__file__) == LOADED_SHA, "Benchmark helper changed; reload it first")
    bench.require(profile in PROFILES, "Choose profile='short' or 'long'")
    bench.require(isinstance(repeats, int) and repeats >= 2, "Use at least two repetitions")
    bench.require(isinstance(warmup, int) and warmup >= 1, "Use at least one warm-up update")
    bench.require(run_name and all(c.isalnum() or c in "_-" for c in run_name), "Use a simple run name")
    bench.require(bool(sources), "Select at least one model")
    bench.validate_config(config)
    device = str(device)
    if device.startswith("cuda"):
        bench.require(torch.cuda.is_available(), "CUDA is unavailable; select the cvdl kernel and check the GPU")
        # Existing adapters synchronize the default CUDA device.
        bench.require(device in ("cuda", "cuda:0") and torch.cuda.current_device() == 0,
                      "This benchmark currently supports the default CUDA device only")
    else:
        bench.require(device == "cpu", "Choose cuda or cpu")
        bench.require(config["precision"] == "fp32", "CPU trials require fp32")
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    bench.require(len(train) > 0 and not train.sample_id.duplicated().any(), "Invalid training pool")
    audits = compat.audit_sources(sources, rows, pin, config)
    output_root = Path(output_root).resolve()
    for source in sources.values():
        bench.require(not output_root.is_relative_to(Path(source).resolve()),
                      "Benchmark outputs must be outside every source model folder")
    for key in sources:
        bench.require(config["effective_batch"] % bench.MODELS[key]["batch"] == 0,
                      "Physical batch must divide effective batch")
    code_files = [Path(__file__), Path(bench.__file__), Path(compat.__file__),
                  Path(compat.reference.__file__)]
    identity = dict(
        schema=1, protocol=PROTOCOL, run_name=run_name, profile=profile, measured_updates=PROFILES[profile],
        warmup_updates=warmup, repeats=repeats, schedule_epoch=0,
        config=deepcopy(config), models={k: deepcopy(bench.MODELS[k]) for k in sources},
        source_checkpoints={k: dict(source=str(Path(sources[k]).resolve()),
                                   signature=a["signature"], checkpoint_sha256=a["best_sha256"],
                                   selected_epoch=a["best_epoch"]) for k, a in audits.items()},
        train_pool_sha256=compat.pool_fingerprint(train),
        runtime=bench.runtime(), device=device,
        machine=dict(host=socket.gethostname(), platform=platform.platform(),
                     python=platform.python_version(), torch_threads=torch.get_num_threads()),
        numeric_settings=dict(
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32),
        code={p.name: bench.rf.file_hash(p) for p in code_files},
        notes="Common suite training recipe for ALL models, including the native Small reference weights.")
    signature = bench.rf.digest(identity)
    directory = output_root / run_name / (profile + "_" + signature[:12])
    return dict(identity=identity, signature=signature, directory=str(directory), audits=audits)


def plan_table(plan):
    identity = plan["identity"]
    return pd.DataFrame([dict(
        model=k, physical_batch=s["batch"],
        accumulation=identity["config"]["effective_batch"] // s["batch"],
        effective_batch=identity["config"]["effective_batch"],
        warmup_updates=identity["warmup_updates"], timed_updates=identity["measured_updates"],
        repetitions=identity["repeats"], checkpoint_epoch=plan["audits"][k]["best_epoch"],
        original_role=plan["audits"][k].get("comparison_role", "comparison_suite"))
        for k, s in identity["models"].items()])


def _metadata_snapshot(source):
    """Cheap integrity checks for source sidecars; checkpoints are hashed separately."""
    source = Path(source)
    names = ["run_config.json", "status.json", "history.csv", "pilot_status.json", "pilot_history.csv"]
    return {name: bench.rf.file_hash(source / name) for name in names if (source / name).is_file()}


def _trial(plan, key, repeat, rows, pin, config, *, progress=True):
    identity = plan["identity"]
    device = identity["device"]
    source = Path(identity["source_checkpoints"][key]["source"])
    before = _metadata_snapshot(source)
    cpu_rng = bench.rng_state()
    adapter = optimizer = scaler = loader = iterator = None
    stats = {"empty_roi_batches": 0}
    try:
        bench.seed_all(config["seed"] + repeat)
        initial_allocated = torch.cuda.memory_allocated() if device.startswith("cuda") else 0
        adapter, checkpoint, audit = compat.load_selected(source, key, rows, pin, config, device)
        bench.require(audit["best_sha256"] == identity["source_checkpoints"][key]["checkpoint_sha256"],
                      "Selected checkpoint changed after benchmark preparation")
        adapter.model.train()
        adapter.epoch(identity["schedule_epoch"])
        optimizer = adapter.optimizer()
        optimizer_info = dict(name=type(optimizer).__name__,
                              learning_rates=[g["lr"] for g in optimizer.param_groups])
        scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16" and device.startswith("cuda"))
        train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
        effective = config["effective_batch"]
        total_updates = identity["warmup_updates"] + identity["measured_updates"]
        indices = bench.draw_indices(train, total_updates * effective, config["seed"], repeat, config["source_balance"])
        loader = DataLoader(
            bench.Frames(train, config["resolution"], indices=indices, seed=config["seed"],
                         epoch=repeat, flip=config["flip_probability"]),
            batch_size=identity["models"][key]["batch"], num_workers=config["workers"],
            collate_fn=bench.collate, generator=torch.Generator().manual_seed(config["seed"] + repeat))
        iterator = iter(loader)
        accumulation = effective // identity["models"][key]["batch"]
        context = nullcontext()
        if key == "fasterrcnn_mobile":
            from torchvision.models.detection import roi_heads
            context = patch.object(roi_heads, "fastrcnn_loss",
                partial(compat._empty_roi_safe_loss, roi_heads.fastrcnn_loss, stats))
        with context, bench.tqdm(total=total_updates, disable=not progress,
                                desc=f"{key} repeat {repeat+1}: warm-up") as bar:
            def update():
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.
                for _ in range(accumulation):
                    images, boxes, _ = next(iterator)
                    with bench.autocast(config, device):
                        loss = adapter.loss(images, boxes)
                    bench.require(bool(torch.isfinite(loss)), "Nonfinite training loss; benchmark stopped")
                    scaler.scale(loss / accumulation).backward()
                    loss_sum += float(loss.detach())
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_grad"], error_if_nonfinite=True)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                bench.require(scaler.get_scale() >= previous_scale,
                              "AMP skipped an optimizer update; this trial is invalid")
                # Match the normal loop: release gradients after each effective batch.
                optimizer.zero_grad(set_to_none=True)
                bar.update(1)
                return loss_sum / accumulation

            for _ in range(identity["warmup_updates"]):
                update()
            bench.sync(device)
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            bar.set_description(f"{key} repeat {repeat+1}: timed training")
            start = time.perf_counter()
            losses = [update() for _ in range(identity["measured_updates"])]
            bench.sync(device)
            seconds = time.perf_counter() - start
            peak_allocated = torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0
            peak_reserved = torch.cuda.max_memory_reserved() if device.startswith("cuda") else 0
        # Source integrity checks happen outside the timed interval.
        bench.require(bench.rf.file_hash(checkpoint) == audit["best_sha256"], "Source checkpoint changed during trial")
        bench.require(_metadata_snapshot(source) == before, "Source metadata changed during trial")
        return dict(
            status="finished", signature=plan["signature"], model=key, repeat=repeat + 1,
            completed_at_utc=_now(), checkpoint_sha256=audit["best_sha256"],
            warmup_updates=identity["warmup_updates"], measured_updates=identity["measured_updates"],
            measured_images=identity["measured_updates"] * effective, measured_seconds=seconds,
            seconds_per_update=seconds / identity["measured_updates"],
            images_per_second=identity["measured_updates"] * effective / seconds,
            mean_native_train_loss=statistics.mean(losses),
            peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
            allocated_before_model_bytes=initial_allocated,
            draw_sequence_sha256=bench.rf.digest(indices), unique_training_frames=len(set(indices)),
            optimizer=optimizer_info, empty_roi_batches=stats["empty_roi_batches"],
            empty_roi_correction="mobilenet_empty_roi_loss_v1" if key == "fasterrcnn_mobile" else None)
    finally:
        iterator = loader = scaler = optimizer = adapter = None
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        bench.restore_rng(cpu_rng)


def _records(plan):
    records = []
    for key in plan["identity"]["models"]:
        for repeat in range(plan["identity"]["repeats"]):
            path = Path(plan["directory"]) / key / f"repeat_{repeat+1:02d}.json"
            if path.is_file():
                value = json.loads(path.read_text(encoding="utf-8"))
                bench.require(value["signature"] == plan["signature"] and value["model"] == key
                              and value["repeat"] == repeat + 1, "Saved benchmark repetition identity differs")
                records.append(value)
    return records


def summary(plan):
    """Read saved trials; no checkpoint loading, model construction or disk writes."""
    records = _records(plan)
    output = []
    identity = plan["identity"]
    for key, spec in identity["models"].items():
        group = [r for r in records if r["model"] == key and r["status"] == "finished"]
        failed = any(r["model"] == key and r["status"] == "error" for r in records)
        row = dict(model=key, status="finished" if len(group) == identity["repeats"] else "error" if failed else
                   "partial" if group else "not_started",
                   completed_repeats=len(group), planned_repeats=identity["repeats"],
                   timed_updates_per_repeat=identity["measured_updates"],
                   physical_batch=spec["batch"], accumulation=identity["config"]["effective_batch"] // spec["batch"])
        if group:
            seconds = [r["seconds_per_update"] for r in group]
            median = statistics.median(seconds)
            row.update(
                median_update_ms=median * 1000,
                training_images_per_second=identity["config"]["effective_batch"] / median,
                estimated_train_epoch_minutes=median * identity["config"]["draws_per_epoch"] / identity["config"]["effective_batch"] / 60,
                min_update_ms=min(seconds) * 1000, max_update_ms=max(seconds) * 1000,
                repeat_spread_pct=(max(seconds) - min(seconds)) / median * 100,
                peak_allocated_GiB=max(r["peak_allocated_bytes"] for r in group) / 1024**3,
                empty_roi_batches=sum(r["empty_roi_batches"] for r in group))
        row.update(benchmark_device=identity["device"],
                   benchmark_GPU=identity["runtime"]["device"] if identity["device"].startswith("cuda") else "cpu",
                   precision=identity["config"]["precision"], training_recipe="common suite loop; selected weights; fresh optimizer")
        output.append(row)
    return pd.DataFrame(output)


def _save_reports(plan, status):
    root = Path(plan["directory"])
    frame = summary(plan)
    frame.to_csv(root / "summary.csv", index=False)
    flat = [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in _records(plan)]
    if flat:
        pd.DataFrame(flat).to_csv(root / "trials.csv", index=False)
    bench.atomic_json(dict(signature=plan["signature"], status=status, updated_at_utc=_now(),
                          completed_repeats=int(frame.completed_repeats.sum()),
                          planned_repeats=len(frame) * plan["identity"]["repeats"]), root / "status.json")
    return frame


def run(plan, rows, pin, config, *, progress=True):
    """Resume missing repetitions; all gradients and optimizer changes are disposable."""
    identity = plan["identity"]
    bench.require(config == identity["config"], "Configuration changed; prepare a new benchmark")
    bench.require(bench.MODELS.keys() >= identity["models"].keys()
                  and all(bench.MODELS[k] == spec for k, spec in identity["models"].items()),
                  "Model settings changed; prepare a new benchmark")
    bench.require(compat.pool_fingerprint(rows.loc[rows.split.eq("train")].reset_index(drop=True))
                  == identity["train_pool_sha256"], "Training images/boxes changed")
    current = compat.audit_sources(
        {k: a["source"] for k, a in identity["source_checkpoints"].items()}, rows, pin, config)
    for key, audit in current.items():
        expected = identity["source_checkpoints"][key]
        bench.require(audit["signature"] == expected["signature"] and audit["best_sha256"] == expected["checkpoint_sha256"],
                      "Source checkpoint changed; prepare a new benchmark")
    bench.require(bench.runtime() == identity["runtime"], "Runtime changed; prepare a new benchmark")
    for name, digest in identity["code"].items():
        bench.require(bench.rf.file_hash(Path(__file__).with_name(name)) == digest,
                      "Benchmark code changed; reload and prepare a new benchmark")
    root = Path(plan["directory"])
    root.mkdir(parents=True, exist_ok=True)
    bench.rf.guard_config(root / "benchmark_config.json", identity)
    keys = list(identity["models"])
    try:
        for repeat in range(identity["repeats"]):
            # Rotation reduces consistent first/last-model placement across repeats.
            order = keys[repeat % len(keys):] + keys[:repeat % len(keys)]
            for key in order:
                existing = [r for r in _records(plan) if r["model"] == key and r["repeat"] == repeat + 1]
                if existing and existing[0]["status"] == "finished":
                    print(f"Reusing {key}, repetition {repeat+1}.", flush=True)
                    continue
                destination = root / key / f"repeat_{repeat+1:02d}.json"
                print(f"Training benchmark: {key}, repetition {repeat+1}/{identity['repeats']}", flush=True)
                try:
                    result = _trial(plan, key, repeat, rows, pin, config, progress=progress)
                except Exception as error:
                    result = dict(signature=plan["signature"], model=key, repeat=repeat + 1,
                                  status="error", error_type=type(error).__name__, error=str(error), failed_at_utc=_now())
                    errors = root / key
                    attempt = len(list(errors.glob(f"error_repeat_{repeat+1:02d}_*.json"))) + 1
                    bench.atomic_json(result, errors / f"error_repeat_{repeat+1:02d}_{attempt:02d}.json")
                    print(f"{key}: {type(error).__name__}: {error}", flush=True)
                bench.atomic_json(result, destination)
                _save_reports(plan, "running")
                if result["status"] == "finished":
                    print(f"  {result['images_per_second']:.2f} images/s; "
                          f"{result['seconds_per_update']:.3f} s/effective update", flush=True)
    except BaseException:
        _save_reports(plan, "interrupted")
        raise
    final = summary(plan)
    return _save_reports(plan, "finished" if final.status.eq("finished").all() else "incomplete")


def plot(plan):
    """Save an explanatory figure from completed repetitions, including partial runs."""
    import matplotlib.pyplot as plt
    frame = summary(plan)
    if "median_update_ms" not in frame or frame.median_update_ms.isna().all():
        return None
    frame = frame.loc[frame.completed_repeats.gt(0)].sort_values("median_update_ms")
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.5, .45 * len(frame) + 1)))
    axes[0].barh(frame.model, frame.median_update_ms, color="#4477AA")
    axes[0].errorbar(frame.median_update_ms, frame.model,
                    xerr=[frame.median_update_ms - frame.min_update_ms,
                          frame.max_update_ms - frame.median_update_ms],
                    fmt="none", ecolor="#333333", capsize=3)
    axes[0].set(xlabel="Milliseconds per effective-batch update (lower is better)",
                title="Training only: median and repeat range")
    axes[1].barh(frame.model, frame.peak_allocated_GiB, color="#228833")
    axes[1].set(xlabel="Peak allocated CUDA memory (GiB)", title="Training phase, after warm-up")
    for axis in axes:
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle(f"{plan['identity']['profile'].title()} training benchmark — "
                 f"{plan['identity']['runtime']['device']}")
    fig.tight_layout()
    path = Path(plan["directory"]) / "training_speed.png"
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    return path
