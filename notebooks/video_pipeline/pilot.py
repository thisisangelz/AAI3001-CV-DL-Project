"""Epoch-boundary recovery and native trainer adapters for the ten-epoch pilot."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch


def atomic_write(path, writer):
    """Write through a same-directory temporary file; replace only after success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    writer(temporary)
    os.replace(temporary, path)


def atomic_save(payload, path):
    """Save a trusted local Torch payload without destroying the previous checkpoint."""
    def write(temporary):
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
    atomic_write(path, write)


def atomic_json(payload, path):
    """Write a readable JSON sidecar atomically."""
    atomic_write(path, lambda p: p.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8"))


def cpu_state(value):
    """Copy nested tensor state to CPU so checkpoints do not retain GPU allocations."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(v) for v in value)
    return deepcopy(value)


def rng_state():
    """Capture Python, NumPy and Torch generators, including CUDA when present."""
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    """Restore saved generators after rebuilding models and loaders."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def learning_rates(optimizer):
    """Return actual rates with stable group indices and native group labels."""
    return {f"lr_pg{i}_{g.get('param_group', g.get('name', 'parameters'))}": float(g["lr"])
            for i, g in enumerate(optimizer.param_groups)}


def optimizer_description(optimizer, model):
    """Describe resolved parameter groups without serializing their large tensors."""
    names = {id(p): name for name, p in model.named_parameters()}
    return {"class": type(optimizer).__name__, "groups": [
        {"index": i, "label": g.get("param_group", g.get("name", "parameters")),
         "initial_lr": g.get("initial_lr", g["lr"]), "weight_decay": g.get("weight_decay"),
         "parameter_names": [names.get(id(p), "<unnamed>") for p in g["params"]]}
        for i, g in enumerate(optimizer.param_groups)]}


@dataclass
class PilotProgress:
    """Raw best-checkpoint tracking, separate from meaningful stopping improvements."""

    max_epochs: int = 10
    first_eligible_epoch: int = 6
    patience: int = 3
    min_delta: float = .001
    completed_epochs: int = 0
    best_epoch: int = 0
    best_ap: float | None = None
    reference_ap: float | None = None
    bad_checks: int = 0
    reason: str = "interrupted"

    def observe(self, epoch, ap):
        """Record one completed epoch; return whether its raw AP sets a new best."""
        if self.finished or epoch != self.completed_epochs + 1 or epoch > self.max_epochs:
            raise ValueError("Epochs must be contiguous and must not exceed the total pilot budget.")
        if not math.isfinite(ap):
            raise ValueError("Validation AP must be finite before committing an epoch.")
        new_best = self.best_ap is None or ap > self.best_ap
        if new_best:
            self.best_ap, self.best_epoch = float(ap), epoch
        # During burn-in, anchor stopping to the best score, without accumulating patience.
        if epoch < self.first_eligible_epoch:
            self.reference_ap, self.bad_checks = self.best_ap, 0
        elif self.reference_ap is None or ap - self.reference_ap >= self.min_delta - 1e-12:
            self.reference_ap, self.bad_checks = float(ap), 0
        else:
            self.bad_checks += 1
        self.completed_epochs = epoch
        self.reason = ("max_epochs" if epoch == self.max_epochs else
                       "early_stopping" if self.bad_checks >= self.patience else "interrupted")
        return new_best

    @property
    def finished(self):
        return self.reason in {"max_epochs", "early_stopping"}


class PilotRun:
    """Small per-detector ledger; the latest full checkpoint is the recovery authority."""

    def __init__(self, name, best, latest, identity, rules, metric, weights):
        self.name, self.best, self.latest = name, Path(best), Path(latest)
        self.directory = self.latest.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = json.loads(json.dumps(identity, sort_keys=True, default=str))
        self.signature = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        self.progress = PilotProgress(**rules)
        self.history = []
        self.metric, self.weights = metric, weights
        self.history_path = self.directory / "pilot_history.csv"
        self.status_path = self.directory / "pilot_status.json"
        self.resolved_path = self.directory / "resolved_training.json"

    def state_dict(self):
        """Return identity, progress and short history for embedding in a full checkpoint."""
        return {"signature": self.signature, "identity": self.identity,
                "progress": asdict(self.progress), "history": self.history}

    def load_state_dict(self, state):
        """Reject foreign settings and restore exactly the committed epoch history."""
        if state["signature"] != self.signature or state["identity"] != self.identity:
            raise ValueError(f"{self.name}: incompatible dataset, experiment, versions or training settings.")
        self.progress = PilotProgress(**state["progress"])
        self.history = state["history"]
        if [r["epoch"] for r in self.history] != list(range(1, self.progress.completed_epochs + 1)):
            raise ValueError("Checkpoint history is not a contiguous set of completed epochs.")

    def inspect(self):
        """Return fresh/resume/reuse and its trusted full payload; refuse weights-only recovery."""
        if not self.latest.is_file():
            if self.best.exists() or self.history_path.exists():
                raise RuntimeError(f"{self.name}: best weights/history exist without a full latest checkpoint. "
                                   "Exact resume is unavailable; restore the latest file or use a new experiment.")
            self.write_sidecars()
            return "fresh", None
        payload = torch.load(self.latest, map_location="cpu", weights_only=False)
        if "pilot" not in payload:
            raise RuntimeError(f"{self.name}: latest checkpoint has no matching pilot recovery metadata.")
        self.load_state_dict(payload["pilot"])
        # Latest is committed BEFORE best/CSV/status. Repair a kill between those writes.
        prior = json.loads(self.status_path.read_text()) if self.status_path.exists() else {}
        stamp = self.best.stat() if self.best.exists() else None
        best_matches = (stamp is not None and prior.get("best_file") == {
            "epoch": self.progress.best_epoch, "bytes": stamp.st_size, "mtime_ns": stamp.st_mtime_ns})
        if not best_matches:
            if payload.get("best_on_commit") is not None:
                atomic_save(payload["best_on_commit"], self.best)
            elif prior.get("best_file") and self.best.exists():
                raise RuntimeError(f"{self.name}: best checkpoint changed outside the committed training run.")
        if not self.best.is_file():
            raise RuntimeError(f"{self.name}: selected best checkpoint is missing.")
        self.write_sidecars()
        return ("reuse" if self.progress.finished else "resume"), payload

    def resolved(self, settings):
        """Retain resolved native settings and reject changes across resumes."""
        settings = json.loads(json.dumps(settings, default=str))
        if self.resolved_path.exists() and json.loads(self.resolved_path.read_text()) != settings:
            raise ValueError(f"{self.name}: resolved trainer settings changed; use a new experiment.")
        atomic_json(settings, self.resolved_path)

    def record(self, epoch, ap, row):
        """Append one completed epoch; raw improvements always select best weights."""
        new_best = self.progress.observe(epoch, float(ap))
        self.history.append({"epoch": epoch, **row, "val_AP50_95": float(ap),
            "new_best": new_best, "best_epoch": self.progress.best_epoch,
            "best_AP50_95": self.progress.best_ap, "stopping_reference": self.progress.reference_ap,
            "bad_checks": self.progress.bad_checks, "eligible_check": epoch >= self.progress.first_eligible_epoch})
        return new_best

    def write_sidecars(self):
        """Rebuild readable history/status from committed state; never append duplicate rows."""
        if self.history:
            atomic_write(self.history_path, lambda p: pd.DataFrame(self.history).to_csv(p, index=False))
        atomic_json({"detector": self.name, **self.state_dict(), "metric": self.metric,
            "validation_weights": self.weights, "status": "finished" if self.progress.finished else "interrupted",
            "completion_reason": self.progress.reason, "best_checkpoint": str(self.best),
            "latest_checkpoint": str(self.latest), "best_file": ({"epoch": self.progress.best_epoch,
                "bytes": self.best.stat().st_size, "mtime_ns": self.best.stat().st_mtime_ns}
                if self.best.exists() else None)}, self.status_path)

    def commit(self, payload, best_payload=None):
        """Atomically commit full state first, then publish best weights and readable ledgers."""
        payload.update(pilot=self.state_dict(), rng=rng_state(), best_on_commit=best_payload)
        atomic_save(payload, self.latest)
        if best_payload is not None:
            atomic_save(best_payload, self.best)
        self.write_sidecars()


def plot_pilot(run, destination):
    """Plot unsmoothed completed-epoch losses, native AP and actual learning rates."""
    import matplotlib.pyplot as plt

    if not run.history:
        print(f"{run.name}: no completed pilot epochs yet.")
        return
    frame = pd.DataFrame(run.history)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for field in ["train_loss", "val_loss"]:
        if field in frame and frame[field].notna().any():
            axes[0].plot(frame.epoch, frame[field], "o-", label=field)
    axes[0].set_title("Native losses (within this detector)")
    axes[0].legend()
    axes[1].plot(frame.epoch, frame.val_AP50_95, "o-", label=run.metric)
    axes[1].scatter([run.progress.best_epoch], [run.progress.best_ap], marker="*", s=150, color="red", label="selected best")
    axes[1].set_title(f"Validation AP50:95 ({run.weights})")
    axes[1].legend(fontsize=7)
    rate_columns = [field for field in frame if field.startswith("lr_pg")]
    rates = frame[rate_columns]
    if len(rate_columns) <= 4:
        for field in rate_columns:
            axes[2].plot(frame.epoch, frame[field], "o-", label=field)
    else:
        axes[2].plot(frame.epoch, rates.max(axis=1), "o-", label="maximum group LR")
        axes[2].plot(frame.epoch, rates.min(axis=1), "o-", label="minimum group LR")
        axes[2].fill_between(frame.epoch, rates.min(axis=1), rates.max(axis=1), alpha=.12)
    axes[2].set_title("Actual training learning rates")
    if (rates > 0).all().all():
        axes[2].set_yscale("log")
    axes[2].legend(fontsize=6)
    for ax in axes:
        ax.set_xlabel("Completed epoch")
        ax.set_xticks(frame.epoch)
        ax.grid(alpha=.2)
        if run.progress.finished:
            ax.axvline(run.progress.completed_epochs, color="grey", linestyle="--", alpha=.6)
    fig.suptitle(f"{run.name}: {run.progress.reason}")
    fig.tight_layout()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=130)
    plt.show()
    plt.close(fig)


def yolo_pilot_trainer(run):
    """Return an Ultralytics 8.4.63 trainer retaining full live-model recovery state."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class Stopper:
        possible_stop = False

        def __call__(self, epoch, fitness):
            # The sole stopping decision is made during save_model after validation.
            return False

    class PilotTrainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            overrides = dict(kwargs.get("overrides") or {})
            destination = run.latest.parent.parent
            overrides.update(project=str(destination.parent), name=destination.name, exist_ok=True)
            kwargs["overrides"] = overrides
            super().__init__(*args, **kwargs)
            if self.save_dir.resolve() != destination.resolve():
                raise RuntimeError("YOLO resolved an output directory outside this pilot.")

        def _setup_train(self):
            super()._setup_train()
            self.stopper = Stopper()  # replace the independent native patience mechanism
            self._pilot_last_step = -1
            if getattr(self, "_pilot_resume", None):
                state = self._pilot_resume
                unwrap_model(self.model).load_state_dict(state["live_model_state"])
                self.scheduler.load_state_dict(state["scheduler"])
                self.optimizer.load_state_dict(state["optimizer"])
                run.load_state_dict(state["pilot"])
                self._pilot_rng = state["rng"]
                self._pilot_last_step = state["last_optimizer_batch"]
                self._pilot_gradients = state["pending_gradients"]
                del self._pilot_resume
            args = vars(self.args).copy()
            for key in ["model", "resume"]:
                args.pop(key, None)  # these paths necessarily change on native resume
            run.resolved({"native_args": args, "optimizer": type(self.optimizer).__name__,
                          "groups": [{k: g[k] for k in ["param_group", "initial_lr", "weight_decay"] if k in g}
                                     for g in self.optimizer.param_groups],
                          "metric": run.metric, "weights": run.weights})
            atomic_json(optimizer_description(self.optimizer, unwrap_model(self.model)),
                        run.directory / "optimizer_groups.json")
            self.callbacks["on_train_start"].append(self._restore_pilot_rng)
            self.callbacks["on_train_epoch_start"].append(self._start_pilot_epoch)
            self.callbacks["on_train_batch_start"].append(self._begin_pilot_batch)
            self.callbacks["on_train_batch_end"].append(self._end_pilot_batch)

        def _restore_pilot_rng(self, trainer):
            if hasattr(self, "_pilot_rng"):
                restore_rng(self._pilot_rng)

        def _start_pilot_epoch(self, trainer):
            if self.batch_size != run.identity["training"]["batch"]:
                raise RuntimeError("Native OOM recovery changed the pilot batch size; refusing a changed recipe.")
            self._pilot_batches = 0
            self._pilot_started = time.perf_counter()

        def _begin_pilot_batch(self, trainer):
            # Native _do_train zeroes gradients once at start; restore accumulation afterwards.
            if hasattr(self, "_pilot_gradients"):
                for name, parameter in unwrap_model(self.model).named_parameters():
                    gradient = self._pilot_gradients.get(name)
                    parameter.grad = None if gradient is None else gradient.to(parameter.device)
                del self._pilot_gradients

        def optimizer_step(self):
            # Execute the unchanged native step from the batch-end hook instead, so its
            # accumulation clock can survive native _do_train's local last_opt_step reset.
            pass

        def _end_pilot_batch(self, trainer):
            index = self.epoch * len(self.train_loader) + self._pilot_batches
            if index - self._pilot_last_step >= self.accumulate:
                super().optimizer_step()
                self._pilot_last_step = index
            self._pilot_batches += 1

        def resume_training(self, checkpoint):
            super().resume_training(checkpoint)
            if checkpoint is not None and self.resume:
                if "live_model_state" not in checkpoint or "scheduler" not in checkpoint:
                    raise RuntimeError("YOLO checkpoint lacks the pilot's full live-model/scheduler state.")
                self._pilot_resume = checkpoint

        def validate(self):
            started = time.perf_counter()
            self._pilot_train_seconds = started - self._pilot_started
            metrics, _ = super().validate()
            self._pilot_val_seconds = time.perf_counter() - started
            ap = float(metrics[run.metric])
            self.best_fitness = max(run.progress.best_ap or -math.inf, ap)
            return metrics, ap  # native loss-fitness fallback must not select checkpoints

        def save_model(self):
            # Native loops call here only after training + validation, never from exception handling.
            if self._pilot_batches != len(self.train_loader):
                raise InterruptedError("Incomplete YOLO epoch: retaining the previous completed checkpoint.")
            components = self.label_loss_items(self.tloss)
            row = {"train_loss": float(self.tloss.sum()), **{k.replace("/", "_"): float(v) for k, v in components.items()},
                   "val_loss": sum(float(v) for k, v in self.metrics.items() if k.startswith("val/")),
                   "val_AP50": float(self.metrics["metrics/mAP50(B)"]),
                   "train_seconds": self._pilot_train_seconds, "val_seconds": self._pilot_val_seconds,
                   "global_step": self.ema.updates,
                   **learning_rates(self.optimizer)}
            if hasattr(self.validator.metrics.box, "all_ap"):
                row["val_AP75"] = float(self.validator.metrics.box.all_ap[:, 5].mean())
            improved = run.record(self.epoch + 1, float(self.fitness), row)
            self.stop |= run.progress.finished
            ema = deepcopy(unwrap_model(self.ema.ema)).cpu().float()
            payload = {"epoch": self.epoch, "best_fitness": run.progress.best_ap, "model": None,
                "ema": ema, "updates": self.ema.updates,
                "global_step": self.ema.updates, "completed_batches": (self.epoch + 1) * len(self.train_loader),
                "optimizer": cpu_state(self.optimizer.state_dict()), "scaler": self.scaler.state_dict(),
                "scheduler": self.scheduler.state_dict(), "live_model_state": cpu_state(unwrap_model(self.model).state_dict()),
                "last_optimizer_batch": self._pilot_last_step,
                "pending_gradients": {k: cpu_state(p.grad) for k, p in unwrap_model(self.model).named_parameters()
                                      if p.grad is not None},
                "train_args": vars(self.args), "train_metrics": {**self.metrics, "fitness": self.fitness},
                "train_results": self.read_results_csv()}
            best = {"epoch": -1, "model": None, "ema": ema, "optimizer": None,
                    "updates": self.ema.updates, "train_args": vars(self.args),
                    "train_metrics": {**self.metrics, "fitness": self.fitness}} if improved else None
            run.commit(payload, best)
            return True

        def final_eval(self):
            # Native final_eval strips optimizer/scaler state from last.pt; keep it resumable.
            if self.best.exists():
                self.validator.args.plots = self.args.plots
                self.validator.args.compile = False
                self.metrics = self.validator(model=self.best)
                self.metrics.pop("fitness", None)

    return PilotTrainer


def rf_pilot_callback(run):
    """Return one Lightning checkpoint/stop callback, retaining native RF-DETR EMA and metrics."""
    from pytorch_lightning.callbacks import ModelCheckpoint
    from rfdetr.training.callbacks.best_model import BestModelCallback

    class PilotCheckpoint(ModelCheckpoint):
        def __init__(self):
            super().__init__(dirpath=run.directory, filename="last", save_top_k=1,
                             save_on_train_epoch_end=True, enable_version_counter=False)
            self._pending_best = None

        def on_train_start(self, trainer, module):
            atomic_json(optimizer_description(trainer.optimizers[0], module), run.directory / "optimizer_groups.json")
            if hasattr(self, "_restored_rng"):
                restore_rng(self._restored_rng)

        def on_train_epoch_start(self, trainer, module):
            self.started = time.perf_counter()
            self.rates = learning_rates(trainer.optimizers[0])

        def on_validation_start(self, trainer, module):
            self.validation_started = time.perf_counter()
            self.train_seconds = self.validation_started - self.started

        def on_validation_end(self, trainer, module):
            self.val_seconds = time.perf_counter() - self.validation_started

        def on_train_epoch_end(self, trainer, module):
            metrics = {k: float(v) for k, v in trainer.callback_metrics.items()
                       if isinstance(v, (torch.Tensor, float, int)) and (not isinstance(v, torch.Tensor) or v.numel() == 1)}
            if run.metric not in metrics:
                raise RuntimeError(f"RF-DETR did not log required native metric {run.metric}.")
            row = {"train_loss": metrics.get("train/loss"), "val_loss": metrics.get("val/loss"),
                   "val_AP50": metrics.get("val/ema_mAP_50"), "val_AP75": metrics.get("val/ema_mAP_75"),
                   "train_seconds": self.train_seconds, "val_seconds": self.val_seconds,
                   "global_step": trainer.global_step, **self.rates,
                   **{k.replace("/", "_"): v for k, v in metrics.items() if k.startswith(("train/loss_", "val/loss_"))}}
            improved = run.record(trainer.current_epoch + 1, metrics[run.metric], row)
            trainer.should_stop |= run.progress.finished
            if improved:
                weights = BestModelCallback._get_ema_model_state_dict(trainer, module)
                if weights is None:
                    raise RuntimeError("RF-DETR EMA validation requires EMA weights in its selected checkpoint.")
                args, model_name, model_config = BestModelCallback._resolve_model_description(trainer, module, weights)
                self._pending_best = {"model": cpu_state(weights), "epoch": trainer.current_epoch,
                    "args": args, "model_name": model_name, "model_config": model_config,
                    "best_total_source": "ema"}
            else:
                self._pending_best = None
            # Native Lightning captures optimizer, scheduler, precision plugin, callbacks and loop counters.
            atomic_write(run.latest, lambda p: trainer.save_checkpoint(str(p), weights_only=False))
            if self._pending_best is not None:
                atomic_save(self._pending_best, run.best)
            run.write_sidecars()

        def on_save_checkpoint(self, trainer, module, checkpoint):
            checkpoint.update(pilot=run.state_dict(), rng=rng_state(), best_on_commit=self._pending_best)

        def on_load_checkpoint(self, trainer, module, checkpoint):
            run.load_state_dict(checkpoint["pilot"])
            self._restored_rng = checkpoint["rng"]

        def on_exception(self, trainer, module, exception):
            # Never save live, partially completed epoch state here.
            pass

        def on_fit_end(self, trainer, module):
            pass

    return PilotCheckpoint()
