"""Lean, resumable MobileNet sampling experiment on the frozen development pool.

The sole learning intervention is frame-vs-component sampling within each source.
Pilot validation is matched between arms; confirmation restores full validation
and the original stopping/selection policy. No source artifacts are overwritten.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from functools import partial
from io import StringIO
import gc
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from . import mobilenet_generalisation_gap as gap
from .comparison import coco_annotations, detection_counts
from .pilot import atomic_json, atomic_save, cpu_state, rng_state, restore_rng

ARMS = ("source_frame", "source_component")
EXPECTED_CONTROL = "17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d"
RUNTIME = dict(workers=0, validation_batch=4, pin_memory=True, checkpoint_updates=100,
               prediction_shard_frames=256, log_every_updates=25)
_VERIFIED_IMAGES = {}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def weights(rows, arm):
    bench.require(arm in ARMS and set(rows.split) == {"train"}, "Sampler accepts a known arm and training rows only")
    if arm == "source_frame":
        return 1. / rows.groupby("source_id").sample_id.transform("size").to_numpy(float)
    size = rows.groupby(["source_id", "component_uid"]).sample_id.transform("size").to_numpy(float)
    components = rows.groupby("source_id").component_uid.transform("nunique").to_numpy(float)
    return 1. / (size * components)


def draw_indices(rows, arm, count, seed, epoch):
    return torch.multinomial(torch.tensor(weights(rows, arm), dtype=torch.double), count,
        replacement=True, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def exposure_tables(rows, count=15264, seed=42, epoch=0):
    components, sources = [], []
    for arm in ARMS:
        w = weights(rows, arm)
        selected = rows.iloc[draw_indices(rows, arm, count, seed, epoch)]
        actual = selected.groupby(["source_id", "component_uid"]).size()
        temp = rows.assign(probability=w / w.sum(), empty=rows.num_chimps.eq(0), crowded=rows.num_chimps.ge(3))
        for (source, component), group in temp.groupby(["source_id", "component_uid"]):
            components.append(dict(arm=arm, source=source, component_uid=component, pool_frames=len(group),
                expected_draws=float(count * group.probability.sum()), actual_draws=int(actual.get((source, component), 0))))
        for source, group in temp.groupby("source_id"):
            sample = selected.loc[selected.source_id.eq(source)]
            probabilities = group.probability / group.probability.sum()
            sources.append(dict(arm=arm, source=source, expected_source_pct=100 * group.probability.sum(),
                actual_draws=len(sample), unique_frames=sample.sample_id.nunique(),
                expected_empty_pct=100 * float(np.dot(probabilities, group["empty"])),
                actual_empty_pct=100 * sample.num_chimps.eq(0).mean(),
                expected_crowded_pct=100 * float(np.dot(probabilities, group.crowded)),
                actual_crowded_pct=100 * sample.num_chimps.ge(3).mean(),
                expected_chimps_per_frame=float(np.dot(probabilities, group.num_chimps))))
    return pd.DataFrame(sources), pd.DataFrame(components)


def state_hash(state):
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def _save_rows(rows, path):
    bench.data.save_manifest(rows, path)


def prepare(project, suite, control, output, *, phase="pilot", runtime=None, monitor_per_source=1024, device="cuda"):
    project, suite, control, output = map(lambda p: Path(p).resolve(), (project, suite, control, output))
    bench.require(phase in {"pilot", "confirmation"}, "Choose pilot or confirmation")
    bench.require(device == "cpu" or (device == "cuda" and torch.cuda.is_available()), "Requested device unavailable; choose cpu explicitly if needed")
    bench.require(output.is_relative_to(project / "notebooks/work") and not output.is_relative_to(suite),
                  "Use this notebook's separate artifact directory")
    execution = {**RUNTIME, **(runtime or {})}
    bench.require(set(execution) == set(RUNTIME), "Unknown runtime option")
    bench.require(isinstance(execution["workers"], int) and execution["workers"] >= 0, "Invalid worker count")
    for key in ("validation_batch", "checkpoint_updates", "prediction_shard_frames", "log_every_updates"):
        bench.require(isinstance(execution[key], int) and execution[key] > 0, "Invalid runtime setting: " + key)
    bench.require(execution["prediction_shard_frames"] % execution["validation_batch"] == 0,
                  "Prediction shard size must divide into validation batches")
    native = read(control / "run_config.json")
    config = native["config"]
    bench.require(config["precision"] == "fp32" and config["resolution"] == 512 and native["model"]["batch"] == 2,
                  "This experiment preserves the original FP32/batch-2/512 protocol")
    reference = project / native["dataset"]["reference"]
    build, rows, _, _ = bench.data.load_frozen_dataset(project, reference)
    pin = read(suite / "dataset_pin.json")
    audit = compat.audit_model(control, "fasterrcnn_mobile", rows, pin, config)
    bench.require(audit["best_sha256"] == EXPECTED_CONTROL, "Expected the saved epoch-20 historical control")
    bench.require(set(rows.source_id) == {"chimpact", "panaf500_chimp"} and set(rows.split) == {"train", "val"},
                  "Only original ChimpACT/PanAf development data is admitted")
    pretrained = bench.weight_paths(project, suite)["fasterrcnn_mobile"]
    bench.require(pretrained.is_file() and bench.rf.file_hash(pretrained) == native["weight_sha256"],
                  "Original COCO-pretrained initialisation is missing or changed")
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    val = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    monitor = gap.recording_sample(val, monitor_per_source, config["seed"])
    gap_rows = gap.recording_sample(rows, 512, config["seed"])
    ledger_path = reference / "data/image_index.json"
    ledger = read(ledger_path)
    bench.require(set(rows.sample_id) <= set(ledger), "Incomplete existing JPEG ledger")
    identity = dict(schema=1, phase=phase, control_sha256=audit["best_sha256"], pretrained_sha256=native["weight_sha256"],
        control_config_sha256=bench.rf.file_hash(control / "run_config.json"), build_id=build.name,
        config=config, model=native["model"], dataset_pin=pin, runtime=execution, environment=bench.runtime(),
        pool_sha256=compat.pool_fingerprint(rows), monitor_sha256=compat.pool_fingerprint(monitor),
        gap_rows_sha256=compat.pool_fingerprint(gap_rows), image_ledger_sha256=bench.rf.file_hash(ledger_path),
        device=device, source_balance="equal probability within each source",
        full_validation_every=3 if phase == "pilot" else 1, early_stopping=phase == "confirmation",
        pilot_monitor_selects_checkpoints=False, selection="strict best full-val equal-source mAP50:95",
        primary_report_metric="COCO AP averaged over IoU .50,.55,.60,.65,.70,.75",
        code={name: bench.rf.file_hash(Path(__file__).with_name(name + ".py")) for name in
              ("mobilenet_sampling_experiment", "detector_benchmark", "detector_compat", "comparison", "detection",
               "pilot", "rfdetr_baseline", "rfdetr_merged_data", "mobilenet_generalisation_gap")})
    run = output / phase / "runs" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(run / "identity.json", identity)
    context = dict(project=project, suite=suite, control=control, reference=reference, pretrained=pretrained,
        output=output, run_dir=run, identity=identity, config=deepcopy(config), runtime=execution,
        device=identity["device"], rows=rows, train=train, val=val, monitor=monitor, gap_rows=gap_rows,
        pin=pin, audit=audit, ledger=ledger)
    for name in ("rows", "train", "val", "monitor", "gap_rows"):
        _save_rows(context[name], run / "inputs" / (name + ".csv"))
    source_table, component_table = exposure_tables(train, config["draws_per_epoch"], config["seed"])
    source_table.to_csv(run / "sampling_sources.csv", index=False)
    component_table.to_csv(run / "sampling_components.csv", index=False)
    atomic_json(audit, run / "historical_control_audit.json")
    atomic_json(dict(directory=str(run), identity_sha256=bench.rf.digest(identity)), output / phase / "LATEST.json")
    snapshot = run / "initialisation" / "epoch_0000.pt"
    if not snapshot.is_file():
        original_rng = rng_state()
        try:
            bench.seed_all(config["seed"])
            adapter = bench.Adapter("fasterrcnn_mobile", config, pretrained, device="cpu")
            initial = cpu_state(adapter.model.state_dict())
            atomic_save(dict(identity=bench.rf.digest(identity), model=initial, state_sha256=state_hash(initial)), snapshot)
            del adapter, initial
        finally:
            restore_rng(original_rng)
    saved = torch.load(snapshot, map_location="cpu", weights_only=True)
    bench.require(saved["identity"] == bench.rf.digest(identity) and state_hash(saved["model"]) == saved["state_sha256"],
                  "Initial model snapshot changed")
    atomic_json(dict(epoch=0, state_sha256=saved["state_sha256"], pretrained_sha256=native["weight_sha256"],
        note="Original COCO factory and seeded two-class head; shared unchanged by both arms"), snapshot.with_suffix(".json"))
    return context


def check_context(context):
    identity = context["identity"]
    bench.require(read(context["run_dir"] / "identity.json") == identity and context["runtime"] == identity["runtime"]
                  and context["config"] == identity["config"] and context["device"] == identity["device"], "Settings changed after preparation")
    for name, digest in identity["code"].items():
        bench.require(bench.rf.file_hash(Path(__file__).with_name(name + ".py")) == digest, "Code changed; reprepare: " + name)
    bench.require(bench.rf.file_hash(context["control"] / "best.pt") == identity["control_sha256"], "Historical control changed")
    bench.require(compat.pool_fingerprint(context["rows"]) == identity["pool_sha256"] and
                  compat.pool_fingerprint(context["monitor"]) == identity["monitor_sha256"] and
                  compat.pool_fingerprint(context["gap_rows"]) == identity["gap_rows_sha256"], "Frame pool changed")
    for split, name in (("train", "train"), ("val", "val")):
        bench.require(compat.pool_fingerprint(context[name]) == compat.pool_fingerprint(
            context["rows"].loc[context["rows"].split.eq(split)].reset_index(drop=True)), "Derived pool changed: " + name)


class VerifiedFrames(bench.Frames):
    """First-use verification persists across epochs; changes trigger rechecking."""
    def __init__(self, rows, resolution, ledger, seed=42, flip=0.):
        super().__init__(rows, resolution, seed=seed, flip=0.)
        self.ledger, self.verified, self.training_flip = ledger, _VERIFIED_IMAGES, flip

    def __getitem__(self, index):
        index, draw, epoch = index if isinstance(index, tuple) else (index, index, 0)
        path = Path(self.rows[index]["image_path"])
        stat = path.stat(); stamp = (stat.st_mtime_ns, stat.st_size)
        key = (str(path), self.ledger[self.rows[index]["sample_id"]])
        if self.verified.get(key) != stamp:
            bench.require(bench.rf.file_hash(path) == self.ledger[self.rows[index]["sample_id"]], "Shared JPEG changed: " + str(path))
            self.verified[key] = stamp
        image, boxes, row = super().__getitem__(index)
        if random.Random(self.seed + 1000003 * epoch + draw).random() < self.training_flip:
            image = image.flip(2); boxes[:, [0, 2]] = self.resolution - boxes[:, [2, 0]]
        return image, boxes, row


class DrawSampler(Sampler):
    def set(self, indices, epoch=0, start=0):
        self.indices, self.epoch, self.start = indices, epoch, start

    def __iter__(self):
        return iter((self.indices[j], j, self.epoch) for j in range(self.start, len(self.indices)))

    def __len__(self):
        return len(self.indices) - self.start


def _loader(dataset, sampler, batch, runtime, seed):
    options = dict(batch_size=batch, num_workers=runtime["workers"], collate_fn=bench.collate,
                   pin_memory=runtime["pin_memory"] and torch.cuda.is_available(),
                   generator=torch.Generator().manual_seed(seed))
    if runtime["workers"]:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, sampler=sampler, **options)


def _close_loader(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()


@contextmanager
def native_loss_guard():
    from torchvision.models.detection import roi_heads
    stats = {"empty_roi_batches": 0}
    with patch.object(roi_heads, "fastrcnn_loss", partial(compat._empty_roi_safe_loss, roi_heads.fastrcnn_loss, stats)):
        yield stats


def build_adapter(context, state=None):
    with torch.random.fork_rng(devices=[0] if context["device"] == "cuda" else []):
        adapter = bench.Adapter("fasterrcnn_mobile", context["config"], pretrained=False, device=context["device"])
    if state is None:
        saved = torch.load(context["run_dir"] / "initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
        bench.require(saved["identity"] == bench.rf.digest(context["identity"]) and state_hash(saved["model"]) == saved["state_sha256"],
                      "Initial snapshot identity/checksum differs")
        state = saved["model"]
    adapter.model.load_state_dict(state, strict=True)
    return adapter


def _loss(adapter, images, boxes):
    images = images.to(adapter.device, non_blocking=True)
    targets = [dict(boxes=b.to(adapter.device, non_blocking=True),
        labels=torch.ones(len(b), device=adapter.device, dtype=torch.long)) for b in boxes]
    return sum(adapter.model(list(images), targets).values())


def ap_metrics(records):
    """One COCO pass gives standard AP and the actual six-threshold AP50:75."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not any(r["gt_boxes"] for r in records):
        return {k: np.nan for k in ("AP50_95", "AP50_75", "AP50", "AP75", "AR100")}
    with redirect_stdout(StringIO()):
        gt = COCO(); gt.dataset = coco_annotations(records); gt.createIndex()
        detections = [dict(image_id=i, category_id=0, score=float(score),
            bbox=[b[0], b[1], b[2]-b[0], b[3]-b[1]]) for i, r in enumerate(records, 1)
            for b, score in zip(r["pred_boxes"], r["scores"], strict=True)]
        if detections:
            detected = gt.loadRes(detections)
        else:
            detected = COCO(); detected.dataset = {**gt.dataset, "annotations": []}; detected.createIndex()
        evaluation = COCOeval(gt, detected, "bbox")
        evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
    precision = evaluation.eval["precision"][:6, :, 0, 0, -1]
    return dict(AP50_95=100*float(evaluation.stats[0]), AP50_75=100*float(precision[precision >= 0].mean()),
                AP50=100*float(evaluation.stats[1]), AP75=100*float(evaluation.stats[2]), AR100=100*float(evaluation.stats[8]))


def score(records):
    rows = [dict(source=s, frames=len(group), **ap_metrics(group))
            for s in sorted({r["source_id"] for r in records})
            for group in [[r for r in records if r["source_id"] == s]]]
    rows.append(dict(source="source_macro", frames=len(records),
                     **{k: float(np.mean([r[k] for r in rows])) for k in ("AP50_95", "AP50_75", "AP50", "AP75", "AR100")}))
    return pd.DataFrame(rows)


def _verify_records(records, rows):
    bench.require(len(records) == len(rows), "Incomplete prediction coverage")
    for record, row in zip(records, rows.to_dict("records"), strict=True):
        for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes"):
            bench.require(record[k] == row[k], "Cached prediction identity/GT mismatch: " + k)
        bench.require(len(record["scores"]) == len(record["pred_boxes"]), "Unaligned predictions")
        for b, s in zip(record["pred_boxes"], record["scores"], strict=True):
            bench.require(np.isfinite(b).all() and np.isfinite(s) and 0 <= s <= 1 and
                          0 <= b[0] < b[2] <= row["width"] and 0 <= b[1] < b[3] <= row["height"], "Invalid prediction")


def predict(context, arm, epoch, scope, adapter=None, state=None, max_new_shards=None):
    """Resumable FP32 inference. The same persistent loader serves all val shards."""
    rows = context[scope].reset_index(drop=True)
    directory = context["run_dir"] / "predictions" / arm / f"epoch_{epoch:04d}" / scope
    identity = dict(run=bench.rf.digest(context["identity"]), arm=arm, epoch=epoch,
                    scope=scope, samples=compat.pool_fingerprint(rows), weights=state)
    bench.rf.guard_config(directory / "identity.json", identity)
    size = context["runtime"]["prediction_shard_frames"]
    records, new, owned, loader = [], 0, adapter is None, None
    sampler = DrawSampler()
    try:
        for start in range(0, len(rows), size):
            part = rows.iloc[start:start+size].reset_index(drop=True)
            path = directory / "shards" / f"{start:08d}.json"
            if path.is_file():
                payload = read(path)
                bench.require(payload["identity"] == bench.rf.digest(identity), "Foreign prediction shard")
                predictions = payload["records"]
            elif max_new_shards is None or new < max_new_shards:
                if adapter is None:
                    saved = _epoch_payload(context, arm, epoch)
                    bench.require(state_hash(saved["model"]) == state, "Evaluation checkpoint changed")
                    adapter = build_adapter(context, saved["model"])
                if loader is None:
                    dataset = VerifiedFrames(rows, context["config"]["resolution"], context["ledger"])
                    loader = _loader(dataset, sampler, context["runtime"]["validation_batch"], context["runtime"], 12345)
                sampler.set(list(range(start, min(start+size, len(rows)))))
                predictions = []
                for images, _, batch in loader:
                    output = adapter.predict(images)
                    for row, (boxes, confidence) in zip(batch, output, strict=True):
                        scale = np.asarray([row["width"], row["height"]]*2)/context["config"]["resolution"]
                        predictions.append({k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes")} |
                            dict(pred_boxes=(np.asarray(boxes).reshape(-1, 4)*scale).tolist(), scores=confidence))
                _verify_records(predictions, part)
                atomic_json(dict(identity=bench.rf.digest(identity), records=predictions), path)
                new += 1
            else:
                continue
            _verify_records(predictions, part); records.extend(predictions)
    finally:
        if loader is not None:
            _close_loader(loader)
        if owned:
            del adapter
            gc.collect()
            if context["device"] == "cuda": torch.cuda.empty_cache()
    status = dict(complete=len(records) == len(rows), frames=len(records), required=len(rows), new_shards=new)
    atomic_json(status, directory / "status.json")
    if status["complete"]:
        path = directory / "metrics.csv"
        if path.is_file():
            metrics = pd.read_csv(path)
        else:
            metrics = score(records); metrics.to_csv(path, index=False)
    else:
        metrics = pd.DataFrame()
    return dict(status=status, records=records, metrics=metrics, directory=directory)


def _model_dir(context, arm):
    bench.require(arm in ARMS, "Unknown sampler arm")
    return context["run_dir"] / "models" / arm


def _epoch_payload(context, arm, epoch):
    path = _model_dir(context, arm) / "epochs" / f"epoch_{epoch:04d}.pt"
    bench.require(path.is_file(), "Complete the requested training epoch first")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(saved["run"] == bench.rf.digest(context["identity"]) and saved["arm"] == arm and saved["epoch"] == epoch,
                  "Foreign epoch checkpoint")
    bench.require(state_hash(saved["model"]) == saved["weights_sha256"], "Epoch model-state checksum differs")
    return saved


def selection(progress, epoch, macro, config):
    """Original strict-best selection and distinct min-delta patience rules."""
    if macro > progress["best_macro"]:
        progress["best_macro"], progress["best_epoch"] = macro, epoch
    if epoch <= config["stop_after_epoch"]:
        progress["selection_reference"], progress["bad_epochs"] = progress["best_macro"], 0
    elif macro >= progress["selection_reference"] + config["min_delta"]:
        progress["selection_reference"], progress["bad_epochs"] = macro, 0
    else:
        progress["bad_epochs"] += 1


def _status(context, arm, progress):
    directory = _model_dir(context, arm)
    history = pd.DataFrame(progress["history"])
    if history.empty: history = pd.DataFrame(columns=["epoch", "train_loss"])
    history.to_csv(directory / "history.csv", index=False)
    fields = ("completed_epochs", "next_draw", "pending_epoch", "finished", "stop_reason", "best_epoch", "best_macro", "bad_epochs")
    result = dict(arm=arm, phase=context["identity"]["phase"], **{k: progress[k] for k in fields})
    atomic_json(result, directory / "status.json")
    return result


def status(context):
    return pd.DataFrame([read(_model_dir(context, arm) / "status.json") if (_model_dir(context, arm) / "status.json").is_file()
                         else dict(arm=arm, completed_epochs=0, next_draw=0, finished=False, stop_reason="not_started") for arm in ARMS])


def train(context, arm, *, to_epoch=6, session_minutes=None, stop_after_updates=None, max_new_validation_shards=None):
    check_context(context)
    config, runtime = context["config"], context["runtime"]
    bench.require(session_minutes is None or session_minutes > 0, "Session duration must be positive")
    bench.require(config["effective_batch"] % 2 == 0 and config["draws_per_epoch"] % config["effective_batch"] == 0,
                  "Use complete physical/effective batches")
    bench.require(isinstance(to_epoch, int) and 0 < to_epoch <= config["max_epochs"], "Invalid session target")
    bench.require(context["identity"]["phase"] != "pilot" or to_epoch % 3 == 0,
                  "Pilot session targets must be multiples of three, ending with scheduled full validation")
    directory = _model_dir(context, arm); directory.mkdir(parents=True, exist_ok=True)
    last = directory / "last.pt"
    progress = dict(completed_epochs=0, next_draw=0, pending_epoch=None, history=[], loss_sum=0., batches=0,
        train_seconds=0., validation_seconds=0., epoch_seconds=0., finished=False, stop_reason="not_started",
        best_epoch=None, best_macro=-1., selection_reference=-1., bad_epochs=0, pending_hash=None)
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.is_file() else None
    if saved:
        bench.require(saved["run"] == bench.rf.digest(context["identity"]) and saved["arm"] == arm, "Foreign recovery checkpoint")
        progress = saved["progress"]
    if progress["finished"] or progress["completed_epochs"] >= to_epoch or (directory / "STOP").exists():
        return _status(context, arm, progress)
    adapter = build_adapter(context, saved["model"] if saved else None)
    optimizer = adapter.optimizer()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["lr_drop_epoch"], gamma=config["lr_gamma"])
    if saved:
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"]); restore_rng(saved["rng"])
        # PyTorch does not serialize its transient step-order flag. A pending
        # validation checkpoint already contains optimizer updates for this epoch.
        optimizer._opt_called = progress["next_draw"] > 0 or progress["completed_epochs"] > 0
    sampler = DrawSampler()
    loader = _loader(VerifiedFrames(context["train"], config["resolution"], context["ledger"], config["seed"], config["flip_probability"]),
        sampler, 2, runtime, config["seed"] + 9371)
    started, updates = time.perf_counter(), 0

    def commit():
        atomic_save(dict(run=bench.rf.digest(context["identity"]), arm=arm, model=cpu_state(adapter.model.state_dict()),
            optimizer=cpu_state(optimizer.state_dict()), scheduler=scheduler.state_dict(), rng=rng_state(),
            progress=deepcopy(progress)), last)
        _status(context, arm, progress)

    try:
        with native_loss_guard():
            while progress["completed_epochs"] < to_epoch and not progress["finished"]:
                epoch = progress["completed_epochs"] + 1
                if progress["pending_epoch"] is None:
                    if progress["next_draw"] == 0:
                        bench.seed_all(config["seed"] + epoch - 1)
                        torch.empty((), dtype=torch.int64).random_()  # Original loader's CPU base-seed consumption.
                    indices = draw_indices(context["train"], arm, config["draws_per_epoch"], config["seed"], epoch - 1)
                    sampler.set(indices, epoch - 1, progress["next_draw"])
                    adapter.model.train(); optimizer.zero_grad(set_to_none=True)
                    accumulation = config["effective_batch"] // 2
                    running = torch.tensor(progress["loss_sum"], dtype=torch.float64, device=adapter.device)
                    update_loss = torch.zeros((), device=adapter.device)
                    tick = time.perf_counter()
                    for micro, (images, boxes, _) in enumerate(tqdm(loader, desc=f"{arm} epoch {epoch}"), 1):
                        loss = _loss(adapter, images, boxes)
                        (loss / accumulation).backward()
                        running += loss.detach().double(); update_loss += loss.detach()
                        progress["batches"] += 1
                        if micro % accumulation:
                            continue
                        bench.require(bool(torch.isfinite(update_loss)), "Nonfinite loss; resume last committed update")
                        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_grad"], error_if_nonfinite=True)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True); update_loss.zero_()
                        progress["next_draw"] += config["effective_batch"]; updates += 1
                        number = progress["next_draw"] // config["effective_batch"]
                        stop = ((directory / "STOP").exists() or (stop_after_updates is not None and updates >= stop_after_updates)
                                or (session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes))
                        if stop or number % runtime["checkpoint_updates"] == 0 or progress["next_draw"] == len(indices):
                            bench.sync(context["device"])
                            progress["train_seconds"] += time.perf_counter() - tick
                            progress["loss_sum"] = float(running)
                            if progress["next_draw"] == len(indices):
                                progress["pending_epoch"], progress["pending_hash"] = epoch, state_hash(adapter.model.state_dict())
                            commit(); tick = time.perf_counter()
                        if number % runtime["log_every_updates"] == 0:
                            print(f"  update {number}/{len(indices)//config['effective_batch']}; mean loss {float(running)/progress['batches']:.4f}")
                        if stop:
                            progress["stop_reason"] = "session_stop"; commit()
                            return _status(context, arm, progress)
                    bench.require(progress["pending_epoch"] == epoch, "Epoch ended in a partial effective batch")
                # Training is durably committed before slow validation. Resume skips it.
                before = time.perf_counter()
                scopes = ["val"] if context["identity"]["phase"] == "confirmation" else ["monitor"] + (["val"] if epoch % 3 == 0 else [])
                evaluations = {}
                for scope in scopes:
                    result = predict(context, arm, epoch, scope, adapter, progress["pending_hash"], max_new_validation_shards)
                    if not result["status"]["complete"]:
                        progress["validation_seconds"] += time.perf_counter() - before
                        progress["stop_reason"] = "validation_partial"; commit()
                        return _status(context, arm, progress)
                    evaluations[scope] = result["metrics"]
                progress["validation_seconds"] += time.perf_counter() - before
                row = dict(epoch=epoch, train_loss=progress["loss_sum"] / progress["batches"],
                    lr=optimizer.param_groups[0]["lr"], train_seconds=progress["train_seconds"], val_seconds=progress["validation_seconds"],
                    weights_sha256=progress["pending_hash"], draws=config["draws_per_epoch"],
                    draw_sequence_sha256=bench.rf.digest(draw_indices(context["train"], arm, config["draws_per_epoch"], config["seed"], epoch - 1)))
                for scope, metrics in evaluations.items():
                    for record in metrics.to_dict("records"):
                        for key in ("AP50_95", "AP50_75", "AP75"):
                            row[f"{scope}_{record['source']}_{key}"] = record[key]
                if "val" in evaluations:
                    macro = float(evaluations["val"].set_index("source").loc["source_macro", "AP50_95"]) / 100.
                    if context["identity"]["phase"] == "confirmation":
                        selection(progress, epoch, macro, config)
                    elif macro > progress["best_macro"]:
                        progress["best_macro"], progress["best_epoch"] = macro, epoch
                progress["history"].append(row)
                epoch_payload = dict(run=bench.rf.digest(context["identity"]), arm=arm, epoch=epoch,
                    model=cpu_state(adapter.model.state_dict()), weights_sha256=progress["pending_hash"])
                epoch_path = directory / "epochs" / f"epoch_{epoch:04d}.pt"
                if not epoch_path.is_file(): atomic_save(epoch_payload, epoch_path)
                if progress["best_epoch"] == epoch:
                    atomic_save(epoch_payload, directory / "best.pt")
                scheduler.step()
                progress.update(completed_epochs=epoch, next_draw=0, pending_epoch=None, pending_hash=None,
                    loss_sum=0., batches=0, train_seconds=0., validation_seconds=0.)
                progress["finished"] = epoch == config["max_epochs"] or (
                    context["identity"]["early_stopping"] and progress["bad_epochs"] >= config["patience"])
                progress["stop_reason"] = ("early_stopping" if progress["finished"] and epoch < config["max_epochs"] else
                    "max_epochs" if progress["finished"] else "session_target_reached")
                commit()
                print(f"{arm}: committed epoch {epoch}, train {row['train_seconds']/60:.1f} min, validation {row['val_seconds']/60:.1f} min; best full-val epoch {progress['best_epoch']}")
                if session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes: break
        return _status(context, arm, progress)
    finally:
        _close_loader(loader)
        del adapter, optimizer, scheduler, loader
        gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()


def selected_epoch(context, arm, through):
    path = _model_dir(context, arm) / "history.csv"
    bench.require(path.is_file(), "Train the selected arm first")
    state = read(_model_dir(context, arm) / "status.json")
    bench.require(state["completed_epochs"] >= through or state["finished"], "Finish the requested matched budget before reporting")
    history = pd.read_csv(path)
    key = "val_source_macro_AP50_95"
    bench.require(key in history, "No committed full-validation checkpoint yet")
    eligible = history.loc[history.epoch.le(through) & history[key].notna()]
    bench.require(len(eligible) > 0, "No eligible full-validation checkpoint")
    return int(eligible.sort_values([key, "epoch"], ascending=[False, True]).iloc[0].epoch)


def selected_predictions(context, arm, through, scope="val"):
    epoch = selected_epoch(context, arm, through)
    saved = _epoch_payload(context, arm, epoch)
    return epoch, predict(context, arm, epoch, scope, state=saved["weights_sha256"])


def historical_reference(context, *, run=False):
    """Historical full-budget context, explicitly separate from a matched pilot."""
    path = context["run_dir"] / "historical_reference.csv"
    if path.is_file(): return pd.read_csv(path)
    if not run: return pd.DataFrame()
    check_context(context)
    candidates = sorted((context["suite"] / "compatible_analysis_v1").glob(
        "*/models/fasterrcnn_mobile/prediction_cache/" + EXPECTED_CONTROL + ".json"))
    candidates.append(context["control"] / "validation_predictions.json")
    for cache in candidates:
        if not cache.is_file(): continue
        payload = read(cache); identity = payload["identity"]
        if identity.get("checkpoint") != EXPECTED_CONTROL: continue
        bench.require(identity["config"] == context["config"] and identity["samples"] == compat.pool_fingerprint(context["val"])
                      and identity["code"] in compat.hash_forms(Path(bench.__file__)).values(), "Historical validation cache differs")
        records = compat.validate_predictions(payload["records"], context["rows"])
        table = score(records).assign(arm="historical_control", selected_epoch=20,
            comparison_role="historical_full_budget_context_not_matched_pilot")
        table.to_csv(path, index=False)
        atomic_json(dict(cache=str(cache), sha256=bench.rf.file_hash(cache)), context["run_dir"] / "historical_reference_provenance.json")
        return table
    raise FileNotFoundError("Matching historical validation cache missing; regenerate in the original comparison analysis")


def report(context, arms=ARMS, through=6, *, run=False):
    check_context(context)
    directory = context["run_dir"] / "reports" / f"through_{through:04d}" / bench.rf.digest(sorted(arms))[:8]
    path = directory / "comparison.csv"
    if not run:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    result = []
    for arm in arms:
        epoch, predictions = selected_predictions(context, arm, through)
        bench.require(predictions["status"]["complete"], "Complete full validation before final reporting")
        for row in predictions["metrics"].to_dict("records"):
            result.append(dict(arm=arm, phase=context["identity"]["phase"], through_epoch=through,
                selected_epoch=epoch, comparison_role="matched_pilot" if context["identity"]["phase"] == "pilot" else "confirmation", **row))
    table = pd.DataFrame(result)
    if set(arms) == set(ARMS):
        baseline = table.loc[table.arm.eq("source_frame")].set_index("source")
        for metric in ("AP50_75", "AP50_95", "AP75"):
            table["delta_vs_frame_" + metric] = [r[metric] - baseline.loc[r["source"], metric] for r in table.to_dict("records")]
    directory.mkdir(parents=True, exist_ok=True); table.to_csv(path, index=False)
    atomic_json(dict(identity=bench.rf.digest(context["identity"]), arms=list(arms), through=through,
        note="Pilot checkpoint selection uses only scheduled full validation; monitor never selects. AP units percent."), directory / "identity.json")
    return table


def generalisation_check(context, arms=ARMS, through=6, *, run=False):
    directory = context["run_dir"] / "reports" / f"through_{through:04d}" / bench.rf.digest(sorted(arms))[:8] / "generalisation"
    if not run:
        return pd.read_csv(directory / "gaps.csv") if (directory / "gaps.csv").is_file() else pd.DataFrame()
    check_context(context)
    all_gaps, all_summary = [], []
    diagnostic = context["gap_rows"]
    train_rows = diagnostic.loc[diagnostic.split.eq("train")].reset_index(drop=True)
    selected_val = set(diagnostic.loc[diagnostic.split.eq("val"), "sample_id"])
    for arm in arms:
        epoch, val = selected_predictions(context, arm, through)
        saved = _epoch_payload(context, arm, epoch)
        child = {**context, "train_gap": train_rows}
        training = predict(child, arm, epoch, "train_gap", state=saved["weights_sha256"])
        records = training["records"] + [r.copy() for r in val["records"] if r["sample_id"] in selected_val]
        lookup = diagnostic.set_index("sample_id").to_dict("index")
        bench.require(len(records) == len(diagnostic), "Incomplete gap diagnostic")
        for record in records: record.update({k: lookup[record["sample_id"]][k] for k in ("split", "recording_group")})
        result = gap.summarise(records, threshold=.5, repeats=2000, seed=context["config"]["seed"])
        directory.mkdir(parents=True, exist_ok=True)
        result["per_recording"].to_csv(directory / (arm + "_per_recording.csv"), index=False)
        all_gaps.append(result["gaps"].assign(arm=arm, selected_epoch=epoch))
        all_summary.append(result["summary"].assign(arm=arm, selected_epoch=epoch))
    pd.concat(all_summary, ignore_index=True).to_csv(directory / "summary.csv", index=False)
    result = pd.concat(all_gaps, ignore_index=True); result.to_csv(directory / "gaps.csv", index=False)
    return result


def plot_history(context):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for arm in ARMS:
        path = _model_dir(context, arm) / "history.csv"
        if not path.is_file(): continue
        history = pd.read_csv(path)
        if history.empty: continue
        axes[0].plot(history.epoch, history.train_loss, "o-", label=arm)
        for scope, style in (("monitor", "--"), ("val", "-")):
            name = f"{scope}_source_macro_AP50_95"
            if name in history:
                part = history.loc[history[name].notna()]
                axes[1].plot(part.epoch, part[name], "o" + style, label=arm + " / " + scope)
    axes[0].set(ylabel="Native training loss", title="Training loss (no quality observer)")
    axes[1].set(ylabel="Equal-source mAP50:95 (%)", title="Monitor and full validation are separate")
    for axis in axes:
        axis.set_xlabel("Completed epoch"); axis.grid(alpha=.2)
        if axis.lines: axis.legend(fontsize=8)
    (context["run_dir"] / "figures").mkdir(exist_ok=True)
    fig.savefig(context["run_dir"] / "figures/training_history.png", dpi=180)
    return fig


def smoke_test(context):
    check_context(context)
    before = rng_state()
    rows = pd.concat([context["train"].loc[context["train"].num_chimps.gt(0)].iloc[:1],
                      context["train"].loc[context["train"].num_chimps.eq(0)].iloc[:1]]).reset_index(drop=True)
    adapter = build_adapter(context)
    try:
        dataset = VerifiedFrames(rows, context["config"]["resolution"], context["ledger"])
        images, boxes, _ = bench.collate([dataset[i] for i in range(len(dataset))])
        adapter.model.train()
        with native_loss_guard():
            loss = _loss(adapter, images, boxes); loss.backward()
        bench.require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in adapter.model.parameters() if p.grad is not None),
                      "Smoke forward/backward has nonfinite values")
        adapter.model.zero_grad(set_to_none=True)
        predictions = adapter.predict(images)
        repeated = images.repeat(4, 1, 1, 1)
        batch4 = adapter.predict(repeated[:4]) + adapter.predict(repeated[4:])
        batch8 = adapter.predict(repeated)
        batch_parity = all(len(a[1]) == len(b[1]) and np.allclose(a[0], b[0], atol=.002, rtol=1e-5)
                           and np.allclose(a[1], b[1], atol=1e-5, rtol=1e-5) for a, b in zip(batch4, batch8, strict=True))
        result = dict(frames=len(rows), native_loss=float(loss), finite_gradients=True,
            prediction_counts=[len(scores) for _, scores in predictions], parameters=sum(p.numel() for p in adapter.model.parameters()),
            validation_batch4_vs8_parity=batch_parity,
            source_frame_draws_match_original=draw_indices(context["train"], "source_frame", 512, 42, 0) == bench.draw_indices(context["train"], 512, 42, 0),
            note="Disposable model only; no experiment training checkpoints written")
        bench.require(result["source_frame_draws_match_original"], "Baseline sampler differs from the original")
        atomic_json(result, context["run_dir"] / "smoke_test.json")
        return result
    finally:
        del adapter
        restore_rng(before); gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()


def benchmark(context, profiles=None, warmup=2, timed_updates=8, validation_frames=64):
    """Disposable runtime trials; never change model recipe or select a profile silently."""
    profiles = profiles or [dict(workers=0, validation_batch=4), dict(workers=0, validation_batch=8), dict(workers=2, validation_batch=8)]
    output, original_rng = [], rng_state()
    config = context["config"]
    for profile in profiles:
        runtime = {**context["runtime"], **profile}
        adapter = loader = val_loader = optimizer = None
        try:
            bench.seed_all(config["seed"])
            adapter = build_adapter(context); optimizer = adapter.optimizer()
            sampler = DrawSampler()
            indices = draw_indices(context["train"], "source_frame", (warmup+timed_updates)*config["effective_batch"], 42, 0)
            sampler.set(indices)
            loader = _loader(VerifiedFrames(context["train"], 512, context["ledger"], flip=.5), sampler, 2, runtime, 123)
            iterator = iter(loader); accumulation = config["effective_batch"] // 2
            adapter.model.train()
            with native_loss_guard():
                for step in range(warmup+timed_updates):
                    if step == warmup: bench.sync(context["device"]); started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    for _ in range(accumulation):
                        images, boxes, _ = next(iterator); loss = _loss(adapter, images, boxes)
                        (loss/accumulation).backward()
                    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                bench.sync(context["device"]); training_seconds = time.perf_counter()-started
            rows = context["monitor"].iloc[:validation_frames]
            val_sampler = DrawSampler(); val_sampler.set(list(range(len(rows))))
            val_loader = _loader(VerifiedFrames(rows, 512, context["ledger"]), val_sampler, runtime["validation_batch"], runtime, 124)
            bench.sync(context["device"]); started = time.perf_counter()
            for images, _, _ in val_loader: adapter.predict(images)
            bench.sync(context["device"]); validation_seconds = time.perf_counter()-started
            output.append(dict(**profile, status="complete", timed_updates=timed_updates,
                train_seconds_per_update=training_seconds/timed_updates,
                estimated_train_epoch_min=training_seconds/timed_updates*(config["draws_per_epoch"]//config["effective_batch"])/60,
                validation_images_per_second=len(rows)/validation_seconds,
                note="Short local estimate; validation includes loader startup; no automatic profile change"))
        except Exception as error:
            output.append(dict(**profile, status="error", error=str(error)))
        finally:
            if loader is not None: _close_loader(loader)
            if val_loader is not None: _close_loader(val_loader)
            adapter = loader = val_loader = optimizer = None
            gc.collect()
            if context["device"] == "cuda": torch.cuda.empty_cache()
    restore_rng(original_rng)
    table = pd.DataFrame(output); table.to_csv(context["run_dir"] / "runtime_benchmark.csv", index=False)
    return table


def viewer(context, arms=ARMS, through=6, video_id=None):
    from .viewer import dataset_from_manifest, prediction_source_from_records, compare_video
    rows = context["val"]
    dataset = dataset_from_manifest(rows, videos=dict(zip(rows.video_id, rows.video_path)), class_names={0: "chimpanzee"})
    sources = {}
    for arm in arms:
        epoch, predictions = selected_predictions(context, arm, through)
        name = f"{arm} epoch {epoch}"
        sources[name] = prediction_source_from_records(predictions["records"], name=name, class_names={0: "chimpanzee"})
    return compare_video(dataset=dataset, sources=sources, video_id=video_id, left="ground_truth", right=next(iter(sources)),
                         confidence=.5, output_dir=context["run_dir"] / "viewer_exports")
