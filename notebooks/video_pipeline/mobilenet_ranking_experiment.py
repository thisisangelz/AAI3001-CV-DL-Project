"""Full-policy MobileNet experiment with a bounded promotion-only ranking loss.

The original native objectives, frame sampler and detector architecture remain.
Only training uses the additional term. Existing experiment helpers stay read-only.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.ops import boxes as box_ops
from tqdm.auto import tqdm

from . import mobilenet_sampling_experiment as lean
from . import detector_benchmark as bench, detector_compat as compat
from .pilot import atomic_json, atomic_save, cpu_state, rng_state, restore_rng

EXPECTED_CONTROL = lean.EXPECTED_CONTROL
EXPECTED_INITIAL = "360172b6a884344624a7aae6f60c0c715cdd7af19962c759944b335d0d606790"
LOSS_DEFAULTS = dict(lambda_max=.02, margin=.2, min_quality=.50, good_quality=.75,
                     min_quality_gap=.10, warmup_epochs=2, ramp_epochs=2)
RUNTIME = deepcopy(lean.RUNTIME)
PARTS = ("native_classifier", "native_box_reg", "native_objectness", "native_rpn_box_reg",
         "rank_raw", "rank_weighted", "eligible_pairs", "violating_pairs", "images_with_pairs")


def read(path):
    return lean.read(path)


def validate_loss(settings):
    bench.require(set(settings) == set(LOSS_DEFAULTS), "Unknown/missing ranking option")
    bench.require(0 <= settings["lambda_max"] <= 1 and 0 < settings["margin"] <= 2, "Invalid ranking weight/margin")
    bench.require(0 < settings["min_quality"] < settings["good_quality"] <= 1
                  and 0 < settings["min_quality_gap"] < 1, "Invalid quality gates")
    for key in ("warmup_epochs", "ramp_epochs"):
        bench.require(type(settings[key]) is int and settings[key] >= 0, "Invalid warmup/ramp")


def loss_weight(settings, epoch):
    """Epochs are completed-training labels starting at 1; original LR is untouched."""
    if epoch <= settings["warmup_epochs"]:
        return 0.
    ramp = max(1, settings["ramp_epochs"])
    return settings["lambda_max"] * min(1., (epoch-settings["warmup_epochs"])/ramp)


def promotion_loss(margins, qualities, assigned, refined_boxes, gt_count, nms_threshold, settings):
    """One pair per GT, no differentiation through quality/pair selection/loser.

    Inputs are RPN-origin, native foreground samples whose refined best GT agrees
    with their original assigned GT. Selection requires only a GT x proposal
    overlap matrix, rather than all proposal-pair combinations.
    """
    zero = margins.sum()*0
    if not len(margins) or not gt_count:
        return zero, margins.new_zeros(3)
    quality = qualities.detach()
    with torch.no_grad():
        valid = torch.isfinite(quality) & (quality >= settings["min_quality"])
        q = torch.where(valid, quality, quality.new_full(quality.shape, -float("inf")))
        best_quality = q.new_full((gt_count,), -float("inf"))
        best_quality.scatter_reduce_(0, assigned, q, reduce="amax", include_self=True)
        indices = torch.arange(len(q), device=q.device)
        # Deterministic first index if several proposals have identical quality.
        possible = valid & (q == best_quality[assigned])
        best = assigned.new_full((gt_count,), len(q))
        best.scatter_reduce_(0, assigned, torch.where(possible, indices, len(q)), reduce="amin", include_self=True)
        safe = best.clamp(max=len(q)-1)
        overlap = box_ops.box_iou(refined_boxes.detach()[safe], refined_boxes.detach())
        pair = (torch.arange(gt_count, device=q.device)[:, None] == assigned[None]) & valid[None]
        pair &= (best_quality[:, None] >= settings["good_quality"])
        pair &= (best_quality[:, None]-q[None] >= settings["min_quality_gap"])
        pair &= (overlap > nms_threshold) & (best[:, None] < len(q))
        has_pair = pair.any(1)
        loose = margins.detach()[None].expand(gt_count, -1).masked_fill(~pair, -float("inf")).argmax(1)
    difference = settings["margin"] + margins[loose].detach() - margins[safe]
    penalties = torch.where(has_pair, F.relu(difference), torch.zeros_like(difference))
    value = penalties.sum()/has_pair.sum().clamp(min=1)
    counts = torch.stack([has_pair.sum(), (has_pair & (difference.detach() > 0)).sum(), has_pair.any()]).to(margins.dtype)
    return value, counts


class RankingRoIHeads(RoIHeads):
    """Original RoI sampling/CE/regression plus the training-only ranking term."""
    @classmethod
    def from_native(cls, native, settings):
        bench.require(not native.has_mask() and not native.has_keypoint(), "Box detector only")
        obj = cls(native.box_roi_pool, native.box_head, native.box_predictor,
            native.proposal_matcher.high_threshold, native.proposal_matcher.low_threshold,
            native.fg_bg_sampler.batch_size_per_image, native.fg_bg_sampler.positive_fraction,
            native.box_coder.weights, native.score_thresh, native.nms_thresh, native.detections_per_img)
        obj.ranking = deepcopy(settings)
        obj.rank_weight, obj.last_rank_stats = 0., None
        obj.train(native.training)
        return obj

    def subsample(self, labels):
        selected = super().subsample(labels)
        # Keep exact native indices, not coordinate-based guesses about GT origin.
        self._rpn_origin = [indices < count for indices, count in zip(selected, self._rpn_counts, strict=True)]
        return selected

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            return super().forward(features, proposals, image_shapes, targets)
        bench.require(targets is not None, "Training targets required")
        self._rpn_counts = [len(p) for p in proposals]
        proposals, matched, labels, regression_targets = self.select_training_samples(proposals, targets)
        pooled = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        logits, regression = self.box_predictor(pooled)
        if len(logits):
            native_ce, box_loss = fastrcnn_loss(logits, regression, labels, regression_targets)
        else:
            # Same documented empty-RoI correction as the historical control.
            native_ce, box_loss = logits.sum(), regression.sum()
        rank = logits.sum()*0
        counts = logits.new_zeros(3)
        if self.rank_weight > 0:
            offset, image_losses = 0, []
            reshaped = regression.reshape(-1, 2, 4)
            for prop, lab, match, origin, target, shape in zip(
                    proposals, labels, matched, self._rpn_origin, targets, image_shapes, strict=True):
                n = len(prop)
                positive = torch.where((lab > 0) & origin)[0]
                scores = logits[offset:offset+n, 1]-logits[offset:offset+n, 0]
                if len(positive):
                    with torch.no_grad():
                        boxes = self.box_coder.decode_single(reshaped[offset+positive, 1].detach(), prop[positive])
                        boxes = box_ops.clip_boxes_to_image(boxes, shape)
                        ious = box_ops.box_iou(boxes, target["boxes"])
                        assignment = match[positive]
                        quality = ious[torch.arange(len(positive), device=ious.device), assignment]
                        agree = ious.argmax(1).eq(assignment)
                        quality = torch.where(agree, quality, quality.new_full(quality.shape, -1))
                    term, numbers = promotion_loss(scores[positive], quality, assignment, boxes,
                        len(target["boxes"]), self.nms_thresh, self.ranking)
                else:
                    term, numbers = scores.sum()*0, logits.new_zeros(3)
                image_losses.append(term); counts += numbers.detach()
                offset += n
            if image_losses:
                rank = torch.stack(image_losses).mean()  # Include pair-free images as zero.
        self.last_rank_loss = rank  # Used only by explicit disposable gradient probes.
        self.last_rank_stats = torch.cat([rank.detach().reshape(1), counts.detach()])
        return [], dict(loss_classifier=native_ce, loss_box_reg=box_loss, loss_ranking=self.rank_weight*rank)


def install_objective(adapter, settings):
    before = tuple(adapter.model.state_dict())
    count = sum(p.numel() for p in adapter.model.parameters())
    adapter.model.roi_heads = RankingRoIHeads.from_native(adapter.model.roi_heads, settings)
    bench.require(tuple(adapter.model.state_dict()) == before and sum(p.numel() for p in adapter.model.parameters()) == count,
                  "Ranking adaptation changed model parameters/state")
    return adapter


def dependencies():
    names = ("mobilenet_ranking_experiment", "mobilenet_sampling_experiment", "detector_benchmark", "detector_compat",
             "comparison", "detection", "pilot", "rfdetr_baseline", "rfdetr_merged_data", "mobilenet_generalisation_gap")
    return {n: bench.rf.file_hash(Path(__file__).with_name(n+".py")) for n in names}


def prepare(project, suite, control, output, *, ranking=None, runtime=None, device="cuda"):
    project, suite, control, output = map(lambda p: Path(p).resolve(), (project, suite, control, output))
    bench.require(output.is_relative_to(project/"notebooks/work") and not output.is_relative_to(suite), "Use isolated output directory")
    bench.require(device == "cpu" or (device == "cuda" and torch.cuda.is_available()), "Requested device unavailable")
    settings = {**LOSS_DEFAULTS, **(ranking or {})}; validate_loss(settings)
    execution = {**RUNTIME, **(runtime or {})}
    bench.require(set(execution) == set(RUNTIME) and type(execution["workers"]) is int and execution["workers"] >= 0,
                  "Invalid runtime options")
    for key in ("validation_batch", "checkpoint_updates", "prediction_shard_frames", "log_every_updates"):
        bench.require(type(execution[key]) is int and execution[key] > 0, "Invalid runtime: "+key)
    bench.require(execution["prediction_shard_frames"] % execution["validation_batch"] == 0, "Shard size must divide into validation batches")
    native = read(control/"run_config.json"); config = deepcopy(native["config"])
    bench.require(config["precision"] == "fp32" and config["resolution"] == 512 and native["model"]["batch"] == 2,
                  "Preserve original FP32/512/physical batch 2")
    reference = project/native["dataset"]["reference"]
    build, rows, _, _ = bench.data.load_frozen_dataset(project, reference)
    pin = read(suite/"dataset_pin.json")
    audit = compat.audit_model(control, "fasterrcnn_mobile", rows, pin, config)
    bench.require(audit["best_sha256"] == EXPECTED_CONTROL, "Expected the completed epoch-20 historical control")
    bench.require(set(rows.source_id) == {"chimpact", "panaf500_chimp"} and set(rows.split) == {"train", "val"},
                  "Only original development data is admitted")
    pretrained = bench.weight_paths(project, suite)["fasterrcnn_mobile"]
    bench.require(bench.rf.file_hash(pretrained) == native["weight_sha256"], "Original pretrained weights differ")
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    val = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    ledger_path = reference/"data/image_index.json"; ledger = read(ledger_path)
    bench.require(set(rows.sample_id) <= set(ledger), "Missing cached image ledger entries")
    identity = dict(schema=1, protocol="native_losses_plus_promotion_only_same_gt_ranking_v1", phase="full",
        config=config, model=native["model"], ranking=settings, runtime=execution, code=dependencies(),
        control_sha256=audit["best_sha256"], control_config_sha256=bench.rf.file_hash(control/"run_config.json"),
        pretrained_sha256=native["weight_sha256"], dataset_pin=pin, pool_sha256=compat.pool_fingerprint(rows),
        train_sha256=compat.pool_fingerprint(train), val_sha256=compat.pool_fingerprint(val),
        image_ledger_sha256=bench.rf.file_hash(ledger_path), environment=bench.runtime(), device=device,
        sampler="original equal-source uniform frame draws, with replacement, seed+epoch",
        full_validation_every=1, early_stopping=True, selection="strict best full-val equal-source AP50:95",
        primary_metric="AP50:95", quality="detached refined IoU with originally assigned GT; refined best GT must agree",
        pair_policy="RPN-origin foreground only; maximum one pair per GT; competing boxes; promotion-only loser detached",
        initialisation="original COCO factory and seed42 head at chimp epoch 0; not trained epoch20")
    run = output/"runs"/bench.rf.digest(identity)[:16]
    bench.rf.guard_config(run/"identity.json", identity)
    context = dict(project=project, suite=suite, control=control, output=output, run_dir=run, identity=identity,
        reference=reference, pretrained=pretrained, config=config, ranking=settings, runtime=execution,
        device=device, rows=rows, train=train, val=val, ledger=ledger, audit=audit, pin=pin)
    for name in ("rows", "train", "val"):
        bench.data.save_manifest(context[name], run/"inputs"/(name+".csv"))
    atomic_json(audit, run/"historical_control_audit.json")
    atomic_json(dict(directory=str(run), identity_sha256=bench.rf.digest(identity)), output/"LATEST.json")
    initial = run/"initialisation/epoch_0000.pt"
    if not initial.exists():
        rng = rng_state()
        try:
            bench.seed_all(config["seed"])
            adapter = bench.Adapter("fasterrcnn_mobile", config, pretrained, device="cpu")
            state = cpu_state(adapter.model.state_dict()); digest = lean.state_hash(state)
            bench.require(digest == EXPECTED_INITIAL, "Reconstructed epoch-0 state differs from the original factory/seed")
            atomic_save(dict(run=bench.rf.digest(identity), model=state, state_sha256=digest, epoch=0), initial)
            del adapter, state
        finally:
            restore_rng(rng)
    saved = torch.load(initial, map_location="cpu", weights_only=True)
    bench.require(saved["run"] == bench.rf.digest(identity) and lean.state_hash(saved["model"]) == EXPECTED_INITIAL,
                  "Initialisation snapshot differs")
    atomic_json(dict(epoch=0, state_sha256=EXPECTED_INITIAL, pretrained_sha256=native["weight_sha256"],
        trained_control_used_for_initialisation=False, note=identity["initialisation"]), initial.with_suffix(".json"))
    return context


def check_context(context):
    identity = context["identity"]
    bench.require(read(context["run_dir"]/"identity.json") == identity, "Run identity differs")
    bench.require(context["config"] == identity["config"] and context["ranking"] == identity["ranking"]
        and context["runtime"] == identity["runtime"] and context["device"] == identity["device"], "Settings changed; reprepare")
    bench.require(dependencies() == identity["code"], "Code changed; reload and prepare a separate run")
    bench.require(bench.rf.file_hash(context["control"]/"best.pt") == identity["control_sha256"], "Historical control changed")
    for name in ("rows", "train", "val"):
        expected = "pool_sha256" if name == "rows" else name+"_sha256"
        bench.require(compat.pool_fingerprint(context[name]) == identity[expected], "Frozen pool changed: "+name)


def build_adapter(context, state=None, *, objective=True):
    with torch.random.fork_rng(devices=[0] if context["device"] == "cuda" else []):
        adapter = bench.Adapter("fasterrcnn_mobile", context["config"], pretrained=False, device=context["device"])
    if state is None:
        saved = torch.load(context["run_dir"]/"initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
        bench.require(saved["run"] == bench.rf.digest(context["identity"]), "Foreign initialisation")
        state = saved["model"]
    adapter.model.load_state_dict(state, strict=True)
    if objective:
        install_objective(adapter, context["ranking"])
    return adapter


def _loss(adapter, images, boxes):
    images = images.to(adapter.device, non_blocking=True)
    targets = [dict(boxes=b.to(adapter.device, non_blocking=True),
                   labels=torch.ones(len(b), device=adapter.device, dtype=torch.long)) for b in boxes]
    losses = adapter.model(list(images), targets)
    stats = adapter.model.roi_heads.last_rank_stats
    values = torch.stack([losses["loss_classifier"].detach(), losses["loss_box_reg"].detach(),
        losses["loss_objectness"].detach(), losses["loss_rpn_box_reg"].detach(), stats[0],
        losses["loss_ranking"].detach(), stats[1], stats[2], stats[3]])
    return sum(losses.values()), values


def _directory(context):
    return context["run_dir"]/"models/ranking"


def status(context):
    path = _directory(context)/"status.json"
    return read(path) if path.exists() else dict(completed_epochs=0, next_draw=0, finished=False, stop_reason="not_started")


def _status(context, progress):
    directory = _directory(context); directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(progress["history"]).to_csv(directory/"history.csv", index=False)
    fields = ("completed_epochs", "next_draw", "pending_epoch", "finished", "stop_reason", "best_epoch", "best_macro", "bad_epochs")
    result = dict(method="ranking", **{k: progress[k] for k in fields})
    atomic_json(result, directory/"status.json")
    return result


def _epoch_payload(context, epoch):
    path = _directory(context)/"epochs"/f"epoch_{epoch:04d}.pt"
    bench.require(path.exists(), "Complete requested epoch first")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(saved["run"] == bench.rf.digest(context["identity"]) and saved["epoch"] == epoch
        and lean.state_hash(saved["model"]) == saved["weights_sha256"], "Epoch checkpoint identity/checksum differs")
    return saved


def predict(context, epoch, scope="val", *, adapter=None, state=None, max_new_shards=None, method="ranking"):
    """Reuse the proven cached/resumable predictor; supply a model for new shards."""
    directory = context["run_dir"]/"predictions"/method/f"epoch_{epoch:04d}"/scope
    count, size = len(context[scope]), context["runtime"]["prediction_shard_frames"]
    cached = all((directory/"shards"/f"{start:08d}.json").exists() for start in range(0, count, size))
    owned = adapter is None and not cached and max_new_shards != 0
    try:
        if owned:
            saved = _epoch_payload(context, epoch) if method == "ranking" else torch.load(
                context["control"]/"best.pt", map_location="cpu", weights_only=False)
            digest = lean.state_hash(saved["model"])
            bench.require(digest == state, "Evaluation model-state hash differs")
            adapter = build_adapter(context, saved["model"], objective=method == "ranking")
            del saved
        return lean.predict(context, method, epoch, scope, adapter=adapter, state=state, max_new_shards=max_new_shards)
    finally:
        if owned:
            del adapter; gc.collect()
            if context["device"] == "cuda": torch.cuda.empty_cache()


def train(context, *, to_epoch=30, session_minutes=None, stop_after_updates=None, max_new_validation_shards=None):
    check_context(context)
    config, runtime = context["config"], context["runtime"]
    bench.require(type(to_epoch) is int and 0 < to_epoch <= config["max_epochs"], "Invalid epoch target")
    bench.require(session_minutes is None or session_minutes > 0, "Session duration must be positive")
    if not context["identity"].get("verification_only"):
        path = context["run_dir"]/"preflight.json"
        bench.require(path.exists() and read(path)["run"] == bench.rf.digest(context["identity"])
                      and read(path)["passed"], "Run section 5 preflight before training")
    directory = _directory(context); directory.mkdir(parents=True, exist_ok=True)
    last = directory/"last.pt"
    progress = dict(completed_epochs=0, next_draw=0, pending_epoch=None, pending_hash=None, history=[],
        sums=[0.]*len(PARTS), batches=0, train_seconds=0., validation_seconds=0.,
        finished=False, stop_reason="not_started", best_epoch=None, best_macro=-1., selection_reference=-1., bad_epochs=0)
    saved = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    if saved:
        bench.require(saved["run"] == bench.rf.digest(context["identity"]), "Foreign recovery checkpoint")
        progress = saved["progress"]
    if progress["finished"] or progress["completed_epochs"] >= to_epoch or (directory/"STOP").exists():
        return _status(context, progress)
    adapter = build_adapter(context, saved["model"] if saved else None)
    optimizer = adapter.optimizer()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["lr_drop_epoch"], gamma=config["lr_gamma"])
    if saved:
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"]); restore_rng(saved["rng"])
        optimizer._opt_called = progress["next_draw"] > 0 or progress["completed_epochs"] > 0
    sampler = lean.DrawSampler()
    loader = lean._loader(lean.VerifiedFrames(context["train"], config["resolution"], context["ledger"],
        config["seed"], config["flip_probability"]), sampler, 2, runtime, config["seed"]+9371)
    started, updates = time.perf_counter(), 0

    def commit():
        atomic_save(dict(run=bench.rf.digest(context["identity"]), model=cpu_state(adapter.model.state_dict()),
            optimizer=cpu_state(optimizer.state_dict()), scheduler=scheduler.state_dict(), rng=rng_state(),
            progress=deepcopy(progress)), last)
        _status(context, progress)

    try:
        while progress["completed_epochs"] < to_epoch and not progress["finished"]:
            epoch = progress["completed_epochs"]+1
            adapter.model.roi_heads.rank_weight = loss_weight(context["ranking"], epoch)
            if progress["pending_epoch"] is None:
                if progress["next_draw"] == 0:
                    bench.seed_all(config["seed"]+epoch-1)
                    torch.empty((), dtype=torch.int64).random_()  # Match original loader base-seed consumption.
                indices = bench.draw_indices(context["train"], config["draws_per_epoch"], config["seed"], epoch-1)
                sampler.set(indices, epoch-1, progress["next_draw"])
                adapter.model.train(); optimizer.zero_grad(set_to_none=True)
                accumulation = config["effective_batch"]//2
                sums = torch.tensor(progress["sums"], dtype=torch.float64, device=adapter.device)
                update_loss = torch.zeros((), device=adapter.device); tick = time.perf_counter()
                for micro, (images, boxes, _) in enumerate(tqdm(loader, desc=f"ranking epoch {epoch}"), 1):
                    loss, parts = _loss(adapter, images, boxes)
                    (loss/accumulation).backward(); sums += parts.double(); update_loss += loss.detach()
                    progress["batches"] += 1
                    if micro % accumulation: continue
                    bench.require(bool(torch.isfinite(update_loss)), "Nonfinite loss; resume last committed update")
                    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_grad"], error_if_nonfinite=True)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); update_loss.zero_()
                    progress["next_draw"] += config["effective_batch"]; updates += 1
                    number = progress["next_draw"]//config["effective_batch"]
                    stop = ((directory/"STOP").exists() or (stop_after_updates is not None and updates >= stop_after_updates)
                        or (session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes))
                    if stop or number % runtime["checkpoint_updates"] == 0 or progress["next_draw"] == len(indices):
                        bench.sync(context["device"]); progress["train_seconds"] += time.perf_counter()-tick
                        progress["sums"] = sums.tolist()
                        if progress["next_draw"] == len(indices):
                            progress["pending_epoch"], progress["pending_hash"] = epoch, lean.state_hash(adapter.model.state_dict())
                        commit(); tick = time.perf_counter()
                    if number % runtime["log_every_updates"] == 0:
                        means = sums[:6]/progress["batches"]
                        print(f"  update {number}/{len(indices)//config['effective_batch']}; "
                              f"native {float(means[:4].sum()):.4f}, weighted ranking {float(means[5]):.5f}")
                    if stop:
                        progress["stop_reason"] = "session_stop"; commit(); return _status(context, progress)
                bench.require(progress["pending_epoch"] == epoch, "Epoch ended with partial effective batch")
            before = time.perf_counter()
            evaluation = predict(context, epoch, adapter=adapter, state=progress["pending_hash"],
                                 max_new_shards=max_new_validation_shards)
            progress["validation_seconds"] += time.perf_counter()-before
            if not evaluation["status"]["complete"]:
                progress["stop_reason"] = "validation_partial"; commit(); return _status(context, progress)
            count = max(progress["batches"], 1); values = dict(zip(PARTS, progress["sums"]))
            row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], rank_weight=loss_weight(context["ranking"], epoch),
                train_seconds=progress["train_seconds"], val_seconds=progress["validation_seconds"],
                weights_sha256=progress["pending_hash"], draws=config["draws_per_epoch"],
                draw_sequence_sha256=bench.rf.digest(bench.draw_indices(context["train"], config["draws_per_epoch"], config["seed"], epoch-1)),
                **{k: v/count if k in PARTS[:6] else int(v) for k, v in values.items()})
            row["train_native_loss"] = sum(row[k] for k in PARTS[:4])
            row["train_total_loss"] = row["train_native_loss"]+row["rank_weighted"]
            for record in evaluation["metrics"].to_dict("records"):
                for metric in ("AP50_95", "AP50", "AP75", "AR100"):
                    row[f"val_{record['source']}_{metric}"] = record[metric]
            macro = row["val_source_macro_AP50_95"]/100.
            lean.selection(progress, epoch, macro, config)
            progress["history"].append(row)
            payload = dict(run=bench.rf.digest(context["identity"]), epoch=epoch,
                           model=cpu_state(adapter.model.state_dict()), weights_sha256=progress["pending_hash"])
            path = directory/"epochs"/f"epoch_{epoch:04d}.pt"
            if not path.exists(): atomic_save(payload, path)
            if progress["best_epoch"] == epoch: atomic_save(payload, directory/"best.pt")
            scheduler.step()
            progress.update(completed_epochs=epoch, next_draw=0, pending_epoch=None, pending_hash=None,
                sums=[0.]*len(PARTS), batches=0, train_seconds=0., validation_seconds=0.)
            progress["finished"] = epoch == config["max_epochs"] or progress["bad_epochs"] >= config["patience"]
            progress["stop_reason"] = ("early_stopping" if progress["finished"] and epoch < config["max_epochs"] else
                "max_epochs" if progress["finished"] else "session_target_reached")
            commit()
            print(f"Committed epoch {epoch}; full-val AP50:95 {100*macro:.3f}%; best epoch {progress['best_epoch']}")
            if session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes: break
        return _status(context, progress)
    finally:
        lean._close_loader(loader)
        del adapter, optimizer, scheduler, loader; gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()


def selected_epoch(context, *, require_finished=True):
    state = status(context)
    bench.require(state.get("best_epoch") is not None, "No committed full-validation checkpoint yet")
    bench.require(not require_finished or state["finished"],
                  "Training has not finished its original stopping policy; inspect learning curves or resume first")
    return int(state["best_epoch"])


def selected_predictions(context):
    epoch = selected_epoch(context)
    saved = _epoch_payload(context, epoch); state = saved["weights_sha256"]; del saved
    return epoch, predict(context, epoch, state=state)


def historical_predictions(context):
    """Reuse the original selected epoch-20 cache, never its weights for training."""
    check_context(context)
    provenance_path = context["run_dir"]/"historical_reference_provenance.json"
    if provenance_path.exists():
        provenance = read(provenance_path); candidates = [Path(provenance["cache"])]
        bench.require(bench.rf.file_hash(candidates[0]) == provenance["sha256"], "Historical prediction cache changed")
    else:
        candidates = sorted((context["suite"]/"compatible_analysis_v1").glob(
            "*/models/fasterrcnn_mobile/prediction_cache/"+EXPECTED_CONTROL+".json"))
        candidates.append(context["control"]/"validation_predictions.json")
    for cache in candidates:
        if not cache.exists(): continue
        payload = read(cache); identity = payload["identity"]
        if identity.get("checkpoint") != EXPECTED_CONTROL: continue
        bench.require(identity["config"] == context["config"]
            and identity["samples"] == compat.pool_fingerprint(context["val"])
            and identity["code"] in compat.hash_forms(Path(bench.__file__)).values(),
            "Historical native validation cache has incompatible config/data/code")
        records = compat.validate_predictions(payload["records"], context["rows"])
        atomic_json(dict(cache=str(cache),sha256=bench.rf.file_hash(cache)),provenance_path)
        return records
    raise FileNotFoundError("Matching original epoch-20 validation cache missing; regenerate in detector_model_comparison analysis")


def report(context, *, run=False):
    check_context(context)
    path = context["run_dir"]/"reports/full_validation/comparison.csv"
    if not run:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    epoch, predictions = selected_predictions(context)
    bench.require(predictions["status"]["complete"], "Complete selected checkpoint validation")
    baseline = lean.score(historical_predictions(context)).assign(method="historical_control", selected_epoch=20)
    candidate = predictions["metrics"].assign(method="ranking", selected_epoch=epoch)
    table = pd.concat([baseline, candidate], ignore_index=True)
    reference = baseline.set_index("source")
    for metric in ("AP50_95", "AP50", "AP75"):
        table["delta_vs_control_"+metric] = [r[metric]-reference.loc[r["source"], metric] for r in table.to_dict("records")]
    table["comparison_role"] = "full_policy_single_seed_historical_control_runtime_may_differ"
    table["primary_metric"] = "AP50:95"
    path.parent.mkdir(parents=True, exist_ok=True); table.to_csv(path, index=False)
    atomic_json(dict(run=bench.rf.digest(context["identity"]), candidate_epoch=epoch, control_epoch=20,
        note="Same original initialisation/recipe and full-val selection; no extra control training; not a fresh paired rerun"),
        path.with_suffix(".json"))
    return table


def generalisation_check(context, *, run=False):
    path = context["run_dir"]/"reports/generalisation/gaps.csv"
    if not run:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    from . import mobilenet_generalisation_gap as gap
    check_context(context)
    epoch, val = selected_predictions(context)
    diagnostic = gap.recording_sample(context["rows"], 512, context["config"]["seed"])
    train_rows = diagnostic.loc[diagnostic.split.eq("train")].reset_index(drop=True)
    val_ids = set(diagnostic.loc[diagnostic.split.eq("val"), "sample_id"])
    lookup = diagnostic.set_index("sample_id").to_dict("index")
    historical = historical_predictions(context)
    results, summaries = [], []
    for method, chosen_epoch, validation in [("ranking", epoch, val["records"]), ("historical_control", 20, historical)]:
        payload = _epoch_payload(context, epoch) if method == "ranking" else torch.load(
            context["control"]/"best.pt", map_location="cpu", weights_only=False)
        state = lean.state_hash(payload["model"]); del payload
        child = {**context, "train_gap": train_rows}
        training = predict(child, chosen_epoch, "train_gap", state=state, method=method)
        records = [r.copy() for r in training["records"]]+[r.copy() for r in validation if r["sample_id"] in val_ids]
        bench.require(len(records) == len(diagnostic), "Incomplete recording-balanced sample")
        for record in records:
            record.update({k: lookup[record["sample_id"]][k] for k in ("split", "recording_group")})
        result = gap.summarise(records, threshold=.5, repeats=2000, seed=context["config"]["seed"])
        path.parent.mkdir(parents=True, exist_ok=True)
        result["per_recording"].to_csv(path.parent/(method+"_per_recording.csv"), index=False)
        results.append(result["gaps"].assign(method=method, selected_epoch=chosen_epoch))
        summaries.append(result["summary"].assign(method=method, selected_epoch=chosen_epoch))
    pd.concat(summaries, ignore_index=True).to_csv(path.parent/"summary.csv", index=False)
    table = pd.concat(results, ignore_index=True); table.to_csv(path, index=False)
    return table


def plot_history(context):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    path = _directory(context)/"history.csv"
    if path.exists() and path.stat().st_size > 2:
        h = pd.read_csv(path)
        for column, label in [("train_native_loss", "Native losses"), ("train_total_loss", "Native + weighted ranking")]:
            axes[0].plot(h.epoch, h[column], "o-", label=label)
        for source in ("chimpact", "panaf500_chimp", "source_macro"):
            axes[1].plot(h.epoch, h["val_"+source+"_AP50_95"], "o-", label=source)
        axes[2].plot(h.epoch, h.eligible_pairs, "o-", label="Eligible pairs")
        axes[2].plot(h.epoch, h.violating_pairs, "o-", label="Violating pairs")
        if (h.epoch > context["ranking"]["warmup_epochs"]).any() and h.eligible_pairs.sum() == 0:
            axes[2].set_title("No eligible pairs: ranking term inactive")
    original = pd.read_csv(context["control"]/"history.csv")
    axes[1].plot(original.epoch, original.source_macro_AP50_95*100, ":", color="black", label="Historical control macro")
    axes[0].set(ylabel="Mean native/total training loss", title="Ranking changes the total loss definition")
    axes[1].set(ylabel="Full-validation AP50:95 (%)", title="Original selection metric")
    axes[2].set(ylabel="Pairs per training epoch")
    for ax in axes:
        ax.set_xlabel("Completed epoch"); ax.grid(alpha=.2)
        if ax.lines: ax.legend(fontsize=8)
    (context["run_dir"]/"figures").mkdir(exist_ok=True)
    figure.savefig(context["run_dir"]/"figures/training_history.png", dpi=180)
    return figure


def _probe_rows(context, count=16):
    pieces = []
    for source, part in context["train"].groupby("source_id", sort=True):
        ranked = part.copy()
        ranked["_rank"] = [bench.rf.digest([42, "ranking-preflight", value]) for value in part.sample_id]
        pieces.append(ranked.sort_values("_rank").head(count).drop(columns="_rank"))
    return pd.concat(pieces, ignore_index=True)


def preflight(context, *, frames_per_source=16, include_trained_control_probe=False):
    """Disposable forwards, native-zero-weight parity, and gradient routing checks.

    The optional trained control is a training-frame diagnostic only. It never
    supplies the experiment's initial model or any optimizer state.
    """
    check_context(context)
    original_rng = rng_state()
    rows = _probe_rows(context, frames_per_source)
    positive = context["train"].loc[context["train"].num_chimps.gt(0)].iloc[:1]
    empty = context["train"].loc[context["train"].num_chimps.eq(0)].iloc[:1]
    smoke_rows = pd.concat([positive, empty]).reset_index(drop=True)
    native = adapted = None
    try:
        initial = torch.load(context["run_dir"]/"initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)["model"]
        dataset = lean.VerifiedFrames(smoke_rows, 512, context["ledger"])
        images, boxes, _ = bench.collate([dataset[i] for i in range(len(dataset))])
        native = build_adapter(context, initial, objective=False)
        bench.seed_all(9142)
        with lean.native_loss_guard():
            native_loss = native.loss(images, boxes)
        native_loss.backward()
        native_value = float(native_loss.detach())
        gradients = {name: p.grad.detach().cpu().clone() for name, p in native.model.named_parameters() if p.grad is not None}
        del native; native = None; gc.collect(); torch.cuda.empty_cache()
        adapted = build_adapter(context, initial); adapted.model.roi_heads.rank_weight = 0.
        bench.seed_all(9142)
        value, _ = _loss(adapted, images, boxes); value.backward()
        torch.testing.assert_close(value.detach().cpu(), torch.tensor(native_value), rtol=1e-4, atol=1e-6)
        difference_squared, reference_squared = 0., 0.
        for name, p in adapted.model.named_parameters():
            if name in gradients:
                actual = p.grad.detach().cpu()
                # Native-vs-native CUDA repeats on this GPU show ~7e-5 relative
                # gradient L2 variation; elementwise near-zero relative errors
                # alone are not an appropriate equivalence check.
                torch.testing.assert_close(actual, gradients[name], rtol=1e-3, atol=1e-4)
                difference_squared += float((actual-gradients[name]).double().square().sum())
                reference_squared += float(gradients[name].double().square().sum())
        gradient_relative_l2 = (difference_squared/max(reference_squared, 1e-30))**.5
        bench.require(gradient_relative_l2 < 2e-4, "Zero-weight gradient difference exceeds native CUDA repeat noise")
        del adapted; adapted = None; del gradients; gc.collect(); torch.cuda.empty_cache()
        # Realistic pair coverage and unweighted gradient norms, without any optimizer step.
        coverage = []
        probes = [("original_pretrained_epoch0", initial)]
        if include_trained_control_probe:
            probes.append(("trained_epoch20_diagnostic_only", torch.load(context["control"]/"best.pt",
                          map_location="cpu", weights_only=False)["model"]))
        dataset = lean.VerifiedFrames(rows, 512, context["ledger"])
        for label, state in probes:
            adapted = build_adapter(context, state); adapted.model.roi_heads.rank_weight = 1.
            for start in range(0, len(dataset), 2):
                images, boxes, batch = bench.collate([dataset[j] for j in range(start, min(start+2, len(dataset)))])
                bench.seed_all(1042+start)
                loss, parts = _loss(adapted, images, boxes)
                head = adapted.model.roi_heads
                # Use actual differentiable ranking output; telemetry is deliberately detached.
                rank_output = head.last_rank_loss
                params = tuple(head.box_head.parameters())+tuple(head.box_predictor.cls_score.parameters())
                rank_grad = torch.autograd.grad(rank_output, params, retain_graph=True, allow_unused=True)
                native_grad = torch.autograd.grad(loss-rank_output, params, retain_graph=False, allow_unused=True)
                norm = lambda grad: float(torch.sqrt(sum((g.detach().double().square().sum() for g in grad if g is not None),
                                                       torch.zeros((), device=adapted.device))))
                gn, gr = norm(native_grad), norm(rank_grad)
                numbers = parts.detach().cpu().tolist()
                coverage.append(dict(probe=label, frames=len(batch), GT=sum(len(b) for b in boxes),
                    eligible_pairs=int(numbers[6]), violating_pairs=int(numbers[7]), raw_rank_loss=numbers[4],
                    native_gradient_norm=gn, rank_gradient_norm=gr,
                    configured_weight_gradient_ratio=context["ranking"]["lambda_max"]*gr/max(gn, 1e-12)))
            del adapted; adapted = None; gc.collect(); torch.cuda.empty_cache()
        table = pd.DataFrame(coverage); table.to_csv(context["run_dir"]/"preflight_pair_coverage.csv", index=False)
        # Synthetic pair makes routing verifiable even when natural epoch-0 pairs are scarce.
        margins = torch.logit(torch.tensor([.199, .960], device=context["device"])).requires_grad_()
        quality = torch.tensor([.880, .556], device=context["device"], requires_grad=True)
        b = torch.tensor([[0.,0.,10.,10.],[0.,0.,13.,10.]], device=context["device"], requires_grad=True)
        term, _ = promotion_loss(margins, quality, torch.tensor([0,0], device=context["device"]), b, 1, .5, context["ranking"])
        route = torch.autograd.grad(term, (margins, quality, b), allow_unused=True)
        bench.require(route[0][0] < 0 and route[0][1] == 0 and route[1] is None and route[2] is None,
                      "Promotion-only/detached-quality routing failed")
        # Original source-frame sampler equality is exact, not approximate.
        for epoch in (0, 1, 15):
            bench.require(bench.draw_indices(context["train"], 512, 42, epoch) ==
                          lean.draw_indices(context["train"], "source_frame", 512, 42, epoch), "Sampler parity failed")
        result = dict(run=bench.rf.digest(context["identity"]), passed=True, native_zero_weight_loss_and_gradients_match=True,
            zero_weight_gradient_relative_l2=gradient_relative_l2, gradient_l2_tolerance=2e-4,
            promotion_gradient_only=True, detached_quality_and_box_targets=True, sampler_matches_original=True,
            initial_tensor_sha256=EXPECTED_INITIAL, parameter_count=18954629,
            pairs_by_probe=table.groupby("probe")[["eligible_pairs", "violating_pairs"]].sum().to_dict("index"),
            training_updates=0, trained_control_is_diagnostic_only=include_trained_control_probe,
            note="Pair scarcity at epoch0 is not evidence of later scarcity; check per-epoch counts after warmup")
        atomic_json(result, context["run_dir"]/"preflight.json")
        return result
    finally:
        del native, adapted; restore_rng(original_rng); gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()


def benchmark(context, *, warmup_updates=2, timed_updates=4, validation_frames=64):
    """Disposable original-init profiles, including actual validation batch parity."""
    check_context(context)
    profiles = [dict(workers=0, validation_batch=4), dict(workers=2, validation_batch=4),
                dict(workers=2, validation_batch=8), dict(workers=0, validation_batch=8)]
    original_rng = rng_state(); records = []
    val = pd.concat([part.iloc[:validation_frames//2] for _, part in context["val"].groupby("source_id")]).reset_index(drop=True)
    reference_outputs = None
    try:
        for number, profile in enumerate(profiles):
            execution = {**context["runtime"], **profile}
            adapter = build_adapter(context); adapter.model.roi_heads.rank_weight = context["ranking"]["lambda_max"]
            optimizer = adapter.optimizer(); train_loader = val_loader = None
            try:
                if context["device"] == "cuda": torch.cuda.reset_peak_memory_stats()
                bench.seed_all(42)
                count = (warmup_updates+timed_updates)*context["config"]["effective_batch"]
                indices = bench.draw_indices(context["train"], count, 42, 0)
                sampler = lean.DrawSampler(); sampler.set(indices)
                train_loader = lean._loader(lean.VerifiedFrames(context["train"], 512, context["ledger"], 42, .5),
                                            sampler, 2, execution, 9371)
                adapter.model.train(); optimizer.zero_grad(set_to_none=True)
                accumulation = context["config"]["effective_batch"]//2
                tick = None
                for micro, (images, boxes, _) in enumerate(train_loader, 1):
                    loss, _ = _loss(adapter, images, boxes); (loss/accumulation).backward()
                    if micro % accumulation: continue
                    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    if micro//accumulation == warmup_updates:
                        bench.sync(context["device"]); tick = time.perf_counter()
                bench.sync(context["device"]); train_seconds = time.perf_counter()-tick
                # Restore identical epoch-0 weights so profile parity is not confounded by training numerics.
                initial = torch.load(context["run_dir"]/"initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
                adapter.model.load_state_dict(initial["model"]); del initial
                sampler = lean.DrawSampler(); sampler.set(list(range(len(val))))
                val_loader = lean._loader(lean.VerifiedFrames(val, 512, context["ledger"]), sampler,
                                          profile["validation_batch"], execution, 12345)
                output = []; bench.sync(context["device"]); tick = time.perf_counter()
                iterator = iter(val_loader); warm_frames = 0
                for _ in range(2):
                    images, _, batch = next(iterator)
                    output.extend(adapter.predict(images)); warm_frames += len(batch)
                bench.sync(context["device"]); startup_seconds = time.perf_counter()-tick
                tick = time.perf_counter()
                for images, _, batch in iterator:
                    output.extend(adapter.predict(images))
                bench.sync(context["device"]); val_seconds = time.perf_counter()-tick
                if reference_outputs is None:
                    reference_outputs = output
                bench.require(len(output) == len(reference_outputs), "Validation profile lost frames")
                for (boxes, scores), (base_boxes, base_scores) in zip(output, reference_outputs, strict=True):
                    torch.testing.assert_close(torch.tensor(boxes), torch.tensor(base_boxes), rtol=2e-4, atol=2e-3)
                    torch.testing.assert_close(torch.tensor(scores), torch.tensor(base_scores), rtol=2e-4, atol=2e-5)
                estimated_train = train_seconds/timed_updates*(context["config"]["draws_per_epoch"]//context["config"]["effective_batch"])
                rate = (len(val)-warm_frames)/val_seconds
                estimated_val = startup_seconds + max(0, len(context["val"])-warm_frames)/rate
                records.append(dict(**profile, status="verified", train_seconds_per_update=train_seconds/timed_updates,
                    validation_images_per_second=rate, validation_startup_seconds=startup_seconds,
                    estimated_epoch_minutes=(estimated_train+estimated_val)/60,
                    peak_GPU_MB=torch.cuda.max_memory_allocated()/1024**2 if context["device"] == "cuda" else 0,
                    validation_parity=True, timed_updates=timed_updates, validation_frames=len(val), validation_warmup_frames=warm_frames))
            except Exception as error:
                records.append(dict(**profile, status="failed", error=str(error), validation_parity=False))
            finally:
                if train_loader is not None: lean._close_loader(train_loader)
                if val_loader is not None: lean._close_loader(val_loader)
                del adapter, optimizer; gc.collect()
                if context["device"] == "cuda": torch.cuda.empty_cache()
            print("Runtime profile:", records[-1], flush=True)
    finally:
        restore_rng(original_rng)
    identity = dict(code=dependencies(), environment=bench.runtime(), device=context["device"], initial=EXPECTED_INITIAL,
        loss=context["ranking"], physical_batch=2, effective_batch=16, precision="fp32", warmup=warmup_updates,
        note="Short local estimate, not a guaranteed epoch time. Validation startup is recorded separately from steady throughput.")
    directory = context["output"]/"runtime_benchmarks"/bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory/"identity.json", identity)
    table = pd.DataFrame(records); table.to_csv(directory/"results.csv", index=False)
    valid = table.loc[table.status.eq("verified")].sort_values("estimated_epoch_minutes")
    if len(valid):
        choice = valid.iloc[0]
        atomic_json(dict(directory=str(directory), workers=int(choice.workers), validation_batch=int(choice.validation_batch)),
                    context["output"]/"runtime_benchmarks/LATEST.json")
    return table


def verified_runtime(output, *, device="cuda"):
    """Use a measured profile only when this code, environment and benchmark agree."""
    pointer = Path(output)/"runtime_benchmarks/LATEST.json"
    bench.require(pointer.exists(), "Run the disposable runtime benchmark before selecting a faster profile")
    selected = read(pointer); directory = Path(selected["directory"]); identity = read(directory/"identity.json")
    bench.require(identity["code"] == dependencies() and identity["environment"] == bench.runtime() and identity["device"] == device
        and identity["initial"] == EXPECTED_INITIAL, "Benchmark is stale or belongs to another environment")
    table = pd.read_csv(directory/"results.csv")
    row = table.loc[table.workers.eq(selected["workers"]) & table.validation_batch.eq(selected["validation_batch"])]
    bench.require(len(row) == 1 and row.iloc[0].status == "verified" and row.iloc[0].validation_parity,
                  "Selected runtime has not passed parity checks")
    return {**RUNTIME, "workers": selected["workers"], "validation_batch": selected["validation_batch"]}


def viewer(context, *, video_id=None):
    from .viewer import dataset_from_manifest, prediction_source_from_records, compare_video
    epoch, candidate = selected_predictions(context)
    original = historical_predictions(context)
    rows = context["val"]
    dataset = dataset_from_manifest(rows, videos=dict(zip(rows.video_id, rows.video_path)), class_names={0:"chimpanzee"})
    sources = {}
    for name, records in [("Original control epoch20", original), (f"Ranking epoch{epoch}", candidate["records"])]:
        sources[name] = prediction_source_from_records(records, name=name, class_names={0:"chimpanzee"})
    return compare_video(dataset=dataset, sources=sources, video_id=video_id, left="ground_truth", right=next(iter(sources)),
                         confidence=.5, output_dir=context["run_dir"]/"viewer_exports")


def export(context, *, run=False):
    if not run: return None
    check_context(context); epoch = selected_epoch(context); saved = _epoch_payload(context, epoch)
    directory = context["run_dir"]/"exports"/f"epoch_{epoch:04d}_{saved['weights_sha256'][:12]}"
    path = directory/"mobilenet_ranking.pt"
    if not path.exists():
        atomic_save(dict(key="fasterrcnn_mobile", model=saved["model"], config=context["config"], epoch=epoch,
                         weights_sha256=saved["weights_sha256"]), path)
    atomic_json(dict(run=bench.rf.digest(context["identity"]), checkpoint_sha256=bench.rf.file_hash(path),
        epoch=epoch, inference="ordinary native Faster R-CNN; ranking was training-only; no GT or auxiliary head",
        preprocessing="RGB, 512x512 square resize, original coordinates restored after inference", config=context["config"]),
        directory/"metadata.json")
    return path
