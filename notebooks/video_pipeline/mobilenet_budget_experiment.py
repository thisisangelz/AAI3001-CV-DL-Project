"""Matched, resumable reduced-budget MobileNet experiments on frozen TRAIN data.

Both arms use native detection losses, fresh epoch selections and the same
recording/condition quotas. Existing training helpers and checkpoints are read-only.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
from pathlib import Path
import time
import uuid

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from . import mobilenet_sampling_experiment as lean
from . import mobilenet_ranking_experiment as ranking
from . import mobilenet_training_redundancy as inventory
from .pilot import atomic_json, atomic_save, atomic_write, cpu_state, rng_state, restore_rng

ARMS = ("budget_random", "budget_informed")
DEFAULTS = dict(fraction=.75, profile="strict", core_fraction=.8, epochs=25,
                macro_tolerance_points=.5, chimpact_tolerance_points=.5)
RUNTIME = {**lean.RUNTIME, "checkpoint_updates": 25}
EXPECTED_INITIAL = ranking.EXPECTED_INITIAL
EXPECTED_CONTROL = lean.EXPECTED_CONTROL
read = lean.read


def _csv(table, path):
    atomic_write(Path(path), lambda temporary: table.to_csv(temporary, index=False))


def _signature(context):
    return bench.rf.digest(context["identity"])


def dependencies():
    names = ("mobilenet_budget_experiment", "mobilenet_training_redundancy", "mobilenet_condition_comparison",
             "mobilenet_sampling_experiment", "mobilenet_ranking_experiment", "detector_benchmark", "detector_compat",
             "comparison", "detection", "pilot", "rfdetr_baseline", "rfdetr_merged_data", "mobilenet_generalisation_gap")
    return {name: bench.rf.file_hash(Path(__file__).with_name(name+".py")) for name in names}


def runtime_profile(project, *, device="cuda", use_verified=True):
    """Borrow the environment-pinned, batch-4 profile; otherwise use portable settings."""
    root = Path(project)/"notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1"
    runtime = deepcopy(RUNTIME)
    provenance = dict(source="portable defaults", workers=0, validation_batch=4)
    if use_verified:
        try:
            measured = ranking.verified_runtime(root, device=device)
            # Actual batch-8 parity failed previously. Preserve native batch 4.
            bench.require(measured["validation_batch"] == 4, "Only the original validation batch 4 is admitted")
            runtime.update(workers=measured["workers"], validation_batch=4, pin_memory=measured["pin_memory"])
            provenance = dict(source="previous environment-pinned ranking runtime profile",
                pointer=read(root/"runtime_benchmarks/LATEST.json"),
                note="Worker/order and validation-batch parity evidence, not a new native-training throughput measurement")
        except (ValueError, FileNotFoundError, KeyError) as error:
            provenance["fallback_reason"] = str(error)
    return runtime, provenance


def make_plan(train, clusters, draws):
    """Bind inventory groups to exact TRAIN row order, with shared feasible quotas."""
    bench.require(set(train.split) == {"train"} and train.sample_id.is_unique, "Unique TRAIN rows only")
    bench.require(clusters.sample_id.is_unique and set(clusters.sample_id) == set(train.sample_id),
                  "Inventory must cover exactly the frozen training pool")
    table = clusters.set_index("sample_id").loc[train.sample_id].reset_index()
    for column, original in (("source", "source_id"), ("component_uid", "component_uid"), ("video_id", "video_id")):
        bench.require(table[column].tolist() == train[original].tolist(), "Inventory row identity differs: "+column)
    table["index"] = np.arange(len(table))
    bench.require(draws % 2 == 0 and set(table.source) == set(inventory.SOURCES), "Equal-source complete budget required")
    plan, records = [], []
    for source in inventory.SOURCES:
        groups = list(table.loc[table.source.eq(source)].groupby(inventory.STRATA, sort=True))
        quotas = inventory.allocate({key: len(group) for key, group in groups}, draws//2)
        for key, group in groups:
            members = [part["index"].to_numpy(np.int64) for _, part in group.groupby("anchor_id", sort=True)]
            quota = quotas[key]
            plan.append(dict(source=source, key=tuple(key), indices=group["index"].to_numpy(np.int64),
                             members=members, quota=quota))
            records.append(dict(source=source, **dict(zip(inventory.STRATA, key)), frames=len(group),
                groups=len(members), quota=quota))
    return plan, pd.DataFrame(records), table


def plan_hash(plan):
    return bench.rf.digest([dict(source=p["source"], key=p["key"], indices=p["indices"].tolist(),
        members=[m.tolist() for m in p["members"]], quota=p["quota"]) for p in plan])


def select_indices(plan, arm, seed, epoch, core_fraction=.8):
    """Fresh random frame/group choices, without replacement, with identical quotas.

    Local RNG never consumes the detector's proposal/dropout RNG. The informed
    arm chooses distinct clusters uniformly, a random member per selected cluster,
    then uniformly samples remaining frames (not just unselected clusters).
    """
    bench.require(arm in ARMS and type(epoch) is int and epoch >= 0, "Unknown arm/epoch")
    bench.require(0 <= core_fraction <= 1, "Invalid core fraction")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 781]))
    indices = []
    for part in plan:
        population, quota = part["indices"], part["quota"]
        if arm == "budget_random":
            chosen = rng.choice(population, size=quota, replace=False).tolist()
        else:
            count = min(int(core_fraction*quota), len(part["members"]))
            groups = rng.choice(len(part["members"]), size=count, replace=False)
            core = [int(rng.choice(part["members"][g])) for g in groups]
            core_set = set(core)
            remainder = np.asarray([i for i in population if i not in core_set], dtype=np.int64)
            chosen = core+rng.choice(remainder, size=quota-count, replace=False).tolist()
        indices.extend(chosen)
    rng.shuffle(indices)
    bench.require(len(indices) == len(set(indices)), "Within-epoch repeated frames are forbidden")
    return indices


def prepare(project, suite, control, output, *, budget=None, runtime=None, runtime_provenance=None, device="cuda"):
    started = time.perf_counter()
    project, suite, control, output = map(lambda p: Path(p).resolve(), (project, suite, control, output))
    bench.require(output.is_relative_to(project/"notebooks/work") and not output.is_relative_to(suite), "Use isolated artifacts")
    bench.require(device == "cpu" or (device == "cuda" and torch.cuda.is_available()), "Requested device unavailable")
    settings = {**DEFAULTS, **(budget or {})}
    bench.require(set(settings) == set(DEFAULTS), "Unknown budget option")
    bench.require(settings["profile"] == "strict", "This predeclared experiment uses strict similarity groups")
    bench.require(0 < settings["fraction"] < 1 and 0 < settings["core_fraction"] < 1, "Invalid budget fraction")
    bench.require(type(settings["epochs"]) is int and 0 < settings["epochs"] <= 30, "Invalid fixed epoch budget")
    for key in ("macro_tolerance_points", "chimpact_tolerance_points"):
        bench.require(np.isfinite(settings[key]) and settings[key] >= 0, "Invalid practical AP tolerance")
    execution = {**RUNTIME, **(runtime or {})}
    bench.require(set(execution) == set(RUNTIME) and type(execution["workers"]) is int and execution["workers"] >= 0,
                  "Invalid runtime options")
    for key in ("validation_batch", "checkpoint_updates", "prediction_shard_frames", "log_every_updates"):
        bench.require(type(execution[key]) is int and execution[key] > 0, "Invalid runtime: "+key)
    bench.require(execution["validation_batch"] == 4 and execution["prediction_shard_frames"] % 4 == 0,
                  "Preserve native validation batch 4 and complete shards")
    native = read(control/"run_config.json"); original = deepcopy(native["config"])
    bench.require(original["precision"] == "fp32" and original["resolution"] == 512 and native["model"]["batch"] == 2,
                  "Preserve FP32, resolution 512 and physical batch 2")
    reference = project/native["dataset"]["reference"]
    _, rows, _, _ = bench.data.load_frozen_dataset(project, reference)
    pin = read(suite/"dataset_pin.json")
    audit = compat.audit_model(control, "fasterrcnn_mobile", rows, pin, original)
    bench.require(audit["best_sha256"] == EXPECTED_CONTROL, "Historical control differs")
    train = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    val = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    bench.require(set(rows.split) == {"train", "val"} and set(rows.source_id) == set(inventory.SOURCES)
        and set(train.component_uid).isdisjoint(val.component_uid), "Frozen development split/source mismatch")
    pretrained = bench.weight_paths(project, suite)["fasterrcnn_mobile"]
    bench.require(pretrained.exists() and bench.rf.file_hash(pretrained) == native["weight_sha256"], "Original pretrained weights differ")
    report = inventory.open_report(project)
    bench.require(compat.pool_fingerprint(train) == report["identity"]["declared_train_pool"], "Inventory TRAIN fingerprint differs")
    cluster_path = report["directory"]/"cluster_assignments.csv"
    clusters = report["cluster_assignments"].loc[report["cluster_assignments"].profile.eq(settings["profile"])].copy()
    config = deepcopy(original)
    config["draws_per_epoch"] = int(original["draws_per_epoch"]*settings["fraction"])//original["effective_batch"]*original["effective_batch"]
    config["max_epochs"] = settings["epochs"]
    plan, quotas, cluster_table = make_plan(train, clusters, config["draws_per_epoch"])
    ledger_path = reference/"data/image_index.json"; ledger = read(ledger_path)
    bench.require(bench.rf.file_hash(ledger_path) == report["identity"]["image_ledger"] and set(rows.sample_id) <= set(ledger),
                  "Frozen image ledger differs")
    history = pd.read_csv(control/"history.csv")
    identity = dict(schema=1, protocol="fixed_epoch_75pct_native_losses_refreshed_strict_group_selection_v1",
        config=config, native_config=original, budget=settings, runtime=execution, code=dependencies(), device=device,
        environment=bench.runtime(), control_sha256=EXPECTED_CONTROL, pretrained_sha256=native["weight_sha256"],
        control_config_sha256=bench.rf.file_hash(control/"run_config.json"), control_history_sha256=bench.rf.file_hash(control/"history.csv"),
        dataset_pin=pin, pool_sha256=compat.pool_fingerprint(rows), train_sha256=compat.pool_fingerprint(train),
        val_sha256=compat.pool_fingerprint(val), image_ledger_sha256=bench.rf.file_hash(ledger_path),
        inventory_identity=report["status"]["identity"], inventory_clusters_sha256=bench.rf.file_hash(cluster_path),
        plan_sha256=plan_hash(plan), full_validation_every=1, early_stopping=False,
        selection="strict best full-val equal-source AP50:95; earliest epoch on ties",
        stopping="fixed identical epoch budgets; session limits do not mark experiment complete",
        initialisation="original COCO factory and seeded two-class head; never trained control/ranking weights",
        reference_completed_epochs=int(history.epoch.max()), arms=list(ARMS))
    run = output/"runs"/bench.rf.digest(identity)[:16]
    bench.rf.guard_config(run/"identity.json", identity)
    context = dict(project=project, suite=suite, control=control, output=output, run_dir=run, reference=reference,
        pretrained=pretrained, identity=identity, config=config, budget=settings, runtime=execution, device=device,
        rows=rows, train=train, val=val, ledger=ledger, plan=plan, quotas=quotas, clusters=cluster_table,
        inventory_report=report["directory"], inventory_clusters=cluster_path, native_config=original)
    for name in ("rows", "train", "val"): bench.data.save_manifest(context[name], run/"inputs"/(name+".csv"))
    _csv(cluster_table, run/"inputs/strict_clusters.csv"); _csv(quotas, run/"sampling_plan.csv")
    atomic_json(audit, run/"historical_control_audit.json")
    atomic_json(runtime_provenance or dict(source="explicit runtime"), run/"runtime_profile_provenance.json")
    initial = run/"initialisation/epoch_0000.pt"
    if not initial.exists():
        before = rng_state()
        try:
            bench.seed_all(config["seed"])
            adapter = bench.Adapter("fasterrcnn_mobile", config, pretrained, device="cpu")
            state = cpu_state(adapter.model.state_dict())
            bench.require(lean.state_hash(state) == EXPECTED_INITIAL, "Original pretrained initial state differs")
            atomic_save(dict(run=_signature(context), model=state, state_sha256=EXPECTED_INITIAL), initial)
            del adapter, state
        finally: restore_rng(before)
    saved = torch.load(initial, map_location="cpu", weights_only=True)
    bench.require(saved["run"] == _signature(context) and lean.state_hash(saved["model"]) == EXPECTED_INITIAL,
                  "Initial snapshot differs")
    atomic_json(dict(epoch=0, state_sha256=EXPECTED_INITIAL, trained_checkpoint_used=False), initial.with_suffix(".json"))
    atomic_json(dict(directory=str(run), identity_sha256=_signature(context)), output/"LATEST.json")
    atomic_json(dict(seconds=time.perf_counter()-started, note="This preparation call only; not training time"), run/"preparation.json")
    return context


def check_context(context):
    identity = context["identity"]
    bench.require(read(context["run_dir"]/"identity.json") == identity and dependencies() == identity["code"],
                  "Code/identity changed; reload and prepare a separate run")
    for name in ("config", "budget", "runtime", "device"):
        bench.require(context[name] == identity[name], "Settings changed: "+name)
    for name in ("rows", "train", "val"):
        key = "pool_sha256" if name == "rows" else name+"_sha256"
        bench.require(compat.pool_fingerprint(context[name]) == identity[key], "Frozen pool changed: "+name)
    bench.require(plan_hash(context["plan"]) == identity["plan_sha256"], "Sampling plan changed")
    bench.require(bench.rf.file_hash(context["inventory_clusters"]) == identity["inventory_clusters_sha256"], "Inventory clusters changed")
    bench.require(bench.rf.file_hash(context["control"]/"best.pt") == identity["control_sha256"], "Historical control changed")


def model_dir(context, arm):
    bench.require(arm in ARMS, "Unknown budget arm")
    return context["run_dir"]/"models"/arm


def epoch_draws(context, arm, epoch):
    indices = select_indices(context["plan"], arm, context["config"]["seed"], epoch-1, context["budget"]["core_fraction"])
    path = context["run_dir"]/"sampling"/arm/f"epoch_{epoch:04d}.json"
    payload = dict(run=_signature(context), arm=arm, epoch=epoch, indices=indices, sha256=bench.rf.digest(indices))
    if path.exists(): bench.require(read(path) == payload, "Saved epoch sample sequence changed")
    else: atomic_json(payload, path)
    return indices


def build_adapter(context, state=None):
    with torch.random.fork_rng(devices=[0] if context["device"] == "cuda" else []):
        adapter = bench.Adapter("fasterrcnn_mobile", context["config"], pretrained=False, device=context["device"])
    if state is None:
        saved = torch.load(context["run_dir"]/"initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
        bench.require(saved["run"] == _signature(context) and lean.state_hash(saved["model"]) == EXPECTED_INITIAL, "Foreign initial state")
        state = saved["model"]
    adapter.model.load_state_dict(state, strict=True)
    return adapter


def epoch_payload(context, arm, epoch):
    saved = torch.load(model_dir(context, arm)/"epochs"/f"epoch_{epoch:04d}.pt", map_location="cpu", weights_only=False)
    bench.require(saved["run"] == _signature(context) and saved["arm"] == arm and saved["epoch"] == epoch
        and lean.state_hash(saved["model"]) == saved["weights_sha256"], "Foreign/corrupt epoch checkpoint")
    return saved


def sampling_preview(context, epoch=1):
    records, conditions = [], []
    for arm in ARMS:
        indices = select_indices(context["plan"], arm, context["config"]["seed"], epoch-1, context["budget"]["core_fraction"])
        chosen = context["clusters"].iloc[indices]
        for source, part in chosen.groupby("source"):
            records.append(dict(arm=arm, epoch=epoch, source=source, draws=len(part), unique_frames=part.sample_id.nunique(),
                visual_groups=part.anchor_id.nunique(), recordings=part.component_uid.nunique(), clips=part.video_id.nunique()))
            for condition, group in part.groupby("group"):
                conditions.append(dict(arm=arm, source=source, condition=condition, draws=len(group), percent=100*len(group)/len(part)))
    return pd.DataFrame(records), pd.DataFrame(conditions)


def predict(context, arm, epoch, *, adapter=None, state=None, max_new_shards=None, should_stop=None):
    """Full validation, atomically committed in shards; no repeated training."""
    rows = context["val"].reset_index(drop=True)
    directory = context["run_dir"]/"predictions"/arm/f"epoch_{epoch:04d}"/"val"
    if state is None: state = epoch_payload(context, arm, epoch)["weights_sha256"]
    identity = dict(run=_signature(context), arm=arm, epoch=epoch, scope="val", samples=compat.pool_fingerprint(rows), weights=state)
    bench.rf.guard_config(directory/"identity.json", identity)
    records, fresh, loader, owned = [], 0, None, adapter is None
    sampler = lean.DrawSampler()
    size = context["runtime"]["prediction_shard_frames"]
    try:
        for start in range(0, len(rows), size):
            part = rows.iloc[start:start+size].reset_index(drop=True)
            path = directory/"shards"/f"{start:08d}.json"
            if path.exists():
                payload = read(path)
                bench.require(payload["identity"] == bench.rf.digest(identity), "Foreign prediction shard")
                predictions = payload["records"]
            elif ((max_new_shards is None or fresh < max_new_shards) and not (should_stop and should_stop())):
                if adapter is None:
                    saved = epoch_payload(context, arm, epoch)
                    bench.require(saved["weights_sha256"] == state, "Validation weights changed")
                    adapter = build_adapter(context, saved["model"])
                if loader is None:
                    loader = lean._loader(lean.VerifiedFrames(rows, context["config"]["resolution"], context["ledger"]),
                        sampler, context["runtime"]["validation_batch"], context["runtime"], 12345)
                sampler.set(list(range(start, min(start+size, len(rows)))))
                predictions = []
                for images, _, batch in loader:
                    output = adapter.predict(images)
                    for row, (boxes, scores) in zip(batch, output, strict=True):
                        scale = np.asarray([row["width"], row["height"]]*2)/context["config"]["resolution"]
                        predictions.append({k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame",
                            "component_uid", "width", "height", "gt_boxes")} |
                            dict(pred_boxes=(np.asarray(boxes).reshape(-1, 4)*scale).tolist(), scores=scores))
                lean._verify_records(predictions, part)
                atomic_json(dict(identity=bench.rf.digest(identity), records=predictions), path)
                fresh += 1
                print(f"{arm}: validation epoch {epoch}, shard {start//size+1}/{(len(rows)+size-1)//size}", flush=True)
            else: continue
            lean._verify_records(predictions, part); records.extend(predictions)
    finally:
        if loader is not None: lean._close_loader(loader)
        if owned:
            del adapter; gc.collect()
            if context["device"] == "cuda": torch.cuda.empty_cache()
    result = dict(complete=len(records) == len(rows), frames=len(records), required=len(rows), new_shards=fresh)
    atomic_json(result, directory/"status.json")
    metrics = pd.DataFrame()
    if result["complete"]:
        path = directory/"metrics.json"
        if path.exists():
            cached = read(path)
            bench.require(cached["identity"] == bench.rf.digest(identity), "Foreign metric cache")
            metrics = pd.DataFrame(cached["records"])
        else:
            metrics = lean.score(records)
            atomic_json(dict(identity=bench.rf.digest(identity), records=metrics.to_dict("records")), path)
        _csv(metrics, directory/"metrics.csv")
    return dict(status=result, records=records, metrics=metrics, directory=directory)


def _progress():
    return dict(completed_epochs=0, next_draw=0, pending_epoch=None, pending_hash=None, history=[],
        loss_sum=0., batches=0, train_seconds=0., validation_seconds=0., selection_seconds=0.,
        finished=False, stop_reason="not_started", best_epoch=None, best_macro=-1.)


def _status(context, arm, progress):
    directory = model_dir(context, arm)
    history = pd.DataFrame(progress["history"])
    if history.empty: history = pd.DataFrame(columns=["epoch", "train_loss"])
    _csv(history, directory/"history.csv")
    fields = ("completed_epochs", "next_draw", "pending_epoch", "finished", "stop_reason", "best_epoch", "best_macro")
    result = dict(arm=arm, **{k: progress[k] for k in fields}, epochs_required=context["config"]["max_epochs"])
    atomic_json(result, directory/"status.json")
    return result


def status(context):
    return pd.DataFrame([read(model_dir(context, arm)/"status.json") if (model_dir(context, arm)/"status.json").exists()
        else dict(arm=arm, completed_epochs=0, next_draw=0, pending_epoch=None, finished=False,
                  stop_reason="not_started", epochs_required=context["config"]["max_epochs"]) for arm in ARMS])


def _recovery(context, arm):
    path = model_dir(context, arm)/"last.pt"
    if not path.exists(): return None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(saved["run"] == _signature(context) and saved["arm"] == arm, "Foreign recovery checkpoint")
    bench.require(lean.state_hash(saved["model"]) == saved["weights_sha256"], "Recovery model checksum differs")
    cursor = saved["progress"]["next_draw"]
    bench.require(cursor % context["config"]["effective_batch"] == 0, "Recovery is not at an optimiser boundary")
    return saved


def train(context, arm, *, to_epoch=None, session_minutes=None, stop_after_updates=None, max_new_validation_shards=None):
    """Interrupt anywhere; replay only since the last durable optimiser boundary.

    KeyboardInterrupt NEVER commits partially accumulated gradients or modified
    BatchNorm buffers. STOP/session controls commit at the next safe boundary.
    Session journals include overhead and work replayed following an interrupt.
    """
    check_context(context)
    config, runtime = context["config"], context["runtime"]
    to_epoch = config["max_epochs"] if to_epoch is None else to_epoch
    bench.require(type(to_epoch) is int and 0 < to_epoch <= config["max_epochs"], "Invalid session epoch target")
    bench.require(session_minutes is None or session_minutes > 0, "Invalid session duration")
    bench.require(stop_after_updates is None or (type(stop_after_updates) is int and stop_after_updates > 0), "Invalid update limit")
    bench.require(max_new_validation_shards is None or (type(max_new_validation_shards) is int and max_new_validation_shards >= 0),
                  "Invalid validation shard limit")
    bench.require(config["effective_batch"] % 2 == 0 and config["draws_per_epoch"] % config["effective_batch"] == 0,
                  "Complete physical/effective batches required")
    preflight = context["run_dir"]/"preflight.json"
    bench.require(context["identity"].get("verification_only") or (preflight.exists() and read(preflight)["run"] == _signature(context)
        and read(preflight)["passed"]), "Run section 5 preflight first")
    directory = model_dir(context, arm); directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(context["run_dir"]/"active_training.lock"), timeout=0), FileLock(str(directory/"active.lock"), timeout=0):
        return _train_locked(context, arm, to_epoch, session_minutes, stop_after_updates, max_new_validation_shards)


def _train_locked(context, arm, to_epoch, session_minutes, stop_after_updates, max_new_validation_shards):
    config, runtime = context["config"], context["runtime"]
    directory = model_dir(context, arm)
    saved = _recovery(context, arm)
    progress = saved["progress"] if saved else _progress()
    if progress["finished"] or progress["completed_epochs"] >= to_epoch or (directory/"STOP").exists():
        return _status(context, arm, progress)
    started, updates, outcome = time.perf_counter(), 0, "running"
    session_path = directory/"sessions"/(uuid.uuid4().hex+".json")
    session = dict(run=_signature(context), arm=arm, started_utc=datetime.now(timezone.utc).isoformat(),
        finished=False, seconds=None, cursor_before=progress["next_draw"], epoch_before=progress["completed_epochs"])
    atomic_json(session, session_path)
    adapter = optimizer = scheduler = loader = None

    def should_stop():
        return (directory/"STOP").exists() or (session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes)

    def commit():
        model = cpu_state(adapter.model.state_dict())
        atomic_save(dict(run=_signature(context), arm=arm, model=model, weights_sha256=lean.state_hash(model),
            optimizer=cpu_state(optimizer.state_dict()), scheduler=scheduler.state_dict(), rng=rng_state(),
            progress=deepcopy(progress)), directory/"last.pt")
        _status(context, arm, progress)

    try:
        adapter = build_adapter(context, saved["model"] if saved else None)
        optimizer = adapter.optimizer()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["lr_drop_epoch"], gamma=config["lr_gamma"])
        if saved:
            optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
            restore_rng(saved["rng"])
            optimizer._opt_called = progress["next_draw"] > 0 or progress["completed_epochs"] > 0
        else:
            bench.seed_all(config["seed"])
            commit()  # An interrupt before the first periodic save can resume epoch 0.
        sampler = lean.DrawSampler()
        loader = lean._loader(lean.VerifiedFrames(context["train"], config["resolution"], context["ledger"],
            config["seed"], config["flip_probability"]), sampler, 2, runtime, config["seed"]+9371)
        with lean.native_loss_guard():
            while progress["completed_epochs"] < to_epoch and not progress["finished"]:
                epoch = progress["completed_epochs"]+1
                if progress["pending_epoch"] is None:
                    tick = time.perf_counter()
                    indices = epoch_draws(context, arm, epoch)
                    progress["selection_seconds"] += time.perf_counter()-tick
                    if progress["next_draw"] == 0:
                        bench.seed_all(config["seed"]+epoch-1)
                        torch.empty((), dtype=torch.int64).random_()  # Same original-loader base-seed consumption.
                    sampler.set(indices, epoch-1, progress["next_draw"])
                    adapter.model.train(); optimizer.zero_grad(set_to_none=True)
                    accumulation = config["effective_batch"]//2
                    running = torch.tensor(progress["loss_sum"], dtype=torch.float64, device=adapter.device)
                    update_loss = torch.zeros((), device=adapter.device)
                    tick = time.perf_counter()
                    for micro, (images, boxes, _) in enumerate(tqdm(loader, desc=f"{arm} epoch {epoch}"), 1):
                        loss = lean._loss(adapter, images, boxes)
                        (loss/accumulation).backward()
                        running += loss.detach().double(); update_loss += loss.detach(); progress["batches"] += 1
                        if micro % accumulation: continue
                        bench.require(bool(torch.isfinite(update_loss)), "Nonfinite loss; resume last durable update")
                        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_grad"], error_if_nonfinite=True)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True); update_loss.zero_()
                        progress["next_draw"] += config["effective_batch"]; updates += 1
                        number = progress["next_draw"]//config["effective_batch"]
                        stop = should_stop() or (stop_after_updates is not None and updates >= stop_after_updates)
                        if stop or number % runtime["checkpoint_updates"] == 0 or progress["next_draw"] == len(indices):
                            bench.sync(context["device"])
                            progress["train_seconds"] += time.perf_counter()-tick
                            progress["loss_sum"] = float(running)
                            if progress["next_draw"] == len(indices):
                                progress["pending_epoch"], progress["pending_hash"] = epoch, lean.state_hash(adapter.model.state_dict())
                            commit(); tick = time.perf_counter()
                        if number % runtime["log_every_updates"] == 0:
                            print(f"  update {number}/{len(indices)//config['effective_batch']}; native loss {float(running)/progress['batches']:.4f}", flush=True)
                        if stop:
                            progress["stop_reason"] = outcome = "session_stop"; commit()
                            return _status(context, arm, progress)
                    bench.require(progress["pending_epoch"] == epoch, "Partial effective batch at epoch end")
                tick = time.perf_counter()
                result = predict(context, arm, epoch, adapter=adapter, state=progress["pending_hash"],
                    max_new_shards=max_new_validation_shards, should_stop=should_stop)
                bench.sync(context["device"])
                progress["validation_seconds"] += time.perf_counter()-tick
                if not result["status"]["complete"]:
                    progress["stop_reason"] = outcome = "validation_partial"; commit()
                    return _status(context, arm, progress)
                metrics = result["metrics"]
                macro = float(metrics.set_index("source").loc["source_macro", "AP50_95"])/100
                if macro > progress["best_macro"]: progress["best_macro"], progress["best_epoch"] = macro, epoch
                row = dict(epoch=epoch, train_loss=progress["loss_sum"]/progress["batches"],
                    lr=optimizer.param_groups[0]["lr"], train_seconds=progress["train_seconds"],
                    selection_seconds=progress["selection_seconds"], val_seconds=progress["validation_seconds"],
                    draws=config["draws_per_epoch"], updates=config["draws_per_epoch"]//config["effective_batch"],
                    weights_sha256=progress["pending_hash"], draw_sequence_sha256=bench.rf.digest(epoch_draws(context, arm, epoch)))
                for record in metrics.to_dict("records"):
                    for key in ("AP50_95", "AP50", "AP75", "AR100"):
                        row[f"val_{record['source']}_{key}"] = record[key]
                payload = dict(run=_signature(context), arm=arm, epoch=epoch, model=cpu_state(adapter.model.state_dict()),
                               weights_sha256=progress["pending_hash"])
                path = directory/"epochs"/f"epoch_{epoch:04d}.pt"
                if path.exists():
                    bench.require(epoch_payload(context, arm, epoch)["weights_sha256"] == progress["pending_hash"], "Epoch archive differs")
                else: atomic_save(payload, path)
                if progress["best_epoch"] == epoch: atomic_save(payload, directory/"best.pt")
                progress["history"].append(row); scheduler.step()
                progress.update(completed_epochs=epoch, next_draw=0, pending_epoch=None, pending_hash=None,
                    loss_sum=0., batches=0, train_seconds=0., validation_seconds=0., selection_seconds=0.,
                    finished=epoch == config["max_epochs"],
                    stop_reason="fixed_budget_complete" if epoch == config["max_epochs"] else "session_target_reached")
                commit()
                print(f"{arm}: committed epoch {epoch}; best full-val epoch {progress['best_epoch']}; AP50:95 {macro*100:.3f}", flush=True)
                if should_stop(): break
        outcome = progress["stop_reason"]
        return _status(context, arm, progress)
    except KeyboardInterrupt:
        # Current weights, BN buffers, gradients and RNG may be half-updated.
        durable = _recovery(context, arm)
        progress = durable["progress"] if durable else _progress()
        outcome = "keyboard_interrupt_rolled_back_to_durable_checkpoint"
        progress["stop_reason"] = outcome
        print("Interrupted safely. Resume this arm from its last durable optimiser boundary; completed validation shards are retained.", flush=True)
        return _status(context, arm, progress)
    except BaseException:
        outcome = "error_last_checkpoint_retained"
        raise
    finally:
        if loader is not None: lean._close_loader(loader)
        del adapter, optimizer, scheduler, loader
        gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()
        session.update(finished=True, seconds=time.perf_counter()-started, outcome=outcome,
                       cursor_after=progress["next_draw"], epoch_after=progress["completed_epochs"])
        atomic_json(session, session_path)


def preflight(context):
    """Disposable native forwards/backward and exact worker/augmentation ordering."""
    check_context(context)
    before = rng_state(); adapter = loader = None; started = time.perf_counter()
    try:
        preview, _ = sampling_preview(context)
        bench.require(preview.unique_frames.eq(preview.draws).all(), "Preview repeats TRAIN frames")
        train = context["train"]
        probes = pd.concat([train.loc[train.num_chimps.gt(0)].head(4), train.loc[train.num_chimps.eq(0)].head(2)]).reset_index(drop=True)
        bench.require(probes.num_chimps.eq(0).any() and probes.num_chimps.gt(0).any(), "Need positive and empty probes")
        expected = lean.VerifiedFrames(probes, context["config"]["resolution"], context["ledger"],
            context["config"]["seed"], context["config"]["flip_probability"])
        sampler = lean.DrawSampler(); sampler.set(list(range(len(probes))), epoch=3)
        loader = lean._loader(expected, sampler, 2, context["runtime"], 9371)
        position = 0
        for images, boxes, rows in loader:
            for j, row in enumerate(rows):
                base_image, base_box, base_row = expected[(position, position, 3)]
                bench.require(row["sample_id"] == base_row["sample_id"] and torch.equal(images[j], base_image)
                    and torch.equal(boxes[j], base_box), "Worker/order/flip parity differs")
                position += 1
        lean._close_loader(loader); loader = None
        adapter = build_adapter(context)
        chosen = probes.iloc[[0, len(probes)-1]].reset_index(drop=True)
        data = lean.VerifiedFrames(chosen, context["config"]["resolution"], context["ledger"])
        images, boxes, _ = bench.collate([data[i] for i in range(len(chosen))])
        adapter.model.train()
        with lean.native_loss_guard():
            loss = lean._loss(adapter, images, boxes); loss.backward()
        bench.require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all())
            for p in adapter.model.parameters() if p.grad is not None), "Nonfinite native loss/gradient")
        adapter.model.zero_grad(set_to_none=True)
        # Native validation batch size stays FOUR in both the old and new recipes.
        batch4 = images.repeat(2, 1, 1, 1)
        output = adapter.predict(batch4)
        bench.require(len(output) == 4, "Validation batch did not preserve frame count")
        result = dict(run=_signature(context), passed=True, native_loss=float(loss.detach()),
            positive_and_empty_forward_backward=True, finite_gradients=True, worker_order_and_flip_parity=True,
            original_initial_state_sha256=EXPECTED_INITIAL, prediction_batch=4, optimizer_steps=0,
            seconds=time.perf_counter()-started,
            note="Disposable model only; no experiment optimiser update or trained checkpoint")
        atomic_json(result, context["run_dir"]/"preflight.json")
        return result
    finally:
        if loader is not None: lean._close_loader(loader)
        del adapter, loader
        restore_rng(before); gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()


def selected_epoch(context, arm, *, require_finished=True):
    directory = model_dir(context, arm)
    bench.require((directory/"history.csv").exists(), "Train the requested arm first")
    current = read(directory/"status.json")
    bench.require(not require_finished or current["finished"], "Finish all fixed-budget epochs before final comparison")
    history = pd.read_csv(directory/"history.csv")
    bench.require(len(history) > 0, "No completed full validation yet")
    return int(history.sort_values(["val_source_macro_AP50_95", "epoch"], ascending=[False, True]).iloc[0].epoch)


def historical_predictions(context):
    """Read the original native-loss epoch-20 cache, checking native config/data."""
    check_context(context)
    provenance_path = context["run_dir"]/"historical_prediction_provenance.json"
    if provenance_path.exists():
        provenance = read(provenance_path); candidates = [Path(provenance["cache"])]
        bench.require(bench.rf.file_hash(candidates[0]) == provenance["sha256"], "Historical prediction cache changed")
    else:
        candidates = sorted((context["suite"]/"compatible_analysis_v1").glob(
            "*/models/fasterrcnn_mobile/prediction_cache/"+EXPECTED_CONTROL+".json"))
        candidates.append(context["control"]/"validation_predictions.json")
    for path in candidates:
        if not path.exists(): continue
        payload = read(path); identity = payload["identity"]
        if identity.get("checkpoint") != EXPECTED_CONTROL: continue
        bench.require(identity["config"] == context["native_config"]
            and identity["samples"] == compat.pool_fingerprint(context["val"])
            and identity["code"] in compat.hash_forms(Path(bench.__file__)).values(), "Historical config/data/code differs")
        records = compat.validate_predictions(payload["records"], context["rows"])
        atomic_json(dict(cache=str(path), sha256=bench.rf.file_hash(path)), provenance_path)
        return records
    raise FileNotFoundError("Compatible historical native validation predictions are missing; use detector_model_comparison analysis")


def _guardrails(records, arm):
    output = []
    for source in inventory.SOURCES:
        group = [r for r in records if r["source_id"] == source]
        empty = [r for r in group if not r["gt_boxes"]]
        counts = lean.detection_counts(group, .5)
        output.append(dict(arm=arm, source=source, frames=len(group), empty_frames=len(empty),
            empty_false_alarm_fraction=(sum(any(s >= .5 for s in r["scores"]) for r in empty)/len(empty) if empty else np.nan),
            **counts))
    return output


def runtime_table(context):
    records = []
    control = pd.read_csv(context["control"]/"history.csv")
    records.append(dict(arm="historical_control", completed_epochs=int(control.epoch.max()),
        selected_epoch=20, finished=True, draws_per_epoch=context["native_config"]["draws_per_epoch"],
        committed_train_seconds=control.train_seconds.sum(), committed_validation_seconds=control.val_seconds.sum(),
        selection_seconds=np.nan, active_session_seconds=np.nan, incomplete_session_journals=0,
        recorded_work_seconds=float((control.train_seconds+control.val_seconds).sum())))
    for arm in ARMS:
        directory = model_dir(context, arm)
        if not (directory/"history.csv").exists(): continue
        history = pd.read_csv(directory/"history.csv")
        current = read(directory/"status.json")
        sessions = [read(path) for path in (directory/"sessions").glob("*.json")]
        training = float(history.train_seconds.sum()) if len(history) else 0.
        validation = float(history.val_seconds.sum()) if len(history) else 0.
        selection = float(history.selection_seconds.sum()) if len(history) else 0.
        records.append(dict(arm=arm, completed_epochs=current["completed_epochs"], selected_epoch=current["best_epoch"],
            finished=current["finished"], draws_per_epoch=context["config"]["draws_per_epoch"],
            committed_train_seconds=training, committed_validation_seconds=validation, selection_seconds=selection,
            recorded_work_seconds=training+validation+selection,
            active_session_seconds=sum(s["seconds"] for s in sessions if s["finished"]),
            incomplete_session_journals=sum(not s["finished"] for s in sessions)))
    table = pd.DataFrame(records)
    baseline = float(table.iloc[0].recorded_work_seconds)
    table["recorded_work_hours"] = table.recorded_work_seconds/3600
    table["change_vs_historical_work_percent"] = 100*(table.recorded_work_seconds/baseline-1)
    table["comparison_note"] = "Historical epoch-work timings exclude some overhead; active sessions include overhead/replays; unfinished arms are not final runtime comparisons"
    return table


def comparison(context, *, run=False):
    directory = context["run_dir"]/"reports/final"
    if not run:
        return pd.read_csv(directory/"comparison.csv") if (directory/"comparison.csv").exists() else pd.DataFrame()
    check_context(context)
    states = status(context)
    bench.require(states.finished.all(), "Both arms must finish the same fixed epoch budget before final comparison")
    baseline = historical_predictions(context)
    tables = [lean.score(baseline).assign(arm="historical_control", selected_epoch=20)]
    guardrails = _guardrails(baseline, "historical_control")
    for arm in ARMS:
        epoch = selected_epoch(context, arm)
        predictions = predict(context, arm, epoch)
        bench.require(predictions["status"]["complete"], "Selected checkpoint validation is incomplete")
        tables.append(predictions["metrics"].assign(arm=arm, selected_epoch=epoch))
        guardrails.extend(_guardrails(predictions["records"], arm))
    table = pd.concat(tables, ignore_index=True)
    native = table.loc[table.arm.eq("historical_control")].set_index("source")
    random_control = table.loc[table.arm.eq("budget_random")].set_index("source")
    for metric in ("AP50_95", "AP50", "AP75", "AR100"):
        table["delta_vs_historical_"+metric] = [row[metric]-native.loc[row["source"], metric] for row in table.to_dict("records")]
        table["delta_vs_random_"+metric] = [row[metric]-random_control.loc[row["source"], metric] for row in table.to_dict("records")]
    table["comparison_role"] = "Matched reduced-budget arms; historical full-budget reference; single seed, not statistical non-inferiority"
    _csv(table, directory/"comparison.csv"); _csv(pd.DataFrame(guardrails), directory/"guardrails.csv")
    _csv(runtime_table(context), directory/"runtime.csv")
    decisions = []
    for arm in ARMS:
        part = table.loc[table.arm.eq(arm)].set_index("source")
        macro = float(part.loc["source_macro", "delta_vs_historical_AP50_95"])
        chimp = float(part.loc["chimpact", "delta_vs_historical_AP50_95"])
        decisions.append(dict(arm=arm, macro_AP50_95_delta=macro, chimpact_AP50_95_delta=chimp,
            within_predeclared_AP_tolerances=macro >= -context["budget"]["macro_tolerance_points"]
                and chimp >= -context["budget"]["chimpact_tolerance_points"],
            interpretation="Practical single-seed screen only; inspect time and false-positive guardrails before adoption"))
    _csv(pd.DataFrame(decisions), directory/"practical_screen.csv")
    atomic_json(dict(run=_signature(context), budget=context["budget"], primary_metric="AP50:95",
        historical_reference_not_freshly_retrained=True), directory/"identity.json")
    return table


def plot_history(context):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    old = pd.read_csv(context["control"]/"history.csv")
    axes[0, 0].plot(old.epoch, old.train_loss, "--", label="historical_control")
    axes[0, 1].plot(old.epoch, old.source_macro_AP50_95*100, "--", label="historical_control")
    for j, source in enumerate(inventory.SOURCES):
        key = source+"_AP50_95"
        if key in old: axes[1, j].plot(old.epoch, old[key]*100, "--", label="historical_control")
    for arm in ARMS:
        path = model_dir(context, arm)/"history.csv"
        if not path.exists(): continue
        history = pd.read_csv(path)
        if history.empty: continue
        axes[0, 0].plot(history.epoch, history.train_loss, "o-", label=arm)
        axes[0, 1].plot(history.epoch, history.val_source_macro_AP50_95, "o-", label=arm)
        for j, source in enumerate(inventory.SOURCES):
            axes[1, j].plot(history.epoch, history["val_"+source+"_AP50_95"], "o-", label=arm)
    for axis, title, ylabel in zip(axes.flat,
        ("Native loss on each arm's sampled/augmented batches", "Full validation: equal-source AP50:95",
         "Full validation: ChimpACT", "Full validation: PanAf"),
        ("Native training loss", "AP50:95 (%)", "AP50:95 (%)", "AP50:95 (%)")):
        axis.set(title=title, xlabel="Completed epoch", ylabel=ylabel); axis.grid(alpha=.2)
        if axis.lines: axis.legend(fontsize=8)
    path = context["run_dir"]/"figures/history.png"; path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    return figure


def export(context, arm, *, run=False):
    if not run: return None
    check_context(context)
    epoch = selected_epoch(context, arm)
    payload = epoch_payload(context, arm, epoch)
    path = context["run_dir"]/"exports"/(arm+"_epoch_"+str(epoch).zfill(4)+"_"+payload["weights_sha256"][:12]+".pt")
    if not path.exists():
        atomic_save(dict(model=payload["model"], model_key="fasterrcnn_mobile", config=context["config"],
            selected_epoch=epoch, arm=arm, weights_sha256=payload["weights_sha256"],
            provenance=dict(run=_signature(context), dataset_pin=context["identity"]["dataset_pin"],
                            validation_selection=context["identity"]["selection"])), path)
    return path
