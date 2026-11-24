"""Frozen-detector box-quality experiment: feature caches and head-only training.

No work on import. Original data/model directories are read-only. Features are
pooled at refined boxes, not at the proposals which preceded box regression.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import gc
import inspect
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import boxes as box_ops
from torchvision.models.detection.transform import resize_boxes
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from . import detector_stage_diagnostic as stage
from .detection import box_iou_matrix


FEATURES = 1030  # 1024 frozen box-head features + six normalized box coordinates/sizes.
CACHE_DEFAULTS = dict(seed=42, train_frames_per_source=2048,
    monitor_frames_per_source=128, train_rois_per_frame=128, shard_frames=32)
HEAD_DEFAULTS = dict(seed=42, hidden=256, batch=2048, lr=.001, weight_decay=.0001,
    max_epochs=20, patience=4, min_delta=.01, smooth_l1_beta=.1)


def write_json(value, path):
    """Skip unchanged files and allow short-lived Windows sync locks to clear."""
    for attempt in range(5):
        try:
            return stage._write_json(value, path)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.05 * 2 ** attempt)


def save_tensor(value, path):
    for attempt in range(5):
        try:
            return bench.atomic_save(value, path)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.05 * 2 ** attempt)


def _key(seed, value):
    return bench.rf.digest([int(seed), str(value)])


def balanced_frames(frames, split, per_source, seed):
    """Equal source counts, spreading first across recordings, then their videos."""
    bench.require(split in {"train", "val"} and isinstance(per_source, int) and per_source > 0,
                  "Choose train/val and a positive frame cap per source")
    pool = frames.loc[frames.split.eq(split)].copy()
    sources = sorted(pool.source_id.unique())
    bench.require(set(sources) == {"chimpact", "panaf500_chimp"}, "Unexpected detector sources")
    count = min(per_source, int(pool.groupby("source_id").size().min()))
    selected = []
    for source in sources:
        work = pool.loc[pool.source_id.eq(source)].copy()
        work["_hash"] = work.sample_id.map(lambda v: _key(seed, v))
        work = work.sort_values(["_hash", "sample_id"])
        work["_video_rank"] = work.groupby("video_id", sort=False).cumcount()
        work = work.sort_values(["_video_rank", "_hash", "sample_id"])
        work["_component_rank"] = work.groupby("component_uid", sort=False).cumcount()
        work = work.sort_values(["_component_rank", "_hash", "sample_id"]).head(count)
        work["_source_rank"] = np.arange(len(work))
        selected.append(work)
    result = pd.concat(selected).sort_values(["_source_rank", "source_id"])
    return result.drop(columns=[c for c in result if c.startswith("_")]).reset_index(drop=True)


def stratified_rois(targets, limit, seed):
    """Without replacement, spread training candidates across four IoU bins."""
    values = np.asarray(targets, dtype=float)
    if len(values) <= limit:
        return np.arange(len(values), dtype=int)
    rng = np.random.default_rng(seed)
    bins = np.minimum((values * 4).astype(int), 3)
    selected = []
    for index in range(4):
        indices = np.flatnonzero(bins == index)
        selected.extend(rng.permutation(indices)[:limit // 4].tolist())
    remainder = np.setdiff1d(np.arange(len(values)), selected)
    selected.extend(rng.permutation(remainder)[:limit - len(selected)].tolist())
    return np.sort(np.asarray(selected, dtype=int))


def geometry(boxes, image_size):
    height, width = image_size
    scale = boxes.new_tensor([width, height, width, height])
    return torch.cat([boxes / scale, (boxes[:, 2:] - boxes[:, :2]) /
                      boxes.new_tensor([width, height])], dim=1)


class QualityHead(nn.Module):
    """A small trainable branch over a frozen, refined-box RoI representation."""
    def __init__(self, hidden=256):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.network = nn.Sequential(nn.Linear(FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, features):
        visual = self.norm(features[:, :1024])
        return self.network(torch.cat([visual, features[:, 1024:]], dim=1)).flatten().sigmoid()


@torch.no_grad()
def extract_frame(adapter, image, row, *, training_limit=None, seed=42, verify_native=True):
    """One native pass, then frozen RoI pooling/head at refined candidate boxes.

    GT supplies training-only stratification and supervision/evaluation labels.
    It never enters the detector or feature representation. Validation candidates
    are never selected using GT. Inference callers may omit gt_boxes entirely.
    """
    model = adapter.model
    if training_limit is not None:
        bench.require(row.get("split") == "train" and isinstance(training_limit, int) and training_limit > 0,
                      "GT-based RoI sampling is training-only and needs a positive limit")
    bench.require(not model.training and not any(p.requires_grad for p in model.parameters()),
                  "The entire base detector must be frozen and in eval mode")
    features = {}

    def remember(module, args, output):
        features.update({k: v.detach() for k, v in output.items()})

    image = image.to(adapter.device)
    with stage._capture(model) as captured:
        handle = model.backbone.register_forward_hook(remember)
        try:
            native = model([image])[0]
        finally:
            handle.remove()
    roi, size = model.roi_heads, captured["image_size"]
    bench.require(captured["logits"].shape[1] == 2, "Expected one foreground class")
    if len(captured["proposals"][0]):
        decoded = roi.box_coder.decode(captured["regression"], captured["proposals"])
        boxes = box_ops.clip_boxes_to_image(decoded, size)[:, 1, :]
    else:
        boxes = image.new_empty((0, 4))
    scores = captured["logits"].softmax(-1)[:, 1]
    keep = torch.where(scores > roi.score_thresh)[0]
    keep = keep[box_ops.remove_small_boxes(boxes[keep], min_size=1e-2)]
    boxes, scores = boxes[keep], scores[keep]
    if verify_native:
        nms = box_ops.batched_nms(boxes, scores, torch.ones_like(scores, dtype=torch.int64), roi.nms_thresh)
        nms = nms[:roi.detections_per_img]
        torch.testing.assert_close(resize_boxes(boxes[nms], size, image.shape[-2:]),
                                   native["boxes"], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(scores[nms], native["scores"], rtol=1e-6, atol=1e-7)
    original_size = (int(row["height"]), int(row["width"]))
    original_boxes = resize_boxes(boxes, size, original_size).cpu().tolist()
    # Compute labels after the native inference path. They never enter head inputs.
    ground_truth = row.get("gt_boxes", [])
    overlaps = box_iou_matrix(original_boxes, ground_truth)
    targets = overlaps.max(axis=1) if len(ground_truth) else np.zeros(len(boxes), dtype=np.float32)
    indices = np.arange(len(boxes))
    if training_limit is not None:
        bench.require(row["split"] == "train", "Never select validation RoIs using their GT quality")
        indices = stratified_rois(targets, training_limit, int(_key(seed, row["sample_id"])[:8], 16))
    chosen = boxes[torch.as_tensor(indices, dtype=torch.long, device=boxes.device)]
    if len(chosen):
        pooled = roi.box_roi_pool(features, [chosen], [size])
        visual = roi.box_head(pooled)
        bench.require(visual.shape[1] == 1024, "Unexpected frozen RoI feature dimension")
        x = torch.cat([visual, geometry(chosen, size)], dim=1).cpu().float()
    else:
        x = torch.empty((0, FEATURES), dtype=torch.float32)
    bench.require(bool(torch.isfinite(x).all()), "Nonfinite quality features")
    selected_boxes = [original_boxes[i] for i in indices]
    record = {key: row.get(key) for key in ("sample_id", "video_id", "source_id", "component_uid",
                                           "centre_frame", "width", "height")}
    record.update(gt_boxes=ground_truth, split=row.get("split", "inference"))
    record.update(case_id=row.get("case_id", "monitor"),
        candidate_boxes=selected_boxes, class_scores=scores.cpu().numpy()[indices].tolist(),
        native_boxes=resize_boxes(native["boxes"], image.shape[-2:], original_size).cpu().tolist(),
        native_scores=native["scores"].cpu().tolist(), native_output_parity_verified=verify_native)
    return x, torch.as_tensor(targets[indices], dtype=torch.float32), record


def _manifest(rows):
    fields = ["sample_id", "video_id", "source_id", "component_uid", "centre_frame", "width",
              "height", "gt_boxes", "split", "case_id"]
    return [{key: r[key] for key in fields} for r in rows.to_dict("records")]


def prepare(project_root, suite_root, analysis_root, output_root, *, device="cuda",
            cache_config=None, head_config=None, review_stage=None, image_root_override=None):
    """Read the frozen comparison; create independent feature/run identities."""
    bench.require(LOADED_SHA == bench.rf.file_hash(__file__), "Quality helper changed; reload setup before planning")
    project, suite, analysis, root = map(lambda p: Path(p).resolve(),
                                        (project_root, suite_root, analysis_root, output_root))
    bench.require(root.is_relative_to(project / "notebooks/work"), "Keep outputs under notebooks/work")
    cache = deepcopy(CACHE_DEFAULTS) | (cache_config or {})
    head = deepcopy(HEAD_DEFAULTS) | (head_config or {})
    bench.require(set(cache) == set(CACHE_DEFAULTS) and set(head) == set(HEAD_DEFAULTS), "Unknown config keys")
    for key in ("train_frames_per_source", "monitor_frames_per_source", "train_rois_per_frame", "shard_frames"):
        bench.require(isinstance(cache[key], int) and cache[key] > 0, "Invalid cache setting: " + key)
    for key in ("hidden", "batch", "max_epochs", "patience"):
        bench.require(isinstance(head[key], int) and head[key] > 0, "Invalid head setting: " + key)
    bench.require(head["lr"] > 0 and head["weight_decay"] >= 0 and head["smooth_l1_beta"] > 0,
                  "Invalid optimizer/loss settings")
    device = str(torch.device(device))
    if device.startswith("cuda"):
        bench.require(torch.cuda.is_available(), "CUDA unavailable; choose CPU explicitly")
    config = json.loads((suite / "suite_config.json").read_text("utf-8"))["config"]
    pin = json.loads((suite / "dataset_pin.json").read_text("utf-8"))
    frames = bench.relocate_images(bench.data.load_manifest(suite / "frame_manifest.csv"), image_root_override)
    bench.require(config["precision"] == "fp32", "This experiment extends the existing FP32 baseline")
    source = Path(json.loads((analysis / "comparison_provenance.json").read_text("utf-8"))["sources"]["fasterrcnn_mobile"])
    audit = compat.audit_model(source, "fasterrcnn_mobile", frames, pin, config)
    ledger_path = project / pin["reference"] / "data/image_index.json"
    ledger = json.loads(ledger_path.read_text("utf-8"))
    runtime = bench.runtime()
    hardware = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "CPU"
    feature_identity = dict(schema=1, checkpoint_sha256=audit["best_sha256"], config=config,
        image_ledger_sha256=bench.rf.file_hash(ledger_path), feature_dim=FEATURES, dtype="float32",
        device=device, hardware=hardware, packages=runtime["packages"], cuda=runtime["cuda"],
        tf32=bool(torch.backends.cuda.matmul.allow_tf32), cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        feature_code={name: bench.rf.digest(inspect.getsource(value)) for name, value in
                      (("extract_frame", extract_frame), ("geometry", geometry),
                       ("stratified_rois", stratified_rois), ("balanced_frames", balanced_frames))},
        dependencies={"stage": bench.rf.file_hash(stage.__file__), "benchmark": bench.rf.file_hash(bench.__file__)})
    feature_id = bench.rf.digest(feature_identity)
    feature_root = root / "features" / feature_id[:16]
    bench.rf.guard_config(feature_root / "identity.json", feature_identity)
    pools = {}
    selections = {
        "train": balanced_frames(frames, "train", cache["train_frames_per_source"], cache["seed"]),
        "monitor": balanced_frames(frames, "val", cache["monitor_frames_per_source"], cache["seed"] + 1),
    }
    bench.require(selections["monitor"].groupby("source_id").num_chimps.sum().gt(0).all(),
                  "Validation monitor needs labelled chimps in both sources; increase its frame cap")
    if review_stage is not None:
        review_identity = json.loads((Path(review_stage) / "identity.json").read_text("utf-8"))
        bench.require(review_identity["checkpoint_sha256"] == audit["best_sha256"], "Review checkpoint differs")
        lookup = frames.set_index("sample_id", drop=False)
        review_rows = []
        for item in review_identity["frames"]:
            row = lookup.loc[item["sample_id"]].to_dict()
            bench.require(row["split"] == "val" and row["gt_boxes"] == item["gt_boxes"], "Review labels/split differ")
            row["case_id"] = item["case_id"]
            review_rows.append(row)
        selections["review"] = pd.DataFrame(review_rows)
    train_components = set(selections["train"].component_uid)
    for name, rows in selections.items():
        rows = rows.copy()
        if "case_id" not in rows:
            rows["case_id"] = name
        if name != "train":
            bench.require(train_components.isdisjoint(rows.component_uid), "Recording leakage into training")
        pool_identity = dict(feature_id=feature_id, name=name, frames=_manifest(rows),
            image_hashes={r.sample_id: ledger[r.sample_id] for r in rows.itertuples()},
            training_limit=cache["train_rois_per_frame"] if name == "train" else None,
            seed=cache["seed"], shard_frames=cache["shard_frames"])
        pool_id = bench.rf.digest(pool_identity)
        directory = feature_root / (name + "_" + pool_id[:12])
        bench.rf.guard_config(directory / "identity.json", pool_identity)
        saved = rows.copy()
        for column in bench.data.ARRAY_COLUMNS:
            saved[column] = saved[column].map(json.dumps)
        stage._write_csv(saved, directory / "frames.csv")
        pools[name] = dict(id=pool_id, directory=str(directory), identity=pool_identity, rows=rows)
    # Changing head settings reuses frozen features, but starts a distinct head run.
    evaluator = Path(__file__).with_name("box_quality_evaluation.py")
    run_identity = dict(schema=1, architecture="refined_roi1024_geometry6_layernorm_mlp_sigmoid_v1",
        checkpoint_sha256=audit["best_sha256"], train_pool=pools["train"]["id"],
        monitor_pool=pools["monitor"]["id"], config=head, device=device, hardware=hardware,
        helper_sha256=bench.rf.file_hash(__file__), evaluator_sha256=bench.rf.file_hash(evaluator),
        selection="monitor_equal_source_AP50_95_quality_cluster_score", frozen_detector=True,
        paper="https://arxiv.org/abs/1807.11590")
    run_id = bench.rf.digest(run_identity)
    run_dir = root / "runs" / run_id[:16]
    bench.rf.guard_config(run_dir / "identity.json", run_identity)
    write_json(dict(source_checkpoint=str(source / "best.pt"), audit=audit, dataset_pin=pin,
        suite_root=str(suite), feature_root=str(feature_root),
        pools={k: v["directory"] for k, v in pools.items()}), run_dir / "provenance.json")
    return dict(project=project, suite=suite, analysis=analysis, root=root, source=source,
        frames=frames, pin=pin, config=config, cache_config=cache, head_config=head,
        device=device, audit=audit, pools=pools, run_id=run_id, run_dir=run_dir,
        feature_identity=feature_identity)


def load_base(context):
    with torch.random.fork_rng(devices=[]):
        adapter, _, audit = compat.load_selected(context["source"], "fasterrcnn_mobile",
            context["frames"], context["pin"], context["config"], device=context["device"])
    bench.require(audit["best_sha256"] == context["audit"]["best_sha256"], "Base checkpoint changed")
    adapter.model.eval().requires_grad_(False)
    return adapter


def check_implementation(context):
    """Reject stale notebook plans after edits to feature/training/scoring code."""
    identity = json.loads((context["run_dir"] / "identity.json").read_text("utf-8"))
    bench.require(LOADED_SHA == bench.rf.file_hash(__file__) == identity["helper_sha256"] and
        bench.rf.file_hash(Path(__file__).with_name("box_quality_evaluation.py")) == identity["evaluator_sha256"],
        "Quality implementation changed; reload setup and rerun planning for a new run")


def pool_chunks(pool):
    size = pool["identity"]["shard_frames"]
    return [(i // size, pool["rows"].iloc[i:i + size].reset_index(drop=True))
            for i in range(0, len(pool["rows"]), size)]


def _chunk_path(pool, index):
    return Path(pool["directory"]) / "shards" / f"chunk_{index:05d}.pt"


def cache_status(context):
    return pd.DataFrame([dict(pool=name, frames=len(pool["rows"]),
        chunks=len(pool_chunks(pool)), saved_chunks=sum(_chunk_path(pool, i).is_file()
                                                     for i, _ in pool_chunks(pool)),
        complete=all(_chunk_path(pool, i).is_file() and _chunk_path(pool, i).with_suffix(".json").is_file()
                     for i, _ in pool_chunks(pool)))
        for name, pool in context["pools"].items()])


def extract_caches(context, names=("train", "monitor")):
    """Commit one shard at a time; interrupted incomplete shards replay safely."""
    check_implementation(context)
    names = list(names)
    bench.require(names and set(names) <= set(context["pools"]), "Unknown cache pool")
    for name in names:
        pool = context["pools"][name]
        bench.require(_manifest(pool["rows"]) == pool["identity"]["frames"], "Planned feature labels/frames changed")
    work = [(name, i, rows) for name in names for i, rows in pool_chunks(context["pools"][name])
            if not _chunk_path(context["pools"][name], i).is_file()]
    if not work:
        print("Selected frozen-feature caches already exist; no detector loading.")
        return cache_summary(context, names)
    adapter = load_base(context)
    try:
        for name, index, rows in tqdm(work, desc="Feature shards", unit="shard"):
            pool = context["pools"][name]
            dataset = bench.Frames(rows, context["config"]["resolution"], flip=0.)
            xs, ys, weights, records = [], [], [], []
            offset = 0
            for j, row in enumerate(rows.to_dict("records")):
                expected = pool["identity"]["image_hashes"][row["sample_id"]]
                bench.require(bench.rf.file_hash(row["image_path"]) == expected,
                              "JPEG differs from frozen ledger: " + row["sample_id"])
                x, y, record = extract_frame(adapter, dataset[j][0], row,
                    training_limit=pool["identity"]["training_limit"], seed=pool["identity"]["seed"])
                record.update(start=offset, end=offset + len(x))
                offset += len(x)
                xs.append(x); ys.append(y)
                weights.append(torch.full((len(x),), 1 / max(len(x), 1)))
                records.append(record)
            payload = dict(pool_id=pool["id"], features=torch.cat(xs), targets=torch.cat(ys),
                weights=torch.cat(weights), records=records)
            path = _chunk_path(pool, index)
            save_tensor(payload, path)
            write_json(dict(pool_id=pool["id"], sha256=bench.rf.file_hash(path),
                            frames=len(records), rois=offset), path.with_suffix(".json"))
    finally:
        del adapter
        gc.collect()
        if context["device"].startswith("cuda"):
            torch.cuda.empty_cache()
    return cache_summary(context, names)


def load_chunk(pool, index, *, verify=False):
    path = _chunk_path(pool, index)
    if not path.is_file():
        raise FileNotFoundError("Feature cache incomplete: " + str(path))
    sidecar = path.with_suffix(".json")
    if sidecar.is_file() and verify:
        meta = json.loads(sidecar.read_text("utf-8"))
        bench.require(meta["sha256"] == bench.rf.file_hash(path), "Feature shard checksum differs")
    data = torch.load(path, map_location="cpu", weights_only=True)
    bench.require(data["pool_id"] == pool["id"], "Feature shard pool differs")
    size = pool["identity"]["shard_frames"]
    scheduled = pool["rows"].iloc[index * size:(index + 1) * size].sample_id.tolist()
    bench.require([r["sample_id"] for r in data["records"]] == scheduled, "Feature frame schedule differs")
    expected = pool["identity"]["frames"][index * size:(index + 1) * size]
    for record, item in zip(data["records"], expected, strict=True):
        bench.require(all(record[key] == value for key, value in item.items()), "Cached feature labels/metadata differ")
    bench.require(data["features"].shape == (len(data["targets"]), FEATURES), "Invalid feature shape")
    if verify and not sidecar.is_file():
        write_json(dict(pool_id=pool["id"], sha256=bench.rf.file_hash(path),
                        frames=len(data["records"]), rois=len(data["targets"])), sidecar)
    return data


def cache_summary(context, names=None):
    output = []
    for name in names or context["pools"]:
        pool = context["pools"][name]
        for index, _ in pool_chunks(pool):
            if not _chunk_path(pool, index).is_file():
                continue
            data = load_chunk(pool, index, verify=True)
            targets = data["targets"].numpy()
            output.append(dict(pool=name, chunk=index, frames=len(data["records"]), rois=len(targets),
                bytes=_chunk_path(pool, index).stat().st_size,
                IoU_0_25=int((targets < .25).sum()), IoU_25_50=int(((targets >= .25) & (targets < .5)).sum()),
                IoU_50_75=int(((targets >= .5) & (targets < .75)).sum()), IoU_75_100=int((targets >= .75).sum())))
    frame = pd.DataFrame(output)
    if not frame.empty:
        label = "_".join(names or context["pools"])
        stage._write_csv(frame, context["run_dir"] / ("cache_inventory_" + label + ".csv"))
    return frame


def _epochs(context):
    return sorted((context["run_dir"] / "checkpoints").glob("epoch_*.pt"))


def _checkpoint(context, path):
    result = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(result["run_id"] == context["run_id"], "Head checkpoint belongs to a different run")
    return result


def history(context):
    paths = _epochs(context)
    return pd.DataFrame(_checkpoint(context, paths[-1])["history"]) if paths else pd.DataFrame()


def best_checkpoint(context):
    paths = _epochs(context)
    if not paths:
        raise FileNotFoundError("No trained quality head. Build caches and run head training first.")
    last = _checkpoint(context, paths[-1])
    return context["run_dir"] / "checkpoints" / f"epoch_{last['best_epoch']:04d}.pt"


def load_head(context):
    check_implementation(context)
    path = best_checkpoint(context)
    saved = _checkpoint(context, path)
    with torch.random.fork_rng(devices=[]):
        head = QualityHead(context["head_config"]["hidden"])
    head.load_state_dict(saved["head"])
    return head.to(context["device"]).eval(), path


def fit(context, *, stop_after_epoch=None, session_minutes=None):
    """Train only the small quality branch; recover at committed epoch boundaries."""
    check_implementation(context)
    from . import box_quality_evaluation as evaluation
    cfg = context["head_config"]
    limit = cfg["max_epochs"] if stop_after_epoch is None else min(cfg["max_epochs"], int(stop_after_epoch))
    bench.require(limit > 0, "Epoch limit must be positive")
    existing = history(context)
    if not existing.empty and (int(existing.iloc[-1].bad_checks) >= cfg["patience"] or
                               int(existing.epoch.max()) >= limit):
        print("Requested training is already committed; reusing saved history.")
        return existing
    for name in ("train", "monitor"):
        pool = context["pools"][name]
        for index, _ in pool_chunks(pool):
            load_chunk(pool, index, verify=True)
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        head = QualityHead(cfg["hidden"]).to(context["device"])
        parameter_count = sum(p.numel() for p in head.parameters())
        optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
        paths = _epochs(context)
        completed, rows, best_epoch, best_score, bad = 0, [], 0, -float("inf"), 0
        if paths:
            last = _checkpoint(context, paths[-1])
            head.load_state_dict(last["head"])
            optimizer.load_state_dict(last["optimizer"])
            completed, rows = last["epoch"], last["history"]
            best_epoch, best_score, bad = last["best_epoch"], last["best_score"], last["bad_checks"]
        else:
            # An untrained-branch control helps distinguish learning from arbitrary reranking.
            head.eval()
            initial = evaluation.monitor(context, head)
            write_json(dict(control="untrained_quality_head", **initial), context["run_dir"] / "initial_monitor.json")
            print(f"Untrained head control: monitor mAP={initial['source_macro_AP50_95']:.2f}; "
                  f"AP75={initial['source_macro_AP75']:.2f}")
        for epoch in range(completed + 1, limit + 1):
            if bad >= cfg["patience"] or (session_minutes is not None and
                    time.perf_counter() - started >= session_minutes * 60):
                break
            head.train()
            epoch_started = time.perf_counter()
            generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
            chunks = pool_chunks(context["pools"]["train"])
            order = torch.randperm(len(chunks), generator=generator).tolist()
            loss_sum = weight_sum = 0.
            for chunk_index in tqdm(order, desc=f"Quality epoch {epoch}", unit="shard"):
                data = load_chunk(context["pools"]["train"], chunk_index)
                permutation = torch.randperm(len(data["targets"]), generator=generator)
                for batch in permutation.split(cfg["batch"]):
                    x = data["features"][batch].to(context["device"])
                    target = data["targets"][batch].to(context["device"])
                    weights = data["weights"][batch].to(context["device"])
                    predicted = head(x)
                    raw = F.smooth_l1_loss(predicted, target, beta=cfg["smooth_l1_beta"], reduction="none")
                    loss = (raw * weights).sum() / weights.sum()
                    bench.require(bool(torch.isfinite(loss)), "Nonfinite quality loss; last epoch remains recoverable")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                    optimizer.step()
                    loss_sum += float((raw.detach() * weights).sum())
                    weight_sum += float(weights.sum())
            train_seconds = time.perf_counter() - epoch_started
            head.eval()
            monitor = evaluation.monitor(context, head)
            score = monitor["source_macro_AP50_95"]
            improved = score > best_score + cfg["min_delta"]
            if improved:
                best_score, best_epoch, bad = score, epoch, 0
            else:
                bad += 1
            row = dict(epoch=epoch, train_loss=loss_sum / max(weight_sum, 1e-12),
                       train_seconds=train_seconds, best_epoch=best_epoch, bad_checks=bad, **monitor)
            rows.append(row)
            payload = dict(run_id=context["run_id"], epoch=epoch,
                head={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                optimizer=_cpu_tree(optimizer.state_dict()),
                best_epoch=best_epoch, best_score=best_score, bad_checks=bad, history=rows,
                base_checkpoint_sha256=context["audit"]["best_sha256"])
            save_tensor(payload, context["run_dir"] / "checkpoints" / f"epoch_{epoch:04d}.pt")
            stage._write_csv(pd.DataFrame(rows), context["run_dir"] / "history.csv")
            print(f"Epoch {epoch}: loss={row['train_loss']:.4f}; monitor mAP={score:.2f}; "
                  f"AP75={monitor['source_macro_AP75']:.2f}; best epoch={best_epoch}")
        del optimizer, head
    gc.collect()
    if context["device"].startswith("cuda"):
        torch.cuda.empty_cache()
    result = history(context)
    if not result.empty:
        write_json(dict(run_id=context["run_id"], completed_epochs=int(result.epoch.max()),
            best_checkpoint=str(best_checkpoint(context)),
            finished=bad >= cfg["patience"] or int(result.epoch.max()) >= cfg["max_epochs"],
            frozen_detector=True, trained_parameters=parameter_count),
            context["run_dir"] / "status.json")
    return result


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


LOADED_SHA = bench.rf.file_hash(__file__)
