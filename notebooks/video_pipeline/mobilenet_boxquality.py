"""MobileNet quality-aware RoI CE with a pinned comparison design.

No work on import. The original seven-model helpers/checkpoints are read-only.
Only the training objective changes; inference uses an ordinary Faster R-CNN.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.ops import boxes as box_ops
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from . import detector_pipeline_audit as pipeline, detector_stage_diagnostic as stage
from .pilot import atomic_save, cpu_state, rng_state, restore_rng

ARMS = ("native_ce", "quality_ce")
DEFAULTS = dict(seed=42, max_epochs=10, learning_rate=0.0005, batch=2,
    effective_batch=16, draws_per_epoch=15264, workers=0, flip_probability=0.5,
    clip_grad=1.0, checkpoint_every_updates=100, monitor_frames_per_source=128,
    evaluation_batch=4, evaluation_shard_frames=64, lr_drop_epoch=15, lr_gamma=0.1,
    patience=5, stop_after_epoch=5, min_delta=0.001)
EXPECTED_PARENT_SHA256 = "17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d"
PROTOCOL = "mobilenet_detached_assigned_iou_soft_ce_v3"


def settings_from_control(source):
    """The original MobileNet recipe, including selection/stopping in AP units 0–1."""
    saved = json.loads((Path(source) / "run_config.json").read_text("utf-8"))
    config, model = saved["config"], saved["model"]
    keys = ("seed", "max_epochs", "effective_batch", "draws_per_epoch", "workers",
            "flip_probability", "clip_grad", "lr_drop_epoch", "lr_gamma", "patience", "stop_after_epoch", "min_delta")
    return DEFAULTS | {k: config[k] for k in keys} | dict(
        learning_rate=model["lr"], batch=model["batch"], evaluation_batch=config["val_batch"])


def is_epoch0(context):
    return context["identity"]["initialisation"]["mode"] == "pretrained_epoch0"


def selected_epoch(context, arm, *, require_finished=True):
    directory = context["run_dir"] / "models" / arm
    status_path = directory / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"{arm}: no training results yet")
    status = json.loads(status_path.read_text("utf-8"))
    committed = sorted((directory / "epochs").glob("epoch_*.pt"))
    if committed and int(committed[-1].stem.split("_")[-1]) > status["completed_epochs"]:
        raise FileNotFoundError(f"{arm}: epoch committed before sidecars were written; rerun the training cell to recover selection")
    if require_finished and not status.get("finished", False):
        raise FileNotFoundError(f"{arm}: training is unfinished; resume it before evaluating the selected best checkpoint")
    epoch = status.get("best_epoch")
    if epoch is None:
        raise FileNotFoundError(f"{arm}: no selected checkpoint yet")
    return int(epoch)


def training_arms(context):
    return tuple(context["identity"]["train_arms"])


def evaluation_methods(context):
    # The original checkpoint remains context for matched continuation studies too.
    return tuple(dict.fromkeys(("reference", context["identity"]["control_method"], *training_arms(context))))


def resolve_epoch(context, epoch=None, *, arm=None):
    if epoch == "best":
        if arm is None:
            bench.require(len(training_arms(context)) == 1, "Choose a numeric epoch for multi-arm comparisons")
            arm = training_arms(context)[0]
        return selected_epoch(context, arm)
    epoch = context["settings"]["max_epochs"] if epoch is None else epoch
    bench.require(type(epoch) is int and 1 <= epoch <= context["settings"]["max_epochs"], "Invalid evaluation epoch")
    return epoch


def comparison_metadata(context):
    """Keep a fixed historical baseline distinct from a matched continuation."""
    fixed = context["identity"]["control_method"] == "reference"
    zero = is_epoch0(context)
    return dict(control_method=context["identity"]["control_method"],
        comparison_design="matched_pretrained_training" if zero else "fixed_saved_baseline" if fixed else "matched_continuations",
        baseline_epoch=context["identity"]["parent_epoch"],
        baseline_checkpoint_sha256=context["identity"]["parent_checkpoint_sha256"],
        training_start_epoch=context["identity"]["training_start_epoch"],
        training_recipe_matches_control=zero, loss_effect_isolated=zero or not fixed,
        selection_policy="best_full_validation_source_macro_mAP" if zero else "fixed_epoch",
        interpretation=("Same reconstructed pretrained initialisation, frozen data, optimisation schedule and "
                        "full-validation checkpoint/stopping policy as the saved control; classification objective changed. "
                        "This is a single-seed historical-control comparison, subject to numerical variation."
                        if zero else "Saved baseline versus additional fine-tuning with the modified objective; "
                        "extra training and the loss change are combined." if fixed else
                        "Same-parent, same-budget native-loss and quality-loss continuations."))


def aligned_iou(predicted, target):
    """One IoU per aligned pair, rather than an unnecessary NxN matrix."""
    lt = torch.maximum(predicted[:, :2], target[:, :2])
    rb = torch.minimum(predicted[:, 2:], target[:, 2:])
    intersection = (rb - lt).clamp(min=0).prod(1)
    a = (predicted[:, 2:] - predicted[:, :2]).clamp(min=0).prod(1)
    b = (target[:, 2:] - target[:, :2]).clamp(min=0).prod(1)
    return (intersection / (a + b - intersection).clamp(min=torch.finfo(predicted.dtype).eps)).clamp(0, 1)


def quality_ce_loss(logits, quality):
    """Two-way CE with target [1-q, q]; quality is always stop-gradient."""
    bench.require(logits.ndim == 2 and logits.shape[1] == 2, "Expected background/chimp logits")
    quality = quality.detach().to(dtype=logits.dtype)
    bench.require(quality.shape == logits.shape[:1], "Quality target shape differs")
    if not len(quality):
        return logits.sum()  # differentiable zero, not mean(empty) -> NaN
    logp = F.log_softmax(logits, dim=1)
    return -((1 - quality) * logp[:, 0] + quality * logp[:, 1]).mean()


class ObservedRoIHeads(RoIHeads):
    """Native box-only training path plus detached targets and scalar diagnostics.

    Evaluation delegates to TorchVision unchanged. Both arms use this observer,
    so quality diagnostics impose the same extra training work on the control.
    No parameters, feature layers or prediction branches are added.
    """
    @classmethod
    def from_native(cls, native, arm):
        bench.require(arm in ARMS and not native.has_mask() and not native.has_keypoint(),
                      "This experiment supports box-only Faster R-CNN")
        result = cls(native.box_roi_pool, native.box_head, native.box_predictor,
            native.proposal_matcher.high_threshold, native.proposal_matcher.low_threshold,
            native.fg_bg_sampler.batch_size_per_image, native.fg_bg_sampler.positive_fraction,
            native.box_coder.weights, native.score_thresh, native.nms_thresh, native.detections_per_img)
        result.arm, result.last_diagnostics = arm, {}
        result.train(native.training)
        return result

    @torch.no_grad()
    def assigned_quality(self, regression, proposals, labels, matched, targets, image_shapes):
        n = sum(len(p) for p in proposals)
        quality = regression.new_zeros(n)
        if not n:
            return quality
        decoded = self.box_coder.decode(regression.detach(), proposals).reshape(n, 2, 4)[:, 1]
        offset = 0
        for boxes, lab, indices, target, shape in zip(proposals, labels, matched, targets, image_shapes, strict=True):
            count = len(boxes)
            positive = torch.where(lab > 0)[0]
            if len(positive):
                clipped = box_ops.clip_boxes_to_image(decoded[offset:offset + count], shape)
                gt = target["boxes"][indices[positive]]
                quality[offset + positive] = aligned_iou(clipped[positive], gt)
            offset += count
        bench.require(bool(torch.isfinite(quality).all()), "Nonfinite quality supervision")
        return quality

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            return super().forward(features, proposals, image_shapes, targets)
        bench.require(targets is not None, "Training needs GT targets")
        for target in targets:
            bench.require(target["boxes"].is_floating_point() and target["labels"].dtype == torch.int64,
                          "Invalid target dtype")
            bench.require(bool(target["labels"].eq(1).all()), "Only one chimp foreground class is supported")
        proposals, matched, labels, regression_targets = self.select_training_samples(proposals, targets)
        features = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        logits, regression = self.box_predictor(features)
        all_labels = torch.cat(labels)
        if len(all_labels):
            native_ce, box_loss = fastrcnn_loss(logits, regression, labels, regression_targets)
        else:
            native_ce, box_loss = logits.sum(), regression.sum()
        quality = self.assigned_quality(regression, proposals, labels, matched, targets, image_shapes)
        ce = native_ce if self.arm == "native_ce" else quality_ce_loss(logits, quality)
        with torch.no_grad():
            positive = all_labels > 0
            p = logits.softmax(-1)[:, 1]
            q = quality[positive]
            entropy = -(torch.special.xlogy(quality, quality) + torch.special.xlogy(1-quality, 1-quality)).sum()
            values = torch.stack([native_ce.detach(), entropy / max(len(quality), 1),
                positive.sum(), (~positive).sum(), quality.sum(), p[positive].sum(), p[~positive].sum(),
                (q < .25).sum(), ((q >= .25) & (q < .5)).sum(),
                ((q >= .5) & (q < .75)).sum(), (q >= .75).sum()]).cpu().tolist()
            self.last_diagnostics = dict(zip(("hard_CE_reference", "quality_target_entropy", "positive_rois",
                "background_rois", "quality_sum", "positive_score_sum", "background_score_sum",
                "quality_bin_0_025", "quality_bin_025_050", "quality_bin_050_075", "quality_bin_075_100"), values))
            self.last_diagnostics["training_target_entropy"] = values[1] if self.arm == "quality_ce" else 0.
        return [], {"loss_classifier": ce, "loss_box_reg": box_loss}


def install_training_objective(adapter, arm):
    before = tuple(adapter.model.state_dict())
    count = sum(p.numel() for p in adapter.model.parameters())
    adapter.model.roi_heads = ObservedRoIHeads.from_native(adapter.model.roi_heads, arm)
    bench.require(tuple(adapter.model.state_dict()) == before and sum(p.numel() for p in adapter.model.parameters()) == count,
                  "The loss adaptation changed model parameters/state keys")
    return adapter


def state_fingerprint(state):
    """Weights/buffers only; independent of checkpoint path, timings and optimiser."""
    digest = hashlib.sha256()
    for name, value in state.items():
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def validate_settings(settings):
    bench.require(set(settings) == set(DEFAULTS), "Unknown/missing training settings")
    for key in ("max_epochs", "batch", "effective_batch", "draws_per_epoch", "checkpoint_every_updates",
                "monitor_frames_per_source", "evaluation_batch", "evaluation_shard_frames", "lr_drop_epoch", "patience", "stop_after_epoch"):
        bench.require(isinstance(settings[key], int) and settings[key] > 0, key + " must be a positive integer")
    bench.require(settings["effective_batch"] % settings["batch"] == 0 and
                  settings["draws_per_epoch"] % settings["effective_batch"] == 0, "Incomplete accumulation groups")
    bench.require(isinstance(settings["workers"], int) and settings["workers"] >= 0, "Invalid worker count")
    bench.require(0 < settings["learning_rate"] and 0 < settings["clip_grad"] and 0 <= settings["flip_probability"] <= 1,
                  "Invalid LR/gradient clip/augmentation")
    bench.require(0 < settings["lr_gamma"] <= 1 and settings["min_delta"] >= 0, "Invalid LR decay/stopping delta")


def _monitor(rows, settings):
    pieces = []
    for source, group in rows.loc[rows.representative].groupby("source_id", sort=True):
        ordered = group.assign(_rank=[pipeline._rank(settings["seed"], "monitor", s) for s in group.sample_id]).sort_values("_rank")
        chosen = ordered.head(settings["monitor_frames_per_source"]).copy()
        if not chosen.gt_boxes.map(bool).any():
            positives = ordered.loc[ordered.gt_boxes.map(bool)]
            bench.require(not positives.empty, "Monitor needs at least one annotated chimp per source")
            chosen = pd.concat([chosen.iloc[:-1], positives.iloc[:1]])
        pieces.append(chosen.drop(columns="_rank"))
    return pd.concat(pieces, ignore_index=True).sort_values("sample_id").reset_index(drop=True)


def dependencies():
    from . import comparison, detection, pilot, rfdetr_baseline, rfdetr_merged_data
    paths = [Path(m.__file__) for m in (bench, compat, pipeline, stage, comparison, detection, pilot,
                                       rfdetr_baseline, rfdetr_merged_data)]
    paths += [Path(__file__), Path(__file__).with_name("mobilenet_boxquality_eval.py")]
    return {p.name: bench.rf.file_hash(p) for p in paths}


def runtime_flags():
    return dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def _epoch0_initialisation(source_identity, source, settings, weights):
    bench.require(weights is not None and Path(weights).is_file(), "Choose the original local pretrained weights file")
    weights = Path(weights).resolve()
    bench.require(bench.rf.file_hash(weights) == source_identity["weight_sha256"],
                  "Pretrained weights differ from the control's recorded initialisation")
    bench.require(source_identity["protocol"] == "controlled_square_resize_flip_native_loss_live_weights_no_ema_v1",
                  "Unsupported original control training protocol")
    bench.require(source_identity["helper_sha256"] in compat.hash_forms(Path(bench.__file__)).values(),
                  "Original control construction/training helper differs; review before reusing its control")
    bench.require(source_identity["model"] == bench.MODELS["fasterrcnn_mobile"], "Control model recipe changed")
    expected = settings_from_control(source)
    for key in expected:
        if key not in {"checkpoint_every_updates", "monitor_frames_per_source", "evaluation_shard_frames"}:
            bench.require(settings[key] == expected[key], "Epoch-0 recipe differs from saved control: " + key)
    bench.require(settings["workers"] == 0, "Exact original loader RNG replay currently requires workers=0")
    # The original factory builds on CPU, loads COCO, creates the 2-class head,
    # then transfers to the device. Reproduce that CPU RNG sequence exactly.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings["seed"])
        adapter = bench.Adapter("fasterrcnn_mobile", source_identity["config"], weight=weights,
                                pretrained=True, device="cpu")
        initial_state = cpu_state(adapter.model.state_dict())
    del adapter
    return weights, initial_state, dict(mode="pretrained_epoch0", epoch=0,
        pretrained_sha256=source_identity["weight_sha256"], seed=settings["seed"],
        model_state_sha256=state_fingerprint(initial_state),
        construction="original_detector_benchmark.Adapter; COCO load then seeded two-class predictor")


def prepare(project_root, suite_root, source, output_root, *, device="cuda", settings=None,
            audit_reference=None, image_root_override=None, expected_parent_sha256=EXPECTED_PARENT_SHA256,
            control_method="native_ce", train_arms=None, initialisation="checkpoint", pretrained_weights=None):
    """Pin the old detector pool; never follow CURRENT or rebuild source folders."""
    settings = DEFAULTS | (settings or {})
    validate_settings(settings)
    train_arms = tuple(ARMS if train_arms is None else train_arms)
    bench.require(bool(train_arms) and len(set(train_arms)) == len(train_arms) and set(train_arms) <= set(ARMS),
                  "Choose unique supported training arms")
    bench.require(control_method in {"reference", "native_ce"}, "Unknown control method")
    bench.require(control_method == "reference" or control_method in train_arms,
                  "A matched native control must be included in the training arms")
    project, suite, source, output = map(lambda p: Path(p).resolve(), (project_root, suite_root, source, output_root))
    bench.require(output.is_relative_to(project / "notebooks/work"), "Use this notebook's artifacts under notebooks/work")
    bench.require(not output.is_relative_to(suite) and not suite.is_relative_to(output), "Keep outputs separate from comparison inputs")
    frames = bench.data.load_manifest(suite / "frame_manifest.csv")
    frames = bench.relocate_images(frames, image_root_override)
    pin = json.loads((suite / "dataset_pin.json").read_text("utf-8"))
    source_identity = json.loads((source / "run_config.json").read_text("utf-8"))
    parent_config = source_identity["config"]
    bench.require(parent_config["precision"] == "fp32", "This experiment is explicitly FP32")
    audit = compat.audit_model(source, "fasterrcnn_mobile", frames, pin, parent_config)
    if expected_parent_sha256 is not None:
        bench.require(audit["best_sha256"] == expected_parent_sha256, "Selected baseline changed; review SOURCE_DIR and expected hash")
    bench.require(set(frames.source_id) == {"chimpact", "panaf500_chimp"}, "Expected the frozen two-source detector pool")
    train, val = (frames.loc[frames.split.eq(s)].reset_index(drop=True) for s in ("train", "val"))
    bench.require(set(train.component_uid).isdisjoint(val.component_uid), "Recording component leakage")
    bench.require(initialisation in {"checkpoint", "pretrained_epoch0"}, "Unknown initialisation mode")
    initial_state, weights = None, None
    if initialisation == "pretrained_epoch0":
        bench.require(control_method == "reference", "Epoch-0 experiment compares with the saved original control")
        weights, initial_state, initial_identity = _epoch0_initialisation(source_identity, source, settings, pretrained_weights)
    else:
        initial_identity = dict(mode="checkpoint", epoch=audit["best_epoch"], checkpoint_sha256=audit["best_sha256"])
    if audit_reference is not None:
        audit_reference = Path(audit_reference).resolve()
        original = json.loads((audit_reference / "identity.json").read_text("utf-8"))
        status = json.loads((audit_reference / "status.json").read_text("utf-8"))
        bench.require(status["complete"] and original["checkpoint_sha256"] == audit["best_sha256"], "12F reference is incomplete or uses different weights")
        lookup = frames.set_index("sample_id").to_dict("index")
        selected = []
        for expected in original["frames"]:
            row = lookup[expected["sample_id"]] | {"sample_id": expected["sample_id"]}
            for key in ("source_id", "video_id", "centre_frame", "component_uid", "split", "width", "height", "gt_boxes"):
                bench.require(row[key] == expected[key], "12F reference labels differ: " + key)
            selected.append(row | expected)
        audit_rows, audit_settings = pd.DataFrame(selected), original["settings"]
        audit_origin = dict(directory=str(audit_reference), report_id=bench.rf.digest(original))
    else:
        audit_settings = deepcopy(pipeline.DEFAULTS)
        audit_rows, _ = pipeline.select_frames(frames, audit_settings)
        audit_origin = dict(directory=None, report_id=None)
    monitor = _monitor(audit_rows, settings)
    ledger_path = project / pin["reference"] / "data/image_index.json"
    ledger = json.loads(ledger_path.read_text("utf-8"))
    if audit_reference is not None:
        bench.require(bench.rf.file_hash(ledger_path) == original["image_ledger_sha256"],
                      "JPEG ledger differs from the diagnosed 12F baseline")
    bench.require(set(frames.sample_id) <= set(ledger), "Frozen JPEG ledger is incomplete")
    device = str(torch.device(device))
    if device.startswith("cuda"):
        bench.require(torch.cuda.is_available(), "CUDA unavailable; explicitly choose device='cpu'")
    runtime = bench.runtime()
    fixed_baseline = control_method == "reference"
    zero = initialisation == "pretrained_epoch0"
    identity = dict(schema=3, protocol=PROTOCOL, settings=settings, parent_config=parent_config,
        control_method=control_method, train_arms=list(train_arms),
        initialisation=initial_identity, training_start_epoch=initial_identity["epoch"],
        comparison_design="matched_pretrained_training" if zero else "fixed_saved_baseline" if fixed_baseline else "matched_continuations",
        parent_checkpoint_sha256=audit["best_sha256"], parent_epoch=audit["best_epoch"], parent_signature=audit["signature"],
        pool_sha256=compat.pool_fingerprint(frames), image_ledger_sha256=bench.rf.file_hash(ledger_path),
        audit_samples_sha256=bench.rf.digest(audit_rows.drop(columns=["image_path", "video_path"]).to_dict("records")),
        monitor_samples=monitor.sample_id.tolist(), audit_settings=audit_settings, code=dependencies(),
        packages=runtime["packages"], cuda=runtime["cuda"], device=device, numeric_flags=runtime_flags(),
        hardware=torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else "CPU",
        optimiser="fresh_SGD_momentum_0.9_weight_decay_0.0001_" + ("StepLR_as_control" if zero else "constant_lr"),
        selection=("best_full_validation_source_macro_mAP; original_early_stopping_policy" if zero else
                   "fixed_saved_baseline_vs_fixed_finetuning_epoch_primary; best_monitor_chimpact_AP75_auxiliary"
                   if fixed_baseline else "matched_fixed_epoch_primary; best_monitor_chimpact_AP75_auxiliary"),
        subset_sha256={name: compat.pool_fingerprint(rows) for name, rows in
                       (("train", train), ("val", val), ("monitor", monitor), ("audit_rows", audit_rows))},
        quality_target="detached_clipped_refined_box_IoU_with_assigned_GT; background_zero")
    identity = json.loads(json.dumps(identity))  # break aliases to mutable settings
    run_id = bench.rf.digest(identity)
    directory = output / "runs" / run_id[:16]
    bench.rf.guard_config(directory / "run_config.json", identity)
    snapshot = directory / "initialisation" / "epoch_0000.pt" if zero else None
    if zero:
        if snapshot.is_file():
            previous = torch.load(snapshot, map_location="cpu", weights_only=True)
            bench.require(previous["run_id"] == run_id and state_fingerprint(previous["model"]) == initial_identity["model_state_sha256"],
                          "Epoch-0 initial snapshot differs")
        else:
            atomic_save(dict(run_id=run_id, model=initial_state, **initial_identity), snapshot)
        del initial_state
    stage._write_json(dict(parent_source=str(source), parent_audit=audit, dataset_pin=pin,
                          audit_reference=audit_origin, image_ledger=str(ledger_path),
                          pretrained_weights=str(weights) if weights else None,
                          initial_snapshot=str(snapshot) if snapshot else None), directory / "provenance.json")
    (directory / "inputs").mkdir(exist_ok=True)
    for name, rows in (("train", train), ("validation", val), ("monitor", monitor), ("audit", audit_rows)):
        input_snapshot = rows.copy()
        for column in bench.data.ARRAY_COLUMNS:
            input_snapshot[column] = input_snapshot[column].map(json.dumps)
        stage._write_csv(input_snapshot, directory / "inputs" / (name + "_frames.csv"))
    return dict(project=project, suite=suite, source=source, root=output, run_dir=directory, run_id=run_id,
        identity=identity, settings=deepcopy(settings), config=deepcopy(parent_config), audit=audit, pin=pin, device=device,
        frames=frames, train=train, val=val, monitor=monitor, audit_rows=audit_rows, audit_settings=audit_settings,
        audit_reference=audit_reference, ledger=ledger, pretrained_weights=weights, initial_snapshot=snapshot)


def check_context(context):
    bench.require(bench.rf.digest(context["identity"]) == context["run_id"], "Experiment identity was mutated")
    bench.require(context["identity"]["code"] == dependencies(), "Implementation changed; reload and prepare a new experiment")
    bench.require(context["settings"] == context["identity"]["settings"], "Training settings changed after planning")
    bench.require(context["config"] == context["identity"]["parent_config"] and context["device"] == context["identity"]["device"],
                  "Inference settings/device changed after planning")
    bench.require(runtime_flags() == context["identity"]["numeric_flags"], "Torch numerical settings changed after planning")
    bench.require(compat.pool_fingerprint(context["frames"]) == context["identity"]["pool_sha256"], "Frozen frame/GT pool changed")
    for name, fingerprint in context["identity"]["subset_sha256"].items():
        bench.require(compat.pool_fingerprint(context[name]) == fingerprint, "Prepared frame subset changed: " + name)
    bench.require(bench.rf.file_hash(context["source"] / "best.pt") == context["identity"]["parent_checkpoint_sha256"], "Parent checkpoint changed")
    if is_epoch0(context):
        bench.require(bench.rf.file_hash(context["pretrained_weights"]) == context["identity"]["initialisation"]["pretrained_sha256"],
                      "Pretrained initialisation file changed")


class VerifiedFrames(bench.Frames):
    """Reuse RGB/resize/flip code, verifying each JPEG when first used or changed."""
    def __init__(self, rows, resolution, *, ledger, **kwargs):
        super().__init__(rows, resolution, **kwargs)
        self.ledger, self.verified = ledger, {}

    def __getitem__(self, draw):
        row = self.rows[self.indices[draw]]
        path = Path(row["image_path"])
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if self.verified.get(str(path)) != stamp:
            bench.require(bench.rf.file_hash(path) == self.ledger[row["sample_id"]], "Frozen JPEG changed: " + row["sample_id"])
            self.verified[str(path)] = stamp
        return super().__getitem__(draw)


def build_adapter(context, *, arm=None, state=None, training=False):
    device = torch.device(context["device"])
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        adapter = bench.Adapter("fasterrcnn_mobile", context["config"], pretrained=False, device=str(device))
    if state is None:
        if training and is_epoch0(context):
            saved = torch.load(context["initial_snapshot"], map_location="cpu", weights_only=True)
            bench.require(saved["run_id"] == context["run_id"] and
                          state_fingerprint(saved["model"]) == context["identity"]["initialisation"]["model_state_sha256"],
                          "Epoch-0 model snapshot differs")
        else:
            saved = torch.load(context["source"] / "best.pt", map_location="cpu", weights_only=False)
            bench.require(saved["epoch"] == context["identity"]["parent_epoch"], "Parent epoch differs")
        state = saved["model"]
    adapter.model.load_state_dict(state, strict=True)
    if training:
        install_training_objective(adapter, arm)
        adapter.model.train()
    else:
        adapter.model.eval()
    return adapter


def checkpoint_path(context, arm, epoch):
    epoch = resolve_epoch(context, epoch, arm=arm)
    bench.require(arm in ARMS and isinstance(epoch, int) and epoch > 0, "Choose a trained arm and positive epoch")
    return context["run_dir"] / "models" / arm / "epochs" / f"epoch_{epoch:04d}.pt"


def _recover(context, arm):
    directory = context["run_dir"] / "models" / arm
    candidates = sorted((directory / "epochs").glob("epoch_*.pt"))
    paths = candidates[-1:] + ([directory / "last.pt"] if (directory / "last.pt").is_file() else [])
    selected = None
    for path in paths:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        bench.require(saved["run_id"] == context["run_id"] and saved["arm"] == arm, "Foreign recovery checkpoint")
        if selected is None or (saved["completed_epochs"], saved["next_draw"]) > (selected["completed_epochs"], selected["next_draw"]):
            selected = saved
    return selected


def _payload(context, arm, adapter, optimizer, progress, scheduler=None):
    return dict(schema=1, run_id=context["run_id"], arm=arm,
        model=cpu_state(adapter.model.state_dict()), optimizer=cpu_state(optimizer.state_dict()),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        rng=rng_state(), **deepcopy(progress))


def update_selection(progress, epoch, macro, settings):
    """Exactly the control's strict-best and min-delta early-stopping rules.

    macro/min_delta are fractions (0–1), while history/report AP is percent.
    Strict improvement selects a checkpoint even if it is below min_delta.
    """
    progress["best_macro"] = max(progress["best_macro"], macro)
    if epoch <= settings["stop_after_epoch"]:
        progress["selection_reference"], progress["bad_epochs"] = progress["best_macro"], 0
    elif macro >= progress["selection_reference"] + settings["min_delta"]:
        progress["selection_reference"], progress["bad_epochs"] = macro, 0
    else:
        progress["bad_epochs"] += 1
    progress["finished"] = epoch == settings["max_epochs"] or progress["bad_epochs"] >= settings["patience"]
    progress["stop_reason"] = ("early_stopping" if progress["bad_epochs"] >= settings["patience"] else
                               "max_epochs" if progress["finished"] else "session_or_manual")


def _write_sidecars(context, arm, saved, status):
    directory = context["run_dir"] / "models" / arm
    stage._write_csv(pd.DataFrame(saved["history"]), directory / "history.csv")
    zero = is_epoch0(context)
    best = max(saved["history"], key=lambda h: (h["source_macro_AP50_95"], -h["epoch"])) if saved["history"] else None
    stage._write_json(dict(arm=arm, run_id=context["run_id"], status="finished" if saved["finished"] else status,
        completed_epochs=saved["completed_epochs"], next_draw=saved["next_draw"],
        updates_in_epoch=saved["next_draw"] // context["settings"]["effective_batch"],
        draws_per_epoch=context["settings"]["draws_per_epoch"], source_epoch=context["identity"]["training_start_epoch"],
        finished=saved["finished"], stop_reason=saved["stop_reason"], bad_epochs=saved["bad_epochs"],
        best_epoch=best["epoch"] if best else None,
        best_macro_pct=best["source_macro_AP50_95"] if best else None,
        selection_scope="full_validation" if zero else "monitor"),
        directory / "status.json")
    if zero and best is not None:
        selection = dict(run_id=context["run_id"], arm=arm, epoch=best["epoch"],
            metric="source_macro_AP50_95", value_pct=best["source_macro_AP50_95"],
            scope="full_validation", finished=saved["finished"], weights_sha256=best["weights_sha256"])
        selection_path = directory / "selected_checkpoint.json"
        old = json.loads(selection_path.read_text("utf-8")) if selection_path.is_file() else {}
        if not (directory / "best.pt").is_file() or old.get("weights_sha256") != selection["weights_sha256"]:
            source = checkpoint_path(context, arm, int(best["epoch"]))
            complete = torch.load(source, map_location="cpu", weights_only=False)
            atomic_save({k: complete[k] for k in ("run_id", "arm", "model", "weights_sha256", "completed_epochs")} |
                        dict(epoch=best["epoch"], selection=selection), directory / "best.pt")
        stage._write_json(selection, selection_path)
    elif saved["history"]:
        best = max(saved["history"], key=lambda h: (h["chimpact_AP75"], -h["epoch"]))
        stage._write_json(dict(epoch=best["epoch"], monitor_chimpact_AP75=best["chimpact_AP75"],
                              auxiliary_selection=True, primary_comparison=context["identity"]["selection"]),
                          directory / "best_monitor.json")


def training_status(context):
    rows = []
    for arm in training_arms(context):
        path = context["run_dir"] / "models" / arm / "status.json"
        rows.append(json.loads(path.read_text("utf-8")) if path.is_file() else dict(arm=arm, status="not_started", completed_epochs=0, next_draw=0))
    return pd.DataFrame(rows)


def _loss_row(sums, batches):
    result = {k: v / max(batches, 1) for k, v in sums.items() if k.startswith("loss_") or k in ("hard_CE_reference", "quality_target_entropy", "training_target_entropy")}
    result["classification_excess_CE"] = result.get("loss_classifier", 0) - result.get("training_target_entropy", 0)
    positive, background = sums.get("positive_rois", 0), sums.get("background_rois", 0)
    result.update(positive_rois=positive, background_rois=background,
        mean_positive_quality=sums.get("quality_sum", 0) / max(positive, 1),
        mean_positive_score=sums.get("positive_score_sum", 0) / max(positive, 1),
        mean_background_score=sums.get("background_score_sum", 0) / max(background, 1))
    result.update({k: v for k, v in sums.items() if k.startswith("quality_bin_")})
    return result


def train(context, arm, *, to_epoch=None, session_minutes=None, stop_after_updates=None):
    """Recover at an optimiser boundary; replay at most the unsaved update block.

    Private DataLoader RNG and original draw positions preserve RoI sampling and
    per-draw flips on resume. Selected arms reset SGD at the pinned initial weights.
    Epoch-0 runs use the control's full-validation selection/early stopping and
    StepLR. Legacy continuations retain their fixed-epoch constant-LR protocol.
    """
    from . import mobilenet_boxquality_eval as evaluation
    check_context(context)
    settings = context["settings"]
    to_epoch = resolve_epoch(context, to_epoch)
    bench.require(arm in training_arms(context), "Arm is not enabled in this experiment's pinned training plan")
    bench.require(session_minutes is None or session_minutes > 0, "Session budget must be positive")
    bench.require(stop_after_updates is None or (isinstance(stop_after_updates, int) and stop_after_updates > 0), "Invalid update limit")
    directory = context["run_dir"] / "models" / arm
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "STOP").exists():
        print(f"{arm}: STOP file present; remove {directory / 'STOP'} before resuming.")
        return training_status(context)
    saved = _recover(context, arm)
    progress_keys = ("completed_epochs", "next_draw", "history", "sums", "batches", "train_active_seconds",
                     "peak_allocated_bytes", "best_macro", "selection_reference", "bad_epochs", "finished", "stop_reason")
    progress = {k: deepcopy(saved[k]) for k in progress_keys} if saved else dict(
        completed_epochs=0, next_draw=0, history=[], sums={}, batches=0, train_active_seconds=0., peak_allocated_bytes=0,
        best_macro=-1., selection_reference=-1., bad_epochs=0, finished=False, stop_reason="not_started")
    if progress["finished"] or progress["completed_epochs"] >= to_epoch:
        _write_sidecars(context, arm, progress, "target_reached")
        print(f"{arm}: epoch {to_epoch} already committed; no training needed.")
        return training_status(context)
    bench.seed_all(settings["seed"])
    adapter = build_adapter(context, arm=arm, state=saved["model"] if saved else None, training=True)
    optimizer = torch.optim.SGD(adapter.model.parameters(), lr=settings["learning_rate"], momentum=.9, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, settings["lr_drop_epoch"], gamma=settings["lr_gamma"]) if is_epoch0(context) else None
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        restore_rng(saved["rng"])
        print(f"{arm}: resuming after epoch {progress['completed_epochs']}, draw {progress['next_draw']}.")
    started, session_updates, outcome = time.perf_counter(), 0, "target_reached"
    try:
        while progress["completed_epochs"] < to_epoch and not progress["finished"]:
            epoch = progress["completed_epochs"] + 1
            native_epoch = context["identity"]["training_start_epoch"] + epoch - 1
            if progress["next_draw"] == 0:
                bench.seed_all(settings["seed"] + native_epoch)
                if is_epoch0(context):
                    # The original workers=0 DataLoader consumes one CPU base-seed
                    # draw before sampling RoIs. Emulate it once, then use a private
                    # loader generator so a mid-epoch resume consumes no extra draw.
                    torch.empty((), dtype=torch.int64).random_()
            indices = bench.draw_indices(context["train"], settings["draws_per_epoch"], settings["seed"], native_epoch,
                                         context["config"]["source_balance"])
            dataset = VerifiedFrames(context["train"], context["config"]["resolution"], ledger=context["ledger"], indices=indices,
                seed=settings["seed"], epoch=native_epoch, flip=settings["flip_probability"])
            loader = DataLoader(Subset(dataset, range(progress["next_draw"], len(indices))), batch_size=settings["batch"],
                num_workers=settings["workers"], collate_fn=bench.collate,
                generator=torch.Generator().manual_seed(settings["seed"] + native_epoch + 9371))
            adapter.model.train(); optimizer.zero_grad(set_to_none=True)
            accumulation = settings["effective_batch"] // settings["batch"]
            base_seconds, clock = progress["train_active_seconds"], time.perf_counter()
            micro = 0
            if str(context["device"]).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            bar = tqdm(loader, desc=f"{arm} training epoch {epoch}", unit="batch")
            for images, boxes, _ in bar:
                images = images.to(adapter.device)
                targets = [{"boxes": b.to(adapter.device), "labels": torch.ones(len(b), device=adapter.device, dtype=torch.int64)} for b in boxes]
                losses = adapter.model(list(images), targets)
                total = sum(losses.values())
                bench.require(bool(torch.isfinite(total)), "Nonfinite loss; last complete recovery checkpoint is preserved")
                (total / accumulation).backward()
                values = {k: float(v.detach()) for k, v in losses.items()} | adapter.model.roi_heads.last_diagnostics
                values["loss_total"] = float(total.detach())
                for key, value in values.items():
                    progress["sums"][key] = progress["sums"].get(key, 0.) + value
                progress["batches"] += 1
                micro += 1
                if micro % accumulation:
                    continue
                torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), settings["clip_grad"], error_if_nonfinite=True)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                progress["next_draw"] += settings["effective_batch"]
                session_updates += 1
                stop = ((directory / "STOP").exists() or
                    (session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes) or
                    (stop_after_updates is not None and session_updates >= stop_after_updates))
                updates = progress["next_draw"] // settings["effective_batch"]
                if hasattr(bar, "set_postfix"):
                    diagnostics = adapter.model.roi_heads.last_diagnostics
                    bar.set_postfix(loss=f"{values['loss_total']:.3f}",
                        q=f"{diagnostics['quality_sum']/max(diagnostics['positive_rois'], 1):.2f}", updates=updates)
                if stop or updates % settings["checkpoint_every_updates"] == 0 or progress["next_draw"] == len(indices):
                    bench.sync(context["device"])
                    progress["train_active_seconds"] = base_seconds + time.perf_counter() - clock
                    if str(context["device"]).startswith("cuda"):
                        progress["peak_allocated_bytes"] = max(progress["peak_allocated_bytes"], torch.cuda.max_memory_allocated())
                    atomic_save(_payload(context, arm, adapter, optimizer, progress, scheduler), directory / "last.pt")
                    _write_sidecars(context, arm, progress, "training" if not stop else "session_stop")
                if stop:
                    outcome = "session_stop"
                    return training_status(context)
            bench.require(progress["next_draw"] == len(indices), "Epoch ended inside an accumulation group")
            fingerprint = state_fingerprint(adapter.model.state_dict())
            scope = "full_validation" if is_epoch0(context) else "monitor"
            validation_started = time.perf_counter()
            monitor = evaluation.predict(context, scope, arm, epoch=epoch, adapter=adapter, weights_sha256=fingerprint, run=True)
            metrics = evaluation.ap_table(monitor["records"], arm)
            by_source = metrics.set_index("source")
            row = dict(epoch=epoch, equivalent_source_epoch=context["identity"]["training_start_epoch"] + epoch,
                draw_sequence_sha256=bench.rf.digest(indices), draws=len(indices), unique_frames=len(set(indices)),
                train_seconds=progress["train_active_seconds"], monitor_seconds=monitor["inference_seconds"] if scope == "monitor" else 0.,
                val_seconds=time.perf_counter() - validation_started, validation_scope=scope,
                learning_rate=optimizer.param_groups[0]["lr"], weights_sha256=fingerprint,
                source_macro_AP50_95=float(by_source.loc["source_macro", "AP50_95"]),
                chimpact_AP75=float(by_source.loc["chimpact", "AP75"]),
                peak_allocated_bytes=progress["peak_allocated_bytes"],
                **_loss_row(progress["sums"], progress["batches"]))
            for source in ("chimpact", "panaf500_chimp"):
                for metric in ("AP50_95", "AP50", "AP75"):
                    row[source + "_" + metric] = float(by_source.loc[source, metric])
            progress["history"].append(row)
            if scheduler is not None:
                update_selection(progress, epoch, row["source_macro_AP50_95"] / 100., settings)
                scheduler.step()
            progress.update(completed_epochs=epoch, next_draw=0, sums={}, batches=0, train_active_seconds=0., peak_allocated_bytes=0)
            path = checkpoint_path(context, arm, epoch)
            bench.require(not path.exists(), "Committed epoch exists; recover it instead of overwriting")
            payload = _payload(context, arm, adapter, optimizer, progress, scheduler)
            payload["weights_sha256"] = fingerprint
            atomic_save(payload, path)
            _write_sidecars(context, arm, progress, "target_reached" if epoch == to_epoch else "training")
            print(f"{arm}: epoch {epoch} committed; {scope} ChimpACT AP75={row['chimpact_AP75']:.2f}, "
                  f"macro mAP={row['source_macro_AP50_95']:.2f}; train {row['train_seconds']/60:.1f} min.")
            if progress["finished"]:
                print("Training finished:", progress["stop_reason"], "| selected epoch:", selected_epoch(context, arm))
    except BaseException as error:
        outcome = type(error).__name__
        stage._write_json(dict(arm=arm, run_id=context["run_id"], exception_type=outcome,
                              message=str(error), traceback=traceback.format_exc(),
                              note="Resume from last.pt or the latest committed epoch; uncommitted updates replay."), directory / "last_failure.json")
        raise
    finally:
        stage._write_json(dict(arm=arm, outcome=outcome, elapsed_seconds=time.perf_counter()-started,
                              updates_this_session=session_updates), directory / "last_session.json")
        del adapter, optimizer, scheduler
        gc.collect()
        if str(context["device"]).startswith("cuda"):
            torch.cuda.empty_cache()
    return training_status(context)


def load_selected(context, method, epoch=None):
    """Inference always builds the ordinary native architecture, never the observer."""
    if method == "reference":
        return build_adapter(context), context["identity"]["parent_checkpoint_sha256"]
    epoch = resolve_epoch(context, epoch)
    path = checkpoint_path(context, method, epoch)
    bench.require(path.is_file(), f"{method} has no committed epoch {epoch}; finish training or change EVALUATION_EPOCH")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(saved["run_id"] == context["run_id"] and saved["arm"] == method and saved["completed_epochs"] == epoch,
                  "Checkpoint identity/epoch differs")
    bench.require(state_fingerprint(saved["model"]) == saved["weights_sha256"], "Model-state checksum differs")
    return build_adapter(context, state=saved["model"]), saved["weights_sha256"]


def smoke_test(context):
    """Common training initialisation: eval parity and unchanged direct box loss.

    Models are temporary. There is no optimiser step and no training checkpoint.
    A foreground image and, when available, an annotated-empty image are used.
    """
    check_context(context)
    positive = context["train"].loc[context["train"].gt_boxes.map(bool)].iloc[:1]
    empty = context["train"].loc[~context["train"].gt_boxes.map(bool)].iloc[:1]
    rows = pd.concat([positive, empty if len(empty) else positive]).reset_index(drop=True)
    dataset = VerifiedFrames(rows, context["config"]["resolution"], ledger=context["ledger"])
    images, boxes, _ = bench.collate([dataset[i] for i in range(len(dataset))])
    original_rng = rng_state()
    native_predictions, box_gradient, native_losses = None, None, None
    reports = []
    adapter = None
    initial_state = None
    if is_epoch0(context):
        saved = torch.load(context["initial_snapshot"], map_location="cpu", weights_only=True)
        bench.require(state_fingerprint(saved["model"]) == context["identity"]["initialisation"]["model_state_sha256"],
                      "Smoke-test initial snapshot differs")
        initial_state = saved["model"]
    try:
        for arm in ("reference", *ARMS):
            adapter = build_adapter(context, arm=arm if arm in ARMS else None, state=initial_state, training=arm in ARMS)
            adapter.model.eval()
            predictions = adapter.predict(images)
            if native_predictions is None:
                native_predictions = predictions
            else:
                for (a, s), (b, t) in zip(native_predictions, predictions, strict=True):
                    torch.testing.assert_close(torch.tensor(a), torch.tensor(b))
                    torch.testing.assert_close(torch.tensor(s), torch.tensor(t))
            bench.seed_all(context["settings"]["seed"] + 997)
            adapter.model.train()
            targets = [{"boxes": b.to(adapter.device), "labels": torch.ones(len(b), device=adapter.device, dtype=torch.int64)} for b in boxes]
            losses = adapter.model(list(images.to(adapter.device)), targets)
            total = sum(losses.values())
            bench.require(bool(torch.isfinite(total)), "Smoke loss is nonfinite")
            total.backward()
            bench.require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in adapter.model.parameters()), "Nonfinite smoke gradients")
            gradient = adapter.model.roi_heads.box_predictor.bbox_pred.weight.grad.detach().cpu().clone()
            if box_gradient is None:
                box_gradient, native_losses = gradient, {k: v.detach().cpu() for k, v in losses.items()}
            else:
                torch.testing.assert_close(gradient, box_gradient, rtol=1e-4, atol=1e-6)
                for key in ("loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
                    torch.testing.assert_close(losses[key].detach().cpu(), native_losses[key], rtol=1e-4, atol=1e-6)
                if arm == "native_ce":
                    torch.testing.assert_close(losses["loss_classifier"].detach().cpu(), native_losses["loss_classifier"], rtol=1e-4, atol=1e-6)
            reports.append(dict(arm="initial_native" if is_epoch0(context) and arm == "reference" else arm,
                initialisation=context["identity"]["initialisation"]["mode"], parameters=sum(p.numel() for p in adapter.model.parameters()),
                eval_parity=True, finite_gradients=True, **{k: float(v.detach()) for k, v in losses.items()},
                **getattr(adapter.model.roi_heads, "last_diagnostics", {})))
            del adapter; adapter = None
            gc.collect()
            if str(context["device"]).startswith("cuda"):
                torch.cuda.empty_cache()
    finally:
        del adapter
        restore_rng(original_rng)
    table = pd.DataFrame(reports)
    stage._write_csv(table, context["run_dir"] / "smoke_test.csv")
    return table
