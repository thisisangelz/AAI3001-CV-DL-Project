"""Frozen MobileNet evaluation on manually reviewed ChimpBehave frames.

No optimizer, training, downloads, or writes to reference experiments. New image,
prediction, and diagnostic caches belong to a fingerprinted external-test run.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from fractions import Fraction
import gc
import json
from pathlib import Path
import sqlite3

import av
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm

from . import detector_benchmark as bench, detector_compat as compat
from .chimpbehave_review import ChimpBehaveReviewCatalog, FRIEND1, FRIEND2
from .comparison import detection_ap, detection_counts
from .pilot import atomic_json, atomic_write, rng_state, restore_rng

EXPECTED_CONTROL_SHA256 = "17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d"
CONFIRMATION = "User confirmed on 2026-11-21 that every visible chimp was checked in the intended evaluation frames."
KEY = "fasterrcnn_mobile"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fingerprint(rows):
    return bench.rf.digest(rows.drop(columns=[c for c in ("image_path", "video_path") if c in rows]).to_dict("records"))


def _save_rows(rows, path):
    saved = rows.copy()
    saved["gt_boxes"] = saved.gt_boxes.map(json.dumps)
    atomic_write(path, lambda p: saved.to_csv(p, index=False, lineterminator="\n"))


def _boxes_valid(boxes, width, height):
    return all(len(b) == 4 and np.isfinite(b).all() and 0 <= b[0] < b[2] <= width
               and 0 <= b[1] < b[3] <= height for b in boxes)


def annotation_rows(catalog, frozen_build, friend1_scope="edited_frames", stride=1):
    """Promote only the declared reviewed scope; remove ambiguous shared endpoints.

    The user's session confirmation supplies completeness beyond the legacy JSON
    flags. The JSON itself and the master dataset's approval/split flags stay intact.
    """
    bench.require(friend1_scope in {"edited_frames", "export_approved_frames", "all_clip_frames"},
                  "Unknown Friend 1 scope")
    bench.require(isinstance(stride, int) and stride >= 1, "Stride must be a positive integer")
    bench.require(catalog.build.resolve() == Path(frozen_build).resolve(),
                  "CURRENT differs from the control's frozen build; review the reference deliberately")
    with closing(sqlite3.connect((catalog.build / "manifest.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        metadata = {r["video_uid"]: dict(r) for r in db.execute("""
            SELECT v.video_uid, v.video_sha256, s.component_uid
            FROM videos v JOIN split_assignments s USING(source_group)
            WHERE v.source_id='chimpbehave'""")}
    rows = []
    for vid in tqdm(catalog.video_ids, desc="Read reviewed annotations"):
        video = catalog.videos[vid]
        dataset, sources, details = catalog.load_video(vid)
        reviewer = "Friend 2" if vid in catalog.tasks else "Friend 1"
        source = sources[FRIEND2 if reviewer == "Friend 2" else FRIEND1]
        if reviewer == "Friend 2" or friend1_scope == "all_clip_frames":
            selected = range(video["frame_count"])
        else:
            selected = details["patch_frames" if friend1_scope == "edited_frames" else "approved_frames"]
        info = metadata[video["video_uid"]]
        parent_first = json.loads(video["extra_json"])["parent_first"]
        for index in sorted(selected):
            if index % stride:
                continue
            boxes = [list(b.xyxy) for b in source.frames[vid, index]]
            # Percentage interpolation can produce e.g. 1080.0000000000002.
            # Accept numerical roundoff only; substantive out-of-image GT fails.
            raw = np.asarray(boxes, dtype=float).reshape(-1, 4)
            limits = np.array([video["width"], video["height"]] * 2)
            bench.require(np.isfinite(raw).all() and (raw >= -1e-6).all() and (raw <= limits + 1e-6).all(),
                          f"Invalid reviewed box: {vid}/f{index:07d}")
            boxes = np.clip(raw, 0, limits).tolist()
            bench.require(_boxes_valid(boxes, video["width"], video["height"]), "Invalid reviewed box: " + vid)
            rows.append(dict(sample_id=f"external/{vid}/f{index:07d}", source_id="chimpbehave",
                video_id=video["video_uid"], native_video_id=vid, centre_frame=index,
                parent_frame=parent_first + index, recording_group=video["source_group"],
                component_uid=info["component_uid"], video_path=str(dataset.videos[vid]),
                video_sha256=info["video_sha256"], width=video["width"], height=video["height"],
                fps_num=video["fps_num"], fps_den=video["fps_den"], split="external",
                reviewer=reviewer, gt_boxes=boxes, num_chimps=len(boxes),
                annotation_basis="corrected_native" if reviewer == "Friend 1" else
                    "stored_keyframe" if details["stored_per_frame"][index] == len(boxes) else "interpolated",
                legacy_explicit_approval=index in details["approved_frames"],
                full_scene_confirmation=CONFIRMATION))
    result = pd.DataFrame(rows)
    bench.require(len(result) > 0, "The declared review scope contains no frames")
    # Inclusive native clip endpoints occasionally repeat the same parent frame.
    # Exclude ALL occurrences before inference, rather than choosing between labels.
    duplicated = result.duplicated(["recording_group", "parent_frame"], keep=False)
    excluded = result.loc[duplicated].copy()
    result = result.loc[~duplicated].sort_values(["video_id", "centre_frame"]).reset_index(drop=True)
    bench.require(not result.sample_id.duplicated().any(), "Duplicate external sample")
    return result, excluded


def fixed_sample(rows, per_source=64, seed=42):
    """Uniform frame samples within source, chosen without looking at predictions."""
    bench.require(isinstance(per_source, int) and per_source > 0, "Sample size must be positive")
    groups = []
    for source, group in rows.groupby("source_id", sort=True):
        group = group.sort_values("sample_id")
        salt = int(bench.rf.digest(source)[:8], 16)
        chosen = np.random.default_rng(seed + salt).choice(len(group), min(per_source, len(group)), replace=False)
        groups.append(group.iloc[sorted(chosen)])
    return pd.concat(groups, ignore_index=True)


def prepare(project_root, suite_root, source_dir, output_root, *, device="cuda",
            friend1_scope="edited_frames", stride=1, threshold=.5, batch_size=4,
            shard_frames=64, diagnostic_frames_per_source=64, loss_repeats=3,
            confirmation=CONFIRMATION):
    project, suite, source, output = map(lambda p: Path(p).resolve(),
                                       (project_root, suite_root, source_dir, output_root))
    bench.require(output.is_relative_to(project / "notebooks/work") and not output.is_relative_to(suite),
                  "Use a separate output folder under notebooks/work")
    bench.require(bool(confirmation.strip()), "Record the existing reviewer completeness confirmation")
    bench.require(device == "cpu" or (device == "cuda" and torch.cuda.is_available()), "Requested device is unavailable")
    bench.require(isinstance(batch_size, int) and batch_size > 0 and isinstance(shard_frames, int)
                  and shard_frames > 0 and shard_frames % batch_size == 0, "Shards must contain complete inference batches")
    bench.require(isinstance(loss_repeats, int) and loss_repeats > 0, "Loss repeats must be positive")
    bench.require(0 <= threshold <= 1, "Threshold must be within [0, 1]")
    native = read(source / "run_config.json")
    config = native["config"]
    reference = project / native["dataset"]["reference"]
    build, development, _, _ = bench.data.load_frozen_dataset(project, reference)
    pin = read(suite / "dataset_pin.json")
    audit = compat.audit_model(source, KEY, development, pin, config)
    bench.require(audit["best_sha256"] == EXPECTED_CONTROL_SHA256 and audit["best_epoch"] == 20,
                  "Expected the original selected epoch-20 control")
    bench.require(set(development.source_id) == {"chimpact", "panaf500_chimp"},
                  "Control development sources changed; recheck the external-test claim")
    catalog = ChimpBehaveReviewCatalog(project)
    external, excluded = annotation_rows(catalog, build, friend1_scope, stride)
    external["full_scene_confirmation"] = confirmation
    for name in ("video_id", "component_uid", "video_sha256"):
        bench.require(set(external[name]).isdisjoint(development[name]), "External/development overlap: " + name)
    diagnostic = dict(train_diagnostic=fixed_sample(development.loc[development.split.eq("train")], diagnostic_frames_per_source),
        val_diagnostic=fixed_sample(development.loc[development.split.eq("val")], diagnostic_frames_per_source),
        external_diagnostic=fixed_sample(external, diagnostic_frames_per_source))
    helper_names = ("mobilenet_external_evaluation", "chimpbehave_review", "viewer", "detector_benchmark",
                    "detector_compat", "comparison", "detection")
    identity = dict(schema=1, control_sha256=audit["best_sha256"], control_epoch=20,
        control_config_sha256=bench.rf.file_hash(source / "run_config.json"),
        control_history_sha256=bench.rf.file_hash(source / "history.csv"),
        build_id=build.name, dataset_pin=pin, review_inputs=catalog.fingerprints,
        merge_core_sha256=bench.rf.file_hash(project / "data/chimp_merge_v3/merge_core.py"),
        friend1_scope=friend1_scope, frame_stride=stride, completeness_confirmation=confirmation,
        external_rows_sha256=_fingerprint(external), excluded_rows_sha256=_fingerprint(excluded),
        diagnostic_rows_sha256={scope: _fingerprint(rows) for scope, rows in diagnostic.items()},
        threshold=threshold, threshold_policy="fixed_before_external_results_no_external_tuning",
        inference_config=config, inference_batch=batch_size, shard_frames=shard_frames,
        diagnostic_frames_per_source=diagnostic_frames_per_source, loss_repeats=loss_repeats,
        loss_protocol="native_training_proposals_frozen_backbone_and_normalisation_no_flip_no_updates_batch2_v1",
        duplicate_policy="exclude_all_repeated_parent_frame_occurrences_before_inference",
        jpeg_quality=95, device=device, runtime=bench.runtime(),
        helpers={name: bench.rf.file_hash(Path(__file__).with_name(name + ".py")) for name in helper_names})
    run = output / "runs" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(run / "identity.json", identity)
    external["image_path"] = [str(run / "images" / (bench.rf.digest(s)[:24] + ".jpg")) for s in external.sample_id]
    _save_rows(external, run / "external_manifest.csv")
    _save_rows(excluded, run / "excluded_shared_parent_frames.csv")
    _save_rows(development, run / "development_manifest.csv")
    atomic_json(audit, run / "control_audit.json")
    atomic_json(dict(run_directory=str(run), identity_sha256=bench.rf.digest(identity)), output / "LATEST.json")
    external.groupby("reviewer").agg(frames=("sample_id", "size"), clips=("video_id", "nunique"),
        recordings=("recording_group", "nunique"), chimp_boxes=("num_chimps", "sum")).to_csv(run / "review_counts.csv")
    context = dict(project=project, suite=suite, source=source, reference=reference, run_dir=run,
        identity=identity, audit=audit, pin=pin, config=config, device=device,
        external=external, development=development, excluded=excluded)
    context.update(diagnostic)
    context["external_diagnostic"] = external.loc[external.sample_id.isin(diagnostic["external_diagnostic"].sample_id)].reset_index(drop=True)
    for scope in ("train_diagnostic", "val_diagnostic", "external_diagnostic"):
        _save_rows(context[scope], run / (scope + "_manifest.csv"))
    return context


def check_context(context):
    bench.require(read(context["run_dir"] / "identity.json") == context["identity"], "Run identity changed")
    bench.require(bench.rf.file_hash(context["source"] / "best.pt") == context["identity"]["control_sha256"],
                  "Control checkpoint changed")
    for name, digest in context["identity"]["helpers"].items():
        bench.require(bench.rf.file_hash(Path(__file__).with_name(name + ".py")) == digest,
                      "Helper changed; rerun preparation: " + name)
    for name, digest in context["identity"]["review_inputs"].items():
        bench.require(bench.rf.file_hash(context["project"] / "data/chimp_merge_v4" / name) == digest,
                      "Review input changed; rerun preparation: " + name)
    bench.require(context["config"] == context["identity"]["inference_config"], "Configuration changed after preparation")
    bench.require(_fingerprint(context["external"]) == context["identity"]["external_rows_sha256"], "External manifest changed")
    for scope, digest in context["identity"]["diagnostic_rows_sha256"].items():
        bench.require(_fingerprint(context[scope]) == digest, "Diagnostic sample changed: " + scope)


def _image_marker(context, video_id):
    return context["run_dir"] / "image_ledgers" / (bench.rf.digest(video_id)[:24] + ".json")


def image_status(context, rows=None):
    rows = context["external"] if rows is None else rows
    ready = 0
    for vid, group in rows.groupby("video_id", sort=True):
        path = _image_marker(context, vid)
        index = read(path)["images"] if path.is_file() else {}
        ready += sum(r.sample_id in index and Path(r.image_path).is_file() for r in group.itertuples())
    return dict(ready_images=ready, required_images=len(rows), complete=ready == len(rows))


def export_images(context, *, rows=None, run=False, max_new_videos=None):
    """Sequential original-frame decode; JPEG95 matches the original frozen export.

    A committed per-video ledger permits reuse across smoke tests and full runs.
    Incomplete videos are re-decoded; committed images are hash checked on use.
    """
    check_context(context)
    rows = context["external"] if rows is None else rows
    bench.require(set(rows.sample_id) <= set(context["external"].sample_id), "Export accepts external rows only")
    if not run:
        return image_status(context, rows)
    completed = 0
    for vid, group in tqdm(list(rows.groupby("video_id", sort=True)), desc="Export reviewed JPEGs"):
        marker = _image_marker(context, vid)
        first = group.iloc[0]
        index = read(marker)["images"] if marker.is_file() else {}
        needed = {}
        for row in group.itertuples():
            path = Path(row.image_path)
            if row.sample_id in index and path.is_file():
                bench.require(bench.rf.file_hash(path) == index[row.sample_id], "Changed external JPEG: " + row.sample_id)
            else:
                needed[row.centre_frame] = row
        if not needed:
            continue
        if max_new_videos is not None and completed >= max_new_videos:
            break
        path = Path(first.video_path)
        before = path.stat()
        bench.require(bench.rf.file_hash(path) == first.video_sha256, "Changed original video: " + vid)
        found, origin = set(), None
        with av.open(str(path), mode="r") as container:
            for position, frame in enumerate(container.decode(video=0)):
                bench.require(frame.pts is not None, "Decoded frame has no timestamp")
                stamp = frame.pts * frame.time_base
                origin = stamp if origin is None else origin
                if position in needed:
                    row = needed[position]
                    bench.require(abs(float(stamp - origin - Fraction(position * row.fps_den, row.fps_num)))
                                  <= .51 * row.fps_den / row.fps_num, "Decoded timestamp/frame mismatch: " + row.sample_id)
                    bench.require((frame.width, frame.height) == (row.width, row.height), "Decoded image dimensions differ")
                    image = frame.to_image().convert("RGB")
                    atomic_write(row.image_path, lambda p: image.save(p, format="JPEG", quality=95))
                    index[row.sample_id] = bench.rf.file_hash(row.image_path)
                    found.add(position)
                if len(found) == len(needed):
                    break
        bench.require(found == set(needed), "Missing decoded frames: " + vid)
        after = path.stat()
        bench.require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "Video changed while decoding")
        atomic_json(dict(video_id=vid, video_sha256=first.video_sha256, jpeg_quality=95, images=index), marker)
        completed += 1
    return image_status(context, rows)


def _verify_images(context, rows):
    native = read(context["reference"] / "data/image_index.json") if not rows.source_id.eq("chimpbehave").all() else {}
    external_ledgers = {}
    for row in rows.itertuples():
        if row.source_id == "chimpbehave":
            if row.video_id not in external_ledgers:
                marker = _image_marker(context, row.video_id)
                bench.require(marker.is_file(), "Export external images first (section 5)")
                saved = read(marker)
                bench.require(saved["video_id"] == row.video_id and saved["video_sha256"] == row.video_sha256
                              and saved["jpeg_quality"] == 95, "Image ledger identity mismatch")
                external_ledgers[row.video_id] = saved["images"]
            index = external_ledgers[row.video_id]
        else:
            index = native
        bench.require(row.sample_id in index and Path(row.image_path).is_file(), "Missing exported image: " + row.sample_id)
        bench.require(bench.rf.file_hash(row.image_path) == index[row.sample_id], "Image hash mismatch: " + row.sample_id)


def load_control(context):
    check_context(context)
    adapter, _, _ = compat.load_selected(context["source"], KEY, context["development"],
        context["pin"], context["config"], context["device"])
    return adapter


def smoke_test(context):
    """Two reviewed images, native predictions/losses, and complete state parity."""
    rows = pd.concat([g.iloc[[len(g) // 2]] for _, g in context["external"].groupby("reviewer")], ignore_index=True)
    export_images(context, rows=rows, run=True)
    _verify_images(context, rows)
    adapter = load_control(context)
    before = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    try:
        records = bench.infer(adapter, rows, {**context["config"], "val_batch": 2}, progress=False)
        _verify_records(records, rows)
        dataset = bench.Frames(rows, context["config"]["resolution"])
        images, boxes, _ = bench.collate([dataset[i] for i in range(len(dataset))])
        targets = [{"boxes": b.to(adapter.device), "labels": torch.ones(len(b), device=adapter.device, dtype=torch.long)} for b in boxes]
        with loss_mode(adapter.model):
            bench.seed_all(42)
            losses = adapter.model(list(images.to(adapter.device)), targets)
            losses = {k: float(v) for k, v in losses.items()}
        bench.require(all(np.isfinite(v) for v in losses.values()), "Smoke test has nonfinite loss")
        bench.require(all(torch.equal(v.detach().cpu(), before[k]) for k, v in adapter.model.state_dict().items()),
                      "Smoke test changed model parameters/buffers")
        check_context(context)
        result = dict(frames=len(rows), sample_ids=rows.sample_id.tolist(), prediction_counts=[len(r["scores"]) for r in records],
            native_loss_components=losses, model_state_unchanged=True, checkpoint_unchanged=True,
            note="Interface check only; no AP, optimizer, backward pass, or test-driven tuning")
        atomic_json(result, context["run_dir"] / "smoke_test.json")
        return result
    finally:
        del adapter, before
        gc.collect()
        if context["device"] == "cuda":
            torch.cuda.empty_cache()


def _verify_records(records, rows):
    bench.require(len(records) == len(rows), "Incomplete prediction shard")
    for record, row in zip(records, rows.to_dict("records"), strict=True):
        for key in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes"):
            bench.require(record[key] == row[key], "Prediction identity/GT mismatch: " + key)
        bench.require(len(record["pred_boxes"]) == len(record["scores"]), "Unaligned prediction arrays")
        bench.require(_boxes_valid(record["pred_boxes"], row["width"], row["height"])
                      and all(np.isfinite(s) and 0 <= s <= 1 for s in record["scores"]), "Invalid prediction geometry/score")


def predict(context, scope="external", *, run=False, max_new_shards=None):
    """Resume fixed-size prediction shards; incomplete coverage is never a final score."""
    check_context(context)
    bench.require(scope in {"external", "train_diagnostic"}, "Unsupported prediction scope")
    rows = context[scope]
    size = context["identity"]["shard_frames"]
    directory = context["run_dir"] / "predictions" / scope
    records, new, adapter = [], 0, None
    try:
        for start in tqdm(range(0, len(rows), size), desc=scope, disable=not run):
            shard = rows.iloc[start:start + size].reset_index(drop=True)
            path = directory / f"{start:08d}.json"
            identity = dict(run=bench.rf.digest(context["identity"]), scope=scope, rows_sha256=_fingerprint(shard))
            if path.is_file():
                saved = read(path)
                bench.require(saved["identity"] == identity, "Stale prediction shard")
                batch_records = saved["records"]
            elif run and (max_new_shards is None or new < max_new_shards):
                _verify_images(context, shard)
                if adapter is None:
                    adapter = load_control(context)
                config = {**context["config"], "val_batch": context["identity"]["inference_batch"]}
                batch_records = bench.infer(adapter, shard, config, progress=False)
                _verify_records(batch_records, shard)
                atomic_json(dict(identity=identity, records=batch_records), path)
                new += 1
            else:
                continue
            _verify_records(batch_records, shard)
            for record, row in zip(batch_records, shard.to_dict("records"), strict=True):
                record.update({k: row[k] for k in ("recording_group", "reviewer") if k in row})
            records.extend(batch_records)
    finally:
        del adapter
        gc.collect()
        if context["device"] == "cuda":
            torch.cuda.empty_cache()
    status = dict(scope=scope, predicted_frames=len(records), required_frames=len(rows),
                  complete=len(records) == len(rows), new_shards=new)
    atomic_json(status, directory / "status.json")
    return dict(status=status, records=records)


def validation_records(context):
    """Import only full validation predictions matching the selected epoch-20 weights."""
    expected = compat.pool_fingerprint(context["development"].loc[lambda x: x.split.eq("val")].reset_index(drop=True))
    candidates = sorted((context["suite"] / "compatible_analysis_v1").glob(
        "*/models/fasterrcnn_mobile/prediction_cache/" + context["audit"]["best_sha256"] + ".json"))
    candidates.append(context["source"] / "validation_predictions.json")
    for path in candidates:
        if not path.is_file():
            continue
        saved = read(path)
        identity = saved["identity"]
        if identity.get("checkpoint") != context["audit"]["best_sha256"]:
            continue
        bench.require(identity["config"] == context["config"] and identity["samples"] == expected,
                      "Validation prediction settings/frames differ")
        bench.require(identity["code"] in compat.hash_forms(Path(bench.__file__)).values(), "Unknown validation cache code")
        return compat.validate_predictions(saved["records"], context["development"]), path
    raise FileNotFoundError("No matching epoch-20 validation cache. Generate it in the original comparison analysis first.")


def _metric_row(records, scope, group, threshold):
    row = dict(scope=scope, group=group, frames=len(records), GT=sum(len(r["gt_boxes"]) for r in records),
               **detection_counts(records, threshold))
    if any(r["gt_boxes"] for r in records):
        row.update({k: 100 * v if v >= 0 else np.nan for k, v in detection_ap(records).items()})
    else:
        row.update({k: np.nan for k in ("AP50_95", "AP50", "AP75", "AP_small", "AR100")})
    for name in ("precision50", "recall50", "F1_50", "complete_positive_frames"):
        row[name] *= 100
    return row


def report(context, *, run=False, by_recording=True):
    directory = context["run_dir"] / "reports"
    if not run:
        return {name: pd.read_csv(directory / (name + ".csv")) if (directory / (name + ".csv")).is_file()
                else pd.DataFrame() for name in ("comparison", "external_by_recording")}
    external = predict(context, "external")
    bench.require(external["status"]["complete"], "Complete external inference before reporting final metrics")
    validation, cache = validation_records(context)
    threshold = context["identity"]["threshold"]
    rows = [_metric_row([r for r in validation if r["source_id"] == source], "validation", source, threshold)
            for source in sorted({r["source_id"] for r in validation})]
    rows.append(dict(scope="validation", group="equal_source_macro", frames=len(validation),
                     **{k: float(np.mean([r[k] for r in rows])) for k in ("AP50_95", "AP50", "AP75", "AR100")}))
    rows.append(_metric_row(external["records"], "external", "all_reviewed_frames", threshold))
    for reviewer in sorted({r["reviewer"] for r in external["records"]}):
        rows.append(_metric_row([r for r in external["records"] if r["reviewer"] == reviewer], "external", reviewer, threshold))
    training = predict(context, "train_diagnostic")
    if training["status"]["complete"]:
        for source in sorted({r["source_id"] for r in training["records"]}):
            rows.append(_metric_row([r for r in training["records"] if r["source_id"] == source],
                                   "train_diagnostic_sample", source, threshold))
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / "comparison.csv", index=False)
    recording_rows = []
    if by_recording:
        for group in tqdm(sorted({r["recording_group"] for r in external["records"]}), desc="Score parent recordings"):
            recording_rows.append(_metric_row([r for r in external["records"] if r["recording_group"] == group],
                                               "external_recording", group, threshold))
    if recording_rows:
        pd.DataFrame(recording_rows).to_csv(directory / "external_by_recording.csv", index=False)
    atomic_json(dict(identity_sha256=bench.rf.digest(context["identity"]), validation_cache=str(cache),
        validation_cache_sha256=bench.rf.file_hash(cache), AP_units="percent; unsupported size AP is NaN",
        operating_metrics="greedy IoU>=0.5; threshold fixed before external evaluation",
        train_sample=training["status"], complete_external=external["status"]), directory / "report_provenance.json")
    return report(context)


@contextmanager
def loss_mode(model):
    """Use native training proposal/target sampling with frozen BN/dropout.

    Loss forwards need the detector/RPN/RoI training flags. Backbone and transform
    remain in evaluation mode; parameters, modes, buffers and RNG are preserved.
    No backward or optimizer step occurs anywhere in this module.
    """
    modes = [(m, m.training) for m in model.modules()]
    buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    rng = rng_state()
    try:
        model.eval()
        model.training = model.rpn.training = model.roi_heads.training = True
        with torch.no_grad():
            yield
    finally:
        with torch.no_grad():
            for name, buffer in model.named_buffers():
                buffer.copy_(buffers[name])
        for module, mode in modes:
            module.training = mode
        restore_rng(rng)


def loss_diagnostics(context, *, run=False, max_new_batches=None):
    """Fixed checkpoint, fixed images, no flips; repeat stochastic native samplers.

    These are NEW measurements, never a reconstructed historical val-loss curve.
    Loss means are physical-batch means weighted by image count.
    """
    check_context(context)
    directory = context["run_dir"] / "loss_diagnostics"
    jobs = []
    for scope in ("train_diagnostic", "val_diagnostic", "external_diagnostic"):
        for source, group in context[scope].groupby("source_id", sort=True):
            group = group.reset_index(drop=True)
            for repeat in range(context["identity"]["loss_repeats"]):
                for start in range(0, len(group), 2):
                    batch = group.iloc[start:start + 2].reset_index(drop=True)
                    key = dict(scope=scope, source=source, repeat=repeat, start=start,
                               rows_sha256=_fingerprint(batch), run=bench.rf.digest(context["identity"]))
                    jobs.append((key, batch, directory / "batches" / (bench.rf.digest(key)[:24] + ".json")))
    results, new, adapter = [], 0, None
    try:
        for key, batch, path in tqdm(jobs, desc="No-update loss forwards", disable=not run):
            if path.is_file():
                saved = read(path)
                bench.require(saved["identity"] == key, "Loss batch identity changed")
            elif run and (max_new_batches is None or new < max_new_batches):
                _verify_images(context, batch)
                if adapter is None:
                    adapter = load_control(context)
                dataset = bench.Frames(batch, context["config"]["resolution"], flip=0.)
                images, boxes, _ = bench.collate([dataset[i] for i in range(len(dataset))])
                targets = [{"boxes": b.to(adapter.device), "labels": torch.ones(len(b), dtype=torch.long, device=adapter.device)} for b in boxes]
                with loss_mode(adapter.model):
                    bench.seed_all(int(bench.rf.digest(key)[:8], 16))
                    losses = adapter.model(list(images.to(adapter.device)), targets)
                    values = {name: float(value) for name, value in losses.items()}
                bench.require(all(np.isfinite(v) for v in values.values()), "Nonfinite diagnostic loss")
                saved = dict(identity=key, frames=len(batch), losses={**values, "total_loss": sum(values.values())})
                atomic_json(saved, path)
                new += 1
            else:
                continue
            results.append(dict(**key, frames=saved["frames"], **saved["losses"]))
    finally:
        del adapter
        gc.collect()
        if context["device"] == "cuda":
            torch.cuda.empty_cache()
    status = dict(completed_batches=len(results), required_batches=len(jobs), complete=len(results) == len(jobs), new_batches=new)
    atomic_json(status, directory / "status.json")
    summary = []
    if status["complete"]:
        table = pd.DataFrame(results)
        names = [c for c in table if c.startswith("loss_") or c == "total_loss"]
        repeats = []
        for (scope, source, repeat), group in table.groupby(["scope", "source", "repeat"]):
            repeats.append(dict(scope=scope, source=source, repeat=repeat, frames=int(group.frames.sum()),
                **{name: float(np.average(group[name], weights=group.frames)) for name in names}))
        repeat_table = pd.DataFrame(repeats)
        for (scope, source), group in repeat_table.groupby(["scope", "source"]):
            summary.append(dict(scope=scope, source=source, frames=int(group.frames.iloc[0]), repeats=len(group),
                **{name: float(group[name].mean()) for name in names}, total_loss_repeat_std=float(group.total_loss.std(ddof=0))))
        pd.DataFrame(summary).to_csv(directory / "summary.csv", index=False)
        repeat_table.to_csv(directory / "repeat_means.csv", index=False)
    return dict(status=status, summary=pd.DataFrame(summary))


def plot_history(context):
    import matplotlib.pyplot as plt
    path = context["source"] / "history.csv"
    bench.require(bench.rf.file_hash(path) == context["identity"]["control_history_sha256"], "Control history changed")
    history = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].plot(history.epoch, history.train_loss, "o-", markersize=3, label="Historical training loss")
    axes[0].set(ylabel="Native total loss", title="Original training (augmented, sampled batches)")
    for column, label in (("chimpact_AP50_95", "ChimpACT"), ("panaf500_chimp_AP50_95", "PanAf"),
                          ("source_macro_AP50_95", "Equal-source mean")):
        axes[1].plot(history.epoch, 100 * history[column], "o-", markersize=3, label=label)
    axes[1].set(ylabel="mAP50:95 (%)", title="Original validation (no validation loss saved)")
    for axis in axes:
        axis.axvline(20, color="gray", linestyle="--", label="Selected epoch 20")
        axis.set_xlabel("Completed epoch")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    directory = context["run_dir"] / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(directory / ("original_training_history." + suffix), dpi=180)
    return fig, history


def open_viewer(context, records, video_id=None):
    """Reviewed GT and cached detections only; unprocessed frames stay unavailable."""
    from .viewer import dataset_from_manifest, prediction_source_from_records, compare_video
    bench.require(bool(records), "Run external inference before opening the prediction viewer")
    selected = {r["sample_id"] for r in records}
    rows = context["external"].loc[lambda x: x.sample_id.isin(selected)]
    videos = dict(zip(rows.video_id, rows.video_path))
    dataset = dataset_from_manifest(records, videos=videos, class_names={0: "chimpanzee"})
    source = prediction_source_from_records(records, name="Frozen MobileNet", class_names={0: "chimpanzee"})
    return compare_video(dataset=dataset, sources={source.name: source}, video_id=video_id,
        left="ground_truth", right=source.name, confidence=context["identity"]["threshold"],
        output_dir=context["run_dir"] / "viewer_exports")
