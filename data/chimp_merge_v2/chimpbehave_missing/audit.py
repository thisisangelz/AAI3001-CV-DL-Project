"""RF-DETR proposals versus ChimpBehave focal annotations, for human review.

No source annotation, split, merge approval or checkpoint is modified. Inference
caches and analysis releases are independent so matching thresholds can change
without another GPU pass. Imports are lightweight until video/model work begins.
"""
from __future__ import annotations

import collections
import contextlib
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import sys
from fractions import Fraction


INFERENCE_DEFAULTS = {
    "resolution": 640, "device": "cuda", "precision": "fp32", "batch_size": 8,
    "score_floor": 0.10, "max_detections": 100, "frame_stride": 1,
    "seed": 42, "strict_determinism": False, "expected_rfdetr_version": "1.11.2",
}
ANALYSIS_DEFAULTS = {
    "candidate_score": 0.30, "high_score": 0.50,
    "duplicate_iou": 0.85, "focal_match_iou": 0.30,
    "focal_match_containment": 0.60, "outside_max_iou": 0.10,
    "outside_max_overlap_fraction": 0.20, "focal_margin": 0.15,
    "max_focal_clipping": 0.25, "event_max_gap_seconds": 0.12,
    "event_link_iou": 0.25, "persistent_min_hits": 3,
    "persistent_min_span_seconds": 0.08,
}
PREDICTION_FIELDS = ["frame_index", "timestamp_seconds", "pts", "time_base_num", "time_base_den",
                     "width", "height", "boxes", "scores", "cap_hit"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def safe_output(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    require(path != root and path.is_relative_to(root), "Outputs must remain below chimpbehave_missing")
    return path


def configure_environment(output_root):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    for key, name in [("MPLCONFIGDIR", "matplotlib"), ("YOLO_CONFIG_DIR", "ultralytics"),
                      ("TORCH_HOME", "torch"), ("HF_HOME", "huggingface"), ("XDG_CACHE_HOME", "xdg")]:
        folder = safe_output(output_root / "library_cache" / name, output_root)
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Source packages are read-only; cache files belong in the output workspace.
    sys.dont_write_bytecode = True


def source_catalog(project_root, output_root):
    """Inventory every segment; video hashes are calculated when actually scanned."""
    configure_environment(output_root)
    import av
    project_root = Path(project_root).resolve()
    source = project_root / "data/chimpbehave"
    split_path = project_root / "data/chimp_merge_v2/inputs/split_manifest.json"
    splits = read_json(split_path)["assignments"] if split_path.exists() else {}
    labels, duplicate_count = {}, 0
    with (source / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["new_filename_with_ext"]
            require(Path(name).name == name and name.endswith(".mp4"), "Unsafe source video name")
            value = row["class"], int(row["class_id"])
            if name in labels:
                require(labels[name] == value, f"Conflicting source labels: {name}")
                duplicate_count += 1
            labels[name] = value
    catalog = []
    for name, (label, native_id) in sorted(labels.items()):
        video_id = Path(name).stem
        group, first, last = video_id.rsplit("_", 2)
        annotation = source / "bboxes" / (video_id + "_bboxes.json")
        video = source / "original" / name
        require(annotation.is_file() and video.is_file(), f"Missing native video/annotation: {name}")
        rows = read_json(annotation)
        indices = [int(r["frame_id"]) for r in rows]
        require(len(indices) == len(set(indices)), f"Repeated annotation frame: {video_id}")
        n = int(last) - int(first) + 1
        require(set(indices) == set(range(n)), f"Annotation/parent timeline disagreement: {video_id}")
        with av.open(str(video), mode="r") as container:
            streams = container.streams.video
            require(len(streams) == 1, "Expected exactly one video stream")
            stream = streams[0]
            fps = stream.average_rate
            require(fps is not None and fps > 0, "Unavailable video frame rate")
            require(stream.frames in (0, n), f"Container/annotation frame count differs: {video_id}")
            width, height = stream.codec_context.width, stream.codec_context.height
        catalog.append({"video_id": video_id, "filename": name, "parent_recording": group,
                        "parent_first_frame": int(first), "parent_last_frame": int(last),
                        "split": splits.get("chimpbehave/" + group, "unknown"),
                        "focal_behavior": label, "native_class_id": native_id, "frame_count": n,
                        "fps_num": fps.numerator, "fps_den": fps.denominator,
                        "width": width, "height": height,
                        "video_path": video.relative_to(project_root).as_posix(),
                        "annotation_path": annotation.relative_to(project_root).as_posix(),
                        "annotation_sha256": file_hash(annotation)})
    actual = {p.name for p in (source / "original").glob("*.mp4")}
    require(actual == set(labels), "Unlabelled/missing source videos; review inventory")
    return catalog, duplicate_count


def checkpoint_info(project_root, checkpoint, training_run):
    """Pin the completed 640 full-data experiment; never choose a smoke/last file."""
    root, checkpoint, training_run = Path(project_root).resolve(), Path(checkpoint).resolve(), Path(training_run).resolve()
    require(checkpoint == (training_run / "models/rfdetr_small/checkpoint_best_total.pth").resolve(),
            "Use the specified full-run best checkpoint, not smoke/last/512 weights")
    require(checkpoint.is_file(), "640 best checkpoint not found")
    config = read_json(training_run / "run_config.json")
    status = read_json(training_run / "models/rfdetr_small/pilot_status.json")
    resolved = read_json(training_run / "models/rfdetr_small/resolved_training.json")
    require(config["resolution"] == resolved["model_config"]["resolution"] == 640, "Training resolution is not 640")
    require(resolved["model_config"]["num_classes"] == 1, "Expected a single chimpanzee class")
    require(status["status"] == "finished", "Training is not recorded as finished")
    require(status["best_file"]["bytes"] == checkpoint.stat().st_size, "Best checkpoint file size changed")
    return {"checkpoint_relative_path": checkpoint.relative_to(root).as_posix(),
            "checkpoint_sha256": file_hash(checkpoint), "training_run": training_run.relative_to(root).as_posix(),
            "training_config_sha256": file_hash(training_run / "run_config.json"),
            "training_resolution": 640, "foreground_class": "chimpanzee", "foreground_class_id": 0,
            "weights": resolved["weights"], "best_epoch_one_based": status["progress"]["best_epoch"],
            "completed_epochs": status["progress"]["completed_epochs"],
            "training_sources": "Provided ChimpACT train partition; checkpoint selected on ChimpACT validation"}


def runtime_info(config):
    import torch
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "rfdetr", "av", "Pillow", "numpy")}
    require(packages["rfdetr"] == config["expected_rfdetr_version"],
            "RF-DETR version differs from the tested adapter; explicitly review/update its configuration")
    require(config["resolution"] == 640 and config["batch_size"] >= 1 and config["frame_stride"] >= 1,
            "Invalid inference resolution/batch/stride")
    require(config["precision"] in ("fp32", "fp16"), "Choose fp32 or fp16 explicitly")
    device = config["device"]
    require(device in ("cuda", "cpu"), "Device must be cuda or cpu")
    require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable: choose CPU/fp32 explicitly")
    require(config["precision"] != "fp16" or device == "cuda", "Use fp32 on CPU")
    return {"packages": packages, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "cuda_runtime": torch.version.cuda, "precision": config["precision"],
            "adapter": "RFDETRSmall.from_checkpoint; native 640; RGB PIL batches; original-pixel xyxy; eager",
            "fresh_gpu_bit_identity_guaranteed": False,
            "reproducibility": "Fixed seed/settings plus immutable hashed predictions; deterministic downstream analysis. Installed Torch 2.5 CUDA cumsum does not support strict deterministic RF-DETR inference."}


def load_detector(checkpoint, config):
    import torch
    from rfdetr import RFDETRSmall
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(config["strict_determinism"])
    model = RFDETRSmall.from_checkpoint(str(checkpoint), trust_checkpoint=True, device=config["device"])
    require(model.model_config.resolution == model.model.resolution == 640, "Checkpoint reload lost resolution")
    require(model.model_config.num_classes == 1 and list(model.class_names) == ["chimpanzee"],
            "Reloaded checkpoint has the wrong label space")
    model.model.model.eval()
    return model


def predict_batch(model, images, config):
    import torch
    amp = torch.autocast("cuda", dtype=torch.float16) if config["precision"] == "fp16" else contextlib.nullcontext()
    with torch.inference_mode(), amp:
        result = model.predict(images, threshold=config["score_floor"], include_source_image=False)
    if not isinstance(result, list):
        result = [result]
    require(len(result) == len(images), "Detector batch count changed")
    records = []
    for image, prediction in zip(images, result):
        boxes, scores, classes = prediction.xyxy.tolist(), prediction.confidence.tolist(), prediction.class_id.tolist()
        require(len(boxes) == len(scores) == len(classes), "Unaligned detector arrays")
        require(all(c == 0 for c in classes), "Unexpected detector class IDs")
        valid = []
        for box, score in zip(boxes, scores):
            require(len(box) == 4 and all(math.isfinite(x) for x in box) and math.isfinite(score), "Nonfinite prediction")
            x1, y1, x2, y2 = box
            clipped = [max(0.0, min(image.width, x1)), max(0.0, min(image.height, y1)),
                       max(0.0, min(image.width, x2)), max(0.0, min(image.height, y2))]
            if clipped[2] > clipped[0] and clipped[3] > clipped[1] and config["score_floor"] <= score <= 1:
                valid.append((float(score), clipped))
        valid.sort(key=lambda pair: (-pair[0], *pair[1]))
        records.append({"boxes": [b for _, b in valid[:config["max_detections"]]],
                        "scores": [s for s, _ in valid[:config["max_detections"]]],
                        "cap_hit": len(valid) >= config["max_detections"]})
    return records


def cache_rows(path, expected_header):
    """Read/validate a complete cache, including exact processed-frame coverage."""
    path = Path(path)
    hasher, rows = hashlib.sha256(), []
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        require(header == {"header": expected_header}, f"Stale prediction cache: {path.name}")
        footer = None
        for line in stream:
            item = json.loads(line)
            if "complete" in item:
                require(footer is None and not stream.read(), "Cache has trailing/unexpected records")
                footer = item["complete"]
                break
            hasher.update(line.encode())
            rows.append(item)
    require(footer is not None, "Interrupted cache without completion footer")
    expected = list(range(0, expected_header["frame_count"], expected_header["frame_stride"]))
    require([r["frame_index"] for r in rows] == expected, "Cache has missing/duplicate/out-of-order frames")
    require(footer == {"record_count": len(rows), "records_sha256": hasher.hexdigest(),
                       "decoded_frames": expected_header["frame_count"]}, "Cache payload/footer mismatch")
    return rows


def infer_video(model, project_root, item, config, path, header):
    """Decode each video once; batch original frames without temporal padding."""
    import av
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    h, count, decoded, origin = hashlib.sha256(), 0, 0, None
    batch, meta = [], []
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical({"header": header}) + "\n")

        def flush():
            nonlocal count
            if not batch:
                return
            for info, prediction in zip(meta, predict_batch(model, batch, config)):
                row = {**info, **prediction}
                line = canonical(row) + "\n"
                stream.write(line)
                h.update(line.encode())
                count += 1
            batch.clear()
            meta.clear()

        with av.open(str(Path(project_root) / item["video_path"]), mode="r") as container:
            for index, frame in enumerate(container.decode(video=0)):
                decoded += 1
                require((frame.width, frame.height) == (item["width"], item["height"]), "Decoded dimensions changed")
                require(frame.pts is not None, "Frame without presentation time")
                stamp = frame.pts * frame.time_base
                if origin is None:
                    origin = stamp
                relative = stamp - origin
                # Verify source-native frame indexing, not just average metadata.
                expected = Fraction(index * item["fps_den"], item["fps_num"])
                require(abs(relative - expected) <= Fraction(1, 1000000), "Variable/offset source timing needs explicit review")
                if index % config["frame_stride"]:
                    continue
                batch.append(frame.to_image().convert("RGB"))
                meta.append({"frame_index": index, "timestamp_seconds": float(relative),
                             "pts": frame.pts, "time_base_num": frame.time_base.numerator,
                             "time_base_den": frame.time_base.denominator,
                             "width": frame.width, "height": frame.height})
                if len(batch) == config["batch_size"]:
                    flush()
            flush()
        require(decoded == item["frame_count"], f"Decoded frame count disagrees with focal timeline: {item['video_id']}")
        stream.write(canonical({"complete": {"record_count": count, "records_sha256": h.hexdigest(),
                                             "decoded_frames": decoded}}) + "\n")
    temporary.replace(path)


def scan(project_root, output_root, catalog, checkpoint, model_info, config, selected_ids, run=False, progress=None):
    """Resumable per-video inference. Missing caches remain explicitly unscanned."""
    configure_environment(output_root)
    project_root, output_root = Path(project_root).resolve(), Path(output_root).resolve()
    require(file_hash(Path(__file__)) == LOADED_CODE_SHA256, "Audit code changed after import; reload before running")
    require(file_hash(checkpoint) == model_info["checkpoint_sha256"], "Checkpoint changed after preflight")
    require(set(config) == set(INFERENCE_DEFAULTS), "Unexpected/missing inference configuration")
    runtime = runtime_info(config)
    # Review rendering/matching edits must not invalidate an hours-long GPU pass.
    inference_functions = (configure_environment, runtime_info, load_detector, predict_batch,
                           infer_video, cache_rows, scan)
    code_identity = digest({f.__name__: inspect.getsource(f).replace("\r\n", "\n") for f in inference_functions})
    identity = {"config": config, "model": model_info, "runtime": runtime,
                "adapter_code_sha256": code_identity, "schema_version": 1}
    inference_id = digest(identity)
    directory = safe_output(output_root / "cache" / inference_id, output_root)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "identity.json", identity)
    by_id = {i["video_id"]: i for i in catalog}
    selected = sorted(set(selected_ids))
    require(set(selected) <= set(by_id), "Unknown selected source video")
    model, caches, failures, hashes = None, {}, {}, {}
    try:
        for number, name in enumerate(selected, 1):
            item = by_id[name]
            video = project_root / item["video_path"]
            before = video.stat()
            video_hash = file_hash(video)
            hashes[name] = video_hash
            header = {"inference_id": inference_id, "video_id": name,
                      "video_sha256": video_hash, "frame_count": item["frame_count"],
                      "frame_stride": config["frame_stride"], "width": item["width"], "height": item["height"]}
            target = directory / (name + "__" + video_hash[:16] + ".jsonl")
            if target.exists():
                cache_rows(target, header)
                caches[name] = {"path": target, "header": header, "sha256": file_hash(target), "reused": True}
            elif run:
                if model is None:
                    model = load_detector(checkpoint, config)
                infer_video(model, project_root, item, config, target, header)
                cache_rows(target, header)
                caches[name] = {"path": target, "header": header, "sha256": file_hash(target), "reused": False}
            else:
                failures[name] = "not_scanned_inference_disabled"
            after = video.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "Source video changed during scan")
            if progress:
                progress(number, len(selected), name, name in caches)
    finally:
        if model is not None:
            del model
            import torch
            if config["device"] == "cuda":
                torch.cuda.empty_cache()
    return {"inference_id": inference_id, "identity": identity, "directory": directory,
            "caches": caches, "unscanned": failures, "video_hashes": hashes, "selected_ids": selected}


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return {"iou": intersection / (area_a + area_b - intersection) if area_a + area_b - intersection else 0,
            "detection_covered": intersection / area_a if area_a else 0,
            "focal_covered": intersection / area_b if area_b else 0}


def focal_annotations(project_root, item, config):
    path = Path(project_root) / item["annotation_path"]
    require(file_hash(path) == item["annotation_sha256"], "Focal annotations changed after catalog creation; rebuild catalog")
    result = {}
    for row in read_json(path):
        index = int(row["frame_id"])
        raw = [b for group in row["track_bboxes"] for b in group if b[0] == 0]
        entry = {"status": "missing", "raw_box": None, "box": None, "clipping_fraction": None,
                 "source_tracking_confidence": None}
        if len(raw) > 1:
            entry["status"] = "multiple_focal_boxes"
        elif raw:
            box = [float(x) for x in raw[0][1:5]]
            entry["raw_box"] = box
            entry["source_tracking_confidence"] = float(raw[0][5]) if len(raw[0]) > 5 else None
            if len(box) != 4 or not all(math.isfinite(x) for x in box) or box[2] <= box[0] or box[3] <= box[1]:
                entry["status"] = "invalid_geometry"
            else:
                clipped = [max(0.0, min(item["width"], box[0])), max(0.0, min(item["height"], box[1])),
                           max(0.0, min(item["width"], box[2])), max(0.0, min(item["height"], box[3]))]
                retained = max(0, clipped[2] - clipped[0]) * max(0, clipped[3] - clipped[1]) / ((box[2] - box[0]) * (box[3] - box[1]))
                entry.update(box=clipped, clipping_fraction=max(0.0, 1 - retained),
                             status="valid" if retained >= 1 - config["max_focal_clipping"] else "large_clipping")
                if retained == 0:
                    entry["status"] = "outside_image"
        result[index] = entry
    return result


def classify_frame(prediction, focal, config):
    """Geometric proposals, never proof of biological identity or absence."""
    selected = [(i, b, s) for i, (b, s) in enumerate(zip(prediction["boxes"], prediction["scores"]))
                if s >= config["candidate_score"]]
    kept, suppressed = [], []
    for index, box, score in sorted(selected, key=lambda x: (-x[2], *x[1], x[0])):
        duplicate = next((j for j, b, _ in kept if overlap(box, b)["iou"] >= config["duplicate_iou"]), None)
        if duplicate is not None:
            suppressed.append({"raw_index": index, "kept_raw_index": duplicate, "reason": "near_identical_detection"})
        else:
            kept.append((index, box, score))
    usable = focal["status"] == "valid"
    scored = []
    for index, box, score in kept:
        geometry = overlap(box, focal["box"]) if usable else {"iou": None, "detection_covered": None, "focal_covered": None}
        plausible = usable and (geometry["iou"] >= config["focal_match_iou"] or
                                geometry["detection_covered"] >= config["focal_match_containment"] or
                                geometry["focal_covered"] >= config["focal_match_containment"])
        scored.append({"raw_detection_index": index, "box": box, "score": score,
                       **geometry, "plausible_focal_match": bool(plausible), "role": "identity_uncertain"})
    matches = sorted((r for r in scored if r["plausible_focal_match"]),
                     key=lambda r: (-r["iou"], -r["score"], r["raw_detection_index"]))
    focal_match = matches[0]["raw_detection_index"] if matches else None
    for r in scored:
        if r["raw_detection_index"] == focal_match:
            r["role"] = "geometric_focal_match"
        elif usable:
            x1, y1, x2, y2 = focal["box"]
            margin_x, margin_y = (x2 - x1) * config["focal_margin"], (y2 - y1) * config["focal_margin"]
            cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
            outside_center = not (x1 - margin_x <= cx <= x2 + margin_x and y1 - margin_y <= cy <= y2 + margin_y)
            outside = r["iou"] < config["outside_max_iou"] and max(r["detection_covered"], r["focal_covered"]) < config["outside_max_overlap_fraction"] and outside_center
            r["role"] = "outside_focal_region" if outside else "overlap_or_duplicate_ambiguous"
    outside = [r for r in scored if r["role"] == "outside_focal_region"]
    ambiguous = [r for r in scored if r["role"] == "overlap_or_duplicate_ambiguous"]
    high = [r for r in scored if r["score"] >= config["high_score"]]
    case, priority, candidate = "no_additional_detection", 0, False
    if not usable:
        case, priority, candidate = "focal_annotation_review", 4, bool(scored)
    elif focal_match is not None and outside:
        strongest = max(r["score"] for r in outside)
        case = "extra_chimp_suspected" if strongest >= config["high_score"] else "extra_chimp_possible_low_confidence"
        priority, candidate = (1 if strongest >= config["high_score"] else 3), True
    elif focal_match is not None and ambiguous:
        case, priority, candidate = "overlapping_chimp_or_duplicate_uncertain", 3, True
    elif focal_match is None and len(high) >= 2:
        case, priority, candidate = "multiple_detections_focal_unmatched", 2, True
    elif focal_match is None and scored:
        case, priority, candidate = "single_or_low_confidence_detection_focal_unmatched", 4, True
    elif focal_match is None:
        case = "no_detection_focal_unverified"
    return {"case": case, "priority": priority, "candidate": candidate,
            "geometric_focal_match": focal_match is not None, "focal_match_raw_index": focal_match,
            "detection_count": len(scored), "high_score_detection_count": len(high),
            "outside_detection_count": len(outside), "overlap_ambiguous_count": len(ambiguous),
            "suppressed_near_duplicates": suppressed, "detections": scored}


FRAME_FIELDS = [
    "video_id", "filename", "parent_recording", "split", "frame_index", "frame_number_one_based",
    "timestamp_seconds", "parent_frame_index", "parent_timestamp_seconds", "case", "priority",
    "candidate", "focal_annotation_status", "geometric_focal_match", "focal_match_raw_index",
    "detection_count", "high_score_detection_count", "outside_detection_count", "overlap_ambiguous_count",
    "focal_bbox_json", "focal_clipping_fraction", "detections_json", "suppressed_near_duplicates_json", "cap_hit",
]
VIDEO_FIELDS = [
    "video_id", "filename", "parent_recording", "split", "status", "expected_frames", "processed_frames",
    "frame_stride", "candidate_frame_count", "extra_suspected_frame_count", "focal_unmatched_frame_count",
    "persistent_event_count", "candidate_frames_json", "extra_suspected_frames_json", "video_sha256",
]
EVENT_FIELDS = ["event_id", "video_id", "family", "best_case", "priority", "start_frame", "end_frame_inclusive",
                "start_seconds", "end_seconds", "hit_count", "hit_frames_json", "persistent",
                "peak_candidate_score", "representative_frame"]
BOX_FIELDS = ["video_id", "frame_index", "timestamp_seconds", "case", "raw_detection_index", "role",
              "score", "bbox_xyxy_json", "focal_iou", "detection_covered", "focal_covered"]


def csv_writer(path, fields):
    stream = Path(path).open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    return stream, writer


def event_family(case):
    if case.startswith("extra_chimp"):
        return "extra_with_geometric_focal_match"
    if case == "multiple_detections_focal_unmatched":
        return "multiple_without_focal_match"
    if case == "overlapping_chimp_or_duplicate_uncertain":
        return "overlapping_or_duplicate"
    return "focal_or_annotation_uncertain"


def candidate_boxes(row):
    return [d for d in json.loads(row["detections_json"]) if d["role"] != "geometric_focal_match"]


def build_events(rows, config):
    """Spatially linked review runs, not verified chimp tracks/identities."""
    events = []
    for row in rows:
        boxes = candidate_boxes(row)
        family = event_family(row["case"])
        compatible = []
        for i, event in enumerate(events):
            gap = row["timestamp_seconds"] - event["last"]["timestamp_seconds"]
            if event["family"] != family or gap > config["event_max_gap_seconds"]:
                continue
            score = max((overlap(a["box"], b["box"])["iou"] for a in boxes for b in event["last_boxes"]), default=0)
            if score >= config["event_link_iou"]:
                compatible.append((score, -i, i))
        if compatible:
            index = max(compatible)[2]
            event = events[index]
            event["rows"].append(row)
            event.update(last=row, last_boxes=boxes)
        else:
            events.append({"family": family, "rows": [row], "last": row, "last_boxes": boxes})
    result = []
    for event in events:
        hits = event["rows"]
        first, last = hits[0], hits[-1]
        best = min(hits, key=lambda r: (r["priority"], -max((d["score"] for d in candidate_boxes(r)), default=0), r["frame_index"]))
        span = last["timestamp_seconds"] - first["timestamp_seconds"]
        persistent = len(hits) >= config["persistent_min_hits"] and span + 1e-9 >= config["persistent_min_span_seconds"]
        result.append({"event_id": digest([first["video_id"], event["family"], first["frame_index"],
                                           [r["frame_index"] for r in hits]])[:24],
                       "video_id": first["video_id"], "family": event["family"], "best_case": best["case"],
                       "priority": min(r["priority"] for r in hits), "start_frame": first["frame_index"],
                       "end_frame_inclusive": last["frame_index"], "start_seconds": first["timestamp_seconds"],
                       "end_seconds": last["timestamp_seconds"], "hit_count": len(hits),
                       "hit_frames_json": canonical([r["frame_index"] for r in hits]), "persistent": int(persistent),
                       "peak_candidate_score": max((d["score"] for r in hits for d in candidate_boxes(r)), default=0),
                       "representative_frame": best["frame_index"]})
    return sorted(result, key=lambda r: (r["video_id"], r["start_frame"], r["event_id"]))


def analyze(project_root, output_root, catalog, scan_result, config, scope_name):
    """Export all-video coverage plus exact suspected frames and review events."""
    require(set(config) == set(ANALYSIS_DEFAULTS), "Unexpected/missing analysis configuration")
    require(scan_result["identity"]["config"]["score_floor"] <= config["candidate_score"] <= config["high_score"] <= 1,
            "Candidate scores must be >= cached inference floor and <= high-score threshold")
    project_root, output_root = Path(project_root).resolve(), Path(output_root).resolve()
    require(file_hash(Path(__file__)) == LOADED_CODE_SHA256, "Audit code changed after import; reload before analysis")
    inputs = {"schema_version": 1, "scope": scope_name, "inference_id": scan_result["inference_id"],
              "analysis_config": config, "analysis_code_sha256": file_hash(Path(__file__)),
              "annotations": {i["video_id"]: i["annotation_sha256"] for i in catalog},
              "cached_predictions": {name: r["sha256"] for name, r in sorted(scan_result["caches"].items())},
              "source_catalog": catalog}
    analysis_id = digest(inputs)
    output = safe_output(output_root / "runs" / analysis_id, output_root)
    work = safe_output(output_root / "_work", output_root)
    work.mkdir(parents=True, exist_ok=True)
    # Staging remains below the requested output folder. No recursive removal of
    # source paths is ever performed; the checked temporary directory is private.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="analysis-", dir=work) as temporary:
        stage = safe_output(temporary, work)
        streams = []
        try:
            writers = {}
            for name, fields in [("all_frame_audit", FRAME_FIELDS), ("candidate_frames", FRAME_FIELDS),
                                 ("focal_review_frames", FRAME_FIELDS), ("candidate_boxes", BOX_FIELDS),
                                 ("videos", VIDEO_FIELDS), ("events", EVENT_FIELDS)]:
                stream, writer = csv_writer(stage / (name + ".csv"), fields)
                streams.append(stream)
                writers[name] = writer
            totals, case_counts = collections.Counter(), collections.Counter()
            review_template = []
            for item in catalog:
                name = item["video_id"]
                cache = scan_result["caches"].get(name)
                if cache is None:
                    writers["videos"].writerow({"video_id": name, "filename": item["filename"],
                        "parent_recording": item["parent_recording"], "split": item["split"],
                        "status": "not_scanned", "expected_frames": item["frame_count"], "processed_frames": 0,
                        "frame_stride": scan_result["identity"]["config"]["frame_stride"],
                        "candidate_frames_json": "null", "extra_suspected_frames_json": "null"})
                    totals["not_scanned_videos"] += 1
                    continue
                rows = cache_rows(cache["path"], cache["header"])
                focal = focal_annotations(project_root, item, config)
                candidates, video_cases, unmatched = [], collections.Counter(), 0
                for prediction in rows:
                    index = prediction["frame_index"]
                    gt = focal.get(index, {"status": "missing", "box": None, "clipping_fraction": None})
                    assessed = classify_frame(prediction, gt, config)
                    row = {"video_id": name, "filename": item["filename"], "parent_recording": item["parent_recording"],
                           "split": item["split"], "frame_index": index, "frame_number_one_based": index + 1,
                           "timestamp_seconds": prediction["timestamp_seconds"],
                           "parent_frame_index": item["parent_first_frame"] + index,
                           "parent_timestamp_seconds": (item["parent_first_frame"] + index) * item["fps_den"] / item["fps_num"],
                           **{k: assessed[k] for k in ("case", "priority", "focal_match_raw_index", "detection_count",
                               "high_score_detection_count", "outside_detection_count", "overlap_ambiguous_count")},
                           "candidate": int(assessed["candidate"]), "focal_annotation_status": gt["status"],
                           "geometric_focal_match": int(assessed["geometric_focal_match"]),
                           "focal_bbox_json": canonical(gt["box"]), "focal_clipping_fraction": gt["clipping_fraction"],
                           "detections_json": canonical(assessed["detections"]),
                           "suppressed_near_duplicates_json": canonical(assessed["suppressed_near_duplicates"]),
                           "cap_hit": int(prediction["cap_hit"])}
                    writers["all_frame_audit"].writerow(row)
                    case_counts[row["case"]] += 1
                    video_cases[row["case"]] += 1
                    if not row["geometric_focal_match"] or gt["status"] != "valid":
                        writers["focal_review_frames"].writerow(row)
                        unmatched += 1
                    if assessed["candidate"]:
                        candidates.append(row)
                        writers["candidate_frames"].writerow(row)
                        for detection in candidate_boxes(row):
                            writers["candidate_boxes"].writerow({"video_id": name, "frame_index": index,
                                "timestamp_seconds": row["timestamp_seconds"], "case": row["case"],
                                "raw_detection_index": detection["raw_detection_index"], "role": detection["role"],
                                "score": detection["score"], "bbox_xyxy_json": canonical(detection["box"]),
                                "focal_iou": detection["iou"], "detection_covered": detection["detection_covered"],
                                "focal_covered": detection["focal_covered"]})
                events = build_events(candidates, config)
                writers["events"].writerows(events)
                for event in events:
                    review_template.append({"event_id": event["event_id"], "video_id": name,
                                            "representative_frame": event["representative_frame"],
                                            "decision": "unreviewed", "focal_visible": "unknown",
                                            "reviewer": "", "notes": ""})
                stride = scan_result["identity"]["config"]["frame_stride"]
                extra_frames = [r["frame_index"] for r in candidates if r["case"] == "extra_chimp_suspected"]
                writers["videos"].writerow({"video_id": name, "filename": item["filename"],
                    "parent_recording": item["parent_recording"], "split": item["split"],
                    "status": "all_frames_scanned" if stride == 1 else "sampled_frames_scanned",
                    "expected_frames": item["frame_count"], "processed_frames": len(rows), "frame_stride": stride,
                    "candidate_frame_count": len(candidates), "extra_suspected_frame_count": len(extra_frames),
                    "focal_unmatched_frame_count": unmatched,
                    "persistent_event_count": sum(e["persistent"] for e in events),
                    "candidate_frames_json": canonical([r["frame_index"] for r in candidates]),
                    "extra_suspected_frames_json": canonical(extra_frames),
                    "video_sha256": cache["header"]["video_sha256"]})
                totals.update(scanned_videos=1, processed_frames=len(rows), candidate_frames=len(candidates),
                              extra_suspected_frames=len(extra_frames), events=len(events),
                              persistent_events=sum(e["persistent"] for e in events),
                              videos_with_candidates=int(bool(candidates)))
            summary = {"analysis_id": analysis_id, "inference_id": scan_result["inference_id"], "scope": scope_name,
                       "source_videos": len(catalog), "source_frames": sum(i["frame_count"] for i in catalog),
                       "counts": dict(sorted(totals.items())), "case_counts": dict(sorted(case_counts.items())),
                       "all_source_frames_scanned": totals["scanned_videos"] == len(catalog) and
                            scan_result["identity"]["config"]["frame_stride"] == 1,
                       "automatic_annotation_changes": 0,
                       "interpretation": "Candidate detections need human review. No focal match does not establish absence. Zero detections does not establish an empty image. Negative or incomplete scans do not establish full-scene annotation completeness."}
        finally:
            for stream in streams:
                stream.close()
        write_json(stage / "provenance.json", {**inputs, "model": scan_result["identity"]["model"],
                                               "inference_identity": scan_result["identity"]})
        write_json(stage / "summary.json", summary)
        payload = {p.name: file_hash(p) for p in sorted(stage.iterdir()) if p.is_file()}
        write_json(stage / "checksums.json", payload)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            actual = {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()}
            require(actual == {**payload, "checksums.json": file_hash(stage / "checksums.json")},
                    "Unchanged analysis inputs produced different bytes; original report preserved")
        else:
            stage.rename(output)
    decisions = safe_output(output_root / "reviews" / analysis_id / "decisions.csv", output_root)
    if not decisions.exists():
        decisions.parent.mkdir(parents=True, exist_ok=True)
        stream, writer = csv_writer(decisions, ["event_id", "video_id", "representative_frame", "decision", "focal_visible", "reviewer", "notes"])
        with stream:
            writer.writerows(review_template)
    pointer_name = "CURRENT_FULL.json" if summary["all_source_frames_scanned"] else "CURRENT_PARTIAL.json"
    write_json(output_root / pointer_name, {"analysis_id": analysis_id, "relative_run": output.relative_to(output_root).as_posix(),
                                          "all_source_frames_scanned": summary["all_source_frames_scanned"]})
    return {"analysis_id": analysis_id, "output_dir": output, "summary": summary,
            "scan": scan_result, "catalog": catalog, "analysis_config": config, "decisions_path": decisions}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def render_review(project_root, output_root, result, video_id, frame_index):
    """Native focal box (left), detector proposals (right); no FP/FN metrics."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    item = next(i for i in result["catalog"] if i["video_id"] == video_id)
    cache = result["scan"]["caches"][video_id]
    rows = cache_rows(cache["path"], cache["header"])
    prediction = next(r for r in rows if r["frame_index"] == int(frame_index))
    gt = focal_annotations(project_root, item, result["analysis_config"])[int(frame_index)]
    assessment = classify_frame(prediction, gt, result["analysis_config"])
    path = Path(project_root) / item["video_path"]
    wanted = Fraction(prediction["pts"] * prediction["time_base_num"], prediction["time_base_den"])
    image = None
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        container.seek(int(wanted / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(video=0):
            stamp = frame.pts * frame.time_base
            if stamp == wanted:
                image = frame.to_image().convert("RGB")
                break
            if stamp > wanted:
                break
    require(image is not None, "Could not recover exact cached presentation frame")
    left, right = image.copy(), image.copy()
    font = ImageFont.load_default(size=25)
    draw = ImageDraw.Draw(left)
    if gt["box"] is not None:
        draw.rectangle(gt["box"], outline="#00ff66", width=5)
    draw.text((12, 12), f"Native focal annotation: {gt['status']} (not proof of visibility)",
              fill="white", stroke_width=2, stroke_fill="black", font=font)
    colors = {"geometric_focal_match": "#00c8ff", "outside_focal_region": "#ff9c00",
              "overlap_or_duplicate_ambiguous": "#ff77ff", "identity_uncertain": "#ffff33"}
    draw = ImageDraw.Draw(right)
    for proposal in assessment["detections"]:
        box = proposal["box"]
        draw.rectangle(box, outline=colors[proposal["role"]], width=5)
        text = f"{proposal['raw_detection_index']}: {proposal['score']:.3f} {proposal['role']}"
        bounds = draw.textbbox((0, 0), text, font=font, stroke_width=2)
        label_x = max(8, min(box[0] + 3, image.width - (bounds[2] - bounds[0]) - 8))
        label_y = max(36, min(box[1] - 30, image.height - 36))
        draw.text((label_x, label_y), text,
                  fill="white", stroke_width=2, stroke_fill="black", font=font)
    draw.text((12, 12), f"RF-DETR 640 | frame {frame_index} | {assessment['case']}",
              fill="white", stroke_width=2, stroke_fill="black", font=font)
    target_width = 960
    target_height = round(image.height * target_width / image.width)
    canvas = Image.new("RGB", (2 * target_width, target_height))
    canvas.paste(left.resize((target_width, target_height)), (0, 0))
    canvas.paste(right.resize((target_width, target_height)), (target_width, 0))
    target = safe_output(Path(output_root) / "reviews" / result["analysis_id"] / f"{video_id}_f{int(frame_index):07d}.png", output_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target)
    write_json(target.with_suffix(".png.json"), {"video_id": video_id, "frame_index": int(frame_index),
               "analysis_id": result["analysis_id"], "native_focal": gt, "assessment": assessment,
               "image_is_review_material_not_ground_truth": True})
    return target


LOADED_CODE_SHA256 = file_hash(Path(__file__))
