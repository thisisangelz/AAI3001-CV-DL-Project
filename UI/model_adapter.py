"""Baseline integration, adapted from the team's ChimpWatch deployment adapter.

Detector and classifier selection stay independent. No training, annotation
lookup or synthetic predictions occur here. Model imports/loading are lazy.
"""

from functools import lru_cache
import gc
import json
import math
from pathlib import Path
import sys
import time

from analysis import ACTION_NAMES
from detector_runtime import COMPARISON_DETECTORS, load_comparison_detector, load_fast_fasterrcnn
from v3_classifier import ADAPTER_WEIGHTS as V3_ADAPTERS


PROJECT = Path(__file__).resolve().parent.parent
TRACKER_CALIBRATION_STRIDE = 10  # Original calibration counted misses every ten source frames.
REQUIRED_WEIGHTS = {
    "detectors": {name: ("detector",) for name in ("chimpact_pose", "fasterrcnn_fast", *COMPARISON_DETECTORS)},
    # Classifier v3 (single label, 16 classes): see v3_classifier.py for the four adapters.
    "classifiers": {"privi_mean": ("action_encoder", "action_head", "thresholds"), **V3_ADAPTERS},
}


def required_weights(kind, adapter):
    """Unknown/unfinished adapters remain unavailable in the dropdown registry."""
    return REQUIRED_WEIGHTS.get(kind, {}).get(adapter)


@lru_cache(maxsize=1)
def cpu_backbone(checkpoint, byte_size, modified_ns):
    """Retain at most one frozen CPU backbone; file changes invalidate the key."""
    vendor_root = str(PROJECT / "notebooks/privi-main")
    if vendor_root not in sys.path:
        sys.path.insert(0, vendor_root)
    from privi.backbones.vjepa import VJEPA

    # Match the existing baseline/handed-over loader and preprocessing exactly.
    return VJEPA(cfg={
        "pretrained_path": checkpoint, "training_mode": "frozen", "out_layers": [23],
    }, device="cpu").requires_grad_(False).eval()


@lru_cache(maxsize=1)
def v3_scorer(adapter, files, device):
    """Retain the last classifier v3 model. ``files``: ((key, path, size, mtime), ...), so a changed file reloads."""
    import v3_classifier

    return v3_classifier.build_scorer(adapter, {key: path for key, path, _, _ in files}, device)


def v3_observations(results, frames, class_names):
    """Classifier v3 output: the most probable behaviour per chimp, with all 16 probabilities."""
    by_frame = {int(frame): [] for frame in frames}
    for row in results:
        if row["top_name"] != class_names[row["top_id"]]:
            raise ValueError("The v3 head's classes do not match the registry's class_names.")
        by_frame[row["frame"]].append({
            "track_id": row["track_id"], "bbox": row["bbox"], "score": row["score"],
            "actions": [{"id": row["top_id"], "name": row["top_name"], "score": row["top_score"]}],
            "probabilities": row["probabilities"],
        })
    return [{"frame_index": index, "objects": objects} for index, objects in by_frame.items()]


def observations(predictions, frames, class_names):
    """Preserve empty sampled frames, calibrated positives and zero-based IDs."""
    by_frame = {int(frame): [] for frame in frames}
    ids = {name: index for index, name in enumerate(class_names)}
    for row in predictions:
        probabilities = json.loads(row.probabilities_json)
        by_frame[int(row.frame)].append({
            "track_id": str(row.track_id),
            "bbox": [float(row.x1), float(row.y1), float(row.x2), float(row.y2)],
            "score": float(row.detection_score),
            "actions": [{"id": ids[name], "name": name, "score": probabilities[name]}
                        for name in row.actions.split("|") if name],
            "probabilities": probabilities,
        })
    # No inferred validity between samples: each box supports one exact frame.
    return [{"frame_index": index, "objects": objects} for index, objects in by_frame.items()]


def tracking_observations(detections, action_frames, frame_indices, action_stride):
    """Use measured boxes each frame; retain recent labels only for the same ID.

    These frames are display output, not additional classifier observations.
    No boxes are invented when a detector misses a target. Action provenance and
    expiry distinguish carried labels from a new classifier prediction.
    """
    by_frame = {int(index): [] for index in frame_indices}
    for row in detections:
        by_frame[int(row.frame)].append(row)
    samples = {frame["frame_index"]: frame["objects"] for frame in action_frames}
    latest = {}
    output = []
    for index, rows in by_frame.items():
        for obj in samples.get(index, []):
            latest[obj["track_id"]] = (index, obj)
        objects = []
        for row in rows:
            track_id = str(row.track_id)
            source, classified = latest.get(track_id, (None, None))
            recent = source is not None and 0 <= index-source < action_stride
            objects.append({
                "track_id": track_id,
                "bbox": [float(row.x1), float(row.y1), float(row.x2), float(row.y2)],
                "score": float(row.detection_score),
                "actions": classified["actions"] if recent else [],
                "action_source_frame": source if recent else None,
                "action_carried_forward": bool(recent and source != index),
            })
        output.append({"frame_index": index, "objects": objects})
    return output


def tracker_missed_updates(settings, tracking_stride):
    """Preserve the calibrated track lifetime independently of behaviour cadence."""
    return math.ceil(int(settings.get("tracker_max_missed", 5)) * TRACKER_CALIBRATION_STRIDE / tracking_stride)


def run_inference(video_path, output_dir, profile, report_progress):
    """Track predictions from the selected detector and classify with PriVi."""
    detector_profile, classifier_profile = profile["detector"], profile["classifier"]
    detector_kind = detector_profile["adapter"]
    classifier_kind = classifier_profile["adapter"]
    if not required_weights("detectors", detector_kind) or classifier_kind not in ("privi_mean", *V3_ADAPTERS):
        raise ValueError("This detector/classifier combination has no inference adapter yet.")
    # Script and uvicorn entrypoints may initially have only UI on sys.path.
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from notebooks import predict_privi_raw_video as pipeline

    started = time.perf_counter()
    settings = detector_profile["settings"]
    classifier_settings = classifier_profile["settings"]
    metadata = pipeline._video_metadata(video_path)
    stride = int(settings.get("frame_stride", 1))
    tracking_stride = int(settings.get("tracking_stride", 1))
    maximum = settings.get("max_samples")
    maximum = int(maximum) if maximum is not None else None
    frames, tracking_frames = pipeline.build_sampling_plan(
        metadata["frame_count"], action_stride=stride, tracking_stride=tracking_stride,
        max_action_samples=maximum,
    )
    # Track the final sample window too, including the last source-video frame
    # when tracking_stride=1. The shared plan otherwise ends at the last action sample.
    sampled_end = min(metadata["frame_count"], frames[-1] + stride)
    tracking_frames = sorted(set(tracking_frames).union(
        range(frames[-1]+tracking_stride, sampled_end, tracking_stride)))
    class_names = tuple(classifier_profile.get("class_names") or ACTION_NAMES)
    weights = classifier_profile["weights"]
    if classifier_kind in V3_ADAPTERS:
        import v3_classifier

        report_progress(5, "Checking the classifier v3 files")
        v3_classifier.check_weights(classifier_kind, weights, class_names)
    else:
        report_progress(5, "Checking calibrated baseline checkpoints")
        thresholds = pipeline.load_action_thresholds(weights["thresholds"], expected_action_names=class_names)
        head, head_metadata = pipeline.load_action_head(
            weights["action_head"], expected_head=thresholds.head,
            expected_class_names=class_names, device="cpu",
        )
        if int(head_metadata["embedding_dim"]) != 1024:
            raise ValueError("The baseline mean-pooled PriVi adapter requires a 1,024-feature head.")
    device = pipeline._resolve_device(settings.get("device", "auto"))
    if classifier_settings.get("device", "auto") not in ("auto", str(device)):
        raise ValueError("Select the same inference device for the baseline detector and classifier.")
    if settings.get("tracker", "iou") != "iou":
        raise ValueError("The baseline adapter preserves the calibrated IoU tracker.")
    if device.type == "cuda":
        pipeline.torch.cuda.reset_peak_memory_stats(device)

    report_progress(15, f"Detecting and tracking {len(tracking_frames)} frames on {device}")
    checkpoint = Path(detector_profile["weights"]["detector"])
    score_threshold = float(settings.get("score_threshold", .9))
    if detector_kind == "chimpact_pose":
        detector = pipeline._load_pose_model(checkpoint, device)
        frame_device = device
        nms_iou = float(settings.get("nms_iou", .4))
    elif detector_kind == "fasterrcnn_fast":
        detector = load_fast_fasterrcnn(checkpoint, device)
        frame_device = device
        # Torchvision already applies the native detector's class-aware NMS.
        nms_iou = 1.0
    else:
        detector = load_comparison_detector(detector_kind, checkpoint, device, score_threshold)
        # The comparison models apply their own RGB preprocessing and box filtering.
        frame_device = pipeline.torch.device("cpu")
        nms_iou = 1.0

    try:
        detections = pipeline._detect_and_track(
            Path(video_path), detector, frame_device, tracking_frames,
            score_threshold=score_threshold, nms_iou=nms_iou,
            tracker_iou=float(settings.get("tracker_iou", .3)),
            # Keep the original stride-10 calibration budget when behaviour cadence changes.
            # Missing detections keep an association alive; they never produce a displayed box.
            tracker_max_missed=tracker_missed_updates(settings, tracking_stride),
            tracker_type="iou", tracker_center_distance=.5,
            tracker_high_threshold=.9, tracker_low_iou=.1,
        )
    finally:
        del detector
        gc.collect()
        if device.type == "cuda":
            pipeline.torch.cuda.empty_cache()

    rows = []
    action_detections = detections[detections["frame"].isin(frames)] if not detections.empty else detections
    if classifier_kind in V3_ADAPTERS:
        if not action_detections.empty:
            report_progress(45, f"Loading {classifier_profile.get('name', 'the classifier')}")
            files = tuple((key, str(Path(weights[key])), Path(weights[key]).stat().st_size, Path(weights[key]).stat().st_mtime_ns)
                          for key in V3_ADAPTERS[classifier_kind])
            scorer = v3_scorer(classifier_kind, files, str(device))
            rows = v3_classifier.classify_tracks(
                Path(video_path), detections, frames, metadata, scorer,
                progress=lambda done, total: report_progress(
                    50 + int(45*done/total), f"Classifying chimp clip {done}/{total}"),
            )
            rows = v3_classifier.smooth_results(                       # anti-flicker, per tracked chimp
                rows, metadata["fps"], float(classifier_settings.get("smoothing_seconds", 8.4)))
    elif not action_detections.empty:
        report_progress(45, "Loading the frozen PriVi backbone")
        checkpoint = Path(weights["action_encoder"])
        stat = checkpoint.stat()
        backbone = cpu_backbone(str(checkpoint), stat.st_size, stat.st_mtime_ns)
        try:
            backbone.to(device)
            groups = list(action_detections.groupby("frame", sort=True))
            for index, (_, group) in enumerate(groups, 1):
                prediction = pipeline._classify_detections(
                    Path(video_path), group, backbone, head, thresholds, device, metadata["fps"],
                )
                rows.extend(prediction.itertuples(index=False))
                report_progress(50 + int(45*index/len(groups)),
                                f"Classifying sampled frame {index}/{len(groups)}")
        finally:
            backbone.to("cpu")
            if device.type == "cuda":
                pipeline.torch.cuda.empty_cache()

    limited = sampled_end < metadata["frame_count"]
    last_time = frames[-1] / metadata["fps"]
    note = (f"Tracked {len(tracking_frames)} video frames and classified {len(frames)} "
            f"behaviour samples at stride {stride}; last behaviour sample {last_time:.2f}s. "
            + ("A sample limit is enabled; the rest of the video has not been analysed. " if limited
               else "Tracking spans the full video. ")
            + "Boxes use frame-specific detections. "
            + ("Behaviour is classified on every detected frame." if stride == 1 else
               "Behaviour labels are retained between classifier updates for the same track."))
    action_observations = (v3_observations(rows, frames, class_names) if classifier_kind in V3_ADAPTERS
                           else observations(rows, frames, class_names))
    return {
        "sample_step_seconds": stride / metadata["fps"],
        "frames": action_observations,
        "overlay_frames": tracking_observations(
            detections.itertuples(index=False) if not detections.empty else (),
            action_observations, tracking_frames, stride),
        "note": note,
        "analysis_window": {"first_frame": frames[0], "last_frame": frames[-1],
                            "last_timestamp": last_time, "limited": limited,
                            "sampling_stride": stride, "tracking_stride": tracking_stride,
                            "last_tracking_frame": tracking_frames[-1], "max_samples": maximum},
        "inference": {"device": str(device), "wall_seconds": round(time.perf_counter()-started, 3),
                      "tracking_frames": len(tracking_frames),
                      "peak_cuda_memory_mb": round(pipeline.torch.cuda.max_memory_allocated(device)/2**20, 1)
                      if device.type == "cuda" else None},
    }
