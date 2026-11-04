"""Small format adapters and standard metrics for the detector/tracker notebook."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .detection import box_iou_matrix, greedy_iou_match
from .tracking import IoUTracker


def coco_annotations(records: list[dict]) -> dict:
    """Convert frame records (dimensions + gt_boxes) to one-class COCO annotations."""
    images, annotations = [], []
    for image_id, record in enumerate(records, 1):
        images.append({
            "id": image_id, "file_name": record.get("file_name", record["sample_id"] + ".jpg"),
            "width": int(record["width"]), "height": int(record["height"]),
        })
        for x1, y1, x2, y2 in record["gt_boxes"]:
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 0,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            })
    return {"info": {}, "images": images, "annotations": annotations,
            "categories": [{"id": 0, "name": "chimpanzee", "supercategory": "none"}]}


def detection_ap(records: list[dict]) -> dict[str, float]:
    """Score original-pixel pred_boxes/scores against gt_boxes using COCO AP and AR."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not records or not any(record["gt_boxes"] for record in records):
        raise ValueError("AP needs at least one annotated chimp in the evaluated frames.")
    predictions = []
    for image_id, record in enumerate(records, 1):
        for box, score in zip(record["pred_boxes"], record["scores"], strict=True):
            x1, y1, x2, y2 = map(float, box)
            predictions.append({"image_id": image_id, "category_id": 0,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    with redirect_stdout(StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = coco_annotations(records)
        ground_truth.createIndex()
        if predictions:
            detected = ground_truth.loadRes(predictions)
        else:  # COCO.loadRes([]) fails; an empty result dataset correctly scores all misses.
            detected = COCO()
            detected.dataset = {**ground_truth.dataset, "annotations": []}
            detected.createIndex()
        evaluator = COCOeval(ground_truth, detected, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = {"AP50_95": 0, "AP50": 1, "AP75": 2, "AP_small": 3, "AR100": 8}
    return {name: float(evaluator.stats[index]) for name, index in names.items()}


def detection_counts(records: list[dict], threshold: float) -> dict:
    """Return baseline-style greedy-IoU counts at one confidence threshold (not AP)."""
    tp = fp = fn = complete = positive_frames = 0
    matched_ious = []
    for record in records:
        boxes = [b for b, s in zip(record["pred_boxes"], record["scores"], strict=True) if s >= threshold]
        matches, extra, missed = greedy_iou_match(boxes, record["gt_boxes"], min_iou=0.5)
        tp += len(matches)
        fp += len(extra)
        fn += len(missed)
        matched_ious.extend(iou for _, _, iou in matches)
        positive_frames += bool(record["gt_boxes"])
        complete += bool(record["gt_boxes"]) and not missed
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"threshold": float(threshold), "precision50": precision, "recall50": recall,
            "F1_50": 2 * precision * recall / max(precision + recall, 1e-12),
            "TP": tp, "FP": fp, "FN": fn, "FP_per_frame": fp / max(len(records), 1),
            "complete_positive_frames": complete / max(positive_frames, 1),
            "mean_matched_IoU": float(np.mean(matched_ious)) if matched_ious else 0.0}


def track_records(records: list[dict], kind: str, settings: dict) -> list[dict]:
    """Track chronological, regularly spaced frames; return boxes, scores and local IDs per frame.

    Ground truth is carried through for later scoring but is never supplied to a tracker.
    ByteTrack/OC-SORT use Ultralytics 8.4.63. Their output boxes may be Kalman-smoothed.
    """
    if kind not in {"iou", "bytetrack", "ocsort"}:
        raise ValueError(f"Unknown tracker: {kind}")
    if kind != "iou":
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.oc_sort import OCSORT

    import time

    output = []
    by_video = defaultdict(list)
    for record in records:
        by_video[record["video_id"]].append(record)
    for video_records in by_video.values():
        video_records.sort(key=lambda r: r["frame"])
        frames = [r["frame"] for r in video_records]
        if len(frames) > 1 and not np.all(np.diff(frames) == 10):
            raise ValueError("Tracking requires complete sequences of ten-frame annotation steps.")
        if kind == "iou":
            tracker = IoUTracker(min_iou=settings["min_iou"], max_missed=settings["max_missed"])
        else:
            tracker = (BYTETracker if kind == "bytetrack" else OCSORT)(SimpleNamespace(**settings))
        for record in video_records:
            boxes = np.asarray(record["pred_boxes"], dtype=np.float32).reshape(-1, 4)
            scores = np.asarray(record["scores"], dtype=np.float32)
            if len(boxes) != len(scores):
                raise ValueError("Each detector box needs one confidence score.")
            started = time.perf_counter()
            if kind == "iou":
                keep = scores >= settings["confidence"]
                tracked_boxes, tracked_scores = boxes[keep], scores[keep]
                track_ids = tracker.update(tracked_boxes)
            else:
                detections = Boxes(np.column_stack([boxes, scores, np.zeros(len(scores))]),
                                   orig_shape=(record["height"], record["width"]))
                tracked = np.asarray(tracker.update(detections)).reshape(-1, 8)
                tracked_boxes, track_ids, tracked_scores = tracked[:, :4], tracked[:, 4], tracked[:, 5]
            seconds = time.perf_counter() - started
            tracked_boxes = np.asarray(tracked_boxes, dtype=float).reshape(-1, 4)
            tracked_boxes[:, [0, 2]] = tracked_boxes[:, [0, 2]].clip(0, record["width"])
            tracked_boxes[:, [1, 3]] = tracked_boxes[:, [1, 3]].clip(0, record["height"])
            valid = np.isfinite(tracked_boxes).all(1) & (tracked_boxes[:, 2:] > tracked_boxes[:, :2]).all(1)
            track_ids = np.asarray(track_ids, dtype=int)[valid]
            if len(set(track_ids)) != len(track_ids):
                raise ValueError("A tracker emitted the same ID twice in one frame.")
            output.append({**record, "track_boxes": tracked_boxes[valid].tolist(),
                           "track_ids": track_ids.tolist(),
                           "track_scores": np.asarray(tracked_scores)[valid].tolist(),
                           "tracking_seconds": seconds})
    return output


def _trackeval_sequence(records: list[dict]) -> dict:
    """Map one video's UUID/anonymous IDs to TrackEval's contiguous ID arrays."""
    gt_map = {value: i for i, value in enumerate(sorted({str(v) for r in records for v in r["gt_chimp_ids"]}))}
    pred_map = {value: i for i, value in enumerate(sorted({int(v) for r in records for v in r["track_ids"]}))}
    gt_ids, pred_ids, similarities = [], [], []
    for record in records:
        if len(record["gt_boxes"]) != len(record["gt_chimp_ids"]):
            raise ValueError("Ground-truth boxes and identities are misaligned.")
        if len(record["track_boxes"]) != len(record["track_ids"]):
            raise ValueError("Track boxes and identities are misaligned.")
        g = np.array([gt_map[str(v)] for v in record["gt_chimp_ids"]], dtype=int)
        p = np.array([pred_map[int(v)] for v in record["track_ids"]], dtype=int)
        if len(set(g)) != len(g) or len(set(p)) != len(p):
            raise ValueError("An identity occurs twice in a single frame.")
        gt_ids.append(g)
        pred_ids.append(p)
        similarities.append(box_iou_matrix(record["gt_boxes"], record["track_boxes"]))
    return {"num_timesteps": len(records), "num_gt_ids": len(gt_map), "num_tracker_ids": len(pred_map),
            "num_gt_dets": sum(map(len, gt_ids)), "num_tracker_dets": sum(map(len, pred_ids)),
            "gt_ids": gt_ids, "tracker_ids": pred_ids, "similarity_scores": similarities}


def tracking_metrics(records: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Return standard combined/per-video HOTA, Identity and CLEAR metrics on labelled frames.

    Scores are fractions, not percentages. Sequence results are combined by TrackEval,
    rather than averaging video scores. IDs reset per video and empty frames are retained.
    """
    from trackeval.metrics import CLEAR, HOTA, Identity

    if not records:
        raise ValueError("No tracking records to evaluate.")
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
    results = {metric.get_name(): {} for metric in metrics}
    by_video = defaultdict(list)
    for record in records:
        by_video[record["video_id"]].append(record)
    for video_id, video_records in by_video.items():
        data = _trackeval_sequence(sorted(video_records, key=lambda r: r["frame"]))
        for metric in metrics:
            results[metric.get_name()][video_id] = metric.eval_sequence(data)

    def flatten(parts):
        """Select report columns from the three official metric result dictionaries."""
        hota, identity, clear = parts["HOTA"], parts["Identity"], parts["CLEAR"]
        return {**{k: float(np.mean(hota[k])) for k in ("HOTA", "DetA", "AssA", "LocA")},
                "IDF1": float(identity["IDF1"]), "MOTA": float(clear["MOTA"]),
                **{k: int(clear[k]) for k in ("IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN")}}

    combined = flatten({m.get_name(): m.combine_sequences(results[m.get_name()]) for m in metrics})
    per_video = pd.DataFrame([
        {"video_id": video, **flatten({m.get_name(): results[m.get_name()][video] for m in metrics})}
        for video in by_video
    ])
    combined["tracker_updates_per_second"] = len(records) / max(sum(r.get("tracking_seconds", 0) for r in records), 1e-12)
    return combined, per_video


def track_diagnostics(records: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Return greedy-IoU coverage/purity diagnostics and per-track support, separate from HOTA."""
    counts, lengths = defaultdict(Counter), Counter()
    gt_total = matched = output_total = interruptions = 0
    previous_match, ever_matched = {}, set()
    for record in sorted(records, key=lambda r: (r["video_id"], r["frame"])):
        gt_total += len(record["gt_boxes"])
        output_total += len(record["track_boxes"])
        for track_id in record["track_ids"]:
            lengths[(record["video_id"], track_id)] += 1
        matches, _, _ = greedy_iou_match(record["track_boxes"], record["gt_boxes"], min_iou=0.5)
        matched_gt = {g for _, g, _ in matches}
        for g, chimp_id in enumerate(record["gt_chimp_ids"]):
            key = (record["video_id"], str(chimp_id))
            is_matched = g in matched_gt
            interruptions += is_matched and key in ever_matched and not previous_match.get(key, False)
            previous_match[key] = is_matched
            if is_matched:
                ever_matched.add(key)
        for p, g, _ in matches:
            counts[(record["video_id"], record["track_ids"][p])][str(record["gt_chimp_ids"][g])] += 1
            matched += 1
    rows = []
    for (video, track_id), length in lengths.items():
        identities = counts[(video, track_id)]
        dominant, n_correct = identities.most_common(1)[0] if identities else (None, 0)
        rows.append({"video_id": video, "track_id": track_id, "observations": length,
                     "matched_observations": sum(identities.values()), "dominant_gt_id": dominant,
                     "matched_identity_purity": n_correct / max(sum(identities.values()), 1)})
    summary = {"gt_observation_coverage": matched / max(gt_total, 1),
               "predicted_tracks": len(lengths), "never_matched_tracks": sum(not counts[k] for k in lengths),
               "matched_output_fraction": matched / max(output_total, 1),
               "matched_observation_interruptions": int(interruptions)}
    return summary, pd.DataFrame(rows, columns=["video_id", "track_id", "observations", "matched_observations",
                                               "dominant_gt_id", "matched_identity_purity"])
