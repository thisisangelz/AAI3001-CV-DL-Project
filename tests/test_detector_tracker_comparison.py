"""Known-answer checks for the comparison notebook's format and metric adapters."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import unittest

from notebooks.video_pipeline.comparison import (
    coco_annotations, detection_ap, track_records, tracking_metrics, track_diagnostics,
)


def frame(index=0, video="v", boxes=None, identities=None, scores=None):
    """Return a small, regular frame record with exact detections by default."""
    boxes = [[10, 10, 30, 40]] if boxes is None else boxes
    return {"sample_id": f"{video}_{index}", "video_id": video, "frame": index * 10,
            "width": 100, "height": 100, "gt_boxes": boxes,
            "gt_chimp_ids": ["a"] if identities is None else identities,
            "pred_boxes": deepcopy(boxes), "scores": [.9] * len(boxes) if scores is None else scores}


IOU = {"confidence": .5, "min_iou": .3, "max_missed": 2}
BYTE = {"track_high_thresh": .5, "track_low_thresh": .1, "new_track_thresh": .5,
        "track_buffer": 2, "match_thresh": .8, "fuse_score": False}
OC = {**BYTE, "delta_t": 3, "inertia": .2, "use_byte": False}


class FormatTests(unittest.TestCase):
    def test_coco_keeps_empty_images_and_uses_correct_coordinates(self):
        payload = coco_annotations([frame(), frame(1, boxes=[], identities=[])])
        self.assertEqual(len(payload["images"]), 2)
        self.assertEqual(len(payload["annotations"]), 1)
        self.assertEqual(payload["annotations"][0]["bbox"], [10, 10, 20, 30])
        self.assertEqual(payload["annotations"][0]["category_id"], 0)

    def test_sparse_sequence_cannot_silently_skip_steps(self):
        with self.assertRaisesRegex(ValueError, "complete sequences"):
            track_records([frame(0), frame(2)], "iou", IOU)


@unittest.skipUnless(importlib.util.find_spec("pycocotools"), "Install requirements-comparison.txt")
class DetectionMetricTests(unittest.TestCase):
    def test_perfect_and_all_missed_detection(self):
        records = [frame(i) for i in range(3)]
        self.assertAlmostEqual(detection_ap(records)["AP50_95"], 1.)
        for record in records:
            record.update(pred_boxes=[], scores=[])
        self.assertEqual(detection_ap(records)["AP50_95"], 0.)

    def test_false_positive_on_empty_frame_reduces_ap(self):
        positive = frame()
        negative = frame(1, boxes=[], identities=[])
        negative.update(pred_boxes=[[60, 60, 80, 90]], scores=[.99])
        self.assertLess(detection_ap([positive, negative])["AP50_95"], .75)


@unittest.skipUnless(importlib.util.find_spec("trackeval"), "Install requirements-comparison.txt")
class TrackingMetricTests(unittest.TestCase):
    def test_perfect_tracks_and_video_local_id_reset(self):
        records = [frame(i, video=v) for v in ["v1", "v2"] for i in range(3)]
        output = track_records(records, "iou", IOU)
        scores, per_video = tracking_metrics(output)
        self.assertEqual(len(per_video), 2)
        self.assertAlmostEqual(scores["HOTA"], 1.)
        self.assertAlmostEqual(scores["IDF1"], 1.)

    def test_identity_swap_penalizes_association_with_perfect_boxes(self):
        records = [frame(i, boxes=[[10, 10, 30, 40], [60, 60, 80, 90]], identities=["a", "b"])
                   for i in range(4)]
        output = track_records(records, "iou", IOU)
        for record in output[2:]:
            record["track_ids"] = list(reversed(record["track_ids"]))
        scores, _ = tracking_metrics(output)
        self.assertAlmostEqual(scores["DetA"], 1.)
        self.assertLess(scores["AssA"], 1.)
        self.assertLess(scores["IDF1"], 1.)
        self.assertEqual(scores["IDSW"], 2)

    def test_missed_interval_counts_as_standard_fragmentation(self):
        records = [frame(i) for i in range(4)]
        records[1].update(pred_boxes=[[60, 60, 80, 90]], scores=[.9])
        output = track_records(records, "iou", IOU)
        scores, _ = tracking_metrics(output)
        self.assertEqual(scores["Frag"], 1)
        self.assertEqual(scores["CLR_FN"], 1)

    def test_all_missed_and_spurious_tracks_are_scored(self):
        records = [frame(i) for i in range(3)]
        for record in records:
            record.update(pred_boxes=[], scores=[])
        scores, _ = tracking_metrics(track_records(records, "iou", IOU))
        self.assertEqual(scores["HOTA"], 0.)
        self.assertEqual(scores["CLR_FN"], 3)
        negative = frame(3, boxes=[], identities=[])
        negative.update(pred_boxes=[[60, 60, 80, 90]], scores=[.99])
        scores, _ = tracking_metrics(track_records([*records, negative], "iou", IOU))
        self.assertEqual(scores["CLR_FP"], 1)

    def test_diagnostic_records_a_gap_even_when_the_entire_frame_has_no_outputs(self):
        records = [frame(i) for i in range(3)]
        records[1].update(pred_boxes=[], scores=[])
        summary, _ = track_diagnostics(track_records(records, "iou", IOU))
        self.assertEqual(summary["matched_observation_interruptions"], 1)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Install requirements-comparison.txt")
class TrackerAdapterTests(unittest.TestCase):
    def test_byte_recovers_low_score_detection_while_oc_byte_stage_is_off(self):
        records = [frame(0), frame(1), frame(2, scores=[.2])]
        byte = track_records(records, "bytetrack", BYTE)
        oc = track_records(records, "ocsort", OC)
        self.assertEqual(byte[0]["track_ids"], byte[2]["track_ids"])
        self.assertEqual(len(byte[2]["track_ids"]), 1)
        self.assertEqual(oc[2]["track_ids"], [])

    def test_all_adapters_accept_empty_frames_and_keep_frame_alignment(self):
        records = [frame(0, boxes=[], identities=[]), frame(1), frame(2),
                   frame(3, boxes=[], identities=[])]
        for kind, settings in [("iou", IOU), ("bytetrack", BYTE), ("ocsort", OC)]:
            with self.subTest(kind=kind):
                output = track_records(records, kind, settings)
                self.assertEqual([r["sample_id"] for r in output], [r["sample_id"] for r in records])
                self.assertEqual(output[0]["track_ids"], [])
                self.assertEqual(output[-1]["track_ids"], [])
                self.assertTrue(output[2]["track_ids"])


if __name__ == "__main__":
    unittest.main()
