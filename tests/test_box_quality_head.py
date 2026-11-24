"""Quality scoring must select geometry without consulting validation ground truth."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline import box_quality_head as qh
from video_pipeline import box_quality_evaluation as qe


class BoxQualityTests(unittest.TestCase):
    def test_quality_selects_tight_geometry_and_optionally_transfers_class_evidence(self):
        boxes = [[0, 0, 10, 10], [-1, -1, 11, 11], [30, 30, 40, 40]]
        scores, quality = [.2, .99, .7], [.95, .5, .8]
        selected, updated = qe.quality_nms(boxes, scores, quality, score_mode="cluster")
        self.assertEqual(selected, [0, 2])
        self.assertEqual(updated, [.99, .7])
        selected, updated = qe.quality_nms(boxes, scores, quality, score_mode="keep")
        self.assertEqual(selected, [2, 0])
        self.assertEqual(updated, [.7, .2])

    def test_final_cap_is_applied_after_class_confidence_sorting(self):
        boxes = [[0, 0, 10, 10], [30, 30, 40, 40]]
        selected, scores = qe.quality_nms(boxes, [.1, .9], [.99, .1], max_detections=1)
        self.assertEqual(selected, [1])
        self.assertEqual(scores, [.9])
        self.assertEqual(qe.quality_nms([], [], []), ([], []))

    def test_quality_nms_does_not_edit_inputs_and_validates_quality(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]])
        original = boxes.copy()
        qe.quality_nms(boxes, [.5, .7], [.9, .2])
        np.testing.assert_array_equal(boxes, original)
        with self.assertRaisesRegex(ValueError, "Quality"):
            qe.quality_nms(boxes, [.5, .7], [2, .2])

    def test_frame_sampling_is_order_independent_balanced_and_split_specific(self):
        rows = []
        for source in ["chimpact", "panaf500_chimp"]:
            for split in ["train", "val"]:
                for group in range(3):
                    for frame in range(5):
                        rows.append(dict(sample_id=f"{source}/{split}/{group}/{frame}",
                            source_id=source, split=split, component_uid=f"{source}/{split}/{group}",
                            video_id=f"{source}/{split}/{group}", centre_frame=frame))
        frame = pd.DataFrame(rows)
        a = qh.balanced_frames(frame, "train", 6, 42)
        b = qh.balanced_frames(frame.sample(frac=1, random_state=9), "train", 6, 42)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.groupby("source_id").size().tolist(), [6, 6])
        self.assertEqual(set(a.split), {"train"})
        self.assertEqual(a.component_uid.nunique(), 6)

    def test_training_ROI_sampling_covers_quality_bins_without_duplicates(self):
        values = np.linspace(0, 1, 200)
        indices = qh.stratified_rois(values, 32, 42)
        self.assertEqual(len(indices), 32)
        self.assertEqual(len(set(indices)), 32)
        self.assertEqual(set(np.minimum((values[indices] * 4).astype(int), 3)), {0, 1, 2, 3})
        np.testing.assert_array_equal(indices, qh.stratified_rois(values, 32, 42))

    def test_only_quality_head_parameters_receive_gradients(self):
        with torch.random.fork_rng(devices=[]):
            head = qh.QualityHead()
            self.assertEqual(sum(p.numel() for p in head.parameters()), 266241)
            features = torch.randn(8, qh.FEATURES)
            target = torch.linspace(0, 1, 8)
            torch.nn.functional.smooth_l1_loss(head(features), target).backward()
            self.assertTrue(all(p.grad is not None for p in head.parameters()))
            self.assertIsNone(features.grad)
            self.assertTrue(((head(features) >= 0) & (head(features) <= 1)).all())

    def test_postprocessing_predictions_are_independent_of_GT(self):
        record = dict(sample_id="s", case_id="D1", source_id="chimpact", video_id="v", component_uid="g",
            centre_frame=0, width=100, height=100, gt_boxes=[[0, 0, 10, 10]],
            candidate_boxes=[[0, 0, 10, 10], [-1, -1, 11, 11]], class_scores=[.2, .99],
            native_boxes=[[-1, -1, 11, 11]], native_scores=[.99])
        other = record | {"gt_boxes": [[50, 50, 60, 60]]}
        config = dict(min_score=.001, max_detections=100)
        for method in qe.METHODS:
            first = qe.postprocess(record, [.95, .5], method, config)
            second = qe.postprocess(other, [.95, .5], method, config)
            self.assertEqual(first["pred_boxes"], second["pred_boxes"])
            self.assertEqual(first["scores"], second["scores"])

    def test_full_validation_rejects_a_sliced_or_changed_pool(self):
        context = dict(frames=pd.DataFrame([dict(sample_id="s", image_path="image", video_path="video")]),
                       pin=dict(dataset=dict(selected_frames_sha256="different-pool")))
        with self.assertRaisesRegex(ValueError, "changed or sliced"):
            qe.evaluate_full_validation(context)


if __name__ == "__main__":
    unittest.main()
