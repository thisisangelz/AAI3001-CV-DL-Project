"""Analytic checks for Soft-NMS decay, reselection, floors and immutable inputs."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline.detector_soft_nms import soft_nms


class SoftNMSTests(unittest.TestCase):
    def test_gaussian_reselects_after_decay_and_preserves_input(self):
        boxes = np.array([[0., 0., 10., 10.], [0., 0., 10., 10.], [20., 20., 30., 30.]])
        scores = np.array([.9, .8, .7])
        original_boxes, original_scores = boxes.copy(), scores.copy()
        indices, updated = soft_nms(boxes, scores, method="gaussian", sigma=.5)
        self.assertEqual(indices, [0, 2, 1])
        np.testing.assert_allclose(updated, [.9, .7, .8 * math.exp(-2)])
        np.testing.assert_array_equal(boxes, original_boxes)
        np.testing.assert_array_equal(scores, original_scores)

    def test_continuous_coordinates_have_no_inclusive_pixel_offset(self):
        indices, scores = soft_nms([[0, 0, 1, 1], [.5, 0, 1.5, 1]], [.9, .8], sigma=.5)
        self.assertEqual(indices, [0, 1])
        self.assertAlmostEqual(scores[1], .8 * math.exp(-(1 / 3) ** 2 / .5))

    def test_linear_only_decays_above_threshold(self):
        boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [5, 0, 15, 10]]
        indices, scores = soft_nms(boxes, [.9, .8, .7], method="linear", iou_threshold=.5)
        self.assertEqual(indices, [0, 2])
        np.testing.assert_allclose(scores, [.9, .7])

    def test_empty_input_score_floor_cap_and_ties(self):
        self.assertEqual(soft_nms([], []), ([], []))
        boxes = [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]]
        self.assertEqual(soft_nms(boxes, [.5, .5, .5], max_detections=2)[0], [0, 1])
        self.assertEqual(soft_nms(boxes, [.001, .001, .001], score_floor=.001), ([], []))

    def test_invalid_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            soft_nms([[0, 0, 1, 1]], [.5], sigma=0)
        with self.assertRaisesRegex(ValueError, "Non-positive"):
            soft_nms([[0, 0, 0, 1]], [.5])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            soft_nms([[0, 0, 1, 1]], [np.nan])


if __name__ == "__main__":
    unittest.main()
