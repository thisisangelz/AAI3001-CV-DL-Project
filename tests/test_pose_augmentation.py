import random
import unittest

import cv2  # noqa: F401
import numpy as np
import torch

from notebooks.exploration.train_chimpact_pose import apply_pose_augmentation


class PoseAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 200, 3), 128, dtype=np.uint8)
        self.boxes = torch.tensor([[20.0, 10.0, 180.0, 90.0]])
        self.keypoints = torch.zeros((1, 16, 3), dtype=torch.float32)
        self.keypoints[0, :, 0] = 100.0
        self.keypoints[0, :, 1] = 50.0
        self.keypoints[0, :, 2] = 2.0

    def test_none_preserves_inputs(self):
        image, boxes, keypoints = apply_pose_augmentation(
            self.image.copy(), self.boxes.clone(), self.keypoints.clone(), "none"
        )
        np.testing.assert_array_equal(image, self.image)
        self.assertTrue(torch.equal(boxes, self.boxes))
        self.assertTrue(torch.equal(keypoints, self.keypoints))

    def test_robust_keeps_targets_valid(self):
        random.seed(7)
        np.random.seed(7)
        image, boxes, keypoints = apply_pose_augmentation(
            self.image.copy(), self.boxes.clone(), self.keypoints.clone(), "robust"
        )
        self.assertEqual(image.shape, self.image.shape)
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(float(boxes[0, 2]), float(boxes[0, 0]))
        self.assertGreater(float(boxes[0, 3]), float(boxes[0, 1]))
        self.assertTrue(bool((boxes[:, [0, 2]] >= 0).all()))
        self.assertTrue(bool((boxes[:, [0, 2]] <= 200).all()))
        self.assertTrue(bool((boxes[:, [1, 3]] >= 0).all()))
        self.assertTrue(bool((boxes[:, [1, 3]] <= 100).all()))
        visible = keypoints[:, :, 2] > 0
        self.assertTrue(bool((keypoints[:, :, 0][visible] >= 0).all()))
        self.assertTrue(bool((keypoints[:, :, 0][visible] < 200).all()))
        self.assertTrue(bool((keypoints[:, :, 1][visible] >= 0).all()))
        self.assertTrue(bool((keypoints[:, :, 1][visible] < 100).all()))

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_pose_augmentation(
                self.image.copy(), self.boxes.clone(), self.keypoints.clone(), "unknown"
            )


if __name__ == "__main__":
    unittest.main()
