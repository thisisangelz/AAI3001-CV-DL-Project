import unittest

from privi.predict_raw_video import GreedyIoUTracker


class TrackerTests(unittest.TestCase):
    def test_tracks_overlapping_boxes_and_creates_new_identity(self):
        tracker = GreedyIoUTracker(iou_threshold=0.2, max_missed=1)
        first = tracker.update([[10, 10, 30, 30], [60, 10, 80, 30]])
        second = tracker.update([[12, 10, 32, 30], [62, 10, 82, 30]])
        third = tracker.update([[5, 60, 25, 80]])

        self.assertEqual(first, [1, 2])
        self.assertEqual(second, [1, 2])
        self.assertEqual(third, [3])


if __name__ == "__main__":
    unittest.main()
