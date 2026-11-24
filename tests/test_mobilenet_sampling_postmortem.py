"""Check diagnostic counts do not conflate duplicates, misses and AP."""
import unittest
from notebooks.video_pipeline.mobilenet_sampling_postmortem import frame_metrics


class FrameMetricTests(unittest.TestCase):
    def test_duplicate_boxes_do_not_count_as_multiple_true_positives(self):
        result=frame_metrics(dict(gt_boxes=[[0,0,10,10]],pred_boxes=[[0,0,10,10],[0,0,10,10]],scores=[.9,.8]))
        self.assertEqual(result["TP75_c50"],1)
        self.assertEqual(result["FP75_c50"],1)
        self.assertEqual(result["FN75_c50"],0)

    def test_low_confidence_good_box_is_available_but_not_visible_at_point_five(self):
        result=frame_metrics(dict(gt_boxes=[[0,0,10,10]],pred_boxes=[[0,0,10,10]],scores=[.2]))
        self.assertEqual(result["TP75_floor"],1)
        self.assertEqual(result["TP75_c50"],0)
        self.assertEqual(result["FN75_c50"],1)

    def test_empty_frame_detections_are_false_positives(self):
        result=frame_metrics(dict(gt_boxes=[],pred_boxes=[[0,0,10,10]],scores=[.9]))
        self.assertEqual(result["TP50_c50"],0)
        self.assertEqual(result["FP50_c50"],1)
        self.assertEqual(result["FN50_c50"],0)


if __name__=="__main__":unittest.main()
