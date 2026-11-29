"""Affected-target accounting and unchanged-transform RNG safeguards."""
import random
import unittest
import numpy as np
from notebooks.video_pipeline import mobilenet_augmentation_stress as stress
from notebooks.video_pipeline import mobilenet_augmentation_stress_visuals as visuals


class StressEvaluationTests(unittest.TestCase):
    def test_pasted_detection_does_not_count_as_a_detected_host(self):
        record=dict(sample_id="synthetic",component_uid="recording",width=100,height=100,
            gt_boxes=[[0,0,100,100],[20,20,40,40]],pred_boxes=[[20,20,40,40]],scores=[.99])
        host=stress._metrics([record],{"synthetic":[0]},stress.DEFAULTS)
        foreground=stress._metrics([record],{"synthetic":[1]},stress.DEFAULTS)
        self.assertEqual(host["detected50"],0)
        self.assertEqual(foreground["detected50"],1)
        self.assertEqual(host["AP50_95"],foreground["AP50_95"])
        self.assertGreater(host["AP50_95"],0)  # Frame AP retains foreground GT.

    def test_host_trace_does_not_change_random_sequence(self):
        plain=random.Random(7319);trace=stress.TraceRandom(7319)
        for _ in range(10):
            self.assertEqual(plain.random(),trace.random())
            selected=plain.choice([0,2,4]);self.assertEqual(selected,trace.choice([0,2,4]))
            self.assertEqual(trace.host,selected)
            self.assertEqual(plain.getrandbits(64),trace.getrandbits(64))

    def test_one_detection_cannot_count_for_two_real_overlapping_chimps(self):
        record=dict(sample_id="real",component_uid="recording",width=100,height=100,
            gt_boxes=[[0,0,50,50],[1,0,51,50]],pred_boxes=[[0,0,50,50]],scores=[.9])
        metrics=stress._metrics([record],{"real":[0,1]},stress.DEFAULTS)
        self.assertEqual(metrics["GT_affected"],2)
        self.assertEqual(metrics["detected50"],1)

    def test_quality_exclusion_removes_every_variant_equally_and_preserves_raw(self):
        rows=[dict(sample_id="bad_base",original_sample_id="bad"),
              dict(sample_id="bad_paste",original_sample_id="bad"),
              dict(sample_id="good_base",original_sample_id="good")]
        raw={m:list(rows) for m in stress.compare.METHODS}
        clean=visuals.quality_filter(raw,dict(original_sample_ids=["bad"]))
        self.assertTrue(all(len(r)==1 for r in clean.values()))
        self.assertTrue(all(len(r)==3 for r in raw.values()))
        with self.assertRaises(ValueError):visuals.quality_filter(raw,dict(original_sample_ids=["unknown"]))


if __name__=="__main__":unittest.main()
