"""Safeguards for mechanism attribution and exact promotion-pair selection."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_ranking_pipeline_audit as audit


class RankingPipelineAuditTests(unittest.TestCase):
    def test_pair_selection_matches_real_promotion_loss_and_excludes_gt_append(self):
        settings = audit.ranking.LOSS_DEFAULTS
        boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 12., 10.], [0., 0., 10., 10.]])
        rows = [dict(position=i, label=1, origin="rpn" if i < 2 else "appended_gt", assigned_gt=0,
            refined_best_gt=0, quality=q, margin=m, score=.8, refined_box=boxes[i].tolist())
            for i, (q, m) in enumerate([(.85, 1.2), (.6, 2.), (1., 5.)])]
        pairs = audit.select_loss_pairs(rows, 1, .5, settings)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["better_position"], pairs[0]["loose_position"]), (0, 1))
        official, _ = audit.ranking.promotion_loss(torch.tensor([1.2, 2.]), torch.tensor([.85, .6]),
            torch.tensor([0, 0]), boxes[:2], 1, .5, settings)
        self.assertAlmostEqual(pairs[0]["penalty"], float(official), places=6)
        self.assertFalse(pairs[0]["correct_order"])

    def test_accurate_different_animals_are_outside_same_gt_loss(self):
        boxes = [[0, 0, 100, 100], [20, 0, 120, 100]]
        record = dict(gt_boxes=boxes, settings=dict(roi_nms=.5), stages={
            "rpn_all": dict(boxes=boxes), "roi_decoded_all": dict(boxes=boxes, scores=[.8, .9]),
            "roi_before_nms": dict(boxes=boxes, scores=[.8, .9])})
        result = audit.pair_scope(record, 0, 1, audit.ranking.LOSS_DEFAULTS)
        self.assertFalse(result["hypothetically_in_scope"])
        self.assertIn("different_original_GT_assignments", result["exclusion_reasons"])
        self.assertEqual(result["child_refined_GT"], 0)
        self.assertEqual(result["parent_refined_GT"], 1)

    def test_original_background_is_distinct_from_refined_quality(self):
        gt = [[0, 0, 100, 100]]
        record = dict(gt_boxes=gt, settings=dict(roi_nms=.5), stages={
            "rpn_all": dict(boxes=[[0, 0, 100, 100], [80, 0, 180, 100]]),
            "roi_decoded_all": dict(boxes=[[0, 0, 100, 100], [0, 0, 130, 100]], scores=[.8, .9]),
            "roi_before_nms": dict(boxes=[[0, 0, 100, 100], [0, 0, 130, 100]], scores=[.8, .9])})
        result = audit.pair_scope(record, 0, 1, audit.ranking.LOSS_DEFAULTS)
        self.assertIn("suppressor_original_background", result["exclusion_reasons"])
        self.assertGreater(audit.conditions.iou_matrix([record["stages"]["roi_before_nms"]["boxes"][1]], gt)[0, 0], .5)

    def test_one_candidate_cannot_supply_two_distinct_recall_matches(self):
        matrix = np.array([[.9, .9]])
        self.assertEqual(len(audit.pipeline.maximum_matches(matrix, .75)), 1)


if __name__ == "__main__": unittest.main()
