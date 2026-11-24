"""Target assignment, per-logit derivatives and read-only audit reproducibility."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

module_path = Path(__file__).resolve().parents[1] / "notebooks/video_pipeline/boxquality_investigation.py"
spec = importlib.util.spec_from_file_location("boxquality_investigation", module_path)
investigation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(investigation)


def trace(method, background_best=False):
    pairs = [dict(proposal_index=0, proposal_IoU=.45 if background_best else .7,
                  assigned_gt=0, refined_best_gt=0, refined_IoU_same_gt=.9, refined_best_IoU=.9, score=.1),
             dict(proposal_index=1, proposal_IoU=.7, assigned_gt=0, refined_best_gt=0,
                  refined_IoU_same_gt=.6, refined_best_IoU=.6, score=.9)]
    boxes = [[0., 0., 10., 10.], [0., 0., 12., 12.]]
    stage = dict(boxes=boxes, scores=[.1, .9])
    return dict(sample_id="one", source_id="chimpact", video_id="chimpact/video", centre_frame=20,
                representative=True, population_weight=2., native_output_parity_verified=True,
                report_id=method, stages=dict(roi_decoded_all=copy.deepcopy(stage), roi_before_nms=stage),
                regression_pairs=pairs)


class InvestigationTests(unittest.TestCase):
    def test_tight_box_from_negative_proposal_retains_background_target(self):
        good, comparisons = investigation.inspect_trace(trace("quality_ce", background_best=True))
        self.assertEqual(len(good), 1)
        self.assertEqual(good[0]["target_q"], 0.)
        self.assertGreater(good[0]["foreground_logit_derivative"], 0.)
        self.assertTrue(comparisons[0]["reversal"])
        self.assertLess(comparisons[0]["best"]["target_q"], comparisons[0]["top"]["target_q"])

    def test_correct_quality_targets_encourage_both_desired_logit_directions(self):
        _, comparisons = investigation.inspect_trace(trace("quality_ce"))
        pair = comparisons[0]
        self.assertLess(pair["best"]["foreground_logit_derivative"], 0.)
        self.assertGreater(pair["top"]["foreground_logit_derivative"], 0.)

    def test_target_uses_originally_assigned_gt_not_best_refined_gt(self):
        pair = dict(proposal_IoU=.7, assigned_gt=0, refined_best_gt=1,
                    refined_IoU_same_gt=.2, refined_best_IoU=.9)
        self.assertEqual(investigation.hypothetical_target(pair), .2)

    def test_derivative_matches_finite_difference_of_soft_cross_entropy(self):
        q, z, epsilon = .8, -2., 1e-6
        def loss(x):
            return math.log1p(math.exp(x)) - q*x
        derivative = (loss(z + epsilon) - loss(z - epsilon)) / (2*epsilon)
        self.assertAlmostEqual(derivative, 1/(1+math.exp(-z)) - q, places=8)

    def test_artifacts_are_reproducible_and_inputs_remain_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value), encoding="utf-8")
            write(root / "models/quality_ce/selected_checkpoint.json", dict(epoch=20, run_id="test"))
            audit = root / "pipeline_audit/epoch_0020"
            write(audit / "status.json", dict(complete=True, run_id="test"))
            paths = []
            for method in ("reference", "quality_ce"):
                directory = audit / method / "fixture"
                write(directory / "identity.json", dict(method=method, run_id="test", frames=[dict(sample_id="one")]))
                write(directory / "status.json", dict(complete=True, report_id=method))
                path = directory / "frames/one.json"
                write(path, trace(method, background_best=method == "quality_ce"))
                paths.append(path)
            history = root / "models/quality_ce/history.csv"
            history.write_text("epoch,positive_rois,quality_bin_0_025,quality_bin_025_050,quality_bin_050_075,quality_bin_075_100,mean_positive_quality,mean_positive_score\n20,100,0,1,9,90,0.9,0.8\n", encoding="utf-8")
            originals = {p: p.read_bytes() for p in paths}
            first = investigation.run(root)
            second = investigation.run(root)
            self.assertEqual(first["directory"], second["directory"])
            self.assertEqual(first["target_rule_summary"], investigation.load_latest(root)["target_rule_summary"])
            self.assertTrue(first["status"]["no_inference"])
            self.assertTrue(first["status"]["no_training"])
            for p in paths:
                self.assertEqual(p.read_bytes(), originals[p])
            modified = next(r for r in first["target_rule_summary"] if r["method"] == "quality_ce")
            self.assertEqual(float(modified["good_candidates_background_target_pct"]), 100.)
            self.assertEqual(float(modified["reversal_target_order_correct_pct"]), 0.)


if __name__ == "__main__":
    unittest.main()
