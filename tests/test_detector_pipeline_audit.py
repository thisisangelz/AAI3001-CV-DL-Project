"""Audit invariants: sampling weights, matching opportunity and stage attribution."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline import detector_pipeline_audit as audit


def manifest():
    rows = []
    for source in ("a", "b"):
        for component, n in (("big", 20), ("small", 5)):
            for i in range(n):
                rows.append(dict(sample_id=f"{source}_{component}_{i}", source_id=source,
                    video_id=f"{source}/{component}/video{i % 2}", component_uid=f"{source}/{component}",
                    split="val", centre_frame=i, width=100, height=100,
                    gt_boxes=[] if i % 4 == 0 else [[0, 0, 20, 20]]))
    rows.append(dict(rows[0], sample_id="test_only", component_uid="test_component", split="test"))
    rows.append(dict(rows[0], sample_id="train_only", component_uid="train_component", split="train"))
    return pd.DataFrame(rows)


def record(gt, proposals, refined, scores, kept):
    def stage(boxes, confidence=None):
        return dict(boxes=boxes, scores=confidence)
    stages = dict(rpn_top100=stage(proposals), rpn_all=stage(proposals),
        roi_decoded_all=stage(refined, scores), roi_before_nms=stage(refined, scores),
        roi_after_nms_uncapped=stage([refined[k] for k in kept], [scores[k] for k in kept]),
        final_native_floor=stage([refined[k] for k in kept], [scores[k] for k in kept]))
    stages["final_conf_0.50"] = stage([refined[k] for k in kept if scores[k] >= .5],
                                           [scores[k] for k in kept if scores[k] >= .5])
    early = [audit._measure(name, proposals, gt) for name in (
        "anchors", "rpn_decoded_all", "rpn_topk_before_size_score", "rpn_before_nms", "rpn_after_nms_uncapped")]
    return dict(gt_boxes=gt, stages=stages, early_metrics=early, settings=dict(roi_nms=.5))


class AuditTests(unittest.TestCase):
    def test_real_torchvision_zero_proposals_are_valid_for_empty_and_positive_gt(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with torch.random.fork_rng():
                config = audit.bench.DEFAULTS | dict(resolution=32)
                adapter = audit.bench.Adapter("fasterrcnn_mobile", config, pretrained=False, device="cpu")
                adapter.model.eval()
                # Force native proposal filtering to return no proposals. This
                # exercises the real BoxCoder [0, 8] edge case in BOTH tracers.
                adapter.model.rpn.score_thresh = 1.0
                for gt in ([], [[2, 2, 8, 8]]):
                    with self.subTest(gt=gt):
                        row = dict(sample_id="empty-proposals", source_id="a", video_id="a/video",
                            component_uid="a/group", centre_frame=0, split="val", width=32, height=32,
                            case_id="broad", is_focus=False, gt_boxes=gt, representative=True,
                            geometry_stress=False, review_stress=False, population_weight=1.)
                        row.update(audit._categories(row, audit.DEFAULTS))
                        trace = audit.trace_frame(adapter, torch.zeros(3, 32, 32), row, audit.DEFAULTS)
                        self.assertTrue(trace["native_output_parity_verified"])
                        self.assertTrue(trace["rpn_output_parity_verified"])
                        self.assertEqual(trace["stages"]["rpn_all"]["boxes"], [])
                        self.assertEqual(trace["stages"]["roi_decoded_all"]["boxes"], [])
                        metrics, details, pairs, events = audit.analyse_trace(trace, audit.DEFAULTS)
                        self.assertEqual(len(details), len(gt))
                        self.assertEqual((pairs, events), ([], []))
                        final = next(m for m in metrics if m["stage"] == "final_native_floor")
                        self.assertEqual(final["score_tp_50"], 0)
                        self.assertEqual(final["score_fp_50"], 0)
        finally:
            torch.set_num_threads(previous_threads)

    def test_cache_repair_reuses_only_exact_compatible_identity_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(sample_id="sample", source_id="a", video_id="a/video", centre_frame=4,
                component_uid="a/group", split="val", width=100, height=100, gt_boxes=[[0, 0, 20, 20]],
                case_id="broad", is_focus=False, representative=True, geometry_stress=False,
                review_stress=False, population_weight=1., image_sha256="image")
            meta.update(audit._categories(meta, audit.DEFAULTS))
            identity = dict(schema=1, protocol="native_hooks_stratified_validation_pipeline_v1",
                settings=audit.DEFAULTS, frames=[meta], checkpoint_sha256="checkpoint",
                helper_sha256="new-helper", stage_helper_sha256="new-stage-helper")
            old_pair = next(iter(audit.EMPTY_PROPOSAL_COMPATIBLE_HELPERS))
            old = identity | dict(helper_sha256=old_pair[0], stage_helper_sha256=old_pair[1])
            old_directory, new_directory = root / "old", root / "new"
            audit.stage_diag._write_json(old, old_directory / "identity.json")
            audit.stage_diag._write_json(identity, new_directory / "identity.json")
            saved = record(meta["gt_boxes"], meta["gt_boxes"], meta["gt_boxes"], [.9], [0]) | meta
            saved.update(report_id=audit.bench.rf.digest(old), native_output_parity_verified=True,
                         rpn_output_parity_verified=True)
            measurements, details, pairs, events = audit.analyse_trace(saved, audit.DEFAULTS)
            saved.update(measurements=measurements, gt_diagnostics=details, regression_pairs=pairs,
                         suppression_events=events)
            old_path = audit._frame_path(old_directory, "sample")
            audit.stage_diag._write_json(saved, old_path)
            original = old_path.read_bytes()
            plan = dict(directory=str(new_directory), report_id=audit.bench.rf.digest(identity), identity=identity)
            self.assertEqual(audit.reuse_empty_proposal_compatible_frames(plan), 1)
            copied = audit._read_trace(audit._frame_path(new_directory, "sample"), identity, meta)
            self.assertEqual(copied["inference_origin"]["report_id"], saved["report_id"])
            self.assertEqual(old_path.read_bytes(), original)
            self.assertEqual(audit.reuse_empty_proposal_compatible_frames(plan), 1)
            for changes in (dict(checkpoint_sha256="different"), dict(settings=audit.DEFAULTS | dict(seed=7))):
                with self.subTest(changes=changes):
                    changed = identity | changes
                    directory = root / ("different-" + next(iter(changes)))
                    audit.stage_diag._write_json(changed, directory / "identity.json")
                    different_plan = dict(directory=str(directory), report_id=audit.bench.rf.digest(changed), identity=changed)
                    self.assertEqual(audit.reuse_empty_proposal_compatible_frames(different_plan), 0)
                    self.assertFalse(audit._frame_path(directory, "sample").is_file())

    def test_probability_selection_is_order_independent_and_never_uses_test(self):
        settings = audit.DEFAULTS | dict(frames_per_source=10, min_per_component=2,
                                        stress_per_category_source=0, review_frames_per_video=0)
        first, inventory = audit.select_frames(manifest(), settings)
        second, _ = audit.select_frames(manifest().sample(frac=1, random_state=9), settings)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(set(first.split), {"val"})
        self.assertEqual(first.groupby("source_id").size().tolist(), [10, 10])
        self.assertEqual(first.component_uid.nunique(), 4)
        self.assertEqual(first.groupby("source_id").population_weight.sum().tolist(), [25., 25.])
        self.assertTrue((inventory.sampled_frames >= 2).all())

    def test_supplements_do_not_change_probability_sample_or_weights(self):
        settings = audit.DEFAULTS | dict(frames_per_source=10, min_per_component=2, review_frames_per_video=0)
        base, _ = audit.select_frames(manifest(), settings | dict(stress_per_category_source=0))
        supplement, _ = audit.select_frames(manifest(), settings | dict(stress_per_category_source=3))
        pd.testing.assert_frame_equal(base[["sample_id", "population_weight"]],
            supplement.loc[supplement.representative, ["sample_id", "population_weight"]].reset_index(drop=True))
        self.assertTrue((supplement.loc[~supplement.representative, "population_weight"] == 0).all())

    def test_insufficient_budget_and_split_leakage_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            audit.select_frames(manifest(), audit.DEFAULTS | dict(frames_per_source=3, min_per_component=2))
        rows = manifest()
        rows.loc[rows.split.eq("train"), "component_uid"] = "a/big"
        with self.assertRaisesRegex(ValueError, "crosses"):
            audit.select_frames(rows, audit.DEFAULTS)

    def test_maximum_matching_recovers_augmenting_path_and_never_double_counts(self):
        ious = np.array([[.90, .80], [.70, .10]])
        self.assertEqual(len(audit.maximum_matches(ious, .5)), 2)
        self.assertEqual(len(audit.maximum_matches(ious[:1], .5)), 1)
        self.assertEqual(audit.maximum_matches(np.zeros((0, 2)), .5), [])
        self.assertEqual(audit.maximum_matches(np.zeros((2, 0)), .5), [])

    def test_score_ordered_actual_recall_can_be_lower_than_geometric_opportunity(self):
        gt = [[0, 0, 20, 20], [10, 0, 30, 20]]
        boxes = [[0, 0, 30, 20], [0, 0, 20, 20]]
        m = audit._measure("final_native_floor", boxes, gt, [.9, .8])
        self.assertEqual(m["potential_matches_50"], 2)
        self.assertEqual(m["score_tp_50"], 1)
        self.assertEqual(m["score_fp_50"], 1)

    def test_regression_keeps_original_gt_instead_of_following_a_target_switch(self):
        gt = [[0, 0, 20, 20], [50, 0, 70, 20]]
        r = record(gt, [gt[0]], [gt[1]], [.9], [0])
        _, _, pairs, _ = audit.analyse_trace(r, audit.DEFAULTS)
        self.assertEqual(pairs[0]["assigned_gt"], 0)
        self.assertEqual(pairs[0]["refined_best_gt"], 1)
        self.assertEqual(pairs[0]["delta_IoU"], -1.)
        self.assertEqual(pairs[0]["refined_best_IoU"], 1.)

    def test_suppression_records_better_box_and_its_worse_higher_scored_parent(self):
        gt = [[0, 0, 20, 20]]
        boxes = [[0, 0, 20, 20], [0, 0, 25, 25]]
        r = record(gt, boxes, boxes, [.4, .9], [1])
        _, details, _, events = audit.analyse_trace(r, audit.DEFAULTS)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["better_box_suppressed"])
        self.assertEqual(events[0]["suppressor_index"], 1)
        self.assertAlmostEqual(events[0]["suppressor_same_gt_IoU"], .64, places=5)
        self.assertTrue(details[0]["ranking_reversal"])
        self.assertEqual(details[0]["roi_before_nms_best_IoU"], 1.)
        self.assertLess(details[0]["final_native_floor_best_IoU"], .75)

    def test_empty_frames_produce_false_positives_without_invented_recall(self):
        boxes = [[0, 0, 20, 20]]
        r = record([], boxes, boxes, [.9], [0])
        metrics, details, pairs, events = audit.analyse_trace(r, audit.DEFAULTS)
        self.assertEqual((details, pairs, events), ([], [], []))
        final = next(m for m in metrics if m["stage"] == "final_native_floor")
        self.assertEqual(final["score_fp_50"], 1)
        self.assertEqual(final["potential_matches_50"], 0)

    def test_equal_scores_are_separated_from_strict_ranking_reversals(self):
        gt = [[0, 0, 20, 20]]
        boxes = [[0, 0, 25, 25], [0, 0, 20, 20]]
        _, details, _, _ = audit.analyse_trace(record(gt, boxes, boxes, [1., 1.], [0]), audit.DEFAULTS)
        self.assertFalse(details[0]["ranking_reversal"])
        self.assertTrue(details[0]["ranking_score_tie"])

    def test_rpn_forward_losses_are_not_scores_and_hooks_are_always_removed(self):
        class RPN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Identity()
                self.anchor_generator = torch.nn.Identity()

            def forward(self):
                return [torch.zeros(0, 4)], {}

        model = torch.nn.Module()
        model.transform, model.rpn = torch.nn.Identity(), RPN()
        model.roi_heads = torch.nn.Module()
        model.roi_heads.box_predictor = torch.nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with audit._capture_rpn(model) as captured:
                model.rpn()
                self.assertEqual(len(captured["proposals"]), 1)
                self.assertNotIn("proposal_scores", captured)
                raise RuntimeError("failed forward")
        for module in (model.transform, model.rpn, model.rpn.head, model.rpn.anchor_generator,
                       model.roi_heads.box_predictor):
            self.assertEqual(len(module._forward_hooks), 0)

    def test_weighted_summary_uses_frame_weights_not_equal_component_average(self):
        rows = [dict(cohort="representative", source_id="a", stage="final_native_floor", GT=1, boxes=1,
            sample_id=str(i), video_id=str(i), component_uid=str(i), analysis_weight=w,
            covered_50=tp, covered_75=tp, potential_matches_50=tp, potential_matches_75=tp,
            score_tp_50=tp, score_tp_75=tp, score_fp_50=1-tp, score_fp_75=1-tp)
            for i, (w, tp) in enumerate([(9., 1), (1., 0)])]
        summary = audit._summary(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(summary.potential_recall50_pct, 90.)
        self.assertEqual(summary.FP50_per_frame, .1)

    def test_report_reopens_without_inference_and_checks_saved_metadata(self):
        for gt in ([[0, 0, 20, 20]], []):
            with self.subTest(gt=gt), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                meta = dict(sample_id="sample", source_id="a", video_id="a/video", centre_frame=4,
                    component_uid="a/group", split="val", width=100, height=100, gt_boxes=gt,
                    case_id="broad", is_focus=False, representative=True, geometry_stress=False,
                    review_stress=False, population_weight=2., image_sha256="image", **audit._categories(
                        dict(gt_boxes=gt, width=100, height=100), audit.DEFAULTS))
                identity = dict(protocol="native_hooks_stratified_validation_pipeline_v1",
                    settings=audit.DEFAULTS | dict(thresholds=[.5]), frames=[meta], checkpoint_sha256="checkpoint")
                r = record(gt, gt, gt, [.9] * len(gt), list(range(len(gt)))) | meta
                r.update(report_id=audit.bench.rf.digest(identity), native_output_parity_verified=True,
                         rpn_output_parity_verified=True)
                metrics, details, pairs, events = audit.analyse_trace(r, audit.DEFAULTS)
                r.update(measurements=metrics, gt_diagnostics=details, regression_pairs=pairs, suppression_events=events)
                audit.stage_diag._write_json(identity, directory / "identity.json")
                path = audit._frame_path(directory, "sample")
                audit.stage_diag._write_json(r, path)
                result = audit.load_report(directory)
                self.assertTrue(result["status"]["complete"])
                self.assertTrue((directory / "stage_summary.csv").is_file())
                before = path.read_bytes()
                with patch.object(audit.compat, "load_selected", side_effect=AssertionError("Unexpected inference")):
                    audit.load_report(directory)
                self.assertEqual(path.read_bytes(), before)
                r["split"] = "test"
                path.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError, "metadata differs"):
                    audit.load_report(directory)


if __name__ == "__main__":
    unittest.main()
