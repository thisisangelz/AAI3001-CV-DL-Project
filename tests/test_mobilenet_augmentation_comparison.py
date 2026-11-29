"""Safeguards against misleading model/condition comparisons."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from notebooks.video_pipeline import mobilenet_augmentation_comparison as audit


def record(sample, *, source="chimpact", component="a"):
    return dict(sample_id=sample, source_id=source, component_uid=component,
        video_id=component, centre_frame=0, width=100, height=100,
        gt_boxes=[[0, 0, 10, 10], [1, 0, 11, 10]], pred_boxes=[[0, 0, 10, 10]], scores=[.9])


class AugmentationComparisonTests(unittest.TestCase):
    def test_predictions_are_bound_to_actual_checkpoint_tensors(self):
        identity = dict(val_sha256="samples", arm="lighting")
        state = {"w": torch.tensor([1.])}; weights = audit.lean.state_hash(state)
        checkpoint = dict(run=audit.bench.rf.digest(identity), arm="lighting", epoch=20,
                          weights_sha256=weights, model=state)
        prediction = dict(run=checkpoint["run"], arm="lighting", epoch=20,
                          weights=weights, samples="samples", scope="val")
        self.assertEqual(audit.validate_prediction_identity(prediction, checkpoint, identity, "lighting", 20), weights)
        changed = deepcopy(checkpoint); changed["model"]["w"] += 1
        with self.assertRaises(ValueError):
            audit.validate_prediction_identity(prediction, changed, identity, "lighting", 20)
        with self.assertRaises(ValueError):
            audit.validate_prediction_identity(prediction, checkpoint, identity, "lighting", 17)

    def test_reviewed_difficult_target_cannot_steal_an_easy_targets_detection(self):
        r = record("s")
        with tempfile.TemporaryDirectory() as folder:
            context = dict(directory=Path(folder), ledger={"s": "sha"}, settings=dict(score_cutoff=.5),
                lookup={m: {"s": r} for m in audit.METHODS})
            # The only prediction belongs to G0, even though it overlaps G1 too.
            case = dict(case_id="difficult", sample_id="s", image_sha256="sha",
                        review_targets={"overlap": [1]})
            table = audit.reviewed_results(context, [case])
            self.assertTrue(table.hit50.eq(0).all())
            alias = {**case, "case_id": "same-image-alias"}
            repeated = audit.reviewed_results(context, [case, alias])
            self.assertEqual(len(repeated), len(audit.METHODS))
            self.assertTrue(repeated.GT.eq(1).all())

    def test_reviews_reject_wrong_image_and_invalid_target_indices(self):
        context = dict(ledger={"s": "sha"}, lookup={"original_control": {"s": record("s")}})
        for sha, indices in [("changed", [0]), ("sha", [2]), ("sha", [True]), ("sha", [0, 0])]:
            with self.subTest(sha=sha, indices=indices), self.assertRaises(ValueError):
                audit.validate_reviews(context, [dict(sample_id="s", image_sha256=sha,
                    review_targets={"occlusion": indices})])

    def test_recording_bootstrap_preserves_pairing_and_zero_target_clusters(self):
        identical = audit.paired_cluster_interval([2, 0, 5], [2, 0, 5], [3, 0, 8], repetitions=500)
        self.assertEqual(identical, (0., 0.))
        positive = audit.paired_cluster_interval([0, 0, 0], [1, 0, 2], [2, 0, 3], repetitions=500)
        self.assertGreater(positive[0], 0)
        self.assertEqual(audit.paired_cluster_interval([0, 0], [1, 0], [2, 0]), (None, None))
        with self.assertRaises(ValueError):
            audit.paired_cluster_interval([3], [0], [2])

    def test_AP_on_unlabelled_empty_scene_group_is_undefined_not_zero(self):
        frame = pd.DataFrame([dict(sample_id="a", source_id="chimpact", component_uid="a", n_gt=0),
                              dict(sample_id="b", source_id="panaf500_chimp", component_uid="b", n_gt=0)])
        with tempfile.TemporaryDirectory() as folder, patch.object(audit, "ap", return_value={k: None for k in audit.METRICS}):
            table = audit.score_groups(dict(directory=Path(folder)), frame, {"empty": ["a", "b"]})
            self.assertTrue(table.AP50_95.isna().all())
            self.assertTrue(table.delta_AP50_95.isna().all())

    def test_exact_ap_bootstrap_retains_repeated_recordings_and_resumes(self):
        rows = pd.DataFrame([dict(sample_id="a1", source_id="chimpact", component_uid="a"),
                             dict(sample_id="b1", source_id="chimpact", component_uid="b")])
        lookup = {m: {r["sample_id"]: record(r["sample_id"]) for r in rows.to_dict("records")}
                  for m in audit.METHODS}
        calls = []
        def score(records):
            calls.append([r["sample_id"] for r in records]); return {"AP50_95": 12.}
        with tempfile.TemporaryDirectory() as folder:
            context = dict(directory=Path(folder), settings=dict(seed=42), lookup=lookup, provenance={})
            with patch.object(audit.lean, "ap_metrics", side_effect=score):
                first = audit.optional_ap_bootstrap(context, rows, repetitions=8, max_new_replicates=3)
                self.assertEqual(first.replicates.unique().tolist(), [3])
                audit.optional_ap_bootstrap(context, rows, repetitions=8, max_new_replicates=0)
                self.assertEqual(len(calls), 3*len(audit.METHODS))
                finished = audit.optional_ap_bootstrap(context, rows, repetitions=8)
                self.assertEqual(finished.replicates.unique().tolist(), [8])
                self.assertTrue(finished.lo.eq(0).all())
                self.assertTrue(any(len(set(ids)) < len(ids) for ids in calls))


if __name__ == "__main__": unittest.main()
