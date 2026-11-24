"""Scientific safeguards for an image/annotation redundancy proxy."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_training_redundancy as inventory
from video_pipeline import mobilenet_redundancy_visuals as visuals


def fixture(scene_values, *, small=False):
    boxes = [[5, 5, 10, 10]] if small else [[5, 5, 25, 25]]
    rows = pd.DataFrame([dict(sample_id=f"s{i}", video_id="video", component_uid="recording", source_id="chimpact",
        native_video_id="video", centre_frame=i*10, timestamp_seconds=i*.4, width=100, height=100,
        gt_boxes=boxes, gt_chimp_ids=["animal"], instance_uids=[f"instance{i}"], split="train", num_chimps=1)
        for i in range(len(scene_values))])
    features = dict(scene=np.stack([np.full((32, 32, 3), v, np.uint8) for v in scene_values]),
        scene_hash=np.zeros(len(rows), np.uint64),
        crops=[np.full((1, 32, 32, 3), 100, np.uint8) for _ in rows.index],
        crop_hash=[np.zeros(1, np.uint64) for _ in rows.index])
    return rows, inventory.metadata(rows), features


class TrainingRedundancyTests(unittest.TestCase):
    def test_drift_cannot_chain_through_dropped_frames(self):
        rows, meta, features = fixture([20, 25, 30])
        self.assertTrue(inventory.accepts(inventory.compare(0, 1, rows, meta, features), inventory.PROFILES["strict"]))
        self.assertTrue(inventory.accepts(inventory.compare(1, 2, rows, meta, features), inventory.PROFILES["strict"]))
        self.assertFalse(inventory.accepts(inventory.compare(0, 2, rows, meta, features), inventory.PROFILES["strict"]))
        clusters, _ = inventory.cluster_profile(rows, meta, features, "strict")
        self.assertEqual(clusters.anchor_id.tolist(), ["s0", "s0", "s2"])

    def test_changed_animal_crop_is_retained_even_if_background_matches(self):
        rows, meta, features = fixture([20, 20])
        features["crops"][1][:] = 160
        pair = inventory.compare(0, 1, rows, meta, features)
        self.assertEqual(pair["scene_mae"], 0.)
        self.assertFalse(inventory.accepts(pair, inventory.PROFILES["exploratory"]))

    def test_new_annotated_identity_is_retained_despite_identical_pixels(self):
        rows, _, features = fixture([20, 20])
        rows.at[1, "gt_chimp_ids"] = ["another animal"]
        pair = inventory.compare(0, 1, rows, inventory.metadata(rows), features)
        self.assertFalse(pair["structural_ok"])
        self.assertFalse(inventory.accepts(pair, inventory.PROFILES["exploratory"]))

    def test_small_targets_keep_strict_appearance_safeguards(self):
        rows, meta, features = fixture([20, 20], small=True)
        features["crops"][1][:] = 113
        pair = inventory.compare(0, 1, rows, meta, features)
        self.assertLess(pair["crop_mae"], inventory.PROFILES["balanced"]["crop_mae"])
        self.assertGreater(pair["crop_mae"], inventory.PROFILES["strict"]["crop_mae"])
        self.assertFalse(inventory.accepts(pair, inventory.PROFILES["balanced"]))

    def test_quota_covers_strata_without_exceeding_population_or_budget(self):
        capacities = {("a",): 1, ("b",): 10, ("c",): 89}
        quotas = inventory.allocate(capacities, 20)
        self.assertEqual(sum(quotas.values()), 20)
        self.assertTrue(all(1 <= quotas[k] <= capacities[k] for k in quotas))
        with self.assertRaises(ValueError): inventory.allocate(capacities, 2)

    def test_finite_population_probability_matches_exact_small_example(self):
        # Five frames, a cluster of two, two draws: miss = C(3,2)/C(5,2).
        self.assertAlmostEqual(inventory.hit_probability(5, 2, 2), .7)
        self.assertEqual(inventory.hit_probability(5, 0, 2), 0.)
        self.assertEqual(inventory.hit_probability(5, 5, 1), 1.)

    def test_refreshed_core_coverage_matches_enumerated_cluster_selection(self):
        # Clusters {a,b}, {c}, {d}; choose one core cluster, its first member,
        # and one uniformly random remaining frame. Enumerate every outcome.
        groups = [(0, 1), (2,), (3,)]
        for target in groups:
            outcomes = []
            for chosen in groups:
                anchor = chosen[0]
                for extra in set(range(4))-{anchor}:
                    outcomes.append(bool({anchor, extra} & set(target)))
            expected = sum(outcomes)/len(outcomes)
            self.assertAlmostEqual(visuals.refreshed_core_hit(4, 2, len(target), 3, 1), expected)


if __name__ == "__main__": unittest.main()
