"""Scientific safeguards for the condition comparison, without real model runs."""
import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_condition_comparison as audit


class ConditionComparisonTests(unittest.TestCase):
    def test_box_overlap_is_not_crowding_and_uses_smaller_box_fraction(self):
        separated = [[5, 5, 25, 25], [40, 5, 60, 25], [70, 5, 90, 25]]
        self.assertEqual(audit.geometry(separated, 100, 100)["group"], "crowded_separated")
        # Containment gives IoM=1 despite low IoU; not a visibility assertion.
        overlap = audit.geometry([[0, 0, 100, 100], [10, 10, 20, 20]], 100, 100)
        self.assertEqual(overlap["max_iom"], 1.)
        self.assertEqual(overlap["target_overlap"], [True, True])
        self.assertEqual(audit.geometry([], 100, 100)["group"], "empty")

    def test_spacing_is_per_video_and_handles_float_boundary(self):
        table = pd.DataFrame([
            dict(video_id=video, sample_id=video+str(i), centre_frame=i, timestamp_seconds=t)
            for video in ("a", "b") for i, t in enumerate([0., .04, .39999999, .44, .8])])
        self.assertEqual(set(audit.spaced_ids(table)), {"a0", "a2", "a4", "b0", "b2", "b4"})

    def test_matching_retains_equal_counts_only_within_shared_conditions(self):
        rows = []
        for source, n in zip(audit.SOURCES, (5, 2)):
            for i in range(n):
                rows.append(dict(sample_id=source+str(i), source=source, group="single",
                    count_bin="1", size_bin="1-4%", component_uid=str(i % 2), video_id=str(i)))
        rows.append(dict(sample_id="unsupported", source="chimpact", group="crowded_separated",
                         count_bin="3-4", size_bin="1-4%", component_uid="z", video_id="z"))
        table = pd.DataFrame(rows)
        ids, _ = audit.matched_ids(table)
        selected = table.loc[table.sample_id.isin(ids)]
        self.assertEqual(selected.groupby("source").size().tolist(), [2, 2])
        self.assertNotIn("unsupported", ids)
        self.assertEqual(set(ids), set(audit.matched_ids(table.sample(frac=1, random_state=12))[0]))
        self.assertEqual(selected.loc[selected.source.eq("chimpact"), "component_uid"].nunique(), 2)

    def test_match_all_gt_before_slicing_difficult_targets(self):
        record = dict(gt_boxes=[[0, 0, 10, 10], [1, 0, 11, 10]],
                      pred_boxes=[[0, 0, 10, 10]], scores=[.9])
        # A single detection cannot count for both overlapping chimps.
        self.assertEqual(audit.match_targets(record, .5, .5), [(0, 0)])
        self.assertEqual(audit.match_targets(record, .95, .5), [])
        self.assertEqual(audit.match_targets(dict(gt_boxes=[], pred_boxes=[], scores=[])), [])


if __name__ == "__main__":
    unittest.main()
