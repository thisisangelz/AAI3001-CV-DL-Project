"""Balanced coverage, whole-recording summaries and safe resumable inference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from notebooks.video_pipeline import mobilenet_generalisation_gap as gap


def frame(sample, component, split="train", positive=True, detected=True):
    return dict(sample_id=sample, source_id="chimpact", split=split, component_uid=component,
        recording_group="recording-" + component, video_id="video-" + component,
        centre_frame=int(sample.rsplit("-", 1)[-1]), width=96, height=64,
        gt_boxes=[[10, 10, 30, 30]] if positive else [],
        pred_boxes=[[10, 10, 30, 30]] if detected else [], scores=[.9] if detected else [])


class GapTests(unittest.TestCase):
    def test_sampling_covers_small_components_and_spreads_temporal_positions(self):
        rows = pd.DataFrame([frame(f"sample-{i}", component) for component, count in (("a", 20), ("b", 20), ("c", 2)) for i in range(count)])
        rows["sample_id"] = rows.component_uid + "-" + rows.centre_frame.astype(str)
        selected = gap.recording_sample(rows, budget=12)
        self.assertEqual(selected.groupby("component_uid").size().to_dict(), {"a": 5, "b": 5, "c": 2})
        self.assertEqual(len(selected), 12)
        self.assertFalse(selected.sample_id.duplicated().any())
        positions = selected.loc[selected.component_uid.eq("a"), "centre_frame"].to_numpy()
        self.assertEqual((positions // 4).tolist(), [0, 1, 2, 3, 4])
        again = gap.recording_sample(rows.sample(frac=1, random_state=99), budget=12)
        self.assertEqual(selected.sample_id.tolist(), again.sample_id.tolist())

    def test_budget_cannot_silently_exclude_recordings_or_include_external(self):
        rows = pd.DataFrame([frame(f"s-{i}", str(i)) for i in range(3)])
        with self.assertRaisesRegex(ValueError, "cover every recording"):
            gap.recording_sample(rows, budget=2)
        rows["split"] = "external"
        with self.assertRaisesRegex(ValueError, "development frames only"):
            gap.recording_sample(rows)

    def test_equal_recording_mean_is_not_dominated_by_long_easy_recording(self):
        records = [frame(f"s-{i}", "easy") for i in range(10)]
        records += [frame("s-100", "hard", detected=False)]
        records += [frame("s-101", "background", positive=False)]
        records += [frame("s-102", "validation", split="val")]
        result = gap.summarise(records, repeats=100)
        train = result["summary"].loc[lambda x: x.split.eq("train")].iloc[0]
        self.assertAlmostEqual(train.mean_recording_AP50_95, 50)
        self.assertEqual(train.recording_components, 3)
        self.assertEqual(train.components_with_chimps, 2)
        self.assertAlmostEqual(train.FP_per_frame, 1 / 12)
        self.assertGreater(train.sample_AP50_95, train.mean_recording_AP50_95)
        self.assertAlmostEqual(result["gaps"].iloc[0].gap_pp, -50)
        self.assertTrue(np.isnan(result["gaps"].iloc[0].gap_95_low_pp))

    def test_component_bootstrap_is_reproducible_and_handles_too_few_groups(self):
        first = gap.bootstrap_gap([80, 90, 100], [10, 20, 30], repeats=200, seed=42)
        self.assertEqual(first, gap.bootstrap_gap([80, 90, 100], [10, 20, 30], repeats=200, seed=42))
        self.assertGreater(first[0], 0)
        self.assertTrue(all(np.isnan(x) for x in gap.bootstrap_gap([80], [10, 20])))

    def test_partial_predictions_are_not_reported_and_resume_does_not_repeat_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows = pd.DataFrame([frame(f"s-{i}", "train") for i in range(65)] +
                                [frame(f"s-{i}", "val", split="val") for i in range(65, 67)])
            identity = dict(helper=gap.bench.rf.file_hash(gap.__file__), samples=gap.external._fingerprint(rows),
                inference_batch=4, threshold=.5, bootstrap_repeats=100, seed=42)
            context = dict(config=gap.bench.DEFAULTS.copy(), device="cpu")
            plan = dict(context=context, rows=rows, directory=Path(temporary), identity=identity)
            cache = Path(temporary) / "validation.json"
            cache.write_text("{}")
            calls = []

            def infer(adapter, shard, config, progress=False):
                calls.append(len(shard))
                return shard.to_dict("records")

            val = rows.loc[rows.split.eq("val")].to_dict("records")
            with patch.object(gap.external, "check_context"), patch.object(gap.external, "_verify_images"), \
                    patch.object(gap.external, "load_control", return_value=object()), \
                    patch.object(gap.bench, "infer", side_effect=infer), \
                    patch.object(gap.external, "validation_records", return_value=(val, cache)):
                first = gap.run(plan, max_new_shards=1)
                self.assertFalse(first["status"]["complete"])
                self.assertTrue(first["gaps"].empty)
                final = gap.run(plan)
                self.assertTrue(final["status"]["complete"])
                self.assertEqual(calls, [64, 1])
                reopened = gap.run(plan, enabled=False)
                self.assertTrue(reopened["status"]["complete"])
                self.assertEqual(calls, [64, 1])


if __name__ == "__main__":
    unittest.main()
