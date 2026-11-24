"""Fixed-epoch historical comparisons must not select or retrain the control."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from notebooks.video_pipeline import mobilenet_sampling_reference as reference
from tools.add_mobilenet_epoch12_reference import update_notebook


def predictions(value):
    metrics = pd.DataFrame([dict(source=s, frames=1, AP50_95=value, AP50_75=value+10,
        AP50=value+20, AP75=value-2, AR100=value+15) for s in ["chimpact", "panaf500_chimp", "source_macro"]])
    return dict(status=dict(complete=True), metrics=metrics)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        pd.DataFrame([dict(epoch=12, source_macro_AP50_95=.4, chimpact_AP50_95=.4,
                           panaf500_chimp_AP50_95=.4)]).to_csv(self.root / "history.csv", index=False)
        self.reference = dict(run_dir=self.root, source=self.root,
            identity=dict(comparison_role="historical_control_fixed_epoch"))

    def tearDown(self):
        self.temporary.cleanup()

    def test_report_compares_fixed_epoch_and_reads_cached_results_without_inference(self):
        history = (self.root / "history.csv").read_bytes()
        with patch.object(reference, "_check"), \
             patch.object(reference, "_candidate_predictions", return_value=predictions(42)) as candidate, \
             patch.object(reference, "_reference_predictions", return_value=predictions(40)) as original, \
             patch.object(reference.sampling, "train", side_effect=AssertionError("No training")), \
             patch.object(reference.sampling, "selected_epoch", side_effect=AssertionError("No selection")):
            table = reference.report({}, self.reference, through=12, run=True)
            candidate.assert_called_once_with({}, 12)
            original.assert_called_once_with({}, self.reference, "val")
            self.assertEqual(set(table.selected_epoch), {12})
            self.assertEqual(set(table.checkpoint_policy), {"fixed_epoch"})
            new = table.loc[table.arm.eq("source_component")]
            self.assertTrue((new.delta_vs_original_AP50_75 == 2).all())
            self.assertTrue((new.delta_vs_original_AP50_95 == 2).all())
            candidate.reset_mock(); original.reset_mock()
            cached = reference.report({}, self.reference, through=12, run=False)
            self.assertEqual(len(cached), 6)
            candidate.assert_not_called(); original.assert_not_called()
        self.assertEqual((self.root / "history.csv").read_bytes(), history)

    def test_incomplete_candidate_does_not_start_historical_validation(self):
        with patch.object(reference, "_check"), \
             patch.object(reference, "_candidate_predictions", side_effect=ValueError("Resume section 6 first")), \
             patch.object(reference, "_reference_predictions") as original:
            with self.assertRaisesRegex(ValueError, "Resume section 6"):
                reference.report({}, self.reference, run=True)
            original.assert_not_called()

    def test_gap_uses_identical_samples_and_retains_split_and_recording_groups(self):
        rows = pd.DataFrame([dict(sample_id=f"{split}-{source}", split=split,
                source_id=source, recording_group=f"recording-{split}-{source}")
            for split in ["train", "val"] for source in ["chimpact", "panaf500_chimp"]])
        context = dict(gap_rows=rows, config=dict(seed=42))
        observed = []

        def predict(*args, **kwargs):
            scope = args[2] if len(args) > 2 else "val"
            split = "train" if scope == "train_gap" else "val"
            return dict(records=[dict(sample_id=r.sample_id, score=1) for r in rows.itertuples() if r.split == split])

        def summarise(records, **kwargs):
            observed.append(deepcopy(records))
            value = 8 if len(observed) == 1 else 10
            return dict(per_recording=pd.DataFrame([dict(AP50_95=value)]),
                summary=pd.DataFrame([dict(sample_AP50_95=value)]),
                gaps=pd.DataFrame([dict(source=s, gap_pp=value) for s in ["chimpact", "panaf500_chimp"]]))

        with patch.object(reference, "_check"), \
             patch.object(reference, "_candidate_predictions", side_effect=predict), \
             patch.object(reference, "_reference_predictions", side_effect=lambda ctx, ref, scope, *args: predict(ctx, 12, scope)), \
             patch.object(reference.sampling.gap, "summarise", side_effect=summarise), \
             patch.object(reference.sampling, "train", side_effect=AssertionError("No training")):
            table = reference.generalisation_check(context, self.reference, run=True)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual({r["sample_id"] for r in observed[0]}, set(rows.sample_id))
        self.assertTrue(all("recording_group" in r and "split" in r for r in observed[0]))
        self.assertTrue((table.loc[table.arm.eq("source_component"), "delta_gap_vs_original_pp"] == -2).all())

    def test_notebook_upgrade_is_idempotent_and_keeps_training_off(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/mobilenet_experiment_sampling.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        first = update_notebook(deepcopy(notebook))
        second = update_notebook(deepcopy(first))
        self.assertEqual(first, second)
        for cell in first["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
        config = "".join(first["cells"][4]["source"])
        self.assertIn('SELECTED_ARMS = ["source_component"]', config)
        self.assertIn('TRAIN_TO_EPOCH = 12 if PHASE == "pilot" else 30', config)
        self.assertIn('RUN_TRAINING = False', config)


if __name__ == "__main__":
    unittest.main()
