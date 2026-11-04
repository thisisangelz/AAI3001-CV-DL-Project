"""Focused checks of the pilot's stopping, atomic ledger and epoch-boundary recovery."""
from copy import deepcopy
from dataclasses import asdict
import json
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from notebooks.video_pipeline.pilot import (
    PilotProgress, PilotRun, atomic_save, atomic_write, learning_rates, rng_state, restore_rng,
)


VERIFY = Path(__file__).resolve().parents[1] / "notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/_verification"
RULES = {"max_epochs": 10, "first_eligible_epoch": 6, "patience": 3, "min_delta": .001}


class StoppingTests(unittest.TestCase):
    def test_burn_in_and_earliest_stop(self):
        progress = PilotProgress(**RULES)
        for epoch in range(1, 9):
            progress.observe(epoch, .5)
            self.assertEqual(progress.bad_checks, max(0, epoch - 5))
            self.assertEqual(progress.finished, epoch == 8)
        self.assertEqual(progress.reason, "early_stopping")

    def test_raw_best_and_meaningful_reference_are_distinct(self):
        progress = PilotProgress(**RULES)
        for epoch in range(1, 6):
            progress.observe(epoch, .5)
        self.assertTrue(progress.observe(6, .5005))
        self.assertEqual(progress.best_epoch, 6)
        self.assertEqual(progress.bad_checks, 1)
        self.assertEqual(progress.reference_ap, .5)
        self.assertTrue(progress.observe(7, .501))  # cumulative +.001 is meaningful
        self.assertEqual(progress.bad_checks, 0)
        self.assertAlmostEqual(progress.reference_ap, .501)

    def test_burn_in_reference_uses_peak_not_last_score(self):
        progress = PilotProgress(**RULES)
        for epoch, ap in enumerate([.4, .5, .6, .5, .4, .55], 1):
            progress.observe(epoch, ap)
        self.assertEqual(progress.reference_ap, .6)
        self.assertEqual(progress.best_epoch, 3)
        self.assertEqual(progress.bad_checks, 1)

    def test_progress_rejects_partial_or_duplicate_epoch(self):
        progress = PilotProgress(**RULES)
        with self.assertRaises(ValueError):
            progress.observe(2, .5)
        with self.assertRaises(ValueError):
            progress.observe(1, float("nan"))

    def test_resume_preserves_reference_and_patience(self):
        progress = PilotProgress(**RULES)
        for epoch in range(1, 8):
            progress.observe(epoch, .5)
        resumed = PilotProgress(**asdict(progress))
        resumed.observe(8, .5002)
        self.assertTrue(resumed.finished)
        self.assertEqual(resumed.best_epoch, 8)
        self.assertEqual(resumed.bad_checks, 3)

    def test_budget_takes_precedence_at_epoch_ten_and_cannot_be_extended(self):
        progress = PilotProgress(**RULES)
        for epoch in range(1, 11):
            progress.observe(epoch, .5 if epoch < 7 else .6)
        self.assertEqual(progress.reason, "max_epochs")
        with self.assertRaises(ValueError):
            progress.observe(11, .7)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        VERIFY.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=VERIFY)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_state(self, identity=None):
        return PilotRun("fasterrcnn", self.directory / "best.pt", self.directory / "latest.pt",
                        identity or {"dataset": "a", "training": {"epochs": 10}}, RULES, "AP50_95", "ordinary")

    def commit(self, run, epoch, score):
        improved = run.record(epoch, score, {"train_loss": 1 / epoch})
        run.commit({"model_state": {"weight": torch.tensor([epoch])}, "optimizer": {"state": epoch},
                    "scheduler": {"last_epoch": epoch}}, {"epoch": epoch} if improved else None)

    def test_incomplete_resumes_even_with_best_and_repairs_history(self):
        run = self.run_state()
        self.assertEqual(run.inspect()[0], "fresh")
        self.commit(run, 1, .5)
        self.assertTrue(run.best.exists())
        pd.DataFrame([{"epoch": 99}]).to_csv(run.history_path, index=False)
        resumed = self.run_state()
        action, payload = resumed.inspect()
        self.assertEqual(action, "resume")
        self.assertEqual(payload["scheduler"]["last_epoch"], 1)
        self.assertEqual(pd.read_csv(run.history_path).epoch.tolist(), [1])
        self.commit(resumed, 2, .5005)
        self.assertEqual(pd.read_csv(run.history_path).epoch.tolist(), [1, 2])

    def test_max_budget_and_early_stop_are_reused_without_touching_best(self):
        for stop_early in [False, True]:
            with self.subTest(stop_early=stop_early):
                directory = self.directory / str(stop_early)
                run = PilotRun("fasterrcnn", directory / "best.pt", directory / "latest.pt", {}, RULES, "AP", "ordinary")
                limit = 8 if stop_early else 10
                for epoch in range(1, limit + 1):
                    self.commit(run, epoch, .5 if stop_early else epoch * .01)
                stamp = run.best.stat().st_mtime_ns
                self.assertEqual(run.inspect()[0], "reuse")
                self.assertEqual(run.best.stat().st_mtime_ns, stamp)
                self.assertEqual(len(run.history), limit)

    def test_weights_only_and_foreign_resume_are_rejected(self):
        run = self.run_state()
        atomic_save({"epoch": 1}, run.best)
        with self.assertRaisesRegex(RuntimeError, "Exact resume is unavailable"):
            run.inspect()
        self.commit(run, 1, .5)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.run_state({"dataset": "other"}).inspect()

    def test_kill_between_latest_and_best_is_repaired(self):
        run = self.run_state()
        self.commit(run, 1, .5)
        run.record(2, .6, {"train_loss": .5})
        original = atomic_save

        def fail_best(payload, path):
            if Path(path) == run.best:
                raise OSError("simulated interruption after latest commit")
            return original(payload, path)

        with patch("notebooks.video_pipeline.pilot.atomic_save", side_effect=fail_best):
            with self.assertRaises(OSError):
                run.commit({"optimizer": {}, "scheduler": {}}, {"epoch": 2})
        recovered = self.run_state()
        self.assertEqual(recovered.inspect()[0], "resume")
        self.assertEqual(torch.load(run.best, weights_only=True)["epoch"], 2)
        self.assertEqual(pd.read_csv(run.history_path).epoch.tolist(), [1, 2])

    def test_failed_atomic_write_keeps_previous_checkpoint(self):
        path = self.directory / "value"
        path.write_text("valid")

        def interrupted(temporary):
            temporary.write_text("partial")
            raise RuntimeError("kill during write")

        with self.assertRaises(RuntimeError):
            atomic_write(path, interrupted)
        self.assertEqual(path.read_text(), "valid")


class SchedulerTests(unittest.TestCase):
    def test_epoch_five_decay_and_resume_do_not_double_step(self):
        parameter = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.SGD([parameter], lr=.005, momentum=.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=.1)
        rates = []
        for _ in range(5):
            rates.append(optimizer.param_groups[0]["lr"])
            parameter.grad = torch.tensor(1.)
            optimizer.step()
            scheduler.step()
        state = deepcopy((optimizer.state_dict(), scheduler.state_dict()))
        other = torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.))], lr=.005, momentum=.9)
        resumed = torch.optim.lr_scheduler.StepLR(other, step_size=5, gamma=.1)
        other.load_state_dict(state[0])
        resumed.load_state_dict(state[1])
        self.assertEqual(rates, [.005] * 5)
        self.assertAlmostEqual(other.param_groups[0]["lr"], .0005)  # epoch 6
        self.assertEqual(resumed.last_epoch, 5)
        other.step()
        resumed.step()
        self.assertAlmostEqual(other.param_groups[0]["lr"], .0005)  # epoch 7

    def test_group_ratios_are_retained(self):
        parameters = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
        optimizer = torch.optim.AdamW([{"params": [parameters[0]], "lr": 1e-4},
                                      {"params": [parameters[1]], "lr": 1e-5}])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=.1)
        for _ in range(5):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-5)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 1e-6)
        self.assertEqual(len(learning_rates(optimizer)), 2)

    def test_rng_round_trip(self):
        state = rng_state()
        expected = [random.random(), np.random.rand(), torch.rand(1).item()]
        restore_rng(state)
        actual = [random.random(), np.random.rand(), torch.rand(1).item()]
        self.assertEqual(actual, expected)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Requires the installed native trainer")
class NativeYoloHookTests(unittest.TestCase):
    def trainer(self):
        from notebooks.video_pipeline.pilot import yolo_pilot_trainer
        run = SimpleNamespace()
        return object.__new__(yolo_pilot_trainer(run))

    def test_accumulation_clock_survives_an_epoch_boundary(self):
        trainer = self.trainer()
        trainer.epoch, trainer.train_loader = 1, [None, None]
        trainer._pilot_batches, trainer._pilot_last_step, trainer.accumulate = 0, 0, 3
        with patch("ultralytics.models.yolo.detect.DetectionTrainer.optimizer_step") as step:
            trainer._end_pilot_batch(trainer)  # global batch 2: not yet due
            step.assert_not_called()
            trainer._end_pilot_batch(trainer)  # global batch 3: preserved clock says due
            step.assert_called_once()
        self.assertEqual(trainer._pilot_last_step, 3)

    def test_partial_epoch_never_replaces_latest(self):
        trainer = self.trainer()
        trainer._pilot_batches, trainer.train_loader = 1, [None, None]
        with self.assertRaises(InterruptedError):
            trainer.save_model()

    def test_final_evaluation_does_not_strip_resume_file(self):
        trainer = self.trainer()
        trainer.best = SimpleNamespace(exists=lambda: True)
        trainer.args = SimpleNamespace(plots=False)
        class Validator:
            args = SimpleNamespace(plots=False, compile=False)
            def __call__(self, **kwargs):
                return {"fitness": .5, "AP": .5}
        trainer.validator = Validator()
        with patch("ultralytics.engine.trainer.strip_optimizer") as strip:
            trainer.final_eval()
            strip.assert_not_called()
        self.assertEqual(trainer.metrics, {"AP": .5})


if __name__ == "__main__":
    unittest.main()
