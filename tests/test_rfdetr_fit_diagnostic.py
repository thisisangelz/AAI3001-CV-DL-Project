"""Selection, identity, interruption and scoring checks; no real model/GPU work."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from notebooks.video_pipeline import rfdetr_baseline as rf
from notebooks.video_pipeline import rfdetr_merged_data as data
from notebooks.video_pipeline import rfdetr_fit_diagnostic as fit


class FitDiagnosticTests(unittest.TestCase):
    def setUp(self):
        verify = Path(__file__).resolve().parents[1] / "notebooks/work/_fit_diagnostic_verification"
        verify.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=verify)
        self.run = Path(self.temp.name)
        if not self.run.resolve().is_relative_to(verify.resolve()):
            raise ValueError("Temporary fixture must remain inside the verification workspace")
        (self.run / "models/rfdetr_small").mkdir(parents=True)
        (self.run / "predictions").mkdir()
        (self.run / "data").mkdir()
        self.checkpoint = self.run / "models/rfdetr_small/checkpoint_best_total.pth"
        self.checkpoint.write_bytes(b"selected epoch twelve EMA")
        rows, image_index = [], {}
        for source in ["chimpact", "panaf500_chimp"]:
            for split in ["train", "val"]:
                for block in range(2):
                    for frame in range(3):
                        sample = f"{source}_{split}_{block}_{frame}"
                        video = f"{source}/{split}/{block}"
                        image = self.run / "data" / (sample + ".jpg")
                        Image.new("RGB", (120, 90), (80, 100, 120)).save(image)
                        boxes = [] if frame == 0 else [[10., 10., 30., 30.]] if frame == 1 else [[10., 10., 60., 70.], [12., 12., 20., 20.]]
                        rows.append(dict(sample_id=sample, source_id=source, split=split, component_uid=video,
                                         recording_group=video, video_id=video, native_video_id=video,
                                         centre_frame=frame, timestamp_seconds=frame * .5, width=120, height=90, fps=2.,
                                         gt_boxes=boxes, gt_chimp_ids=[f"id{i}" for i in range(len(boxes))],
                                         instance_uids=[f"{sample}/{i}" for i in range(len(boxes))],
                                         num_chimps=len(boxes), image_path=str(image), video_path=str(self.run / "unused.mp4")))
                        image_index[sample] = rf.file_hash(image)
        data.save_manifest(pd.DataFrame(rows), self.run / "frame_manifest.csv")
        self.frames = data.load_manifest(self.run / "frame_manifest.csv")
        self.config = dict(resolution=512, dataset="toy-frozen-dataset",
                           dataset_identity=dict(schema_version=3,
                               selected_frames_sha256=rf.digest(self.frames.drop(columns=["image_path", "video_path"]).to_dict("records"))),
                           versions=rf.versions(), code={"rfdetr_baseline": rf.file_hash(Path(rf.__file__))},
                           evaluation=dict(min_score=.01, max_detections=100, operating_confidence=.5))
        rf.atomic_json(self.config, self.run / "run_config.json")
        rf.atomic_json(dict(frames=rf.file_hash(self.run / "frame_manifest.csv"), dataset=self.config["dataset"]), self.run / "manifest_integrity.json")
        rf.atomic_json(dict(progress=dict(best_epoch=12), best_file=dict(epoch=12), validation_weights="EMA"),
                       self.run / "models/rfdetr_small/pilot_status.json")
        rf.atomic_json(image_index, self.run / "data/image_index.json")
        val = self.frames.loc[self.frames.split.eq("val")]
        metadata = dict(checkpoint_sha256=rf.file_hash(self.checkpoint),
                        provenance=dict(dataset=self.config["dataset"], comparison_role="current_v3_experiment"),
                        pixels=rf.digest({s: image_index[s] for s in val.sample_id}), frames=val.sample_id.tolist(),
                        adapter=fit.ADAPTER, min_score=.01, max_detections=100, device="cpu", gpu="cpu")
        self.val_records = [dict(sample_id=r.sample_id, video_id=r.video_id, frame=r.centre_frame,
                                 width=r.width, height=r.height, fps=r.fps, recording_group=r.recording_group,
                                 gt_boxes=r.gt_boxes, gt_chimp_ids=r.gt_chimp_ids,
                                 pred_boxes=r.gt_boxes, scores=[.9] * len(r.gt_boxes),
                                 inference_seconds=.02, image_load_seconds=.001) for r in val.itertuples()]
        rf.atomic_json(dict(metadata=metadata, records=self.val_records), self.run / "predictions/merged_512_val.json")

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self):
        return fit.prepare(self.run, per_source=4, seed=42, temporal_bin_seconds=.25)

    def test_selection_covers_blocks_and_matches_strata_before_predictions(self):
        described = fit.describe_frames(self.frames, 512)
        a = fit.select_cohort(described, per_source=5, seed=42, temporal_bin_seconds=.25)
        b = fit.select_cohort(described.sample(frac=1, random_state=7), per_source=5, seed=42, temporal_bin_seconds=.25)
        self.assertEqual(a.sample_id.tolist(), b.sample_id.tolist())
        self.assertEqual(set(a.component_uid), set(self.frames.component_uid))
        self.assertFalse(a.sample_id.duplicated().any())
        counts = a.loc[a.matched].groupby(["source_id", "frame_stratum", "split"]).size().unstack(fill_value=0)
        self.assertTrue(counts.train.eq(counts.val).all())
        with self.assertRaisesRegex(ValueError, "cover all"):
            fit.select_cohort(described, per_source=1)

    def test_prepare_reuses_exact_validation_checkpoint_and_leaves_inputs_unchanged(self):
        paths = [self.run / "frame_manifest.csv", self.run / "run_config.json", self.run / "predictions/merged_512_val.json", self.checkpoint]
        before = [rf.file_hash(p) for p in paths]
        plan = self.prepare()
        self.assertEqual(len(plan.validation_records), 8)
        self.assertTrue(plan.coverage.blocks.eq(plan.coverage.pool_blocks).all())
        self.assertEqual(before, [rf.file_hash(p) for p in paths])
        self.checkpoint.write_bytes(b"different model")
        with self.assertRaisesRegex(ValueError, "validation cache"):
            self.prepare()

    def test_cache_gt_and_pixels_are_not_silently_accepted(self):
        path = self.run / "predictions/merged_512_val.json"
        cache = json.loads(path.read_text())
        cache["metadata"]["pixels"] = "stale"
        rf.atomic_json(cache, path)
        with self.assertRaisesRegex(ValueError, "validation cache"):
            self.prepare()

    def test_interrupt_preserves_partial_chunk_and_resume_avoids_completed_images(self):
        plan = self.prepare()
        self.assertIsNone(fit.infer(plan, run=False, device="cpu", checkpoint_every=2))
        calls = 0

        def interrupted(*args):
            nonlocal calls
            calls += 1
            if calls == 7: raise KeyboardInterrupt()
            return [], []

        with patch.object(fit, "_load_model", return_value=object()), patch.object(rf, "_predict", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                fit.infer(plan, run=True, device="cpu", checkpoint_every=2)
        chunks = list((plan.output_dir / "train_predictions").glob("chunk_*.json"))
        self.assertEqual(sum(len(json.loads(p.read_text())["records"]) for p in chunks), 3)
        with patch.object(fit, "_load_model", return_value=object()), patch.object(rf, "_predict", return_value=([], [])) as predictor:
            records = fit.infer(plan, run=True, device="cpu", checkpoint_every=2)
            self.assertEqual(predictor.call_count, 8)  # 3 warmups + 5 outstanding images.
        self.assertEqual(len(records), len(plan.selected))
        with patch.object(fit, "_load_model", side_effect=AssertionError("Must not reload the model")):
            again = fit.infer(plan, run=False, device="cpu", checkpoint_every=2)
        self.assertEqual(records, again)
        result = fit.report(plan, records)
        self.assertTrue(all(p.is_file() for p in result["figures"]))
        self.assertTrue((result["directory"] / "README.md").is_file())
        changed = Path(plan.selected.iloc[0].image_path)
        changed.write_bytes(b"changed image")
        with self.assertRaisesRegex(ValueError, "pixels changed"):
            fit.infer(plan, run=False, device="cpu", checkpoint_every=2)

    def test_perfect_detections_and_empty_frames_have_correct_metrics(self):
        plan = self.prepare()
        records = []
        for row in plan.selected.itertuples():
            records.append(dict(sample_id=row.sample_id, video_id=row.video_id, frame=row.centre_frame,
                                width=row.width, height=row.height, gt_boxes=row.gt_boxes, gt_chimp_ids=row.gt_chimp_ids,
                                pred_boxes=row.gt_boxes, scores=[.9] * len(row.gt_boxes)))
        result = fit.analyse(plan, records)
        metrics = result["metrics"].loc[lambda x: x.source_id.ne("source_macro")]
        self.assertTrue(np.allclose(metrics.AP50_95, 1))
        self.assertTrue(metrics.FN.eq(0).all())
        self.assertTrue(metrics.FP.eq(0).all())
        self.assertTrue(result["object_recall"].recall50.eq(1).all())
        counts = result["objects"].groupby("sample_id").size()
        self.assertEqual(int(counts.sum()), int(plan.selected.num_chimps.sum()))
        empty = dict(gt_boxes=[], pred_boxes=[[1, 1, 3, 3]], scores=[.9])
        score = fit._score([empty], plan.selected.iloc[:1], .5)
        self.assertTrue(np.isnan(score["AP50_95"]))
        self.assertEqual(score["empty_false_alarm_rate"], 1)


if __name__ == "__main__":
    unittest.main()
