"""Tests for foreground-only feature extraction; no GPU work/head fitting."""
import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import extract_foreground_features as run


class ForegroundFeatureTests(unittest.TestCase):
    def test_whitelisted_outputs_and_source_protection(self):
        for value in ("../source.json", "features/shards/old.pt", "corrected_targets_full_v1.pt",
                      "fold_artifacts/new_head.pt", str(run.common.PILOT / "features.pt"), str(run.common.CHECKPOINT)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run.target(value)
        self.assertTrue(run.target(run.STORE+"/chunks/new.pt").is_relative_to(run.ROOT))

    def test_immutable_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temporary, patch.object(run,"ROOT",Path(temporary)):
            run.json_file(run.STORE+"/fixture.json",dict(a=1))
            run.json_file(run.STORE+"/fixture.json",dict(a=1))
            with self.assertRaises(ValueError):
                run.json_file(run.STORE+"/fixture.json",dict(a=2))

    def test_progress_is_only_explicitly_replaceable(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temporary, patch.object(run,"ROOT",Path(temporary)):
            run.json_file("features/extraction_progress.json",dict(done=2),replace=True)
            run.json_file("features/extraction_progress.json",dict(done=4),replace=True)
            self.assertEqual(run.read_json("features/extraction_progress.json")["done"],4)
            with self.assertRaises(ValueError):
                run.json_file(run.STORE+"/extraction_config.json",dict(a=1),replace=True)

    def test_chunk_roundtrip_and_checksum(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temporary, patch.object(run,"ROOT",Path(temporary)):
            run.json_file(run.CONFIG_NAME,dict(dtype="float16"))
            feature=torch.arange(2048,dtype=torch.float32).reshape(2,1024)
            result=run.save_chunk(["a","b"],[feature],"test")
            restored=torch.load(result,weights_only=True)
            self.assertEqual(restored["sample_ids"],["a","b"])
            self.assertTrue(torch.equal(restored["features"],feature))
            run.verify_chunk_hashes()

    def test_invalid_and_duplicate_features_rejected(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temporary, patch.object(run,"ROOT",Path(temporary)):
            run.json_file(run.CONFIG_NAME,dict(dtype="float16"))
            for ids,matrix in ((["a","a"],torch.zeros(2,1024)),(["a"],torch.zeros(1,512)),(["a"],torch.full((1,1024),float("nan")))):
                with self.assertRaises(ValueError):
                    run.save_chunk(ids,[matrix],"test")

    def test_partial_files_ignored(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temporary, patch.object(run,"ROOT",Path(temporary)):
            p=run.target(run.STORE+"/chunks/feature_chunk_incomplete.pt.partial")
            p.parent.mkdir(parents=True)
            p.write_bytes(b"incomplete")
            run.verify_chunk_hashes()

    def test_semantics_rejects_changed_resolution(self):
        baseline=run.common.read_json("features/extraction_config.json")
        run.verify_semantics(baseline,baseline)
        changed=dict(baseline,image_size=112)
        with self.assertRaisesRegex(ValueError,"image_size"):
            run.verify_semantics(changed,baseline)

    def test_same_session_rule_and_target_identity(self):
        self.assertEqual(run.common.pilot.session_id("parent_clip_0_1000"),run.common.pilot.session_id("parent_clip_1000_2000"))
        self.assertEqual(run.common.pilot.sample_identity("parent_clip_0_1000__f000000__chimpabc"),("parent_clip_0_1000",0,"abc"))

    def test_no_background_or_head_training_paths(self):
        tree=ast.parse(Path(run.__file__).read_text())
        forbidden={"Popen","spawn","train","train_folds","load_action_head","LinearHead","AdamW","backward","Start-Process"}
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ""
                self.assertNotIn(name,forbidden)

    def test_resume_selection_skips_exact_completed_ids(self):
        rows=[dict(sample_id="a"),dict(sample_id="b"),dict(sample_id="c")]
        committed={"a":dict(source_row=0),"c":dict(source_row=1)}
        remainder=[r for r in rows if r["sample_id"] not in committed]
        self.assertEqual([r["sample_id"] for r in remainder],["b"])


if __name__=="__main__":
    unittest.main(verbosity=2)
