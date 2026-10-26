"""Head-only OOF regression tests; no real data mutation or feature extraction."""
import ast
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import train_full_oof_heads as run


class HeadOOFTests(unittest.TestCase):
    def test_native_mapping_including_zero(self):
        for raw, expected in (([0], [0]), ([1], [1]), ([0, 19], [0, 19]), ([4], [4]), ([22], [22]), ([], [])):
            self.assertEqual(np.flatnonzero(run.pilot.encode_raw(raw)).tolist(), expected)
        self.assertEqual(run.pilot.CLASSES[0], "moving")
        self.assertEqual(run.pilot.CLASSES[-1], "displaying")

    def test_invalid_ids_rejected(self):
        for raw in (-1, 23, True, "0", 0.0, None):
            with self.assertRaises(ValueError):
                run.pilot.encode_raw([raw])

    def test_order_and_unique_ids(self):
        run.pilot.verify_alignment(["a", "b"], ["a", "b"])
        for other in (["b", "a"], ["a"], ["a", "a"]):
            with self.assertRaises(ValueError):
                run.pilot.verify_alignment(["a", "b"], other)

    def test_session_rule(self):
        self.assertEqual(run.pilot.session_id("recording_clip_0_1000"),
                         run.pilot.session_id("recording_clip_1000_2000"))
        with self.assertRaises(ValueError):
            run.pilot.session_id("recording")

    def test_candidate_folds_cover_once_without_leakage(self):
        groups = np.repeat(list("abcdefghijk"), 3)
        for k in (3, 4, 5):
            folds = list(GroupKFold(k).split(np.zeros(len(groups)), groups=groups))
            self.assertTrue(np.all(run.pilot.validate_folds(groups, folds) == 1))

    def test_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, "Session leakage"):
            run.pilot.validate_folds(np.array(["a", "a", "b", "c"]),
                                     [(np.array([0, 2]), np.array([1, 3]))])

    def test_duplicate_coverage_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly once"):
            run.pilot.validate_folds(np.array(["a", "b", "c"]),
                                     [(np.array([0, 1]), np.array([2]))]*2)

    def test_training_weights_zero_support_neutral_one(self):
        y = torch.zeros((100, 23))
        y[:2, 0] = 1
        y[0, 1] = 1
        weights = run.pilot.positive_weights(y)
        self.assertEqual(weights[0].item(), 49)
        self.assertEqual(weights[1].item(), 50)
        self.assertTrue(torch.equal(weights[2:], torch.ones(21)))

    def test_weights_ignore_outer_heldout(self):
        y = torch.zeros((8, 23))
        y[0, 0] = 1
        before = run.pilot.positive_weights(y[:4])
        y[4:] = 1
        self.assertTrue(torch.equal(before, run.pilot.positive_weights(y[:4])))
        self.assertFalse(torch.equal(before, run.pilot.positive_weights(y)))

    def test_support_statuses(self):
        self.assertEqual(run.support_status(0, 20, 0), "NO_POSITIVE_TRAINING_SUPPORT")
        self.assertEqual(run.support_status(2, 20, 1), "ONE_POSITIVE_SESSION")
        self.assertEqual(run.support_status(3, 20, 2), "TWO_POSITIVE_SESSIONS")
        self.assertEqual(run.support_status(4, 20, 3), "SUPPORTED")
        self.assertEqual(run.support_status(20, 0, 4), "NO_NEGATIVE_TRAINING_SUPPORT")

    def test_conservative_mask_separates_weak_and_no_examples(self):
        groups = np.repeat(list("abcdef"), 2)
        y = np.zeros((12, 23), np.float32)
        y[[0, 2, 4, 6, 8], 0] = 1
        y[0, 1] = 1
        folds = list(GroupKFold(3).split(y, groups=groups))
        rows = run.support_rows(y, groups, folds, list(run.pilot.CLASSES))
        mask, has_examples = run.masks_from_support(rows, folds, 12)
        self.assertTrue(mask[:, 0].all())
        self.assertFalse(mask[:, 1].any())
        self.assertTrue(has_examples[:, 1].any())
        self.assertFalse(has_examples[:, 2].any())
        for row in rows:
            held = folds[row['fold']][1]
            self.assertTrue(np.all(mask[held, row['model_class_index']] == (row['support_status'] == 'SUPPORTED')))

    def test_structural_choice_is_not_just_fewer_absolute_combinations(self):
        common = dict(avoidable_zero_positive_combinations=0)
        summaries = [dict(common, n_folds=3, avoidable_conservative_combinations=4, masked_sample_class_pairs=372338),
                     dict(common, n_folds=4, avoidable_conservative_combinations=0, masked_sample_class_pairs=312676),
                     dict(common, n_folds=5, avoidable_conservative_combinations=1, masked_sample_class_pairs=321876)]
        self.assertEqual(min(summaries, key=run.design_key)['n_folds'], 4)

    def test_structural_counts_unavoidable_singletons(self):
        g = np.repeat(list("abcdefghijkl"), 3)
        y = np.zeros((36, 23), np.float32)
        y[0, 0] = 1  # One positive session; every other class globally absent.
        _, _, rows, summaries = run.assess_designs(y, g, list(run.pilot.CLASSES))
        self.assertEqual(len(rows), 23*(3+4+5))
        for s in summaries:
            self.assertEqual(s['no_positive_class_fold_combinations'], 22*s['n_folds']+1)
            self.assertEqual(s['avoidable_zero_positive_combinations'], 0)
            self.assertEqual(s['avoidable_conservative_combinations'], 0)

    def test_head_architecture_and_serialization(self):
        head = run.pilot.LinearHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 25623)
        buffer = io.BytesIO()
        torch.save(dict(model_state=head.state_dict(), sessions=['abc'], seed=42), buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = run.pilot.LinearHead()
        restored.load_state_dict(saved['model_state'])
        head.eval()
        restored.eval()
        x = torch.randn(7, 1024)
        self.assertTrue(torch.equal(torch.sigmoid(head(x)), torch.sigmoid(restored(x))))

    def test_fresh_seeds_do_not_share_initial_state(self):
        torch.manual_seed(42)
        a = run.pilot.state_hash(run.pilot.LinearHead())
        torch.manual_seed(43)
        b = run.pilot.state_hash(run.pilot.LinearHead())
        self.assertNotEqual(a, b)

    def test_probability_gate(self):
        run.pilot.validate_probabilities(np.full((4, 23), .5), 4)
        for p in (np.zeros((4, 22)), np.full((4, 23), np.nan), np.full((4, 23), np.inf),
                  np.full((4, 23), -.01), np.full((4, 23), 1.01)):
            with self.assertRaises(ValueError):
                run.pilot.validate_probabilities(p, 4)

    def test_exclusive_and_confined_writes(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temp, patch.object(run, 'ROOT', Path(temp)):
            run.write_text('new.txt', 'hello')
            with self.assertRaises(ValueError):
                run.write_text('new.txt', 'replacement')
            with self.assertRaises(ValueError):
                run.write_text('../escape.txt', 'bad')
            with self.assertRaises(ValueError):
                run.write_text(str(Path(temp) / 'absolute.txt'), 'bad')

    def test_structural_archive_preserves_bytes(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temp, patch.object(run, 'ROOT', Path(temp)):
            for f in run.DESIGN_FILES:
                Path(temp, f).write_bytes(f.encode())
            records = run.preserve_previous_design()
            self.assertEqual(len(records), 8)
            for r in records:
                self.assertEqual(run.sha256(r['preserved_path']), r['sha256'])
                self.assertFalse(Path(r['original_path']).exists())
            with self.assertRaises(ValueError):
                run.preserve_previous_design()

    def test_source_mutation_is_detected(self):
        with tempfile.TemporaryDirectory(dir=run.ROOT) as temp:
            path = Path(temp) / 'input.txt'
            path.write_bytes(b'original')
            snapshot = run.hash_sources([path])
            run.verify_sources(snapshot)
            path.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'Protected source changed'):
                run.verify_sources(snapshot)

    def test_no_backbone_or_cleanlab_import(self):
        tree = ast.parse(Path(run.__file__).read_text(encoding='utf-8'))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or '')
        for module in imports:
            self.assertFalse(any(word in module.lower() for word in ('vjepa', 'cleanlab', 'full_oof', 'cv2', 'video_pipeline')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
