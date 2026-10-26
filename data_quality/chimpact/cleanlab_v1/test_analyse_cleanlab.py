"""Installed API and read-only-source safeguards; fixtures remain in cleanlab_v1."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import analyse_cleanlab as analysis


class CleanlabTests(unittest.TestCase):
    def toy(self):
        targets = np.asarray([[1,0,0], [0,1,0], [1,1,0], [0,0,0],
                              [1,0,0], [0,1,0], [1,1,0], [0,0,0]], np.float32)
        probs = np.asarray([[.8,.1,.01], [.1,.8,.01], [.8,.8,.01], [.1,.1,.01],
                            [.9,.1,.01], [.1,.9,.01], [.9,.9,.01], [.9,.9,.01]], np.float32)
        mask = np.tile([True, True, False], (8,1))
        return targets, probs, mask

    def test_native_mapping_and_multilabel_empty_sets(self):
        targets = np.zeros((3,23), np.float32)
        targets[0,[0,19]] = 1
        targets[1,22] = 1
        self.assertEqual(analysis.labels_from_targets(targets), [[0,19], [22], []])
        self.assertEqual(analysis.NATIVE_NAMES[0], "moving")
        self.assertEqual(analysis.NATIVE_NAMES[22], "displaying")

    def test_invalid_multihot_rejected(self):
        with self.assertRaises(ValueError):
            analysis.labels_from_targets(np.array([[.5,1]]))

    def test_installed_multilabel_api_has_expected_shape(self):
        evidence = analysis.inspect_api()
        self.assertEqual(len(evidence), 4)
        targets, probs, mask = self.toy()
        result = analysis.analyse(targets, probs, mask)
        self.assertEqual(result['class_scores'].shape, targets.shape)
        self.assertEqual(result['overall_scores'].shape, (8,))
        self.assertEqual(result['issues'].shape, targets.shape)
        self.assertTrue(result['eligible_flags'][-1])
        self.assertFalse(result['issues'][:,2].any())
        # Actual library self-confidence quality, not an invented issue score.
        np.testing.assert_allclose(result['class_scores'], np.where(targets == 1, probs, 1-probs))

    def test_api_does_not_modify_targets_or_probabilities(self):
        targets, probs, mask = self.toy()
        y, p = targets.copy(), probs.copy()
        analysis.analyse(targets, probs, mask)
        np.testing.assert_array_equal(targets,y)
        np.testing.assert_array_equal(probs,p)

    def test_independent_probabilities_are_not_row_normalized(self):
        targets, probs, mask = self.toy()
        self.assertGreater(probs[2].sum(), 1)
        analysis.check_probabilities(probs, targets.shape)
        self.assertEqual(analysis.labels_from_targets(targets)[2], [0,1])

    def test_unsupported_scores_cannot_change_primary_rank_score(self):
        targets, probs, mask = self.toy()
        first = analysis.analyse(targets,probs,mask)
        probs[:,2] = .99
        second = analysis.analyse(targets,probs,mask)
        np.testing.assert_array_equal(first['supported_scores'],second['supported_scores'])
        np.testing.assert_array_equal(first['eligible_flags'],second['eligible_flags'])
        self.assertFalse(np.array_equal(first['overall_scores'],second['overall_scores']))

    def test_unsupported_pair_excluded_even_when_api_flags_it(self):
        targets, probs, mask = self.toy()
        flags = np.zeros_like(targets,dtype=bool)
        flags[0,2] = True
        with patch.object(analysis.ml_filter,'find_multilabel_issues_per_class',return_value=flags), \
             patch.object(analysis.ml_filter,'find_label_issues',return_value=flags.any(1)):
            result = analysis.analyse(targets,probs,mask)
        self.assertFalse(result['eligible_flags'].any())
        self.assertEqual(result['unsupported_issues'].sum(),1)

    def test_mismatched_example_flags_fail(self):
        targets, probs, mask = self.toy()
        with patch.object(analysis.ml_filter,'find_label_issues',return_value=np.zeros(8,bool)):
            with self.assertRaisesRegex(ValueError,'flag mismatch'):
                analysis.analyse(targets,probs,mask)

    def test_variable_support_stops_for_methodology_review(self):
        targets, probs, mask = self.toy()
        mask[0,0] = False
        with self.assertRaisesRegex(ValueError,'Variable support'):
            analysis.analyse(targets,probs,mask)

    def test_probability_integrity(self):
        for bad in (np.full((2,23),np.nan),np.full((2,23),np.inf),np.full((2,23),-0.1),
                    np.full((2,23),1.1),np.zeros((2,22))):
            with self.assertRaises(ValueError):
                analysis.check_probabilities(bad,(2,23))

    def test_ranking_deterministic_ties_and_eligibility(self):
        scores=np.array([.2,.1,.1])
        ids=['c','b','a']
        self.assertEqual(analysis.ranked_indices(scores,ids),[2,1,0])
        self.assertEqual(analysis.ranked_indices(scores,ids,np.array([False,True,False])),[1])

    def test_polarity_is_descriptive_only(self):
        self.assertEqual(analysis.issue_direction(1),'GIVEN_POSITIVE_FLAG')
        self.assertEqual(analysis.issue_direction(0),'GIVEN_ABSENCE_FLAG')

    def test_frame_zero_and_boundary_repeats(self):
        frames=analysis.temporal_indices(0,100)
        self.assertEqual(frames[4],0)
        self.assertEqual(frames,[0,0,0,0,0,10,20,30,40])
        self.assertEqual(analysis.temporal_indices(99,100)[4],99)
        with self.assertRaises(ValueError):
            analysis.temporal_indices(100,100)

    def test_bbox_matches_clamped_native_geometry(self):
        box=analysis.xyxy(dict(bbox=[-2,-3,15,15],source_width=10,source_height=10))
        self.assertEqual(box,[0,0,10,10])

    def test_output_paths_exclusive_and_confined(self):
        with tempfile.TemporaryDirectory(dir=analysis.ROOT) as temp, patch.object(analysis,'ROOT',Path(temp)):
            analysis.write_text('new.txt','original')
            with self.assertRaises(ValueError):
                analysis.write_text('new.txt','replacement')
            with self.assertRaises(ValueError):
                analysis.write_text('../escape.txt','bad')
            with self.assertRaises(ValueError):
                analysis.write_text(str(Path(temp)/'abs.txt'),'bad')

    def test_source_changes_detected(self):
        with tempfile.TemporaryDirectory(dir=analysis.ROOT) as temp:
            path=Path(temp)/'fixture.txt'
            path.write_bytes(b'original')
            snapshot=analysis.snapshot_sources([path])
            analysis.verify_sources(snapshot)
            path.write_bytes(b'changed!')
            with self.assertRaisesRegex(ValueError,'Protected source modified'):
                analysis.verify_sources(snapshot)

    def test_raw_annotation_index_retains_zero_and_track_id(self):
        payload=dict(images=[dict(id=1,file_name='v/images/000028.jpg',width=100,height=100)],
                     annotations=[dict(image_id=1,bbox_id_ori='28a1117a',bbox_id=0,bbox=[1,2,3,4],behaviors=[0])])
        with tempfile.TemporaryDirectory(dir=analysis.ROOT) as temp:
            path=Path(temp)/'fixture.json'
            path.write_text(json.dumps(payload))
            index=analysis.raw_video_index(path)
            self.assertEqual(index[280,'28a1117a']['behaviors'],[0])

    def test_no_training_backbone_or_single_label_import(self):
        tree=ast.parse(Path(analysis.__file__).read_text())
        imports=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                imports.extend(x.name for x in node.names)
            elif isinstance(node,ast.ImportFrom):
                imports.append(node.module or '')
        self.assertNotIn('cleanlab.filter',imports)
        self.assertNotIn('cleanlab.classification',imports)
        self.assertFalse(any('vjepa' in x or 'train_full_oof_heads' in x for x in imports))


if __name__=='__main__':
    unittest.main(verbosity=2)
