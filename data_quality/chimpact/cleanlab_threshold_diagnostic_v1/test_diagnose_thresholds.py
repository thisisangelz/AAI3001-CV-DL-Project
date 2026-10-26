"""Sensitivity and calibration diagnostics never replace source results."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

import diagnose_thresholds as diagnostic


class DiagnosticTests(unittest.TestCase):
    def test_exact_requested_grid(self):
        self.assertEqual(len(diagnostic.SCENARIOS),6)
        self.assertEqual(set(diagnostic.SCENARIOS),{(m,f) for m in ('prune_by_noise_rate','both') for f in (1.,.5,.25)})

    def test_jaccard_and_exclusives(self):
        row=diagnostic.overlap(np.array([True,True,False]),np.array([False,True,True]))
        self.assertEqual(row['intersection'],1)
        self.assertEqual(row['union'],3)
        self.assertEqual(row['a_only'],1)
        self.assertEqual(row['b_only'],1)
        self.assertAlmostEqual(row['jaccard'],1/3)

    def test_zero_overlap_empty_is_defined(self):
        row=diagnostic.overlap(np.zeros(3,bool),np.zeros(3,bool))
        self.assertEqual(row['jaccard'],1)
        self.assertEqual(row['fraction_a_retained'],'')

    def test_reliability_perfect_probabilities_including_one(self):
        y=np.array([0,0,1,1])
        ece,bins=diagnostic.reliability(y,y.astype(float))
        self.assertEqual(ece,0)
        self.assertEqual(sum(b['samples'] for b in bins),4)
        self.assertEqual(bins[9]['samples'],2)
        self.assertTrue(bins[9]['upper_inclusive'])

    def test_reliability_bin_boundaries(self):
        y=np.array([0,0,1,1])
        p=np.array([0,.1,.5,1.])
        _,bins=diagnostic.reliability(y,p)
        self.assertEqual([b['samples'] for b in bins],[1,1,0,0,0,1,0,0,0,1])

    def test_metrics_discrimination_and_no_input_modification(self):
        y=np.array([0,0,1,1])
        p=np.array([0,.1,.9,1.])
        before=p.copy()
        metrics,_=diagnostic.metrics(y,p)
        self.assertEqual(metrics['auroc'],1)
        self.assertEqual(metrics['average_precision'],1)
        self.assertEqual(metrics['ap_prevalence_lift'],2)
        self.assertAlmostEqual(metrics['brier'],.005)
        np.testing.assert_array_equal(before,p)
        self.assertTrue(np.isfinite(metrics['binary_log_loss']))

    def test_unsupported_zero_positive_metrics_are_not_fabricated(self):
        metrics,_=diagnostic.metrics(np.zeros(5),np.full(5,.1))
        self.assertEqual(metrics['auroc'],'')
        self.assertEqual(metrics['average_precision'],'')
        self.assertEqual(metrics['brier_skill_vs_constant'],'')

    def test_all_positive_auroc_undefined(self):
        metrics,_=diagnostic.metrics(np.ones(5),np.full(5,.8))
        self.assertEqual(metrics['auroc'],'')
        self.assertEqual(metrics['average_precision'],1)

    def test_confidence_values_and_missing_class_sentinel(self):
        y=np.zeros((8,23),np.float32)
        y[:4,0]=1
        p=np.full_like(y,.01)
        p[:4,0]=.8
        p[4:,0]=.2
        with tempfile.TemporaryDirectory(dir=diagnostic.ROOT) as temp,patch.object(diagnostic,'ROOT',Path(temp)):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                thresholds=diagnostic.confidence_evidence(y,p,list(diagnostic.old.NATIVE_NAMES))
            self.assertAlmostEqual(thresholds[0,1],.8,places=6)
            self.assertAlmostEqual(thresholds[0,0],.8,places=6)
            self.assertEqual(thresholds[1,1],2.)
            self.assertTrue((Path(temp)/'estimated_pruning_quotas.csv').is_file())

    def test_both_and_noise_rate_equivalence_for_binary_orderings(self):
        labels=[[0],[1],[0,1],[],[0],[1],[0,1],[]]
        p=np.array([[.8,.1],[.1,.8],[.8,.8],[.1,.1],[.9,.1],[.1,.9],[.9,.9],[.9,.9]])
        for frac in (1.,.5,.25):
            kwargs=dict(diagnostic.old.FILTER_KWARGS,frac_noise=frac)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                a=diagnostic.find_multilabel_issues_per_class(labels,p,**dict(kwargs,filter_by='prune_by_noise_rate'))
                b=diagnostic.find_multilabel_issues_per_class(labels,p,**dict(kwargs,filter_by='both'))
            np.testing.assert_array_equal(a,b)

    def test_internal_disagreement_boundary_not_arbitrary_cutoff(self):
        p=np.array([[.5],[.9],[.1]],np.float32)
        y=np.array([[1],[0],[1]])
        actual=diagnostic.binary_disagreement(y,p)
        np.testing.assert_array_equal(actual[:,0],[False,True,True])

    def test_csv_paths_exclusive_and_confined(self):
        with tempfile.TemporaryDirectory(dir=diagnostic.ROOT) as temp,patch.object(diagnostic,'ROOT',Path(temp)):
            diagnostic.write_text('new.txt','original')
            with self.assertRaises(ValueError):
                diagnostic.write_text('new.txt','overwritten')
            with self.assertRaises(ValueError):
                diagnostic.write_text('../originals.txt','bad')


if __name__=='__main__':
    unittest.main(verbosity=2)
