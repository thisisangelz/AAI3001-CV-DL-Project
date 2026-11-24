"""CPU checks for imports and cross-hardware recovery; no real model files changed."""
import copy
from functools import partial
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from test_detector_benchmark import BenchmarkTests, TinyAdapter, b
from video_pipeline import detector_compat as c


class CompatibilityTests(unittest.TestCase):
    setUp = BenchmarkTests.setUp
    tearDown = BenchmarkTests.tearDown

    def test_empty_roi_losses_are_differentiable_zero_and_nonempty_losses_unchanged(self):
        from torchvision.models.detection.roi_heads import fastrcnn_loss
        stats={'empty_roi_batches':0}
        logits=torch.empty((0,2),requires_grad=True)
        regression=torch.empty((0,8),requires_grad=True)
        labels=[torch.empty(0,dtype=torch.long) for _ in range(2)]
        targets=[torch.empty((0,4)) for _ in range(2)]
        self.assertTrue(all(torch.isnan(loss) for loss in fastrcnn_loss(logits,regression,labels,targets)))
        losses=c._empty_roi_safe_loss(fastrcnn_loss,stats,logits,regression,labels,targets)
        self.assertEqual([float(loss.detach()) for loss in losses],[0.,0.])
        sum(losses).backward()
        self.assertIsNotNone(logits.grad);self.assertIsNotNone(regression.grad)
        self.assertEqual(stats['empty_roi_batches'],1)

        logits=torch.randn(3,2,requires_grad=True)
        regression=torch.randn(3,8,requires_grad=True)
        labels=[torch.tensor([0,1]),torch.tensor([0])]
        targets=[torch.randn(2,4),torch.randn(1,4)]
        expected=fastrcnn_loss(logits,regression,labels,targets)
        actual=c._empty_roi_safe_loss(fastrcnn_loss,stats,logits,regression,labels,targets)
        for a,e in zip(actual,expected):self.assertTrue(torch.equal(a,e))
        bad=logits.detach().clone();bad[0,0]=float('nan')
        self.assertTrue(torch.isnan(c._empty_roi_safe_loss(fastrcnn_loss,stats,bad,regression,labels,targets)[0]))
        self.assertEqual(stats['empty_roi_batches'],1)

    def test_native_mobile_empty_proposals_still_train_the_rpn(self):
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn,roi_heads
        previous_threads=torch.get_num_threads();torch.set_num_threads(2)
        try:
            # Force zero proposals to reproduce the failure with the actual native model.
            model=fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,
                num_classes=2,min_size=128,max_size=128,rpn_score_thresh=1.)
            model.train()
            images=[torch.rand(3,128,128) for _ in range(2)]
            targets=[dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long)) for _ in images]
            stats={'empty_roi_batches':0};native=roi_heads.fastrcnn_loss
            with patch.object(roi_heads,'fastrcnn_loss',partial(c._empty_roi_safe_loss,native,stats)):
                losses=model(images,targets)
                self.assertTrue(all(torch.isfinite(loss) for loss in losses.values()))
                self.assertEqual(float(losses['loss_classifier'].detach()),0.)
                self.assertEqual(float(losses['loss_box_reg'].detach()),0.)
                self.assertGreater(float(losses['loss_objectness'].detach()),0.)
                sum(losses.values()).backward()
            self.assertIs(roi_heads.fastrcnn_loss,native)
            self.assertEqual(stats['empty_roi_batches'],1)
            self.assertTrue(any(p.grad is not None and bool(p.grad.ne(0).any()) for p in model.rpn.parameters()))
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
        finally:torch.set_num_threads(previous_threads)

    def test_resume_records_correction_and_restores_native_loss_after_failure(self):
        from torchvision.models.detection import roi_heads
        self.setup_source()
        migration=self.root/'continuation'
        c.prepare_migration(self.source,migration,self.key,self.rows,self.pin,self.config,self.weight)
        parent_hashes=self.source_hashes();native=roi_heads.fastrcnn_loss
        def fail(*args,**kwargs):
            losses=roi_heads.fastrcnn_loss(torch.empty(0,2),torch.empty(0,8),
                [torch.empty(0,dtype=torch.long)],[torch.empty(0,4)])
            self.assertEqual([float(loss) for loss in losses],[0.,0.])
            raise ValueError('Unrelated nonfinite loss still stops training')
        with patch.object(b,'fit',side_effect=fail):
            with self.assertRaisesRegex(ValueError,'Unrelated nonfinite'):
                c.resume_migration(migration,self.key,self.rows,self.pin,self.config,self.weight,device='cpu')
        self.assertIs(roi_heads.fastrcnn_loss,native)
        self.assertEqual(parent_hashes,self.source_hashes())
        correction=c.read(migration/'training_corrections.json')
        self.assertEqual(correction['sessions'][0]['empty_roi_batches'],1)
        self.assertEqual(correction['sessions'][0]['outcome'],'ValueError')
        self.assertEqual(correction['sessions'][0]['end_completed_epoch'],1)

    def setup_source(self, epochs=1):
        self.config.update(max_epochs=10, patience=5, lr_drop_epoch=5)
        self.pin = {'dataset': {'build_id': 'toy-master',
                    'selected_frames_sha256': c.pool_fingerprint(self.rows)}}
        self.key = 'fasterrcnn_mobile'
        self.run = self.root/'source'
        self.source = self.run/'models'/self.key
        with patch.object(b, 'Adapter', TinyAdapter):
            b.fit(self.run, self.key, self.rows, self.pin, self.config,
                  self.weight, device='cpu', stop_after=epochs)
        # Synthetic foreign metadata: only exact line-ending representations and GPU differ.
        identity = c.read(self.source/'run_config.json')
        identity['helper_sha256'] = c.hash_forms(b.__file__)['CRLF']
        for name in identity['dependencies']:
            identity['dependencies'][name] = c.hash_forms(Path(b.__file__).with_name(name+'.py'))['CRLF']
        identity['runtime']['device'] = 'Synthetic foreign GPU'
        identity['runtime']['gpu_bytes'] = 12*1024**3
        signature = b.rf.digest(identity)
        b.atomic_json(identity, self.source/'run_config.json')
        status = c.read(self.source/'status.json'); status['signature'] = signature
        b.atomic_json(status, self.source/'status.json')
        for name in ['last.pt', 'best.pt']:
            saved = torch.load(self.source/name, map_location='cpu', weights_only=False)
            saved['signature'] = signature
            if saved.get('best_on_commit') is not None:
                saved['best_on_commit']['signature'] = signature
            b.atomic_save(saved, self.source/name)

    def source_hashes(self):
        return {p.name: b.rf.file_hash(p) for p in self.source.iterdir() if p.is_file()}

    def assert_nested_equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left: self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, d in zip(left, right): self.assert_nested_equal(a, d)
        elif hasattr(left, 'shape'):
            self.assertTrue((left == right).all())
        else:
            self.assertEqual(left, right)

    def test_only_line_endings_and_equivalent_task_pool_are_accepted(self):
        self.setup_source()
        result = c.audit_model(self.source, self.key, self.rows, self.pin, self.config)
        self.assertTrue(result['equivalent_task_pool'])
        changed_master = copy.deepcopy(self.pin)
        changed_master['dataset']['build_id'] = 'different-master-same-task'
        self.assertFalse(c.audit_model(self.source, self.key, self.rows, changed_master, self.config)['full_master_identity_equal'])
        changed_split = copy.deepcopy(self.pin); changed_split['dataset']['split_sha256'] = 'different'
        with self.assertRaises(ValueError):
            c.audit_model(self.source, self.key, self.rows, changed_split, self.config)
        identity = c.read(self.source/'run_config.json'); identity['helper_sha256'] = '0'*64
        with self.assertRaises(ValueError): c.checked_code(identity)

    def test_cached_reports_and_latency_leave_source_unchanged(self):
        self.setup_source()
        with patch.object(b, 'Adapter', TinyAdapter):
            adapter, _, _ = c.load_selected(self.source, self.key, self.rows, self.pin, self.config, 'cpu')
            val = self.rows.loc[self.rows.split.eq('val')].reset_index(drop=True)
            records = b.infer(adapter, val, self.config, progress=False)
            cache = dict(identity=dict(checkpoint=b.rf.file_hash(self.source/'best.pt'),
                config=self.config, samples=c.pool_fingerprint(val), code=c.hash_forms(b.__file__)['CRLF']), records=records)
            b.atomic_json(cache, self.source/'validation_predictions.json')
            before = self.source_hashes()
            with patch.object(b, 'infer', side_effect=AssertionError('Cache must avoid inference')):
                actual = c.evaluate(self.source, self.root/'reports', self.key, self.rows, self.pin, self.config)
            self.assertEqual(actual, records)
            timing = c.benchmark(self.source, self.root/'reports', self.key, self.rows,
                                 self.pin, self.config, device='cpu', count=5, warmup=1)
            self.assertGreater(timing['p50_ms'], 0.)
        self.assertEqual(before, self.source_hashes())
        with self.assertRaises(ValueError): c.validate_predictions(records[:-1], self.rows)
        wrong = copy.deepcopy(records); wrong[0]['gt_boxes'] = []
        with self.assertRaises(ValueError): c.validate_predictions(wrong, self.rows)
        changed = copy.deepcopy(c.audit_model(self.source, self.key, self.rows, self.pin, self.config))
        changed['best_sha256'] = 'new-checkpoint'
        with self.assertRaises(ValueError): c.report_directory(self.source, self.root/'reports', self.key, changed)

    def test_migration_retains_full_recovery_and_matches_uninterrupted_training(self):
        self.setup_source(epochs=8)  # Three bad checks after burn-in; LR has already dropped.
        before = self.source_hashes()
        parent = torch.load(self.source/'last.pt', map_location='cpu', weights_only=False)
        self.assertEqual(parent['bad'], 3)
        self.assertAlmostEqual(parent['optimizer']['param_groups'][0]['lr'], .001)
        migration = self.root/'continuation'
        manifest = c.prepare_migration(self.source, migration, self.key, self.rows,
                                       self.pin, self.config, self.weight)
        derived = torch.load(migration/'models'/self.key/'last.pt', weights_only=False)
        for key in parent:
            if key != 'signature': self.assert_nested_equal(parent[key], derived[key])
        self.assertNotEqual(parent['signature'], derived['signature'])
        with patch.object(b, 'Adapter', TinyAdapter):
            c.resume_migration(migration, self.key, self.rows, self.pin, self.config,
                               self.weight, device='cpu', session_hours=None)
            b.fit(self.root/'uninterrupted', self.key, self.rows, self.pin,
                  self.config, self.weight, device='cpu')
        continued = torch.load(migration/'models'/self.key/'last.pt', weights_only=False)
        fresh = torch.load(self.root/'uninterrupted/models'/self.key/'last.pt', weights_only=False)
        self.assertEqual(continued['completed'], 10)
        self.assertEqual(continued['bad'], 5)
        self.assertTrue(continued['finished'])
        for key in ['model', 'optimizer', 'scheduler', 'scaler', 'bad', 'reference', 'best']:
            self.assert_nested_equal(continued[key], fresh[key])
        self.assertEqual([h['draw_sequence_sha256'] for h in continued['history']],
                         [h['draw_sequence_sha256'] for h in fresh['history']])
        self.assertEqual(before, self.source_hashes())
        derivative_hash = b.rf.file_hash(migration/'models'/self.key/'last.pt')
        self.assertEqual(c.prepare_migration(self.source, migration, self.key, self.rows,
                                            self.pin, self.config, self.weight), manifest)
        self.assertEqual(derivative_hash, b.rf.file_hash(migration/'models'/self.key/'last.pt'))
        self.assertEqual(c.read(migration/'execution_stages.json')['continuation_start_epoch'], 9)


if __name__ == '__main__': unittest.main()
