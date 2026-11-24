"""Native-reference identity, checkpoint and cross-analysis cache checks on CPU."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

import test_detector_benchmark as legacy
from video_pipeline import detector_compat as c,detector_reference as r

b=legacy.b


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='cvdl-ref-test-');self.root=Path(self.temp.name)
        assert self.root.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
        self.config=copy.deepcopy(b.DEFAULTS);self.config.update(resolution=128,draws_per_epoch=16)
        records=[]
        for i,(source,split) in enumerate([('chimpact','train'),('panaf500_chimp','train'),
                                          ('chimpact','val'),('panaf500_chimp','val')]):
            p=self.root/f'{i}.jpg';Image.fromarray(np.full((128,128,3),40+i,dtype=np.uint8)).save(p)
            records.append(dict(sample_id=str(i),source_id=source,split=split,video_id=source+'/'+split,
                centre_frame=0,component_uid=source+'/'+split,width=128,height=128,
                gt_boxes=[[20.,20.,80.,100.]],image_path=str(p),video_path='unused'))
        self.rows=pd.DataFrame(records)
        identity=dict(dataset_signature='toy',selected_frames_sha256=c.pool_fingerprint(self.rows),
            split_sha256='toy-split',sources=['chimpact','panaf500_chimp'],
            annotation_policy='native_benchmark',recording_unit='component_uid')
        self.pin={'dataset':identity}
        native=self.root/'native';self.source=native/'models/rfdetr_small';self.source.mkdir(parents=True)
        self.native=dict(resolution=128,dataset='toy',dataset_identity=identity,versions=b.runtime()['packages'],
            crop_policy={'probability':.2},recipe={'use_ema':True})
        b.atomic_json(self.native,native/'run_config.json')
        (native/'frame_manifest.csv').write_text('toy manifest',encoding='utf-8')
        b.atomic_json(dict(frames=b.rf.file_hash(native/'frame_manifest.csv'),dataset='toy'),native/'manifest_integrity.json')
        history=pd.DataFrame([dict(epoch=i,train_loss=1.,val_AP50_95=.5,lr_pg0_parameters=.0001,
            train_seconds=1.,val_seconds=1.,chimpact_AP50_95=.5,panaf500_chimp_AP50_95=.5) for i in [1,2]])
        history.to_csv(self.source/'pilot_history.csv',index=False)
        b.atomic_json(dict(identity=self.native,signature=b.rf.digest(self.native),status='finished',
            completion_reason='early_stopping',progress=dict(completed_epochs=2,best_epoch=1,best_ap=.5)),
            self.source/'pilot_status.json')
        model=legacy.TinyAdapter('rfdetr_small',self.config).model
        b.atomic_save(dict(model=model.state_dict(),model_name='RFDETRSmall',epoch=0,
            model_config=dict(resolution=128,num_classes=1),best_total_source='ema'),r.checkpoint(self.source))

    def tearDown(self):self.temp.cleanup()

    def test_native_audit_and_report_history_preserve_originals(self):
        before={p:b.rf.file_hash(p) for p in self.source.iterdir()}
        a=c.audit_model(self.source,'rfdetr_small',self.rows,self.pin,self.config)
        self.assertEqual(a['comparison_role'],'existing_native_reference')
        self.assertEqual(a['best_epoch'],1)
        target=c.report_directory(self.source,self.root/'analysis','rfdetr_small',a)
        history=pd.read_csv(target/'history.csv')
        self.assertEqual(history.source_macro_AP50_95.tolist(),[.5,.5])
        self.assertTrue(history.peak_allocated_bytes.isna().all())
        self.assertEqual(before,{p:b.rf.file_hash(p) for p in self.source.iterdir()})
        wrong=copy.deepcopy(self.pin);wrong['dataset']['split_sha256']='changed'
        with self.assertRaises(ValueError):c.audit_model(self.source,'rfdetr_small',self.rows,wrong,self.config)

    def test_common_evaluation_and_benchmark_use_native_checkpoint_and_reuse_cache(self):
        with patch.object(b,'Adapter',legacy.TinyAdapter):
            records=c.evaluate(self.source,self.root/'analyses/one','rfdetr_small',self.rows,
                               self.pin,self.config,device='cpu',run=True)
            self.assertEqual(len(records),2)
            with patch.object(b,'infer',side_effect=AssertionError('Must reuse previous analysis cache')):
                cached=c.evaluate(self.source,self.root/'analyses/two','rfdetr_small',self.rows,
                                  self.pin,self.config,device='cpu',run=False)
            self.assertEqual(cached,records)
            audit=c.read(self.root/'analyses/two/models/rfdetr_small/import_audit.json')
            self.assertIn('analyses',audit['prediction_cache_source'])
            timing=c.benchmark(self.source,self.root/'analyses/two','rfdetr_small',self.rows,
                               self.pin,self.config,device='cpu',count=5,warmup=1)
            self.assertGreater(timing['p50_ms'],0)
        self.assertEqual(timing['checkpoint_sha256'],b.rf.file_hash(r.checkpoint(self.source)))

    def test_wrong_native_checkpoint_selection_is_rejected(self):
        a=c.audit_model(self.source,'rfdetr_small',self.rows,self.pin,self.config)
        payload=torch.load(r.checkpoint(self.source),weights_only=False)
        payload['best_total_source']='regular'
        b.atomic_save(payload,r.checkpoint(self.source))
        with self.assertRaisesRegex(ValueError,'EMA'):
            r.load(self.source,self.config,a,'cpu')


if __name__=='__main__':unittest.main()
