"""CPU regression checks for the controlled detector notebook (no downloads)."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks'))
from video_pipeline import detector_benchmark as b


class TinyAdapter:
    """Fast deterministic differentiable stand-in to exercise checkpoint orchestration."""
    def __init__(self,key,config,weight=None,pretrained=True,device='cpu'):
        self.model=torch.nn.Linear(3,1);self.device=torch.device(device);self.config=config
    def optimizer(self):return torch.optim.SGD(self.model.parameters(),lr=.01,momentum=.9)
    def epoch(self,completed):pass
    def loss(self,images,boxes):return (self.model(images.mean((2,3))).squeeze()-torch.tensor([len(x) for x in boxes])).square().mean()
    def predict(self,images):return [([[20.,20.,80.,100.]],[.8]) for _ in images]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        base=Path(__file__).resolve().parents[1]/'notebooks/work/detector_model_comparison_artifacts/_tests'
        base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.root=Path(self.temp.name)
        self.assertTrue(self.root.resolve().is_relative_to(base.resolve()))
        self.config=copy.deepcopy(b.DEFAULTS)
        self.config.update(resolution=128,max_epochs=2,draws_per_epoch=16,workers=0,patience=10)
        self.rows=[]
        for i,(source,split,boxes) in enumerate([('chimpact','train',[[20.,20.,80.,100.]]),
             ('panaf500_chimp','train',[]),('chimpact','val',[[20.,20.,80.,100.]]),
             ('panaf500_chimp','val',[[20.,20.,80.,100.]])]):
            p=self.root/f'{i}.jpg';Image.fromarray(np.full((128,128,3),30+i*40,dtype=np.uint8)).save(p)
            self.rows.append(dict(source_id=source,split=split,gt_boxes=boxes,width=128,height=128,
                sample_id=str(i),video_id=source+'/'+split,centre_frame=0,component_uid=source+'/'+split,
                num_chimps=len(boxes),image_path=str(p),video_path='unused'))
        self.rows=pd.DataFrame(self.rows);self.weight=self.root/'released.pt';self.weight.write_bytes(b'test initialization')
    def tearDown(self):self.temp.cleanup()

    def test_config_rejects_bad_resolution_and_exposure(self):
        c=copy.deepcopy(self.config);c['resolution']=130
        with self.assertRaises(ValueError):b.validate_config(c)
        c=copy.deepcopy(self.config);c['draws_per_epoch']=17
        with self.assertRaises(ValueError):b.validate_config(c)

    def test_sampler_same_order_for_all_variants_and_no_validation(self):
        train=self.rows.query("split=='train'")
        self.assertEqual(b.draw_indices(train,100,42,0),b.draw_indices(train,100,42,0))
        self.assertNotEqual(b.draw_indices(train,100,42,0),b.draw_indices(train,100,42,1))
        with self.assertRaises(ValueError):b.draw_indices(self.rows,100,42,0)

    def test_square_resize_and_flip_preserve_all_boxes_and_empty_shape(self):
        ds=b.Frames(self.rows,256,flip=1.)
        image,boxes,_=ds[0]
        self.assertEqual(tuple(image.shape),(3,256,256))
        self.assertTrue(torch.allclose(boxes,torch.tensor([[96.,40.,216.,200.]])))
        self.assertEqual(tuple(ds[1][1].shape),(0,4))

    def test_native_predictions_to_common_metric_include_empty_images(self):
        records=[]
        for r in self.rows.to_dict('records'):
            records.append({**r,'pred_boxes':r['gt_boxes'],'scores':[.9]*len(r['gt_boxes'])})
        macro,rows=b.scores(records)
        self.assertAlmostEqual(macro,1.)
        self.assertEqual(sum(r['frames'] for r in rows),4)
        for r in records:r.update(pred_boxes=[],scores=[])
        self.assertEqual(b.scores(records)[0],0.)

    def test_relocated_images_keep_stable_sample_names(self):
        rows=self.rows.copy();rows['image_path']=[r'C:\original\a.jpg']*len(rows)
        moved=b.relocate_images(rows,self.root)
        self.assertEqual(Path(moved.image_path.iloc[0]),self.root/'a.jpg')

    def test_resume_matches_uninterrupted_weights_and_draws(self):
        with patch.object(b,'Adapter',TinyAdapter):
            b.fit(self.root/'resumed','yolo26n',self.rows,{'test':1},self.config,self.weight,device='cpu',stop_after=1)
            self.assertEqual(b.state(self.root/'resumed','yolo26n')['completed_epochs'],1)
            b.fit(self.root/'resumed','yolo26n',self.rows,{'test':1},self.config,self.weight,device='cpu')
            b.fit(self.root/'fresh','yolo26n',self.rows,{'test':1},self.config,self.weight,device='cpu')
        a=torch.load(self.root/'resumed/models/yolo26n/last.pt',weights_only=False)
        c=torch.load(self.root/'fresh/models/yolo26n/last.pt',weights_only=False)
        for key in a['model']:self.assertTrue(torch.equal(a['model'][key],c['model'][key]))
        self.assertEqual([r['draw_sequence_sha256'] for r in a['history']],[r['draw_sequence_sha256'] for r in c['history']])

    def test_changed_resume_refuses_and_heldout_components_fail(self):
        with patch.object(b,'Adapter',TinyAdapter):
            b.fit(self.root/'run','yolo26n',self.rows,{},self.config,self.weight,device='cpu',stop_after=1)
            changed=copy.deepcopy(self.config);changed['flip_probability']=.1
            with self.assertRaises(ValueError):b.fit(self.root/'run','yolo26n',self.rows,{},changed,self.weight,device='cpu')
            leaked=self.rows.copy();leaked['component_uid']='shared'
            with self.assertRaises(ValueError):b.fit(self.root/'leak','yolo26n',leaked,{},self.config,self.weight,device='cpu')

    def test_best_checkpoint_repair_after_commit_and_completed_reuse(self):
        with patch.object(b,'Adapter',TinyAdapter):
            root=self.root/'run'
            b.fit(root,'yolo26n',self.rows,{},self.config,self.weight,device='cpu',stop_after=1)
            d=root/'models/yolo26n';(d/'best.pt').unlink();(d/'history.csv').unlink()
            b.fit(root,'yolo26n',self.rows,{},self.config,self.weight,device='cpu',stop_after=1)
            self.assertTrue((d/'best.pt').exists());self.assertTrue((d/'history.csv').exists())

    def test_saved_evaluation_latency_and_stale_cache_detection(self):
        root=self.root/'evaluated'
        with patch.object(b,'Adapter',TinyAdapter):
            b.fit(root,'yolo26n',self.rows,{},self.config,self.weight,device='cpu',stop_after=1)
            records=b.evaluate(root,'yolo26n',self.rows,self.config,device='cpu',run=True)
            self.assertEqual(len(records),2)
            self.assertEqual(b.evaluate(root,'yolo26n',self.rows,self.config,device='cpu',run=False),records)
            result=b.benchmark(root,'yolo26n',self.rows,self.config,device='cpu',count=5,warmup=1)
            self.assertGreater(result['p50_ms'],0.)
            self.assertIn('no video/tracker/classifier',result['protocol'])
            p=root/'models/yolo26n/best.pt';p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaises(ValueError):b.evaluate(root,'yolo26n',self.rows,self.config,device='cpu',run=False)

    def test_diagnostic_recall_matches_all_boxes_before_selecting_small_subset(self):
        record=dict(source_id='chimpact',width=100,height=100,
            gt_boxes=[[0,0,50,50],[80,80,85,85]],pred_boxes=[[0,0,50,50]],scores=[.9])
        rows=b.recall_diagnostics([record])
        small=next(r for r in rows if r['subset']=='small_under_1pct_image')
        self.assertEqual(small['gt_boxes'],1);self.assertEqual(small['matched'],0)
        self.assertEqual(next(r for r in rows if r['subset']=='all_chimps')['recall'],.5)

    def test_explicit_download_registry_uses_requested_output_without_network(self):
        paths={'rfdetr_nano':self.root/'weights/rf-detr-nano.pth',
               'fasterrcnn_mobile':self.root/'weights/mobile.pth'}
        calls=[]
        def fake_download(url,path,**kwargs):
            calls.append(url);Path(path).write_bytes(b'mocked transport; never used as model weights')
        with patch.object(torch.hub,'download_url_to_file',fake_download):b.download_weights(paths,list(paths))
        self.assertEqual(len(calls),2);self.assertTrue(all(url.startswith('https://') for url in calls))
        self.assertTrue(all(p.is_file() for p in paths.values()))


if __name__=='__main__':unittest.main()
