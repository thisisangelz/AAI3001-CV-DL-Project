"""Augmentation annotation/RNG contracts and durable interruption recovery."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from notebooks.video_pipeline import mobilenet_augmentation as a

# Reuse the independently tested toy detector, including stochastic forwards and buffers.
spec=importlib.util.spec_from_file_location('budget_test_fixtures',Path(__file__).with_name('test_mobilenet_budget_experiment.py'))
fixture=importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)


def context_fixture(root, rows, ledger, name):
    val=rows.iloc[[0,1,2,3,32,33,34,35]].copy().reset_index(drop=True); val['split']='val'
    return dict(run_dir=root/name,shared=root/'shared',train=rows,val=val,ledger=ledger,
        settings={**a.DEFAULTS,'probability':1.},device='cpu',
        identity=dict(verification_only=True,arm='obstruction',assets=[]),
        config={**a.bench.DEFAULTS,'resolution':128,'draws_per_epoch':32,'max_epochs':2},
        runtime={**a.RUNTIME,'pin_memory':False,'checkpoint_updates':1,'prediction_shard_frames':4})


class AugmentationTests(unittest.TestCase):
    def test_local_rng_extent_safety_and_empty_images(self):
        im=np.full((512,512,3),120,np.uint8)
        boxes=np.array([[80,70,420,440]],np.float32)
        settings={**a.DEFAULTS,'probability':1.,'overlap_probability':1.,'overlap_photo_probability':0.}
        donor=Image.new('RGBA',(80,100),(60,50,40,0))
        from PIL import ImageDraw
        ImageDraw.Draw(donor).ellipse((10,5,70,95),fill=(60,50,40,255))
        donors=[({'sample_id':'different'},donor)]
        for arm in ('obstruction','lighting','chimp_overlap','control'):
            for seed in range(12):
                torch.manual_seed(71); expected=torch.rand(3)
                torch.manual_seed(71)
                out,b,meta=a.augment(im,boxes,arm=arm,settings=settings,rng=random.Random(seed),donors=donors)
                out2,b2,m2=a.augment(im,boxes,arm=arm,settings=settings,rng=random.Random(seed),donors=donors)
                self.assertTrue(torch.equal(torch.rand(3),expected))
                self.assertTrue(np.array_equal(out,out2)); self.assertTrue(np.array_equal(b,b2))
                self.assertEqual(meta,m2); self.assertTrue(np.array_equal(b[:1],boxes))
                self.assertEqual(out.shape,im.shape)
                self.assertLessEqual(meta['coverage'],.25)
                empty=a.augment(im,np.empty((0,4),np.float32),arm=arm,settings=settings,rng=random.Random(seed),donors=donors)
                self.assertEqual(len(empty[1]),0)
                if arm=='chimp_overlap' and meta['applied']:
                    self.assertEqual(len(b),2)
                    self.assertTrue(np.array_equal(out[70:73,80:420],im[70:73,80:420]))

    def test_resume_mid_accumulation_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); rows,_,ledger=fixture.fixtures(root)
            def context(name):
                val=rows.iloc[[0,1,32,33]].copy().reset_index(drop=True); val['split']='val'
                return dict(run_dir=root/name,train=rows,val=val,ledger=ledger,settings={**a.DEFAULTS,'probability':1.},
                    device='cpu',identity=dict(verification_only=True,arm='obstruction',assets=[]),
                    config={**a.bench.DEFAULTS,'resolution':128,'draws_per_epoch':32,'max_epochs':2},
                    runtime={**a.RUNTIME,'pin_memory':False,'checkpoint_updates':1,'prediction_shard_frames':4})
            T=fixture.ToyAdapter; T.fail_micro=T.fail_prediction=None; T.micro_calls=T.prediction_calls=0
            with patch.multiple(a,check_context=lambda c:None,build_adapter=T):
                whole,interrupted=context('whole'),context('interrupted')
                a.train(whole,'obstruction')
                T.micro_calls=0; T.fail_micro=10
                r=a.train(interrupted,'obstruction')
                self.assertEqual(r['next_draw'],16)
                T.fail_micro=None; a.train(interrupted,'obstruction')
                x=a._recovery(whole,'obstruction'); y=a._recovery(interrupted,'obstruction')
                self.assertEqual(x['weights_sha256'],y['weights_sha256'])
                self.assertEqual(x['scheduler'],y['scheduler'])
                for key in ('train_loss','draw_sequence_sha256','augmented_images','added_chimps'):
                    self.assertEqual([r[key] for r in x['progress']['history']],[r[key] for r in y['progress']['history']])
                pending=context('pending'); a.train(pending,'obstruction',max_new_validation_shards=0)
                before=T.micro_calls; a.train(pending,'obstruction',to_epoch=1)
                self.assertEqual(T.micro_calls,before)

    def test_completed_epoch_and_validation_shard_survive_interrupt(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); rows,_,ledger=fixture.fixtures(root)
            c=context_fixture(root,rows,ledger,'validation_interrupt'); T=fixture.ToyAdapter
            T.fail_micro=T.fail_prediction=None; T.micro_calls=T.prediction_calls=0
            with patch.multiple(a,check_context=lambda c:None,build_adapter=T):
                a.train(c,'obstruction',to_epoch=1)
                archive=a.model_dir(c,'obstruction')/'epochs/epoch_0001.pt'
                epoch_bytes=archive.read_bytes()
                # Two shards per epoch. Interrupt validation epoch 2 after shard 1.
                T.fail_prediction=T.prediction_calls+2
                result=a.train(c,'obstruction')
                self.assertEqual(result['completed_epochs'],1)
                self.assertEqual(result['pending_epoch'],2)
                self.assertEqual(result['next_draw'],32)
                self.assertEqual(archive.read_bytes(),epoch_bytes)
                shard=c['run_dir']/'predictions/obstruction/epoch_0002/val/shards/00000000.json'
                stamp=(shard.stat().st_mtime_ns,shard.read_bytes())
                forwards=T.micro_calls; T.fail_prediction=None
                a.train(c,'obstruction')
                self.assertEqual(T.micro_calls,forwards)
                self.assertEqual((shard.stat().st_mtime_ns,shard.read_bytes()),stamp)
                self.assertTrue(a.status(c).iloc[0]['finished'])
                self.assertEqual([r['epoch'] for r in a._recovery(c,'obstruction')['progress']['history']],[1,2])

    def test_interrupt_during_epoch_archive_finalization_is_recoverable(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); rows,_,ledger=fixture.fixtures(root); T=fixture.ToyAdapter
            whole=context_fixture(root,rows,ledger,'whole'); partial=context_fixture(root,rows,ledger,'partial')
            T.fail_micro=T.fail_prediction=None; T.micro_calls=T.prediction_calls=0
            with patch.multiple(a,check_context=lambda c:None,build_adapter=T):
                a.train(whole,'obstruction')
                original_save=a.atomic_save
                def interrupt_best(payload,path):
                    if Path(path).name=='best.pt': raise KeyboardInterrupt()
                    return original_save(payload,path)
                with patch.object(a,'atomic_save',interrupt_best):
                    result=a.train(partial,'obstruction')
                self.assertEqual(result['pending_epoch'],1)
                self.assertTrue((a.model_dir(partial,'obstruction')/'epochs/epoch_0001.pt').exists())
                a.train(partial,'obstruction')
                x=a._recovery(whole,'obstruction'); y=a._recovery(partial,'obstruction')
                self.assertEqual(x['weights_sha256'],y['weights_sha256'])
                self.assertEqual(x['scheduler'],y['scheduler'])
                self.assertEqual([r['epoch'] for r in y['progress']['history']],[1,2])
                for source in ('chimpact','panaf500_chimp'):
                    for field in ('presented','augmented','added'):
                        key=f'{field}_{source}'
                        self.assertEqual([r[key] for r in x['progress']['history']],[r[key] for r in y['progress']['history']])
                import matplotlib
                matplotlib.use('Agg')
                a.report(partial)
                for name in ('full_validation.csv','history.csv','per_recording.csv','sessions.csv','summary.json','learning_curves.png'):
                    self.assertTrue((partial['run_dir']/'results'/name).exists(),name)

    def test_incomplete_checkpoint_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'last.pt'
            a.atomic_save(dict(model=torch.tensor([1.])),path); previous=path.read_bytes()
            def partial_write(payload,stream):
                stream.write(b'incomplete checkpoint'); raise KeyboardInterrupt()
            with patch.object(torch,'save',partial_write):
                with self.assertRaises(KeyboardInterrupt): a.atomic_save(dict(model=torch.tensor([2.])),path)
            self.assertEqual(path.read_bytes(),previous)
            self.assertEqual(torch.load(path,weights_only=True)['model'].item(),1.)

    def test_changed_identity_cannot_silently_restart_a_trained_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); old='a'*64; new='b'*64; arm='lighting'
            a.atomic_json(dict(identity_sha256=old),root/arm/'LATEST.json')
            a.require_resume_identity(root,arm,new)  # No training yet: configuration can change.
            last=root/arm/'runs'/old[:16]/'models'/arm/'last.pt'
            last.parent.mkdir(parents=True); last.write_bytes(b'trained checkpoint fixture')
            a.require_resume_identity(root,arm,old)
            with self.assertRaisesRegex(ValueError,'different run identity'): a.require_resume_identity(root,arm,new)

    def test_run_all_switches_skip_cutouts_and_incomplete_final_report(self):
        import copy
        import re
        notebook=Path(__file__).resolve().parents[1]/'notebooks/mobilenet_augmentation.ipynb'
        cells=[''.join(c['source']) for c in json.loads(notebook.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
        settings=next(c for c in cells if c.startswith('EXPERIMENT='))
        # The owner may legitimately have selected chimp_overlap in the notebook.
        settings="EXPERIMENT='obstruction'\n"+'\n'.join(settings.splitlines()[1:])
        final=next(c for c in cells if c.startswith('training_finished='))
        cuts=[c for c in cells if c.startswith('CREATE_CUTOUT_CANDIDATES=') or c.startswith('APPROVED_CUTOUT_FILES=')]
        with tempfile.TemporaryDirectory() as folder:
            common=dict(BASE=Path(folder),Path=Path,aug=a,copy=copy)
            preview=common.copy(); exec(settings,preview)
            self.assertFalse(preview['RUN_TRAINING']); self.assertFalse(preview['RUN_FINAL_REPORT'])
            bad=settings.replace('RUN_FULL_EXPERIMENT=False','RUN_FULL_EXPERIMENT=True')
            with self.assertRaisesRegex(ValueError,'inspect section 6'): exec(bad,common.copy())
            good=bad.replace('PREVIEWS_REVIEWED=False','PREVIEWS_REVIEWED=True')
            for arm in ('obstruction','lighting'):
                scope=common.copy(); exec(re.sub(r"^EXPERIMENT='[^']*'",f"EXPERIMENT='{arm}'",good),scope)
                self.assertTrue(scope['RUN_TRAINING'] and scope['RUN_PREFLIGHT'] and scope['RUN_FINAL_REPORT'])
                self.assertEqual(scope['TRAIN_TO_EPOCH'],25)
                scope['aug']=SimpleNamespace()  # Any cutout method call would fail.
                for c in cuts: exec(c,scope)
            import pandas as pd
            def must_not_report(c): raise AssertionError('Incomplete run invoked final report')
            scope=dict(aug=SimpleNamespace(status=lambda c:pd.DataFrame([dict(finished=False)]),report=must_not_report),
                RUN_FINAL_REPORT=True,CONTEXT={})
            exec(final,scope)

    def test_overlap_shared_photo_changes_scene_and_donor_without_moving_boxes(self):
        from PIL import ImageDraw
        im=np.full((512,512,3),120,np.uint8); boxes=np.array([[60,60,450,450]],np.float32)
        donor=Image.new('RGBA',(110,140)); draw=ImageDraw.Draw(donor)
        draw.ellipse((10,5,95,130),fill=(220,60,30,255))
        donors=[({'sample_id':'other','file':'test.png'},donor)]
        settings={**a.DEFAULTS,'overlap_probability':1.,'overlap_photo_probability':0.}
        args=dict(arm='chimp_overlap',donors=donors,sample_id='frame')
        baseline,b,meta=a.augment(im,boxes,settings=settings,rng=random.Random(5),**args)
        self.assertEqual(meta['added'],1)
        photo={**settings,'overlap_photo_probability':1.,'overlap_brightness_min':.9,'overlap_brightness_max':.9,
            'overlap_contrast_min':1.,'overlap_contrast_max':1.,'overlap_gamma_min':1.,'overlap_gamma_max':1.}
        changed,gt,info=a.augment(im,boxes,settings=photo,rng=random.Random(5),**args)
        self.assertTrue(np.array_equal(b,gt))
        self.assertTrue(np.all(np.abs(changed.astype(int)-np.rint(baseline*.9).astype(int))<=1))
        self.assertTrue(info['photometric_applied']); self.assertEqual(info['added'],1)
        self.assertNotEqual(int(changed[0,0,0]),int(im[0,0,0]))
        # Ordinary/empty frames receive appearance variation even with paste disabled.
        plain={**photo,'overlap_probability':0.}
        for target in (boxes,np.empty((0,4),np.float32)):
            changed,gt,info=a.augment(im,target,settings=plain,rng=random.Random(5),**args)
            self.assertTrue(np.array_equal(gt,target)); self.assertEqual(info['added'],0)
            self.assertTrue(info['applied'] and info['photometric_applied'])
            self.assertTrue(np.all(changed==108))

    def test_overlap_donor_flip_scale_and_box_alignment(self):
        from PIL import ImageDraw
        im=np.full((512,512,3),120,np.uint8); boxes=np.array([[70,70,440,440]],np.float32)
        donor=Image.new('RGBA',(100,130)); ImageDraw.Draw(donor).polygon([(5,10),(80,5),(95,120),(20,110)],fill=(220,30,40,255))
        before=donor.tobytes(); donors=[({'sample_id':'other','file':'asymmetric.png'},donor)]
        settings={**a.DEFAULTS,'overlap_probability':1.,'overlap_photo_probability':0.}
        flips=set(); sizes=set(); places=set()
        for seed in range(32):
            out,b,info=a.augment(im,boxes,arm='chimp_overlap',settings=settings,rng=random.Random(seed),donors=donors)
            if not info['added']: continue
            flips.add(info['donor_hflip']); sizes.add((info['donor_width'],info['donor_height']))
            places.add((info['paste_left'],info['paste_top']))
            yy,xx=np.where(np.any(out!=im,axis=2))
            self.assertTrue(np.array_equal(b[-1],[xx.min(),yy.min(),xx.max()+1,yy.max()+1]))
            self.assertTrue(np.array_equal(b[0],boxes[0]))
        self.assertEqual(flips,{False,True}); self.assertGreater(len(sizes),3); self.assertGreater(len(places),3)
        self.assertEqual(donor.tobytes(),before)

    def test_overlap_resume_preserves_donor_and_scene_augmentation(self):
        from PIL import ImageDraw
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); rows,_,ledger=fixture.fixtures(root)
            donor=Image.new('RGBA',(90,120));ImageDraw.Draw(donor).ellipse((10,5,80,115),fill=(60,90,120,255))
            donor.save(root/'donor.png')
            def make(name):
                c=context_fixture(root,rows,ledger,name)
                c['identity'].update(arm='chimp_overlap',assets=[dict(file='donor.png',sample_id='different_frame')])
                c['assets_dir']=root
                c['settings'].update(overlap_probability=1.,overlap_photo_probability=1.)
                return c
            whole,partial=make('whole_overlap'),make('partial_overlap'); T=fixture.ToyAdapter
            T.fail_micro=T.fail_prediction=None; T.micro_calls=T.prediction_calls=0
            with patch.multiple(a,check_context=lambda c:None,build_adapter=T):
                a.train(whole,'chimp_overlap')
                T.micro_calls=0; T.fail_micro=10
                a.train(partial,'chimp_overlap'); T.fail_micro=None
                a.train(partial,'chimp_overlap')
                x=a._recovery(whole,'chimp_overlap');y=a._recovery(partial,'chimp_overlap')
                self.assertEqual(x['weights_sha256'],y['weights_sha256'])
                self.assertEqual(x['scheduler'],y['scheduler'])
                for key in ('train_loss','photometric_images','added_chimps'):
                    self.assertEqual([r[key] for r in x['progress']['history']],[r[key] for r in y['progress']['history']])
                self.assertTrue(all(r['photometric_images']==r['presented_images'] for r in y['progress']['history']))
                self.assertGreater(sum(r['added_chimps'] for r in y['progress']['history']),0)


if __name__=='__main__': unittest.main()
