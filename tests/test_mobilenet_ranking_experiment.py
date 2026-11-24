"""Ranking gates, promotion-only gradients, native origin tracking and recovery."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import mobilenet_ranking_experiment as ranking


def frame(sample, source, component):
    return dict(sample_id=sample,source_id=source,component_uid=component,split="train",video_id=component,
        native_video_id=component,centre_frame=0,recording_group=component,width=64,height=48,
        gt_boxes=[[4.,5.,30.,35.]],gt_chimp_ids=["chimp"],instance_uids=[sample+"/chimp"],
        num_chimps=1,video_path="unused.mp4",image_path="unused.jpg")


class RankingLossTests(unittest.TestCase):
    def pair(self, margins=None, qualities=None, assigned=None, boxes=None, gt=1):
        return ranking.promotion_loss(
            torch.tensor([-1.39,3.18],requires_grad=True) if margins is None else margins,
            torch.tensor([.88,.556],requires_grad=True) if qualities is None else qualities,
            torch.tensor([0,0]) if assigned is None else assigned,
            torch.tensor([[0.,0.,10.,10.],[0.,0.,13.,10.]],requires_grad=True) if boxes is None else boxes,
            gt,.5,ranking.LOSS_DEFAULTS)

    def test_only_the_tighter_score_receives_the_extra_gradient(self):
        s=torch.tensor([-1.39,3.18],requires_grad=True)
        q=torch.tensor([.88,.556],requires_grad=True)
        b=torch.tensor([[0.,0.,10.,10.],[0.,0.,13.,10.]],requires_grad=True)
        loss,count=self.pair(s,q,boxes=b)
        grad=torch.autograd.grad(loss,(s,q,b),allow_unused=True)
        torch.testing.assert_close(grad[0],torch.tensor([-1.,0.]))
        self.assertIsNone(grad[1]);self.assertIsNone(grad[2])
        self.assertEqual(count.tolist(),[1.,1.,1.])

    def test_different_animals_and_noncompeting_boxes_are_not_ranked(self):
        loss,count=self.pair(assigned=torch.tensor([0,1]),gt=2)
        self.assertEqual(float(loss),0);self.assertEqual(count[0],0)
        loss,count=self.pair(boxes=torch.tensor([[0.,0.,10.,10.],[50.,50.,60.,60.]]))
        self.assertEqual(float(loss),0);self.assertEqual(count[0],0)

    def test_small_quality_differences_and_missing_tight_candidates_are_skipped(self):
        for q in [torch.tensor([.8,.75]),torch.tensor([.7,.55]),torch.tensor([.9,.4])]:
            loss,count=self.pair(qualities=q)
            self.assertEqual(float(loss),0);self.assertEqual(count[0],0)

    def test_correct_order_has_zero_penalty_and_each_gt_has_at_most_one_pair(self):
        loss,count=self.pair(margins=torch.tensor([4.,3.],requires_grad=True))
        self.assertEqual(float(loss),0);self.assertEqual(count.tolist(),[1.,0.,1.])
        s=torch.tensor([-1.,3.,2.],requires_grad=True)
        loss,count=self.pair(s,torch.tensor([.9,.6,.5]),torch.tensor([0,0,0]),
            torch.tensor([[0.,0.,10.,10.],[0.,0.,12.,10.],[0.,0.,13.,10.]]))
        self.assertEqual(count[0],1)
        torch.testing.assert_close(torch.autograd.grad(loss,s)[0],torch.tensor([-1.,0.,0.]))

    def test_empty_pair_is_differentiable_zero_and_schedule_is_loss_only(self):
        s=torch.empty(0,requires_grad=True)
        loss,count=self.pair(s,torch.empty(0),torch.empty(0,dtype=torch.long),torch.empty(0,4),gt=0)
        loss.backward();self.assertEqual(float(loss),0);self.assertEqual(count.sum(),0)
        self.assertEqual([ranking.loss_weight(ranking.LOSS_DEFAULTS,e) for e in [1,2,3,4,5]],
                         [0.,0.,.01,.02,.02])

    def test_native_indices_distinguish_gt_appends_without_coordinate_guessing(self):
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
        model=fasterrcnn_mobilenet_v3_large_fpn(weights=None,weights_backbone=None,num_classes=2)
        before=tuple(model.state_dict())
        model.roi_heads=ranking.RankingRoIHeads.from_native(model.roi_heads,ranking.LOSS_DEFAULTS)
        self.assertEqual(tuple(model.state_dict()),before)
        model.roi_heads._rpn_counts=[2]
        selected=model.roi_heads.subsample([torch.tensor([1,1,1])])
        self.assertEqual(selected[0].tolist(),[0,1,2])
        self.assertEqual(model.roi_heads._rpn_origin[0].tolist(),[True,True,False])


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.3))
        self.register_buffer("training_forwards",torch.tensor(0))
        self.roi_heads=SimpleNamespace(rank_weight=0.)


class ToyAdapter:
    def __init__(self,context,state=None,**kwargs):
        self.model,self.device=ToyModel(),torch.device("cpu")
        if state is not None:self.model.load_state_dict(state)

    def optimizer(self):
        return torch.optim.SGD(self.model.parameters(),lr=.005,momentum=.9,weight_decay=.0001)

    def predict(self,images):
        self.model.eval();return [([[4,5,30,35]],[.9]) for _ in images]


def toy_loss(adapter,images,boxes):
    adapter.model.training_forwards.add_(1)
    loss=(adapter.model.weight*images.mean()+torch.rand(())*.1-.8).square()
    parts=loss.new_zeros(len(ranking.PARTS));parts[0]=loss.detach()
    return loss,parts


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        rows,ledger=[],{}
        for i in range(8):
            path=self.root/f"{i}.jpg";Image.fromarray(np.full((48,64,3),i*20,dtype=np.uint8)).save(path)
            r=frame(f"sample-{i}","chimpact" if i<4 else "panaf500_chimp","component-"+str(i//2))
            r["image_path"]=str(path);rows.append(r);ledger[r["sample_id"]]=ranking.bench.rf.file_hash(path)
        train=pd.DataFrame(rows);val=train.iloc[[0,4]].copy();val["split"]="val"
        self.context=dict(train=train,val=val,ledger=ledger,device="cpu",ranking=deepcopy(ranking.LOSS_DEFAULTS),
            runtime={**ranking.RUNTIME,"pin_memory":False,"checkpoint_updates":1,"validation_batch":2,"prediction_shard_frames":2},
            config={**ranking.bench.DEFAULTS,"resolution":128,"draws_per_epoch":32,"max_epochs":2},
            identity=dict(verification_only=True))
        self.patches=[patch.object(ranking,"check_context"),patch.object(ranking,"build_adapter",side_effect=ToyAdapter),
                      patch.object(ranking,"_loss",side_effect=toy_loss)]
        for p in self.patches:p.start()

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def test_mid_epoch_resume_matches_uninterrupted_weights_loss_and_scheduler(self):
        a,b=self.context_for("whole"),self.context_for("resumed")
        ranking.train(a,to_epoch=2)
        first=ranking.train(b,to_epoch=2,stop_after_updates=1);self.assertEqual(first["next_draw"],16)
        ranking.train(b,to_epoch=2)
        x=torch.load(a["run_dir"]/"models/ranking/last.pt",weights_only=False)
        y=torch.load(b["run_dir"]/"models/ranking/last.pt",weights_only=False)
        for k in x["model"]:self.assertTrue(torch.equal(x["model"][k],y["model"][k]))
        self.assertEqual(x["scheduler"],y["scheduler"])
        self.assertEqual([r["train_total_loss"] for r in x["progress"]["history"]],
                         [r["train_total_loss"] for r in y["progress"]["history"]])

    def context_for(self,name):
        c=deepcopy(self.context);c["run_dir"]=self.root/name;return c

    def test_pending_full_validation_resume_does_not_repeat_training(self):
        c=self.context_for("pending")
        first=ranking.train(c,to_epoch=2,max_new_validation_shards=0)
        self.assertEqual(first["pending_epoch"],1);self.assertEqual(first["next_draw"],32)
        final=ranking.train(c,to_epoch=2);self.assertTrue(final["finished"])
        saved=torch.load(c["run_dir"]/"models/ranking/last.pt",weights_only=False)
        self.assertEqual(saved["model"]["training_forwards"],32)
        self.assertTrue(all("val_source_macro_AP50_95" in r for r in saved["progress"]["history"]))


class HistoricalCacheTests(unittest.TestCase):
    def test_control_cache_is_read_without_sampling_monitor_context_or_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rows=pd.DataFrame([frame("val1","chimpact","component1"),frame("val2","panaf500_chimp","component2")])
            rows["split"]="val"
            config=deepcopy(ranking.bench.DEFAULTS)
            context=dict(run_dir=root/"run",suite=root/"suite",control=root/"control",rows=rows,val=rows,config=config)
            records=[r|dict(pred_boxes=r["gt_boxes"],scores=[.9]) for r in rows.to_dict("records")]
            path=root/"suite/compatible_analysis_v1/ref/models/fasterrcnn_mobile/prediction_cache"/(ranking.EXPECTED_CONTROL+".json")
            identity=dict(checkpoint=ranking.EXPECTED_CONTROL,config=config,
                samples=ranking.compat.pool_fingerprint(rows),code=ranking.bench.rf.file_hash(ranking.bench.__file__))
            ranking.atomic_json(dict(identity=identity,records=records),path)
            with patch.object(ranking,"check_context"),patch.object(ranking,"build_adapter",side_effect=AssertionError("Cache only")):
                loaded=ranking.historical_predictions(context)
                self.assertEqual(len(loaded),2)
                self.assertTrue((root/"run/historical_reference_provenance.json").exists())
                self.assertEqual(ranking.historical_predictions(context),loaded)
                path.write_text(path.read_text()+" ",encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"cache changed"):
                    ranking.historical_predictions(context)


if __name__=="__main__":unittest.main()
