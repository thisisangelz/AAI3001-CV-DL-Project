"""Merged-detector guards using tiny native-like releases; no full training."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
import pandas as pd
import torch

from notebooks.video_pipeline import rfdetr_baseline as rf
from notebooks.video_pipeline import rfdetr_merged as training
from notebooks.video_pipeline import rfdetr_merged_data as data


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / training.ARTIFACT_FOLDER / "_verification"


class MergedDetectorTests(unittest.TestCase):
    def setUp(self):
        VERIFY.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=VERIFY)
        self.root = Path(self.temp.name)
        self.build = self.root / "data/chimp_merge_v3/builds/toy"
        (self.build / "reports").mkdir(parents=True)
        self.db = sqlite3.connect(self.build / "manifest.sqlite")
        self.db.executescript("""
        CREATE TABLE videos(video_uid TEXT,source_id TEXT,native_video_id TEXT,relative_path TEXT,
         source_group TEXT,split TEXT,video_sha256 TEXT,frame_count INT,width INT,height INT,fps_num INT,fps_den INT,timescale INT);
        CREATE TABLE frames(frame_uid TEXT,video_uid TEXT,frame_index INT,pts_ticks INT,timestamp_seconds REAL,
         detector_eligible INT,detector_approved INT,annotation_scope TEXT,explicit_empty INT);
        CREATE TABLE instances(instance_uid TEXT,frame_uid TEXT,bbox_xyxy_json TEXT,bbox_valid INT,
         track_uid TEXT,deleted INT);
        CREATE TABLE split_assignments(source_group TEXT PRIMARY KEY,component_uid TEXT,split TEXT,basis TEXT);
        """)
        for source_index, source in enumerate(("chimpact", "panaf500_chimp")):
            for split_index, split in enumerate(("train", "validation", "test", "holdout")):
                video = source + "/" + split
                relative = source + "/" + split + ".mp4"
                path = self.root / "data" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with av.open(str(path), "w") as container:
                    stream = container.add_stream("mpeg4", rate=25)
                    stream.width = 32; stream.height = 24; stream.pix_fmt = "yuv420p"
                    for index in range(12):
                        pixels = np.full((24,32,3), 20 + source_index*60 + split_index*15 + index, np.uint8)
                        for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                            container.mux(packet)
                    for packet in stream.encode(): container.mux(packet)
                self.db.execute("INSERT INTO videos VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    video,source,split,relative,video,split,rf.file_hash(path),12,32,24,25,1,25))
                self.db.execute("INSERT INTO split_assignments VALUES(?,?,?,?)", (video,video,split,"test_fixture"))
                for index in range(12):
                    uid = video + f"/f{index}"
                    empty = index == 2
                    self.db.execute("INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?)", (
                        uid,video,index,index,index/25,1,0,"full_scene_candidate",int(empty)))
                    if not empty:
                        for animal in range(2 if index == 1 else 1):
                            self.db.execute("INSERT INTO instances VALUES(?,?,?,?,?,?)", (
                                uid+f"/i{animal}",uid,json.dumps([1+animal*12,2,8+animal*12,13]),1,
                                video+f"/track{animal}",0))
        self.finish_release()
        self.run_dir = training.artifact_dir(self.root, "trial")
        self.pretrained = self.root / "original.pth"; self.pretrained.write_bytes(b"original-init")
        self.reference = self.root / "reference"; self.reference.mkdir()
        real = json.loads((ROOT / "notebooks/work/chimp_rfdetr_tuning_artifacts/resolution640_v1/run_config.json").read_text())
        real["initialization_sha256"] = rf.file_hash(self.pretrained)
        real["recipe"].update(epochs=2)
        real["stopping"].update(max_epochs=2,first_eligible_epoch=1,patience=2)
        rf.atomic_json(real, self.reference / "run_config.json")
        pd.DataFrame([
            {"video_id":"train","centre_frame":0,"split":"train","recording_group":"train"},
            {"video_id":"validation","centre_frame":0,"split":"train","recording_group":"validation"},
            {"video_id":"validation","centre_frame":1,"split":"val","recording_group":"validation"},
        ]).to_csv(self.reference / "frame_manifest.csv",index=False)

    def finish_release(self):
        self.db.commit()
        (self.build / "split_manifest.json").write_text(json.dumps({"schema_version":3,"protocol_name":"chimp_merge_v3_toy"}))
        current = self.build.parents[1] / "CURRENT.json"
        if not current.exists():
            rf.atomic_json({"relative_build_path":"builds/toy"}, current)
        (self.build / "reports/summary.json").write_text(json.dumps({
            "release_status":"native_provisional", "panaf_event_screening_complete":False}))
        rf.atomic_json({name:rf.file_hash(self.build/name) for name in
            ("manifest.sqlite","split_manifest.json","reports/summary.json")}, self.build / "checksums.json")

    def tearDown(self):
        self.db.close(); self.temp.cleanup()

    def selected(self, **kwargs):
        return data.select_frames(self.root, self.build, self.run_dir, **kwargs)

    def configured(self):
        rows, identity = self.selected()
        directory, config = training.configure(self.root,"trial",self.build,rows,identity,self.pretrained,self.reference)
        return rows,directory,config

    def test_selection_preserves_all_boxes_empties_and_validation(self):
        rows,identity = self.selected()
        self.assertEqual(set(rows.split), {"train","val"})
        self.assertEqual(len(rows.query("source_id == 'chimpact' and split == 'train'")),12)
        self.assertEqual(len(rows.query("source_id == 'panaf500_chimp' and split == 'train'")),2)
        self.assertEqual(len(rows.query("split == 'val'")),24)
        self.assertTrue(all(rows.loc[rows.explicit_empty.eq(1),"num_chimps"].eq(0)))
        self.assertEqual(rows.query("source_id == 'chimpact' and centre_frame == 1").num_chimps.tolist(),[2,2])
        self.assertEqual(rows.training_approved.sum(),0)
        self.assertEqual(identity["annotation_policy"],"native_benchmark")

    def test_manual_policy_does_not_silently_override_approvals(self):
        with self.assertRaisesRegex(ValueError,"No detector frames"):
            self.selected(annotation_policy="approved_only")
        self.db.execute("UPDATE frames SET detector_approved=1");self.finish_release()
        rows,_ = self.selected(annotation_policy="approved_only")
        self.assertTrue(rows.training_approved.eq(1).all())

    def test_unsafe_cross_split_recordings_and_video_duplicates_fail(self):
        self.db.execute("UPDATE split_assignments SET component_uid='shared' WHERE source_group LIKE 'chimpact/%'");self.finish_release()
        with self.assertRaisesRegex(ValueError,"crosses splits"):self.selected()

    def test_missing_component_assignment_fails(self):
        self.db.execute("DELETE FROM split_assignments WHERE source_group='panaf500_chimp/holdout'")
        self.finish_release()
        with self.assertRaisesRegex(ValueError,"Missing component assignment"):self.selected()

    def test_component_assignment_must_match_video_split(self):
        self.db.execute("UPDATE split_assignments SET split='train' WHERE source_group='panaf500_chimp/holdout'")
        self.finish_release()
        with self.assertRaisesRegex(ValueError,'assignment differs'):self.selected()

    def test_exact_video_cannot_cross_partitions(self):
        self.db.execute("UPDATE videos SET video_sha256=(SELECT video_sha256 FROM videos WHERE video_uid='chimpact/train') WHERE video_uid='chimpact/test'")
        self.finish_release()
        with self.assertRaisesRegex(ValueError,'crosses splits'):self.selected()

    def test_v3_default_and_legacy_run_rejection(self):
        self.assertEqual(data.resolve_build(self.root),self.build.resolve())
        legacy=self.root/'data/chimp_merge_v2/builds/legacy'
        legacy.mkdir(parents=True)
        (legacy/'manifest.sqlite').write_bytes(b'legacy-placeholder')
        (legacy/'split_manifest.json').write_text(json.dumps({'schema_version':1,'protocol_name':'chimp_merge_v2_old'}))
        saved=self.root/'old_run';saved.mkdir()
        config={'merged_build':legacy.relative_to(self.root).as_posix()}
        rf.atomic_json(config,saved/'run_config.json')
        before=(saved/'run_config.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'Expected chimp_merge_v3'):
            data.resolve_build(self.root,run_dir=saved)
        with self.assertRaisesRegex(ValueError,'Expected chimp_merge_v3'):
            data.resolve_build(self.root,requested=legacy)
        self.assertEqual(before,(saved/'run_config.json').read_bytes())

    def test_invalid_animal_never_silently_becomes_background(self):
        self.db.execute("UPDATE instances SET bbox_xyxy_json='null',bbox_valid=0 WHERE instance_uid='chimpact/train/f0/i0'")
        self.finish_release()
        with self.assertRaisesRegex(ValueError,"invalid animal"):self.selected()

    def test_master_tampering_detected(self):
        self.db.execute("UPDATE frames SET explicit_empty=1 WHERE frame_index=0");self.db.commit()
        with self.assertRaisesRegex(ValueError,"integrity mismatch"):self.selected()

    def test_source_balance_and_epoch_sampler_resume(self):
        rows,_ = self.selected()
        weights = training.sampler_weights(rows)
        train = rows.query("split == 'train'").reset_index(drop=True)
        for source in train.source_id.unique():
            self.assertAlmostEqual(weights[train.source_id.eq(source)].sum(),.5)
        a = training.epoch_sample_indices(weights,128,42,3)
        self.assertEqual(a,training.epoch_sample_indices(weights,128,42,3))
        self.assertNotEqual(a,training.epoch_sample_indices(weights,128,42,4))

    def test_reduced_budget_preserves_full_pool_and_configures_512(self):
        rows, identity = self.selected()
        before = rows.copy(deep=True)
        directory, config = training.configure(self.root, "fast512", self.build, rows, identity,
            self.pretrained, self.reference, resolution=512, draw_fraction=.75, baseline_epoch_draws=20336,
            recipe_overrides={"epochs":30,"batch_size":4,"grad_accum_steps":4,"eval_batch_size":8},
            stopping_overrides={"max_epochs":30,"first_eligible_epoch":6,"patience":5})
        self.assertEqual(config['resolution'],512)
        self.assertEqual(config['sampler']['epoch_draws'],15264)
        self.assertEqual(config['sampler']['epoch_draws']//16,954)
        self.assertEqual(config['sampler']['training_pool_frames'],len(rows.query("split == 'train'")))
        pd.testing.assert_frame_equal(rows,before)
        self.assertEqual(data.load_manifest(directory/'frame_manifest.csv').sample_id.tolist(),rows.sample_id.tolist())
        progress = training.make_run(directory/'models/rfdetr_small',config).progress
        for epoch in range(1,11):
            progress.observe(epoch,.3)
            if epoch<=5:self.assertEqual(progress.bad_checks,0)
            if epoch<10:self.assertFalse(progress.finished)
        self.assertEqual(progress.reason,'early_stopping')

    def test_invalid_reduced_draw_budgets_are_rejected(self):
        recipe={'batch_size':4,'grad_accum_steps':4}
        for baseline,fraction in [(20335,.75),(20336,0),(20336,1.1),(20336,float('nan'))]:
            with self.assertRaises(ValueError):training.reduced_draws(baseline,fraction,recipe)

    def test_coverage_audits_consumed_order_and_recovers_committed_counts(self):
        rows,directory,config = self.configured()
        run=training.make_run(directory/'models/rfdetr_small',config)
        callback=training.sampling_coverage_callback(rows,run,config)
        trainer=SimpleNamespace(current_epoch=0)
        weights=training.sampler_weights(rows)
        sequence=training.epoch_sample_indices(weights,config['sampler']['epoch_draws'],config['seed'],0)
        callback.on_train_start(trainer,None)
        callback.on_train_epoch_start(trainer,None)
        for start in range(0,len(sequence),2):
            batch=(None,[{'image_id':torch.tensor(i+1)} for i in sequence[start:start+2]])
            callback.on_train_batch_end(trainer,None,None,batch,start//2)
        callback.on_train_epoch_end(trainer,None)
        with self.assertRaisesRegex(ValueError,'uncommitted'):callback.write_sidecars()
        run.record(1,.2,{})
        callback.write_sidecars()
        saved=callback.state_dict()
        self.assertEqual(sum(saved['counts']),len(sequence))
        ledger=pd.read_csv(directory/'sampling/coverage_by_epoch.csv')
        self.assertEqual(ledger.draws.sum(),len(sequence))
        self.assertEqual(ledger.pool_frames.sum(),len(weights))
        self.assertEqual(json.loads((directory/'sampling/epoch_0001.json').read_text())['train_indices'],sequence)
        trainer.current_epoch=1
        callback.on_train_epoch_start(trainer,None)
        callback.on_train_batch_end(trainer,None,None,(None,[{'image_id':torch.tensor(1)}]),0)
        self.assertEqual(callback.state_dict(),saved)  # Partial epochs are absent from recovery state.
        restored=training.sampling_coverage_callback(rows,run,config)
        restored.load_state_dict(saved);restored.on_train_start(trainer,None)
        restored.on_train_epoch_start(trainer,None)
        self.assertEqual(restored.expected,training.epoch_sample_indices(weights,len(sequence),config['seed'],1))
        self.assertTrue(np.array_equal(restored.counts,np.bincount(sequence,minlength=len(weights))))
        with self.assertRaisesRegex(ValueError,'Consumed training'):restored.on_train_epoch_end(trainer,None)

    def test_frozen_reuse_keeps_pixels_boxes_and_splits(self):
        rows,source,config=self.configured()
        data.export_data(rows,source,config['dataset'])
        source_bytes=(source/'frame_manifest.csv').read_bytes()
        build,reused,identity,old_config=data.load_frozen_dataset(self.root,source)
        self.assertEqual(old_config['dataset'],config['dataset'])
        target,new_config=training.configure(self.root,'reuse512',build,reused,identity,
            self.pretrained,self.reference,resolution=512)
        data.reuse_frozen_export(reused,target,new_config['dataset'],source)
        training.verify_snapshot(reused,target,new_config)
        self.assertEqual((source/'frame_manifest.csv').read_bytes(),source_bytes)
        self.assertEqual(reused.image_path.tolist(),rows.image_path.tolist())
        self.assertFalse((target/'data/images').exists())
        coco=json.loads((target/'data/coco/valid/_annotations.coco.json').read_text())
        self.assertEqual(len(coco['images']),int(rows.split.eq('val').sum()))

    def test_manifest_float_round_trip_retains_frozen_identity(self):
        rows,_=self.selected()
        rows.loc[0,'timestamp_seconds']=1/60
        path=self.run_dir/'round_trip.csv'
        data.save_manifest(rows,path)
        restored=data.load_manifest(path)
        self.assertEqual(restored.loc[0,'timestamp_seconds'],rows.loc[0,'timestamp_seconds'])
        self.assertEqual(rf.digest(restored.to_dict('records')),rf.digest(rows.to_dict('records')))

    def test_recording_balance_uses_conservative_components(self):
        rows=pd.DataFrame({'source_id':['panaf500_chimp']*3+['chimpact'], 'split':['train']*4,
            'sample_id':['a','b','c','d'],'recording_group':['view1','view2','view3','parent'],
            'component_uid':['shared','shared','other','ca_parent']})
        self.assertTrue(np.allclose(training.sampler_weights(rows,'source_recording'),[.125,.125,.25,.5]))

    def test_historical_reference_exposure_and_saved_role(self):
        rows,directory,config=self.configured()
        policy=config['historical_reference']
        self.assertEqual(policy['role'],'historical_reference')
        self.assertFalse(policy['matched_v3_control'])
        ca=next(r for r in policy['validation_exposure'] if r['source_id']=='chimpact')
        self.assertEqual(ca['reference_train_seen_frames'],1)
        self.assertEqual(ca['reference_prior_val_seen_frames'],1)
        self.assertEqual(ca['reference_train_seen_components'],1)
        self.assertTrue((directory/'historical_reference_exposure.csv').is_file())

    def test_historical_metrics_are_labelled(self):
        rows,_=self.selected();val=rows.query("split == 'val'").reset_index(drop=True)
        policy=data.historical_reference_policy(rows,self.reference)
        records=[dict(sample_id=r.sample_id,video_id=r.video_id,frame=r.centre_frame,
            width=r.width,height=r.height,recording_group=r.recording_group,
            gt_boxes=r.gt_boxes,pred_boxes=r.gt_boxes,scores=[.9]*len(r.gt_boxes),inference_seconds=.1)
            for r in val.itertuples()]
        report=training.reports({'chimpact_640':records},val,self.run_dir/'metrics',historical_policy=policy)
        self.assertTrue(report.comparison_role.eq('historical_reference').all())
        self.assertFalse(report.matched_v3_control.any())
        self.assertEqual(report.loc[report.scope.eq('chimpact'),'reference_train_seen_frames'].iloc[0],1)

    def test_historical_role_is_bound_to_prediction_cache(self):
        rows,directory,config=self.configured()
        weights=Path(config['historical_reference']['checkpoint_path'])
        with patch.object(rf,'cached_validation',return_value=None) as cached:
            _,_,status=training.evaluate(config,rows,directory,directory/'new_model.pth',weights,device='cpu')
        first,second=cached.call_args_list
        self.assertEqual(first.args[4]['comparison_role'],'historical_reference')
        self.assertEqual(first.args[4]['historical_reference'],config['historical_reference'])
        self.assertEqual(second.args[4]['comparison_role'],'current_v3_experiment')
        self.assertEqual(set(status.comparison_role),{'historical_reference','current_v3_experiment'})

    def test_real_pts_export_and_round_trip_no_source_changes(self):
        rows,directory,config = self.configured()
        source_hashes = {p:rf.file_hash(p) for p in rows.video_path.unique()}
        data.export_data(rows,directory,config["dataset"])
        training.verify_snapshot(rows,directory,config)
        self.assertEqual(source_hashes,{p:rf.file_hash(p) for p in source_hashes})
        restored = data.load_manifest(directory/"frame_manifest.csv")
        self.assertEqual(restored.gt_boxes.tolist(),rows.gt_boxes.tolist())
        valid = json.loads((directory/"data/coco/valid/_annotations.coco.json").read_text())
        self.assertEqual(len(valid["images"]),24)
        self.assertTrue(all(a["category_id"]==0 for a in valid["annotations"]))
        self.assertEqual(valid,json.loads((directory/"data/coco/test/_annotations.coco.json").read_text()))
        changed = rows.copy(deep=True);changed.at[0,"gt_boxes"]=[]
        with self.assertRaisesRegex(ValueError,"In-memory"):training.verify_snapshot(changed,directory,config)

    def test_config_change_refused_and_existing_experiment_pins_old_build(self):
        rows,directory,config = self.configured()
        self.assertEqual(data.resolve_build(self.root,run_dir=directory),self.build.resolve())
        rf.atomic_json({'relative_build_path':'builds/not_yet_selected'}, self.build.parents[1]/'CURRENT.json')
        self.assertEqual(data.resolve_build(self.root,run_dir=directory),self.build.resolve())
        with self.assertRaisesRegex(ValueError,"Incompatible configuration"):
            training.configure(self.root,"trial",self.build,rows,config["dataset_identity"],self.pretrained,self.reference,balance="source_recording")
        with self.assertRaisesRegex(ValueError,"SAME original"):
            self.pretrained.write_bytes(b"another-model")
            training.configure(self.root,"another",self.build,rows,config["dataset_identity"],self.pretrained,self.reference)

    def test_macro_callback_scores_sources_equally_and_requires_ema(self):
        rows,_,config=self.configured(); run=training.make_run(self.run_dir/"models/rfdetr_small",config)
        callback=training.source_macro_callback(rows,run,config["evaluation"])
        trainer=SimpleNamespace(callback_metrics={})
        model=object(); module=SimpleNamespace(model=model,_resolve_eval_model=lambda:object(),log=lambda *a,**kw:None)
        callback.on_validation_epoch_start(trainer,module)
        outputs={"targets":[],"results":[]}
        for image_id,row in enumerate(rows.query("split == 'val'").itertuples(),1):
            boxes=row.gt_boxes if row.source_id=="chimpact" else []
            outputs["targets"].append({"image_id":torch.tensor(image_id),"orig_size":torch.tensor([24,32])})
            outputs["results"].append({"boxes":torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                "scores":torch.ones(len(boxes),dtype=torch.bfloat16),"labels":torch.zeros(len(boxes),dtype=torch.long)})
        callback.on_validation_batch_end(trainer,module,outputs,None,0)
        callback.on_validation_epoch_end(trainer,module)
        self.assertAlmostEqual(float(trainer.callback_metrics[training.METRIC]),.5)
        self.assertAlmostEqual(run.source_metrics["chimpact_AP50_95"],1.)
        self.assertAlmostEqual(run.source_metrics["panaf500_chimp_AP50_95"],0.)
        module._resolve_eval_model=lambda:model
        with self.assertRaisesRegex(RuntimeError,"actual EMA"):callback.on_validation_epoch_start(trainer,module)

    def test_cache_reports_distinguish_sources_pool_and_macro(self):
        rows,_=self.selected();val=rows.query("split == 'val'").reset_index(drop=True)
        records=[dict(sample_id=r.sample_id,video_id=r.video_id,frame=r.centre_frame,
            width=r.width,height=r.height,recording_group=r.recording_group,
            gt_boxes=r.gt_boxes,pred_boxes=r.gt_boxes,scores=[.9]*len(r.gt_boxes),inference_seconds=.1)
            for r in val.itertuples()]
        report=training.reports({"model":records},val,self.run_dir/"metrics")
        self.assertEqual(set(report.scope),{"chimpact","panaf500_chimp","pooled","source_macro"})
        self.assertTrue(np.allclose(report.AP50_95,1.))
        with self.assertRaisesRegex(ValueError,"exact same ordered"):
            training.reports({"model":records[::-1]},val,self.run_dir/"metrics")

    def test_notebook_safe_defaults_and_standalone_viewer(self):
        notebook=json.loads((ROOT/"notebooks/chimp_rfdetr_merged_training.ipynb").read_text())
        settings={};source=""
        for cell in notebook["cells"]:
            if cell["cell_type"]!="code":continue
            content="".join(cell["source"]); source+=content
            for node in ast.parse(content).body:
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
                    for target in node.targets:
                        if isinstance(target,ast.Name):settings[target.id]=node.value.value
        for name in ("PREPARE_DATA","RUN_SMOKE","RUN_TRAIN","RUN_VALIDATION","RUN_REFERENCE_VALIDATION"):
            self.assertIs(settings[name],False)
        self.assertIn("from video_pipeline.viewer import dataset_from_manifest, load_detector_cache, compare_video",source)
        self.assertIn("hold_max=0",source)
        self.assertEqual(settings['EXPERIMENT_NAME'],'merged512_v3_draw75_v1')
        self.assertEqual(settings['VIEW_EXPERIMENT'],settings['EXPERIMENT_NAME'])
        self.assertEqual(settings['RESOLUTION'],512)
        self.assertEqual(settings['TRAIN_BATCH_SIZE']*settings['GRAD_ACCUM_STEPS'],16)
        self.assertEqual(settings['VALIDATION_BATCH_SIZE'],8)
        self.assertEqual(settings['TRAIN_DRAW_FRACTION'],.75)
        self.assertEqual(settings['EARLY_STOP_AFTER_EPOCH'],5)
        self.assertIn('reuse_frozen_export',source)
        self.assertIn('coverage_by_epoch.csv',source)
        self.assertIn('ChimpACT-only 640 (historical)',source)
        self.assertTrue(all(not c.get('outputs') for c in notebook['cells'] if c['cell_type']=='code'))


if __name__ == "__main__":
    unittest.main()
