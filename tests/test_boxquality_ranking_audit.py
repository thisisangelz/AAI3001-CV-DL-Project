"""Pair alignment, genuine vs hypothetical targets, cohort isolation and COCO metric."""
import base64
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HELPER = Path(__file__).resolve().parents[1]/"notebooks/video_pipeline/boxquality_ranking_audit.py"
spec = importlib.util.spec_from_file_location("ranking_core", HELPER)
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)


def candidate(index, box, score, target=1., origin="rpn"):
    return dict(index=index,candidate_id=f"A{index:05d}",box=box,refined_box=box,score=score,target=target,
        original_label=int(target>0),assigned_gt=0,original_iou=.6,origin=origin,objectness=.9,status="selected_foreground")


def validation_record():
    boxes = [[0.,0.,10.,10.],[0.,0.,12.,10.],[0.,0.,12.,10.]]
    scores = [.2,.8,.8]
    stages = {name:dict(boxes=boxes,scores=scores) for name in ("roi_decoded_all","roi_before_nms")}
    stages["rpn_all"] = dict(boxes=boxes,scores=None)
    return dict(stages=stages,gt_boxes=[[0.,0.,10.,10.]],native_kept_candidate_indices=[1],native_parent_indices=[1,-1,1],
        settings=dict(roi_detection_limit=100),regression_pairs=[dict(proposal_index=i,proposal_IoU=.6,
        refined_IoU_same_gt=a.iou(b,[0,0,10,10]),assigned_gt=0) for i,b in enumerate(boxes)])


def fixture(root):
    config = dict(parent_checkpoint_sha256="control",subset_sha256=dict(val="pool"))
    run_id = a._digest(config); epoch=20
    a._json(root/"run_config.json",config)
    a._json(root/"models/quality_ce/selected_checkpoint.json",dict(epoch=epoch,run_id=run_id,weights_sha256="modified"))
    audit = root/"pipeline_audit/epoch_0020"
    a._json(audit/"status.json",dict(complete=True,run_id=run_id))
    # Tiny PNG, opened only by the rendering test. All analysis remains stdlib.
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0p8AAAAASUVORK5CYII=")
    image=root/"source.png"; image.write_bytes(png)
    meta=dict(sample_id="sample",source_id="chimpact",video_id="clip",centre_frame=0,component_uid="group",case_id="example",
        gt_boxes=[[0.,0.,10.,10.]],width=20,height=20,image_sha256=a._hash(image),is_focus=False)
    sampler=root/"training_sampler_audit/probe"
    ident=dict(run_id=run_id,epoch=epoch,frames=[meta],weights=dict(reference="control",quality_ce="modified"))
    a._json(sampler/"identity.json",ident); a._json(sampler/"status.json",dict(complete=True))
    a._json(root/"training_sampler_audit/LATEST.json",dict(directory="training_sampler_audit/probe"))
    for method,weight in (("reference","control"),("quality_ce","modified")):
        rec=validation_record() | meta | dict(split="val",report_id=method,native_output_parity_verified=True,
            representative=True,population_weight=1.,gt_diagnostics=[dict(gt_index=0,roi_before_nms_best_IoU=1.,roi_after_nms_uncapped_best_IoU=.8333)],suppression_events=[])
        directory=audit/method/"report"
        a._json(directory/"identity.json",dict(run_id=run_id,checkpoint_sha256=weight,frames=[meta]))
        a._json(directory/"status.json",dict(complete=True,report_id=method))
        a._json(directory/"frames/sample.json",rec)
        a._csv(directory/"selected_frames.csv",[dict(sample_id="sample",image_path=str(image))])
        train=meta | dict(trace_id=method+"_S01_r1",method=method,repeat=1,split="train",audit_id=a._digest(ident),
            actual_sampler_indices_verified=True,image_path="images/S01.png",roi_rows=[])
        for i, c in enumerate((candidate(0,[0,0,10,10],.2),candidate(1,[0,0,14,10],.8))):
            train["roi_rows"].append(dict(pool_index=i,candidate_id=c["candidate_id"],origin="rpn",box=c["box"],
                refined_box=c["refined_box"],foreground_score=c["score"],loss_target=c["target"],label=1,matcher_gt_index=0,
                best_gt_iou=c["original_iou"],objectness=.9,classification_loss_used=True,stage_reason="selected_foreground"))
        a._json(sampler/f"traces/{train['trace_id']}.json",train)
        a._json(sampler/f"batches/{method}.json",dict(trace_ids=[train["trace_id"]]))
    (sampler/"images").mkdir(); (sampler/"images/S01.png").write_bytes(png)
    a._csv(root/"models/quality_ce/history.csv",[dict(epoch=20,positive_rois=100,quality_bin_0_025=0,quality_bin_025_050=5,
        quality_bin_050_075=10,quality_bin_075_100=85,mean_positive_quality=.9,mean_positive_score=.8)])
    ap=[dict(method=m,source=s,frames=1,GT=1,AP50=100.,AP75=0.,AP50_95=30.) for m in ("reference","quality_ce") for s in ("chimpact","source_macro")]
    (root/"reports/full_validation/epoch_0020").mkdir(parents=True)
    a._csv(root/"reports/full_validation/epoch_0020/comparison.csv",ap)
    a._csv(audit/"stage_summary.csv",[dict(cohort="representative",method="reference",source_id="chimpact",stage="roi_before_nms",potential_recall75_pct=100.)])
    paths={}
    for method,weight in (("reference","control"),("quality_ce","modified")):
        relative=f"predictions/{method}.json"; paths[method]=relative
        pred=meta | dict(pred_boxes=[[0.,0.,10.,6.4]],scores=[.9])
        a._json(root/relative,dict(identity=dict(run_id=run_id,scope="full_validation",weights_sha256=weight,rows_sha256="pool"),records=[pred]))
    a._json(root/"reports/full_validation/epoch_0020/prediction_files.json",paths)
    return root


class RankingAuditTests(unittest.TestCase):
    def test_strict_flag_does_not_equate_every_overlap_with_a_merged_box(self):
        gt=[[0,0,10,10],[8,0,18,10]]
        self.assertTrue(a.multi_geometry([0,0,18,10],gt,a.DEFAULTS)["broad_multi"])
        self.assertFalse(a.multi_geometry([0,0,10,10],gt,a.DEFAULTS)["broad_multi"])
        nested=[[0,0,20,20],[5,5,10,10]]
        result=a.multi_geometry(nested[0],nested,a.DEFAULTS)
        self.assertTrue(result["multi"]); self.assertFalse(result["broad_multi"])

    def test_pair_targets_distinguish_equal_correct_and_assignment_conflict(self):
        rows=[candidate(0,[0,0,10,10],.2),candidate(1,[0,0,14,10],.8)]
        pair=a.find_pairs(rows,[[0,0,10,10]],a.DEFAULTS)[0]
        self.assertTrue(pair["reversal"] and pair["ap75_crossing"])
        self.assertEqual(pair["target_order"],"equal")
        rows[0]["target"]=.95; rows[1]["target"]=.7
        self.assertEqual(a.find_pairs(rows,[[0,0,10,10]],a.DEFAULTS)[0]["target_order"],"correct")
        rows[0]["target"]=0.
        self.assertEqual(a.find_pairs(rows,[[0,0,10,10]],a.DEFAULTS)[0]["target_order"],"inverted")

    def test_duplicate_candidates_align_with_native_indices_and_actual_suppressor(self):
        record=validation_record(); record["regression_pairs"][0]["proposal_IoU"]=.4
        rows=a.inference_candidates(record,"quality_ce")
        self.assertEqual([r["index"] for r in rows],[0,1,2])
        self.assertEqual(rows[0]["suppressor_index"],1)
        self.assertEqual(rows[1]["status"],"final_saved")
        self.assertEqual(rows[2]["status"],"roi_nms_rejected")
        self.assertIsNone(rows[0]["assigned_gt"])  # Native background match indices are clamped placeholders.
        self.assertEqual(rows[0]["target"],0.)

    def test_stress_frames_are_excluded_from_weighted_validation_summary(self):
        common=dict(method="reference",source_id="CA",sample_id="one",weight=10.,representative=True,
            reversal=False,ap75_crossing=False,has_good_and_loose=True,target_order="equal",better_original_label=1)
        stress=common | dict(sample_id="stress",weight=999.,representative=False,reversal=True)
        row=a._pair_summary([common,stress],"validation")[0]
        self.assertEqual(row["comparable_GT"],1); self.assertEqual(row["ranking_reversal_pct"],0.)

    def test_report_reopens_without_model_and_changed_trace_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=fixture(Path(tmp)); report=a.run(root)
            self.assertEqual(len(report["pairs"]),4)
            self.assertTrue(all(r["selected_pct"]==100 for r in report["training_summary"]))
            self.assertTrue(all(r["GT_with_hard_foreground_pair"]==1 for r in report["training_exposure"]))
            pair=next(r for r in report["pairs"] if r["kind"]=="training")
            crumbs=a.pipeline_rows(report,pair["pair_id"])
            self.assertTrue(all(r["selected_for_loss"] for r in crumbs))
            self.assertEqual(a.load_latest(root)["identity"],report["identity"])
            path=root/report["trace_index"][pair["trace_key"]]["path"]
            path.write_text(path.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"changed"): a.read_pair(report,pair["pair_id"])

    def test_code_map_uses_actual_source_lines(self):
        for row in a.code_map():
            lines=Path(row["path"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(row["code"],"\n".join(lines[row["line"]-1:row["end_line"]]))

    def test_custom_six_threshold_AP_and_resume_match_standard_COCO_metrics(self):
        try: import pycocotools
        except ImportError: self.skipTest("COCO dependency unavailable")
        sys.path.insert(0,str(HELPER.parents[1]))
        from video_pipeline import boxquality_ranking_audit as full
        with tempfile.TemporaryDirectory() as tmp:
            report=full.run(fixture(Path(tmp)))
            rows=full.evaluate_ap50_75(report)
            self.assertTrue(all(abs(r["AP50_75"]-50.)<1e-6 for r in rows))
            self.assertEqual(rows,full.load_ap50_75(report))
            self.assertEqual(rows,full.evaluate_ap50_75(report))


if __name__=="__main__": unittest.main()
