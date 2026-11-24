"""CPU diagnostics and sparse-video coverage; no real model files are loaded."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks'))
from video_pipeline import detector_difficult_cases as d


class DifficultCaseTests(unittest.TestCase):
    def test_clear_case_frames_exclude_overlap_and_other_small_case_confounds(self):
        def row(boxes):
            return dict(gt_boxes=boxes,width=100,height=100)
        isolated=row([[20,20,25,25]])
        # A 20% intersection passes the old 30% overlap proxy but is excluded here.
        slight_overlap=row([[20,20,25,25],[24,20,29,25]])
        edge=row([[0,20,5,25]])
        crowded=row([[10,10,15,15],[30,30,35,35],[50,50,55,55]])
        large=row([[20,20,60,60]])
        rows=[isolated,slight_overlap,edge,crowded,large,row([])]
        self.assertEqual(d.case_frame_mask(rows,'small').tolist(),[True,False,False,False,False,False])
        self.assertEqual(d.case_frame_mask(rows,'crowded').tolist(),[False,False,False,True,False,False])
        self.assertTrue(d.case_frame_mask(rows,'overlap').all())

    def test_hard_subset_matches_all_animals_before_slicing(self):
        row=dict(gt_boxes=[[0,0,80,80],[0,0,5,5]],width=100,height=100)
        record=dict(pred_boxes=[[0,0,80,80]],scores=[.9])
        result=d.frame_counts(row,record,.5)
        self.assertEqual((result['TP'],result['FP'],result['FN']),(1,0,1))
        self.assertEqual((result['small_GT'],result['small_TP']),(1,0))
        self.assertEqual(result['overlap_GT'],2)

    def test_two_cases_per_type_are_unique_and_recording_diverse(self):
        videos=[];errors=[]
        for i in range(20):
            source='chimpact' if i%2==0 else 'panaf500_chimp'
            row=dict(video_id=f'{source}/{i:02d}',native_video_id=f'{i:02d}',source_id=source,
                component_uid=f'{source}/recording{i}',fps=25.,source_frames=100,
                GT=100.,TP=40.,FP=2.,FN=60.,empty=0.,empty_alarm_rate=np.nan,
                photo_luma_median=150.,photo_chroma_median=20.,mobile_recall=.4)
            for tag in ['small','crowded','overlap','edge']:
                row[tag+'_GT']=60.;row[tag+'_TP']=20.
            videos.append(row)
        for i,tag in [(20,'low_light'),(21,'low_light'),(22,'empty'),(23,'empty')]:
            row=dict(videos[1],video_id=f'panaf500_chimp/{i}',native_video_id=str(i),
                     component_uid=f'panaf500_chimp/recording{i}')
            for kind in ['small','crowded','overlap','edge']:row[kind+'_GT']=row[kind+'_TP']=0.
            if tag=='low_light':row.update(photo_luma_median=20.,photo_chroma_median=0.)
            else:row.update(GT=0.,TP=0.,FN=0.,empty=100.,empty_alarm_rate=.8,mobile_recall=np.nan)
            videos.append(row)
        for row in videos:
            errors.append(dict(row,centre_frame=0,empty=int(row['empty'] > 0)))
        first=d.select_cases(pd.DataFrame(videos),pd.DataFrame(errors))
        second=d.select_cases(pd.DataFrame(videos),pd.DataFrame(errors))
        pd.testing.assert_frame_equal(first,second)
        self.assertEqual(first.video_id.nunique(),12)
        self.assertTrue(first.groupby('difficulty').size().eq(2).all())
        self.assertTrue(first.groupby('difficulty').component_uid.nunique().eq(2).all())

    def test_empty_case_does_not_invent_object_recall(self):
        row=dict(gt_boxes=[],width=100,height=100)
        pred=dict(pred_boxes=[[0,0,10,10]],scores=[.9])
        result=d.score_video([row],[pred],.5,'empty',dict(AP50_95=np.nan))
        self.assertTrue(np.isnan(result['recall_pct']))
        self.assertTrue(np.isnan(result['hard_recall_pct']))
        self.assertEqual(result['empty_alarm_pct'],100.)
        self.assertEqual(result['FP_per_frame'],1.)

    def test_viewer_keeps_sparse_coverage_and_score_floors_honest(self):
        import cv2
        with tempfile.TemporaryDirectory(prefix='cvdl-hard-cases-') as temp:
            root=Path(temp);video=root/'tiny.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
            if not writer.isOpened():self.skipTest('MJPG writer unavailable')
            for i in range(5):writer.write(np.full((48,64,3),30+i*20,np.uint8))
            writer.release()
            frames=pd.DataFrame([dict(video_id='v',video_path=str(video),centre_frame=f,
                width=64,height=48,split='val',gt_boxes=[[2,2,15,20],[30,2,45,20]],
                gt_chimp_ids=['ambiguous','ambiguous']) for f in [0,4]])
            preds=[dict(video_id='v',centre_frame=f,width=64,height=48,
                pred_boxes=[[2,2,15,20]] if f==0 else [],scores=[.85] if f==0 else []) for f in [0,4]]
            (root/'p.json').write_text(json.dumps(dict(metadata={},records=preds)))
            report=dict(directory=root,frames=frames,cases=pd.DataFrame([dict(case_id='SM01',video_id='v',
                source_frames=5,fps=10.)]),provenance=dict(prediction_files={'fasterrcnn_mobile':{'SM01':'p.json'}},
                config=dict(confidence={'fasterrcnn_mobile':.9})))
            dataset,sources,names=d.viewer_inputs(report,'SM01',full_context=True,selected_thresholds=True)
            self.assertEqual(dataset.selection['v'],frozenset(range(5)))
            self.assertEqual(set(dataset.ground_truth.frames),{('v',0),('v',4)})
            self.assertTrue(all(b.identity is None for b in dataset.ground_truth.frames['v',0]))
            source=sources[names['fasterrcnn_mobile']]
            self.assertEqual(set(source.frames),{('v',0),('v',4)})
            self.assertEqual(source.frames['v',0],())
            self.assertNotIn(('v',2),source.frames)
            _,raw,names=d.viewer_inputs(report,'SM01',full_context=False,selected_thresholds=False)
            self.assertEqual(len(raw[names['fasterrcnn_mobile']].frames['v',0]),1)


if __name__=='__main__':unittest.main()
