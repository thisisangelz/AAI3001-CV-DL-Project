"""Three synchronized panels, sparse GT and unavailable prediction handling."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks'))
from video_pipeline.merged_video_review import MergedVideoReview,add_navigation


class MergedReviewTests(unittest.TestCase):
    def test_synchronization_splits_sparse_gt_and_optional_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir()
            video=data/'tiny.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            if not writer.isOpened():self.skipTest('MJPG unavailable')
            for _ in range(5):writer.write(np.full((48,64,3),80,np.uint8))
            writer.release()
            merge=root/'merge';build=merge/'builds/toy';build.mkdir(parents=True)
            (merge/'CURRENT.json').write_text(json.dumps({'relative_build_path':'builds/toy'}))
            conn=sqlite3.connect(build/'manifest.sqlite')
            conn.executescript('''create table videos(video_uid,native_video_id,source_id,relative_path,split,source_group,width,height,frame_count);
            create table frames(frame_uid,video_uid,frame_index,annotation_scope,explicit_empty,coverage_quarantined);
            create table instances(frame_uid,bbox_xyxy_json,deleted,bbox_valid,instance_uid);''')
            for split in ['train','validation','test']:
                uid='toy/'+split
                conn.execute('insert into videos values(?,?,?,?,?,?,?,?,?)',(uid,split,'toy','tiny.avi',split,'group/'+split,64,48,5))
                conn.execute('insert into frames values(?,?,?,?,?,?)',(uid+'/0',uid,0,'full_scene_candidate',0,0))
                conn.execute('insert into frames values(?,?,?,?,?,?)',(uid+'/4',uid,4,'full_scene_candidate',1,0))
                conn.execute('insert into frames values(?,?,?,?,?,?)',(uid+'/2',uid,2,'full_scene_candidate',0,0))
                conn.execute('insert into instances values(?,?,?,?,?)',(uid+'/0','[2,2,20,30]',0,1,'object'))
                conn.execute('insert into instances values(?,?,?,?,?)',(uid+'/2','[2,2,20,30]',0,1,'object2'))
                if split=='test':
                    conn.execute("update frames set annotation_scope='focal_only' where video_uid=?",(uid,))
            conn.commit();conn.close()
            cache=root/'pred.json'
            cache.write_text(json.dumps({'records':[dict(video_id='toy/validation',centre_frame=f,width=64,height=48,
                pred_boxes=boxes,scores=[.9]*len(boxes)) for f,boxes in
                [(0,[[2,2,20,30]]),(1,[[30,30,45,45]]),(2,[]),(4,[[30,30,45,45]])]]+
                [dict(video_id='toy/test',centre_frame=2,width=64,height=48,pred_boxes=[],scores=[])]}))
            review=MergedVideoReview(root,merged_root='merge',prediction_files={'Detector':cache})
            try:
                self.assertEqual(review.split.value,'val')
                self.assertEqual(len(review.players),3)
                self.assertEqual(len(review.players[1].sources['Detector'].frames),4)
                review.players[0].seek(1)
                self.assertTrue(all(p.frame==1 for p in review.players))
                self.assertTrue(all(p._image is review.players[0]._image for p in review.players))
                tasks=[Mock() for p in review.players]
                for p,t in zip(review.players,tasks):p._play_task=t
                review.pause_button.click()
                self.assertTrue(all(p._play_task is None for p in review.players))
                self.assertTrue(all(t.cancel.called for t in tasks))
                tasks=[Mock() for p in review.players]
                for p,t in zip(review.players,tasks):p._play_task=t
                review.scores[1].value=.6
                self.assertTrue(all(p._play_task is None for p in review.players))
                review.scores[1].value=.5
                self.assertIsNone(review.dataset.ground_truth.at('toy/validation',1)[0])
                self.assertEqual(review.dataset.ground_truth.at('toy/validation',4)[0],())
                nav=add_navigation(review)
                review.players[0].seek(0)
                self.assertEqual(nav.jump('labelled'),2)
                self.assertIsNone(nav.jump('labelled'))
                nav.boxes_only.value=False
                self.assertEqual(nav.jump('labelled'),4)
                review.players[0].seek(0)
                self.assertEqual(nav.jump('FN'),2)
                self.assertTrue(all(p.frame==2 for p in review.players))
                self.assertEqual(nav.jump('FP'),4)
                review.players[0].seek(0)
                self.assertEqual(nav.jump('FP'),4)  # Predictions without GT at f1 are excluded.
                self.assertIsNone(nav.jump('FN'))
                review.players[0].seek(0);review.scores[1].value=.95
                self.assertIsNone(nav.jump('FP'))  # Uses the selected panel's current confidence.
                review.scores[1].value=.5
                self.assertNotIn('test',review.split.options)
                old=review.players[0]
                review.split.value='train'
                self.assertTrue(old._closed)
                self.assertEqual(review.players[1].sources['Detector'].frames,{})
                self.assertIsNone(nav.jump('FP'))
                self.assertIn('no saved predictions',nav.message.value)
                review.test.value=True;review.split.value='test'
                self.assertIn('TEST',review.info.value)
                self.assertEqual(len(review.players),3)
                self.assertIsNone(nav.jump('FN'))
                self.assertIn('focal-only',nav.message.value)
                review.dropdowns[2].value='ground_truth'
                self.assertTrue(review.scores[2].disabled)
                review.search.value='does-not-exist'
                self.assertFalse(review.players)
            finally:review.close()


if __name__=='__main__':unittest.main()
