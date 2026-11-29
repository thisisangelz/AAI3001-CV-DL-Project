"""Candidate isolation, preserved approvals, and original-pixel mask versions."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from tools import mobilenet_cutout_preparation as p


class CutoutTests(unittest.TestCase):
    def row(self,sample,boxes):
        return dict(sample_id=sample,width=512,height=512,gt_boxes=boxes)

    def test_filter_before_limits_and_allow_isolated_multi_target_frames(self):
        rows=pd.DataFrame([
            self.row('small1',[[50,50,70,70]]),
            self.row('small2',[[90,90,110,110]]),
            self.row('good',[[100,100,240,270]]),
            self.row('multi',[[20,20,150,180],[300,300,450,490]]),
            self.row('overlap',[[100,100,270,300],[180,180,360,400]]),
            self.row('edge',[[0,0,400,400]])])
        pool=p.candidate_pool(rows,[])
        ids=[v['row']['sample_id'] for v in pool]
        self.assertIn('good',ids);self.assertEqual(ids.count('multi'),2)
        for name in ('small1','small2','overlap','edge'):self.assertNotIn(name,ids)
        self.assertFalse(any(v['row']['sample_id']=='good' for v in p.candidate_pool(rows,[dict(sample_id='good')])))

    def test_review_merge_and_refinement_preserve_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);rgb=np.arange(30*40*3,dtype=np.uint8).reshape(30,40,3)
            alpha=np.full((30,40),255,np.uint8)
            records=[]
            for i in (3,16):
                name=f'cutout_{i:03}.png'; Image.fromarray(np.dstack([rgb,alpha]),'RGBA').save(folder/name)
                records.append(dict(file=name,sample_id=str(i),approved=False,sha256=p.aug.bench.rf.file_hash(folder/name)))
            p.aug.atomic_json(records,folder/'review.json')
            p.record_review(folder,approved=['cutout_003.png'])
            records=p.record_review(folder,approved=['cutout_016.png'])
            self.assertTrue(all(r['approved'] for r in records))
            parent=(folder/'cutout_003.png').read_bytes(); alpha[:,10:15]=0
            name=p.save_refined(folder,'cutout_003.png',rgb,alpha,np.array([0,0,40,30],dtype=np.int64))
            self.assertEqual(parent,(folder/'cutout_003.png').read_bytes())
            out=np.asarray(Image.open(folder/name));self.assertTrue(np.array_equal(out[:,:,:3],rgb))
            self.assertTrue(np.array_equal(out[:,:,3],alpha))
            records=p.aug.read(folder/'review.json');self.assertFalse(records[-1]['approved'])
            self.assertTrue(records[0]['approved'] and records[1]['approved'])
            self.assertTrue(all(isinstance(v,int) for v in records[-1]['crop_xyxy']))


if __name__=='__main__':unittest.main()
