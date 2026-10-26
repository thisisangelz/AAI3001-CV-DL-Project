"""Small synthetic checks for consequential audit assumptions."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from annotation_audit import check_mapping, load_annotations
from duplicate_audit import find_duplicates
from video_audit import perceptual_hashes, pixel_hash, sample_indices


class AuditTests(unittest.TestCase):
    def test_interior_sampling(self):
        indices=sample_indices(1000,10)
        self.assertEqual(len(indices),10)
        self.assertEqual(len(set(indices)),10)
        self.assertTrue(all(0<i<999 for i in indices))
        self.assertEqual(sample_indices(1),[0])

    def test_pixel_hash_includes_dimensions_and_values(self):
        a=np.arange(72,dtype=np.uint8).reshape(4,6,3)
        b=a.reshape(6,4,3)
        self.assertNotEqual(pixel_hash(a),pixel_hash(b))
        self.assertEqual(pixel_hash(a),pixel_hash(a.copy()))

    def test_exact_and_perceptual_pairs_keep_cross_split_information(self):
        rgb=np.random.default_rng(4).integers(0,255,(48,64,3),dtype=np.uint8)
        ph,dh=perceptual_hashes(rgb)
        base={"frame_index":1,"recording_session":"session","phash64":ph,"dhash64":dh,"pixel_sha256":pixel_hash(rgb),"pixel_standard_deviation":float(rgb.std())}
        frames=[{**base,"image_filename":"a.png","video_id":"a","split":"train"},{**base,"image_filename":"b.png","video_id":"b","split":"test"}]
        exact,near=find_duplicates(frames)
        self.assertEqual(len(exact),1)
        self.assertEqual(len(near),1)
        self.assertTrue(exact[0]['cross_split'])
        self.assertEqual(near[0]['phash_distance'],0)
        self.assertEqual(find_duplicates(frames,eligible_video_pairs=set()),([],[]))

    def test_raw_id_zero_is_tested_rather_than_discarded(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            path=Path(tmp)/'train.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                csv.writer(f).writerow(['clip.mp4',0,0,0,1,1,1,7])
            samples=[{"video_id":"clip","frame":0,"bbox_id":"7","bbox_id_ori":"uuid","raw_behavior_ids":[0],"normalized_bbox":[0,0,1,1]}]
            inputs={"csv_paths":{"train":path},"manifest_paths":[]}
            with patch('annotation_audit.write_csv'):
                result=check_mapping(inputs,samples,{1:'moving'})
            self.assertEqual(result['offset'],1)
            self.assertEqual(result['agreement_rate'],1)
            unchanged=next(r for r in result['checks'] if r.get('offset')==0)
            self.assertEqual(unchanged['exact_label_set_matches'],0)
            self.assertEqual(samples[0]['raw_behavior_ids'],[0])

    def test_malformed_dimension_is_not_called_a_coordinate_mismatch(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            path=Path(tmp)/'clip.json'
            path.write_text(json.dumps({'images':[{'id':0,'width':[720],'height':576,'file_name':'clip/images/000000.jpg','box_cnt':0}],'annotations':[],'categories':[]}),encoding='utf-8')
            with patch('annotation_audit.write_csv'):
                samples,issues=load_annotations({'labels':{'clip':path},'splits':{'clip':'train'}},[{'video_id':'clip','width':720,'height':576,'frame_count':1000}])
            self.assertEqual(samples,[])
            self.assertEqual([i['issue'] for i in issues],['invalid_image_dimensions_schema'])


if __name__=='__main__':
    unittest.main()
