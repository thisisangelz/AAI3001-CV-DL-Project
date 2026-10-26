"""Targeted regressions, synthetic sequences and read-only output checks only."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import post_audit_panaf500 as p


@pytest.mark.parametrize('crop,overlay,area',[
    ([0,0,10,10],[20,20,30,30],0),  # miss
    ([0,0,10,10],[10,0,20,10],0),  # edge touch is not positive area
    ([0,0,10,10],[10,10,20,20],0), # corner touch
    ([0,0,10,10],[5,5,15,15],25),
    ([0,0,30,30],[5,5,15,15],100), # contains overlay
    ([5,5,15,15],[0,0,30,30],100), # inside overlay
])
def test_overlay_intersection(crop,overlay,area):
    assert p.intersection(crop,overlay)==area


def test_context_padding_can_enter_overlay():
    raw=[10,10,20,20]; overlay=[21,10,30,30]
    assert p.intersection(p.crop_box(raw,100,100,0),overlay)==0
    assert p.intersection(p.crop_box(raw,100,100,.1),overlay)==0 # 1px reaches boundary only
    assert p.intersection(p.crop_box(raw,100,100,.25),overlay)>0
    assert raw==[10,10,20,20]


def test_padding_is_fraction_per_side_not_total_size():
    assert p.crop_box([10,10,30,30],100,100,.1)==[8,8,32,32]
    assert p.crop_box([10,10,30,30],100,100,.25)==[5,5,35,35]


@pytest.mark.parametrize('raw,expected',[
    ([10,10,20,20],[10,10,20,20]),([-5,10,20,20],[0,10,20,20]),
    ([10,10,105,20],[10,10,100,20]),([10,-5,20,20],[10,0,20,20]),
    ([10,10,20,105],[10,10,20,100]),([-5,-5,105,105],[0,0,100,100]),
])
def test_bbox_clipping_all_edges(raw,expected):
    saved=list(raw)
    assert p.clip_box(raw,100,100)==expected
    assert raw==saved


@pytest.mark.parametrize('box',[[10,10,10,20],[20,10,10,20],[101,0,110,10]])
def test_invalid_or_fully_invisible_crop_fails(box):
    with pytest.raises(ValueError): p.crop_box(box,100,100,0)


@pytest.mark.parametrize('overshoot,outside,bucket',[
    (1,.01,'MILD'),(2,.049,'MILD'),(2.1,.049,'MODERATE'),
    (10,.05,'SEVERE'),(1,.05,'SEVERE'),(10,.0776,'SEVERE'),
])
def test_oob_policy_boundaries_and_precedence(overshoot,outside,bucket):
    assert p.oob_bucket(overshoot,outside)==bucket


def synthetic(n=64,seed=42):
    rng=np.random.default_rng(seed)
    hashes=[int(i) for i in rng.integers(0,2**63-1,size=n,dtype=np.int64)]
    frames=rng.integers(0,256,size=(n,12,16,3),dtype=np.uint8)
    return hashes,frames


def test_full_sequence_identical_alignment():
    hashes,frames=synthetic()
    offsets,matches,best=p.sequence_align(hashes,hashes,frames,frames.copy())
    assert best['offset_b_minus_a']==0
    assert best['mean_rgb96_mae']==0
    assert best['longest_near_match_run_frames']==64


def test_full_sequence_shift_nonmultiple_of_coarse_stride():
    hashes,frames=synthetic()
    extra_h,extra_f=synthetic(7,seed=91)
    offsets,matches,best=p.sequence_align(hashes,extra_h+hashes,frames,np.concatenate([extra_f,frames]))
    assert best['offset_b_minus_a']==7
    assert best['longest_near_match_run_frames']==64
    assert best['mean_rgb96_mae']==0


def test_full_sequence_partial_overlap():
    hashes,frames=synthetic()
    offsets,matches,best=p.sequence_align(hashes,hashes[20:50],frames,frames[20:50])
    assert best['offset_b_minus_a']==-20
    assert best['aligned_frames']==30
    assert best['longest_near_match_run_frames']==30


def test_full_sequence_unrelated_is_not_near_matching_run():
    ha,fa=synthetic(seed=42); hb,fb=synthetic(seed=99)
    offsets,matches,best=p.sequence_align(ha,hb,fa,fb)
    assert max(r['longest_near_match_run_frames'] for r in offsets)==0
    assert best['mean_rgb96_mae']>3


def test_single_boundary_match_is_not_long_overlap():
    ha,fa=synthetic(); hb,fb=synthetic(seed=99)
    hb[-1]=ha[0]; fb[-1]=fa[0]
    offsets,matches,best=p.sequence_align(ha,hb,fa,fb,seed_offset=63)
    boundary=next(r for r in offsets if r['offset_b_minus_a']==63)
    assert boundary['aligned_frames']==boundary['longest_near_match_run_frames']==1
    assert best['aligned_frames']>=24
    assert best['longest_near_match_run_frames']<24


def test_exact_rgb_hash_includes_original_shape():
    _,frames=synthetic()
    rgb=frames[0]
    assert p.rgb_hash(rgb)==p.rgb_hash(rgb.copy())
    assert p.rgb_hash(rgb)!=p.rgb_hash(rgb.reshape(16,12,3))
    assert (p.phash(rgb)^p.phash(rgb.copy())).bit_count()==0


@pytest.mark.parametrize('val,test,expected',[
    (0,0,'NO_POSITIVE_VALIDATION_SUPPORT'),(319,0,'NO_POSITIVE_TEST_SUPPORT'),
    (1,1,'VERY_LIMITED'),(1000,1000,'ADEQUATE')])
def test_class_feasibility_zero_positive_guards(val,test,expected):
    assert p.feasibility(10000,val,test,100,10,.05,100)==expected


def test_single_video_validation_support_is_very_limited():
    assert p.feasibility(10000,1000,1000,100,1,.05,100)=='VERY_LIMITED'
    assert p.feasibility(10000,1000,1000,100,2,.05,100)=='LIMITED'


@pytest.mark.parametrize('target',[
    p.RAW/'videos/never_overwrite.mp4',p.RAW/'annotations/train/never_overwrite.json',
    p.DERIV/'annotations/test/never_overwrite.json',p.CANONICAL,p.MIXED,
    p.OLD/'PANAF500_AUDIT_REPORT.md',p.OLD/'SOURCE_INTEGRITY.json',
    p.OUT/'../panaf500_individual/never_overwrite.csv',p.ROOT/'never_overwrite.csv'])
def test_output_writers_cannot_overwrite_protected_or_escape(target):
    for writer,args in ((p.safe_output,(target,)),(p.write_text,(target,'synthetic')),
                        (p.write_json,(target,{'synthetic':1})),(p.write_csv,(target,[{'synthetic':1}]))):
        with pytest.raises(ValueError,match='Output must stay'):
            writer(*args)


def test_empty_findings_have_headers(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'OUT',tmp_path)
    p.write_csv('empty.csv',[],['kind','status'])
    assert (tmp_path/'empty.csv').read_text(encoding='utf-8-sig').strip()=='kind,status'
    with pytest.raises(ValueError,match='explicit headers'): p.write_csv('missing.csv',[])


def test_current_manual_overlay_coverage_and_uncertainty_are_explicit():
    path=p.OUT/'overlay_exposure_by_video.csv'
    if not path.exists(): pytest.skip('Targeted local outputs not yet generated')
    rows=p.read_csv(path)
    assert len(rows)==len({r['video'] for r in rows})==359
    assert sum(int(r['chimp_instances']) for r in rows)==140629
    assert set(r['bushnell_detected'] for r in rows)=={'True','False','UNCERTAIN'}
    ss=next(r for r in p.read_csv(p.OUT/'overlay_exposure_by_split.csv') if r['split']=='ALL')
    assert int(ss['any_identified_overlay_videos'])+int(ss['no_obvious_overlay_videos'])+int(ss['uncertain_without_identified_type_videos'])==359
    assert int(ss['bushnell_videos'])==138
    assert int(ss['date_time_videos'])==134


def test_crop_summary_denominators_union_and_context_monotonicity():
    path=p.OUT/'overlay_crop_exposure_summary.csv'
    if not path.exists(): pytest.skip('No local crop screen')
    rows=[r for r in p.read_csv(path) if r['split']=='ALL' and r['native_action']=='ALL']
    assert len(rows)==3
    assert all(int(r['chimp_instances_screened'])==140629 for r in rows)
    bypolicy={r['crop_policy']:int(r['instances_intersecting_identified_band']) for r in rows}
    assert bypolicy['exact_bbox']<=bypolicy['context_10pct_each_side']<=bypolicy['context_25pct_each_side']
    for r in rows:
        assert int(r['instances_intersecting_identified_band'])<=int(r['instances_with_identified_regions'])<=140629
        assert float(r['identified_band_intersection_fraction_all_screened'])==pytest.approx(int(r['instances_intersecting_identified_band'])/140629)


def test_oob_raw_review_preserves_all_rows_blank_human_decisions():
    path=p.OUT/'BBOX_OOB_REVIEW.csv'
    if not path.exists(): pytest.skip('No local bbox review')
    rows=p.read_csv(path)
    assert len(rows)==226
    assert sum(r['species']=='chimpanzee' for r in rows)==225
    assert sum(r['severity_bucket']=='SEVERE' for r in rows)==44
    assert all(not r['reviewer_decision'] and not r['reviewer_notes'] for r in rows)
    examples=p.read_csv(p.OUT/'bbox_visual_review_index.csv')
    assert len(examples)==25
    assert {r['video'] for r in examples}=={r['video'] for r in rows}
    assert {r['severity_bucket'] for r in examples}=={'MILD','MODERATE','SEVERE'}


def test_current_native_class_limitations_not_remapped():
    path=p.OUT/'class_feasibility.csv'
    if not path.exists(): pytest.skip('No local class follow-up')
    rows=p.read_csv(path)
    assert len(rows)==9
    assert sum(int(r['consecutive_action_runs']) for r in rows)==1207
    sitting=next(r for r in rows if r['native_action']=='sitting_on_back')
    assert sitting['test_positives']=='0'
    assert sitting['evaluation_feasibility']=='NO_POSITIVE_TEST_SUPPORT'


def test_source_clock_is_not_verified_camera_or_capture_time():
    path=p.OUT/'pair_visual_review.json'
    if not path.exists(): pytest.skip('No manual clock review')
    notes=json.loads(path.read_text(encoding='utf-8'))
    for pair in ('PAIR028','PAIR032'):
        assert notes[pair]['status']=='CANDIDATE'
        assert notes[pair]['verified_camera_identity'] is False
        assert notes[pair]['verified_capture_time'] is False
        assert notes[pair]['verified_recording_event'] is False
