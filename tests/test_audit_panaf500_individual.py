"""Independent PanAf500 audit regressions; no other dataset/project imports."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import audit_panaf500_individual as audit


@pytest.mark.parametrize('chimp,gorilla,unknown,category',[
    (1,0,0,'chimp_only'),(0,2,0,'gorilla_only'),(1,2,0,'mixed_species'),
    (0,0,1,'unknown_only'),(1,0,1,'mixed_with_unknown'),(0,0,0,'no_instances')])
def test_species_composition(chimp,gorilla,unknown,category):
    assert audit.species_category(chimp,gorilla,unknown)==category


@pytest.mark.parametrize('value',['unknown','human','',None,0,1])
def test_unknown_species_fails_clearly(value):
    with pytest.raises(ValueError,match='Unknown/missing native species'):
        audit.require_species(value)


def test_chimp_gorilla_filter_and_mixed_frame():
    raw=[{'species':'chimpanzee','ape_id':0,'behaviour':'walking'},
         {'species':'gorilla','ape_id':1,'behaviour':'standing'}]
    assert audit.species_category(1,1,0)=='mixed_species'
    assert audit.chimp_detections(raw)==[raw[0]]
    assert not audit.chimp_detections(raw[1:])
    assert raw[0]['ape_id']==0  # a legitimate local identity, never falsy background


@pytest.fixture
def native_row():
    return {'video':'opaqueID01','split':'train','frame_id':1,'frame_index':0,
            'species':'chimpanzee','action':'walking','track_id':0,'bbox':[0.,1.,20.,30.],
            'annotation_source':'data/PanAf500/annotations/train/opaqueID01.json',
            'source_video_path':'data/PanAf500/videos/opaqueID01.mp4'}


def test_identical_lineage_preserves_native_zero_frame_track(native_row):
    assert all(audit.compare_lineage(native_row,copy.deepcopy(native_row)).values())


@pytest.mark.parametrize('field,bad',[
    ('video','wrong'),('split','test'),('frame_id',0),('frame_index',1),
    ('species','gorilla'),('action','running'),('track_id',1),
    ('bbox',[0.,1.,21.,30.]),('annotation_source','wrong'),('source_video_path','wrong')])
def test_each_lineage_component_detects_drift(native_row,field,bad):
    changed=copy.deepcopy(native_row)
    changed[field]=bad
    result=audit.compare_lineage(native_row,changed)
    assert result[field] is False
    assert sum(not v for v in result.values())==1


@pytest.mark.parametrize('box,flag',[
    ([10,10,20,20],None),([-1,10,20,20],'partially_outside'),
    ([101,10,120,20],'fully_outside'),([0,0,0,10],'zero_area'),
    ([20,0,10,10],'negative_or_inverted_extent'),([0,0,100,100],'huge_box'),
    ([0,0,1,1],'tiny_box'),([0,0,float('nan'),1],'nonfinite_coordinates'),
    ([0,0,float('inf'),1],'nonfinite_coordinates'),(None,'missing_or_malformed_coordinates'),
    ([0,1,2],'missing_or_malformed_coordinates'),([True,0,2,3],'nonnumeric_coordinates')])
def test_bbox_flags(box,flag):
    result=audit.bbox_geometry(box,100,100)
    if flag is None:
        assert result['flags']==[]
    else:
        assert flag in result['flags']


def test_bbox_oob_magnitude_and_visible_fraction():
    result=audit.bbox_geometry([-1,0,9,10],100,100)
    assert result['visible_fraction']==pytest.approx(.9)
    assert result['outside_fraction']==pytest.approx(.1)
    assert result['maximum_overshoot']==1
    assert result['magnitude']=='mild_<=2px'
    assert not audit.bbox_geometry([0,0,100,100],100,100)['out_of_bounds']


def test_verified_group_cross_split():
    assert audit.observed_group_overlap([{'camera':'A','split':'train'},{'camera':'A','split':'test'}],'camera')=={'A':['test','train']}


def test_verified_group_restricted_to_one_split():
    assert audit.observed_group_overlap([{'camera':'A','split':'train'},{'camera':'A','split':'train'}],'camera')=={}


def test_missing_group_is_unassessable_not_shared_group():
    assert audit.observed_group_overlap([{'camera':'','split':'train'},{'camera':None,'split':'test'},{'camera':'unknown','split':'validation'}],'camera') is None


def test_exact_sha256_identical_bytes(tmp_path):
    a,b=tmp_path/'a.bin',tmp_path/'b.bin'
    a.write_bytes(b'PanAf500 synthetic fixture')
    b.write_bytes(a.read_bytes())
    assert audit.digest(a)==audit.digest(b)
    b.write_bytes(b'different fixture')
    assert audit.digest(a)!=audit.digest(b)


def test_decoded_rgb_hash_preserves_shape_and_pixels():
    rgb=np.arange(60,dtype=np.uint8).reshape(4,5,3)
    assert audit.rgb_digest(rgb)==audit.rgb_digest(rgb.copy())
    assert audit.rgb_digest(rgb)!=audit.rgb_digest(rgb.reshape(5,4,3))
    changed=rgb.copy(); changed[0,0,0]^=1
    assert audit.rgb_digest(rgb)!=audit.rgb_digest(changed)


def test_phash_identical_images_distance_zero():
    image=np.random.default_rng(audit.SEED).integers(0,256,(80,100,3),dtype=np.uint8)
    assert (audit.phash(image)^audit.phash(image.copy())).bit_count()==0


@pytest.mark.parametrize('target',[
    audit.RAW/'videos/never_overwrite.mp4',audit.RAW/'annotations/train/never_overwrite.json',
    audit.DERIV/'annotations/test/never_overwrite.json',audit.CANONICAL,audit.MIXED,
    audit.OUT/'../never_overwrite.csv'])
def test_output_guard_rejects_protected_and_escaped_targets(target):
    with pytest.raises(ValueError,match='Output must remain'):
        audit.output_path(target)
    with pytest.raises(ValueError,match='Output must remain'):
        audit.write_csv(target,[{'synthetic':1}])
    with pytest.raises(ValueError,match='Output must remain'):
        audit.write_text(target,'synthetic')
    with pytest.raises(ValueError,match='Output must remain'):
        audit.write_json(target,{'synthetic':1})


def test_output_guard_accepts_only_new_audit_root():
    assert audit.output_path(audit.OUT/'nested/new.csv')== (audit.OUT/'nested/new.csv').resolve()


def test_source_scope_rejects_unrelated_project_file():
    with pytest.raises(ValueError,match='Refusing to read outside'):
        audit.source_path(audit.ROOT/'README.md')


def test_empty_tables_have_explicit_headers(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'OUT',tmp_path)
    audit.write_csv('empty.csv',[],['kind','status'])
    assert (tmp_path/'empty.csv').read_text(encoding='utf-8-sig').strip()=='kind,status'
    with pytest.raises(ValueError,match='Explicit headers'):
        audit.write_csv('ambiguous.csv',[])


def test_critical_gate_blocks_without_pass(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'OUT',tmp_path)
    with pytest.raises(ValueError,match='Critical lineage gate'):
        audit.require_gate()
    (tmp_path/'lineage_gate_summary.json').write_text('{"status":"FAIL"}',encoding='utf-8')
    with pytest.raises(ValueError,match='Critical lineage gate'):
        audit.require_gate()


def test_current_audit_lineage_and_species_counts():
    path=audit.OUT/'lineage_gate_summary.json'
    if not path.exists(): pytest.skip('No completed local lineage audit')
    g=json.loads(path.read_text(encoding='utf-8'))
    assert g['status']=='PASS'
    assert g['source_videos']==500
    assert g['canonical_rows']==g['exact_lineage_matches']==g['expected_chimp_instances']==140629
    assert g['source_species_counts']=={'chimpanzee':140629,'gorilla':60801}
    assert not any(g['component_failures'].values())
    assert g['filtered_json_issues']==g['species_manifest_mismatches']==0
    rows=audit.read_csv(audit.OUT/'species_filter_verification.csv')
    assert sum(r['included_in_chimp_derivative']=='True' for r in rows)==359
    assert all(r['included_in_chimp_derivative']=='False' for r in rows if r['raw_species_category']=='gorilla_only')


def test_native_nine_classes_chimp_test_absence_is_not_global_absence():
    path=audit.OUT/'class_distribution_by_split.csv'
    if not path.exists(): pytest.skip('No local distribution audit')
    rows=audit.read_csv(path)
    assert len({r['native_action'] for r in rows})==9
    assert next(r for r in rows if r['split']=='test' and r['native_action']=='sitting_on_back')['chimp_instances']=='0'
    assert next(r for r in rows if r['split']=='train' and r['native_action']=='sitting_on_back')['chimp_instances']=='1729'


def test_current_visual_references_and_blank_human_decisions():
    path=audit.OUT/'visual_inspection.json'
    if not path.exists(): pytest.skip('No recorded local visual inspection')
    notes=json.loads(path.read_text(encoding='utf-8'))
    samples={(r['video'],int(r['frame_index'])):r for r in audit.read_csv(audit.OUT/'sampled_frame_context.csv')}
    for example in notes['confirmed_overlay_examples']:
        r=samples[(example['video'],example['frame_index'])]
        assert r['split']==example['split']
        assert r['image']==example['image']
        assert (audit.OUT/r['image']).is_file()
    pairs=audit.read_csv(audit.OUT/'visual_review_pair_index.csv')
    assert len(pairs)==32
    assert {r['pair_id'] for r in notes['priority_pairs']}<={r['pair_id'] for r in pairs}
    assert all(not r['human_decision'] and not r['human_notes'] for r in pairs)


def test_lossless_source_png_matches_pre_export_rgb_hash():
    path=audit.OUT/'sampled_frame_hashes.csv'
    if not path.exists(): pytest.skip('No sampled source frames')
    rows=audit.read_csv(path)
    for row in rows[::500]:
        with Image.open(audit.OUT/row['image']) as im:
            rgb=np.asarray(im.convert('RGB'))
        assert audit.rgb_digest(rgb)==row['rgb_sha256']


def test_seven_block_radius_index_cannot_drop_six_bit_neighbour():
    rng=np.random.default_rng(audit.SEED)
    for _ in range(100):
        a=int.from_bytes(rng.bytes(8),'little')
        b=a
        for bit in rng.choice(64,6,replace=False): b^=1<<int(bit)
        assert (a^b).bit_count()==6
        assert any(((a>>(9*k)) & (1023 if k==6 else 511))==((b>>(9*k)) & (1023 if k==6 else 511)) for k in range(7))
