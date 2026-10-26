"""Post-audit pure logic and read-only exported-proposal regression checks."""
from collections import defaultdict

import pytest

from scripts import post_audit_chimpbehave as post


def synthetic_items():
    return {f'g{g}_c{c}.mp4':{'parent_sequence':f'G{g}', 'subject_token':f'S{g%4}', 'class_id':c, 'label':post.TAXONOMY[c]}
            for g in range(10) for c in range(7)}


def test_deterministic_multi_candidate_group_search_and_exact_coverage():
    items=synthetic_items()
    assignment, logs, config=post.propose_groups(items,restarts=3,steps=150)
    again,_,_=post.propose_groups(items,restarts=3,steps=150)
    assert assignment==again
    assert len(logs)==3
    assert config['seed']==42
    coverage=post.verify_grouped(items,assignment)
    assert set(assignment.values())==set(range(1,6))
    for row in coverage.values():
        assert len(row['test'])==1
        assert len(row['train'])==4
        assert set(row['test']) | set(row['train'])==set(range(1,6))
        assert not set(row['test']) & set(row['train'])
    for fold in range(1,6):
        train={r['parent_sequence'] for r in items.values() if assignment[r['parent_sequence']]!=fold}
        test={r['parent_sequence'] for r in items.values() if assignment[r['parent_sequence']]==fold}
        assert not train & test
    assert set(assignment)=={r['parent_sequence'] for r in items.values()}


@pytest.mark.parametrize('assignment',[{'G0':1}, {f'G{g}':1 for g in range(10)}, {f'G{g}':(g%5)+2 for g in range(10)}])
def test_invalid_grouped_assignments_stop(assignment):
    with pytest.raises(ValueError):
        post.verify_grouped(synthetic_items(),assignment)


def test_exact_duplicate_rows_are_not_label_conflicts():
    a={'new_filename_with_ext':'a.mp4','class':'sitting','class_id':'0'}
    rows=[a.copy(),a.copy()]
    duplicates,conflicts=post.native.duplicate_label_records(rows)
    assert len(duplicates)==1
    assert duplicates[0]['type']=='exact_duplicate_row'
    assert not conflicts
    rows.append({'new_filename_with_ext':'a.mp4','class':'walking','class_id':'2'})
    assert len(post.native.duplicate_label_records(rows)[1])==1


@pytest.mark.parametrize('overshoot,fraction,fully,expected',[
    (0,0,False,'IN_BOUNDS'),(2,.01,False,'MILD'),(2.00001,.01,False,'MODERATE'),
    (50,.099,False,'MODERATE'),(50.00001,.01,False,'SEVERE'),(3,.1,False,'SEVERE'),
    (2,.5,False,'SEVERE'),(20,1,True,'FULLY_OUTSIDE'),(20,1,False,'FULLY_OUTSIDE')])
def test_transparent_bbox_bucket_boundaries(overshoot,fraction,fully,expected):
    assert post.bbox_bucket(overshoot,fraction,fully)==expected


@pytest.mark.parametrize('bounds,result',[((0,19,19,38),('overlap',1,0)),((0,19,20,39),('adjacent',0,0)),((0,19,25,44),('separate',0,5))])
def test_native_inclusive_interval_relationships(bounds,result):
    assert post.native.interval_relation(*bounds)==result


def test_frame_zero_is_valid_and_cv_rotation_is_not_within_fold_evidence():
    row={'filename':'x.mp4','fps':25.,'absolute_start':100,'absolute_end':119,'frame_count':20,
         'parent_sequence':'G1','parent_original':'G1_100_119.mp4','label':'sitting','roles':{1:{'train'},2:{'test'}}}
    sample=post.sample_info('miniclips/x.mp4',0,{'x.mp4':row})
    assert sample['frame']==0 and sample['timestamp']==0
    opposite={**sample,'roles':{1:{'test'}}}
    assert post.case_record(sample,opposite,1,'PARENT_SEQUENCE_DEPENDENCE','fixture')['role_a']=='train'
    with pytest.raises(ValueError):
        post.case_record(sample,{**sample,'roles':{2:{'test'}}},1,'PARENT_SEQUENCE_DEPENDENCE','fixture')


@pytest.mark.parametrize('path',[
    post.SOURCE/'labels.csv',post.SOURCE/'original/x.mp4',post.SOURCE/'bboxes/x.json',
    post.SOURCE/'official_metadata/cross_validation_annotations/chimpbehave/CB_test_cv1.txt',
    post.AUDIT/'CHIMPBEHAVE_AUDIT_REPORT.md',post.OUT/'..'/'escape.csv'])
def test_native_media_folds_and_first_audit_cannot_be_output_destinations(path):
    with pytest.raises(ValueError):
        post.destination(path)


def test_new_folder_is_only_valid_output_root():
    assert post.destination(post.OUT/'new.csv').parent==post.OUT.resolve()


@pytest.mark.skipif(not (post.OUT/'parent_grouped_5fold_proposal.csv').exists(),reason='Proposal not generated yet')
def test_exported_actual_proposal_all_miniclips_once_and_training_four_times():
    rows=post.read_csv(post.OUT/'parent_grouped_5fold_proposal.csv')
    assert len(rows)==9187
    assert len({r['miniclip'] for r in rows})==9187
    groups=defaultdict(set)
    for row in rows:
        f=int(row['proposed_test_fold'])
        groups[row['parent_recording_prefix']].add(f)
        assert set(map(int,row['proposed_train_folds'].split(';')))==set(range(1,6))-{f}
        assert row['status']=='PROPOSAL ONLY'
    assert len(groups)==50
    assert all(len(v)==1 for v in groups.values())
    for fold in range(1,6):
        train={r['parent_recording_prefix'] for r in rows if int(r['proposed_test_fold'])!=fold}
        test={r['parent_recording_prefix'] for r in rows if int(r['proposed_test_fold'])==fold}
        assert not train & test


@pytest.mark.skipif(not (post.OUT/'BBOX_OOB_REVIEW.csv').exists(),reason='Review not generated yet')
def test_current_exported_buckets_match_documented_function():
    rows=post.read_csv(post.OUT/'BBOX_OOB_REVIEW.csv')
    assert len(rows)==1693
    for r in rows:
        assert post.bbox_bucket(float(r['maximum_pixel_overshoot']),float(r['outside_area_fraction']))==r['severity_bucket']
        assert not r['reviewer_decision'] and not r['reviewer_notes']


@pytest.mark.skipif(not (post.OUT/'CROSS_FOLD_REVIEW.csv').exists(),reason='Review not generated yet')
def test_current_cross_fold_cases_are_opposite_within_fold_not_duplicates():
    rows=post.read_csv(post.OUT/'CROSS_FOLD_REVIEW.csv')
    assert 25<=len(rows)<=50
    for r in rows:
        assert {r['role_a'],r['role_b']}=={'train','test'}
        assert not r['reviewer_decision'] and not r['reviewer_notes']
        assert r['automatic_structural_category']!='LEAKAGE'


@pytest.mark.skipif(not (post.OUT/'CROSS_FOLD_REVIEW.csv').exists(),reason='Review not generated yet')
def test_review_diversity_and_all_crossing_overlaps_present():
    rows=post.read_csv(post.OUT/'CROSS_FOLD_REVIEW.csv')
    contextual=defaultdict(int)
    events=set()
    for r in rows:
        event=tuple(sorted((r['original_segment_a'],r['original_segment_b'])))
        assert event not in events
        events.add(event)
        if r['automatic_structural_category'] in ('VISUAL_SIMILARITY_CANDIDATE','PARENT_SEQUENCE_DEPENDENCE'):
            contextual[(r['parent_recording_prefix_a'],r['parent_recording_prefix_b'])]+=1
    assert max(contextual.values())<=2
    assert sum(r['automatic_structural_category']=='OVERLAPPING_SOURCE_INTERVAL' for r in rows)==5
    assert sum(r['automatic_structural_category']=='ADJACENT_SOURCE_INTERVAL' for r in rows)==12


@pytest.mark.skipif(not (post.OUT/'source_interval_overlap_review.csv').exists(),reason='Review not generated yet')
def test_all_overlap_boundaries_are_decoded_inclusive_frame_19_and_zero():
    rows=post.read_csv(post.OUT/'source_interval_overlap_review.csv')
    assert len(rows)==11
    assert sum(bool(r['opposite_role_native_folds']) for r in rows)==5
    for r in rows:
        assert r['overlap_frames']=='1'
        assert r['miniclip_frame_a']=='19' and r['miniclip_frame_b']=='0'
        assert r['both_miniclip_boundary_slots_decoded']=='True'


@pytest.mark.skipif(not (post.OUT/'never_held_out_review.csv').exists(),reason='Review not generated yet')
def test_never_native_held_out_examples_receive_one_proposed_test_fold():
    rows=post.read_csv(post.OUT/'never_held_out_review.csv')
    assert len(rows)==12
    assert all(r['train_folds']=='1;2;3;4;5' and not r['test_folds'] for r in rows)
    assert all(r['proposed_test_count']=='1' and int(r['proposed_test_fold']) in range(1,6) for r in rows)
