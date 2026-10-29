"""Stage 1 stop gate, native units, and threshold-budget regression tests."""
import importlib.util
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
from types import SimpleNamespace

spec=importlib.util.spec_from_file_location('panaf_stage1',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


class StageOneTests(TestCase):
    def obs(self,frames,labels):return [dict(frame_id=f,label=a,ape_id=0) for f,a in zip(frames,labels)]

    def test_gap_not_interpolated_and_zero_identity_valid(self):
        groups=r.native_runs(self.obs([1,2,4],['walking']*3))
        self.assertEqual([[x['frame_id'] for x in g] for g in groups],[[1,2],[4]])
        self.assertTrue(all(x['ape_id']==0 for g in groups for x in g))

    def test_action_change_splits_without_multilabel(self):
        self.assertEqual([len(g) for g in r.native_runs(self.obs([1,2,3],['walking','sitting','sitting']))],[1,2])

    def test_repeated_native_track_frame_fails(self):
        with self.assertRaisesRegex(RuntimeError,'Duplicate'):
            r.native_runs(self.obs([1,1],['walking']*2))

    def test_windows_cover_every_native_instance_once(self):
        groups=r.windows(self.obs(list(range(1,151)),['walking']*150))
        self.assertEqual([len(g) for g in groups],[64,64,22])
        self.assertEqual([x['frame_id'] for g in groups for x in g],list(range(1,151)))

    def test_frame_zero_and_real_short_clip_repetition(self):
        anchor=self.obs([1],['sitting'])[0]
        self.assertEqual(anchor['frame_id']-1,0)
        self.assertEqual(r.sample_frame_indices(1,16),[0]*16)

    def test_native_mapping_has_no_publisher_numeric_shift(self):
        self.assertEqual(r.NAMES[0],'walking');self.assertEqual(r.NAMES[8],'sitting_on_back')
        self.assertEqual(len(r.NAMES),9);self.assertNotIn('no_action',r.NAMES)

    def test_provisional_largest_count_below_thirty_not_exact_twentyfive(self):
        masks=[r.np.arange(100)<n for n in [90,35,29,25,0]]
        self.assertEqual(r.choose_provisional([1,.5,.25,.1,.01],masks),2)

    def test_no_fabricated_flags_when_all_zero_or_thirtyplus(self):
        self.assertIsNone(r.choose_provisional([1,.1],[r.np.ones(31,bool),r.np.zeros(31,bool)]))

    def test_temporal_context_overlap_is_reported_not_filtered(self):
        rows=[dict(sample_id=f's{i}',video='a',track_id=0,run_id='same',start_frame_index=i*64,
                   end_frame_index=i*64+63,frame_index=i*64+31,source_fps=24) for i in range(2)]
        result=r.temporal_repetition([0,1],rows)
        self.assertEqual(result['duplicate_sample_pairs'],0)
        self.assertEqual(result['same_target_clip_interval_overlap_pairs'],0)
        self.assertEqual(result['same_native_track_action_run_pairs'],1)
        self.assertEqual(result['potential_plus_minus_4s_review_context_overlap_pairs'],1)

    def test_stage1_cannot_create_review_or_escape_experiment(self):
        for path in ['review/index.html','review/media/case.mp4','../forbidden.tmp']:
            with self.assertRaises(RuntimeError):r.out(path)

    def test_singlelabel_selfconfidence_contract(self):
        p=r.np.asarray([[.7,.2,.1],[.1,.6,.3]],r.np.float32);y=r.np.array([0,2])
        self.assertTrue(r.np.array_equal(r.get_label_quality_scores(y,p,method='self_confidence'),p[r.np.arange(2),y]))


class StageTwoTests(TestCase):
    def records(self):return [dict(case_id=f'case_{i:03d}',reviewer_name='',decision='',short_reason='',optional_notes='') for i in range(1,28)]

    def test_checker_blank_template_valid_structure_not_completed(self):
        result=r.check_review_records(self.records())
        self.assertTrue(result['valid_case_structure']);self.assertEqual(result['complete'],0)
        self.assertEqual(len(result['blank_rows']),27);self.assertEqual(result['invalid_rows'],[])

    def test_checker_accepts_only_exact_four_decisions(self):
        rows=self.records()
        for row in rows:row.update(reviewer_name='reviewer',decision='FLAG_INCORRECT',short_reason='visible original behaviour')
        self.assertEqual(r.check_review_records(rows)['complete'],27)
        rows[0]['decision']='incorrect';rows[1]['decision']='flag correct'
        result=r.check_review_records(rows)
        self.assertEqual(result['complete'],25);self.assertEqual(result['invalid_rows'],['case_001','case_002'])

    def test_checker_reason_and_unique_ids_required(self):
        rows=self.records();rows[0].update(reviewer_name='r',decision='FLAG_CORRECT')
        self.assertEqual(r.check_review_records(rows)['invalid_rows'],['case_001'])
        rows[1]['case_id']='case_001'
        self.assertFalse(r.check_review_records(rows)['valid_case_structure'])

    def test_display_only_clipping_preserves_raw_coordinates(self):
        box=[-2.2,-4.5,722.3,408.9];original=list(box)
        self.assertEqual(r.display_box(box,720,404,126),[0,126,719,529])
        self.assertEqual(box,original)

    def test_context_covers_complete_clip_near_video_edges(self):
        for start,end,total in [(0,63,360),(286,349,360),(0,0,360),(159,159,360)]:
            row=dict(start_frame_index=start,end_frame_index=end,source_fps=24)
            first,last=r.review_bounds(row,total)
            self.assertLessEqual(first,start);self.assertGreaterEqual(last,end)
            self.assertEqual(first,max(0,start-48));self.assertEqual(last,min(total-1,end+48))

    def test_stage2_dispatch_does_not_enter_training_or_threshold_pipeline(self):
        args=SimpleNamespace(check_review=False,generate_review=True,analyse_only=False,frac_noise=[.1375])
        with patch.object(r,'generate_review') as build,patch.object(r,'main',side_effect=AssertionError('Stage 1 called')):
            self.assertEqual(r.dispatch(args),0);build.assert_called_once_with(.1375)

    def test_checker_dispatch_never_calls_model_or_cleanlab(self):
        args=SimpleNamespace(check_review=True,generate_review=False,analyse_only=False,frac_noise=None)
        with patch.object(r,'check_review',return_value=1) as check,patch.object(r,'main',side_effect=AssertionError('Stage 1 called')),patch.object(r,'generate_review',side_effect=AssertionError('media called')):
            self.assertEqual(r.dispatch(args),1);check.assert_called_once()

    def test_stage2_rejects_unapproved_fraction(self):
        args=SimpleNamespace(check_review=False,generate_review=True,analyse_only=False,frac_noise=[.1])
        with patch.object(r,'generate_review',side_effect=AssertionError('must not run')):
            with self.assertRaises(RuntimeError):r.dispatch(args)


if __name__=='__main__':main()
