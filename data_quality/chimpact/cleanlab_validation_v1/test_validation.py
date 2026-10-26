"""Synthetic fixtures only: never invent decisions for real selected samples."""
import csv
import json
from pathlib import Path
import tempfile
import subprocess
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import analyse_validation as analysis
import build_validation as builder
import review_server as server


class ValidationTests(unittest.TestCase):
    def fixture(self,temp):
        root=Path(temp)
        (root/'interface').mkdir()
        (root/'assets').mkdir()
        for name in ('index.html','app.js','styles.css'):
            (root/'interface'/name).write_text('fixture')
        (root/'assets'/'ctx.jpg').write_bytes(b'fixture')
        (root/'assets'/'clip.mp4').write_bytes(b'0123456789')
        row={key:'' for key in server.PUBLIC_KEYS}
        row.update(sample_id='SYNTHETIC_NOT_A_DATASET_SAMPLE',blind_id='synthetic-id',presentation_index='1',
                   original_labels='["moving"]',context_asset='assets/ctx.jpg',excerpt_asset='assets/clip.mp4')
        with (root/'blinded_review_manifest.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=server.PUBLIC_KEYS);writer.writeheader();writer.writerow(row)
        decision={key:'' for key in server.FIELDS}
        decision.update(sample_id=row['sample_id'],blind_id=row['blind_id'],revision='0')
        (root/'review_decisions.csv').write_bytes(server.csv_bytes([decision]))
        (root/'public_classes.json').write_text('["moving","resting"]')
        (root/'review_group_mapping.csv').write_text('PRIVATE_SENTINEL_MUST_NOT_BE_SERVED')
        return root,row,decision

    def payload(self,row,**changes):
        value=dict(sample_id=row['sample_id'],blind_id=row['blind_id'],review_decision='CORRECT',
                   corrected_labels=None,notes='Synthetic test only',reviewer='SYNTHETIC_TEST',expected_revision=0)
        value.update(changes)
        return value

    def test_persistence_stable_id_across_store_restart(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            saved=server.ReviewStore(root).save(self.payload(row))
            restarted=server.ReviewStore(root).load()[0]
            self.assertEqual(saved,restarted)
            self.assertEqual(restarted['revision'],'1')
            self.assertEqual(len(list((root/'decision_backups').glob('*.csv'))),1)
            self.assertTrue((root/'decision_history.jsonl').is_file())

    def test_competing_revision_prevents_lost_update(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            store=server.ReviewStore(root)
            payload=self.payload(row)
            store.save(payload)
            before=(root/'review_decisions.csv').read_bytes()
            with self.assertRaises(RuntimeError):
                store.save(payload)
            self.assertEqual((root/'review_decisions.csv').read_bytes(),before)

    def test_confirmation_requires_explicit_labels_including_empty(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            store=server.ReviewStore(root)
            with self.assertRaises(ValueError):
                store.save(self.payload(row,review_decision='CONFIRMED_ERROR'))
            saved=store.save(self.payload(row,review_decision='CONFIRMED_ERROR',corrected_labels=[]))
            self.assertEqual(saved['corrected_labels'],'[]')

    def test_policy_uncertainty_persists_without_corrected_labels(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            saved=server.ReviewStore(root).save(self.payload(row,review_decision='ANNOTATION_POLICY_UNCERTAIN'))
            self.assertEqual(saved['review_decision'],'ANNOTATION_POLICY_UNCERTAIN')
            self.assertEqual(saved['corrected_labels'],'')
            self.assertEqual(server.ReviewStore(root).load()[0],saved)

    def test_policy_uncertainty_requires_notes_and_rejects_corrections(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            store=server.ReviewStore(root)
            before=(root/'review_decisions.csv').read_bytes()
            for changes in (dict(notes=''),dict(notes='   '),dict(corrected_labels=[]),dict(corrected_labels=['resting'])):
                with self.subTest(changes=changes),self.assertRaises(ValueError):
                    store.save(self.payload(row,review_decision='ANNOTATION_POLICY_UNCERTAIN',**changes))
            self.assertEqual((root/'review_decisions.csv').read_bytes(),before)

    def test_policy_uncertainty_is_reviewed_but_unresolved_synthetic_only(self):
        row=dict(sample_id='SYNTHETIC_POLICY',review_decision='ANNOTATION_POLICY_UNCERTAIN',
                 reviewer='SYNTHETIC_TEST',updated_utc='test',corrected_labels='')
        self.assertEqual(analysis.validate_completion([row],[dict(sample_id=row['sample_id'])]),[row])
        mapping=[dict(sample_id=row['sample_id'],group='synthetic_group',session_id='synthetic_session',episode_proxy_id='synthetic_episode')]
        result=analysis.calculate([row],mapping,replicates=10)[0]
        self.assertEqual(result['reviewed_samples'],1)
        self.assertEqual(result['resolved_samples'],0)
        self.assertEqual(result['annotation_policy_uncertain'],1)
        self.assertEqual(result['confirmed_annotation_errors'],0)
        self.assertIsNone(result['confirmed_error_rate_resolved'])
        self.assertEqual(result['all_selected_error_lower_bound'],0)
        self.assertEqual(result['all_selected_error_upper_bound'],1)

    def test_policy_uncertainty_option_exists_without_native_taxonomy_change(self):
        text=(builder.ROOT/'interface/index.html').read_text(encoding='utf-8')
        self.assertIn('value="ANNOTATION_POLICY_UNCERTAIN"',text)
        classes=json.loads((builder.ROOT/'public_classes.json').read_text())
        self.assertEqual(len(classes),23)
        self.assertNotIn('ANNOTATION_POLICY_UNCERTAIN',classes)

    def test_unknown_identity_category_or_taxonomy_rejected(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            store=server.ReviewStore(root)
            for changed in (dict(sample_id='WRONG'),dict(blind_id='WRONG'),dict(review_decision='AUTO_CORRECT'),
                            dict(reviewer=''),dict(corrected_labels=['unknown']),dict(corrected_labels=['resting'])):
                with self.subTest(changed=changed),self.assertRaises(ValueError):
                    store.save(self.payload(row,**changed))
            self.assertEqual(store.load()[0]['review_decision'],'')

    def test_native_frame_zero_episode_linking_and_label_set_order(self):
        base=dict(session_id='session',chimp_id='chimp',video='session_clip_1000_2000',raw_behavior_ids='[0,19]',
                  corrected_model_indices='[0,19]')
        rows=[dict(base,sample_id='a',frame_index='0'),dict(base,sample_id='b',frame_index='10',corrected_model_indices='[19,0]'),
              dict(base,sample_id='c',frame_index='20',corrected_model_indices='[0]')]
        result=builder.episode_metadata(rows)
        self.assertEqual(result['a']['absolute_frame'],1000)
        self.assertEqual(result['a']['episode_proxy_id'],result['b']['episode_proxy_id'])
        self.assertNotEqual(result['a']['episode_proxy_id'],result['c']['episode_proxy_id'])

    def test_browser_excerpt_encoding_accepts_odd_source_height(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            file=Path(temp)/'synthetic_odd_height.mp4'
            result=subprocess.run([builder.imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error',
                                   '-f','lavfi','-i','testsrc=size=720x405:rate=50','-frames:v','1','-vf',builder.EXCERPT_FILTER,
                                   '-c:v','libx264','-pix_fmt','yuv420p',str(file)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            cap=builder.cv2.VideoCapture(str(file))
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(builder.cv2.CAP_PROP_FRAME_HEIGHT))%2,0)
            cap.release()

    def test_scene_guard_even_for_different_chimps(self):
        a=dict(sample_id='a',episode_proxy_id='e1',session_id='s',absolute_frame=100)
        b=dict(sample_id='b',episode_proxy_id='e2',session_id='s',absolute_frame=349)
        self.assertFalse(builder.compatible(b,[a]))
        b['absolute_frame']=350
        self.assertTrue(builder.compatible(b,[a]))
        b['episode_proxy_id']='e1'
        self.assertFalse(builder.compatible(b,[a]))

    def test_scene_guard_uses_actual_fps_not_fixed_250_frames(self):
        a=dict(sample_id='a',episode_proxy_id='e1',session_id='s',absolute_frame=100,source_fps=50.)
        b=dict(sample_id='b',episode_proxy_id='e2',session_id='s',absolute_frame=350,source_fps=50.)
        self.assertFalse(builder.compatible(b,[a]))
        b['absolute_frame']=600
        self.assertTrue(builder.compatible(b,[a]))

    def test_public_schema_and_frontend_hide_private_fields(self):
        self.assertFalse(any(word in key for key in server.PUBLIC_KEYS for word in ('rank','score','group','flag','probab','quality')))
        for name in ('index.html','app.js','styles.css'):
            text=(builder.ROOT/'interface'/name).read_text(encoding='utf-8').lower()
            for forbidden in ('cleanlab','review_group_mapping','primary_review_rank','oof_prob','eligible_flagged','supported_quality'):
                self.assertNotIn(forbidden,text)

    def test_http_allowlist_range_csrf_and_private_denial(self):
        with tempfile.TemporaryDirectory(dir=builder.ROOT) as temp:
            root,row,_=self.fixture(temp)
            app=server.make_server(root,0)
            thread=threading.Thread(target=app.serve_forever)
            thread.start()
            base=f'http://127.0.0.1:{app.server_port}'
            try:
                bootstrap=json.loads(urlopen(base+'/api/bootstrap').read())
                self.assertEqual(set(bootstrap['samples'][0]),set(server.PUBLIC_KEYS))
                for path in ('/review_group_mapping.csv','/VALIDATION_SETUP_REPORT.md','/private_sampling_design.json',
                             '/setup_provenance.json','/../review_group_mapping.csv','/assets/../review_group_mapping.csv'):
                    with self.subTest(path=path),self.assertRaises(HTTPError) as error:
                        urlopen(base+path)
                    self.assertEqual(error.exception.code,404)
                response=urlopen(Request(base+'/assets/clip.mp4',headers={'Range':'bytes=2-5'}))
                self.assertEqual(response.status,206)
                self.assertEqual(response.read(),b'2345')
                request=Request(base+'/api/decision',data=json.dumps(self.payload(row)).encode(),headers={'Content-Type':'application/json'})
                with self.assertRaises(HTTPError) as error:
                    urlopen(request)
                self.assertEqual(error.exception.code,403)
                request.add_header('X-Review-Token',bootstrap['csrf_token'])
                saved=json.loads(urlopen(request).read())['saved']
                self.assertEqual(saved['review_decision'],'CORRECT')
                self.assertEqual(server.ReviewStore(root).load()[0]['revision'],'1')
            finally:
                app.shutdown();app.server_close();thread.join()

    def test_outcomes_refuse_no_human_decisions(self):
        manifest=[dict(sample_id='SYNTHETIC')]
        rows=[dict(sample_id='SYNTHETIC',review_decision='',reviewer='',updated_utc='',corrected_labels='')]
        with self.assertRaisesRegex(ValueError,'No human decisions'):
            analysis.validate_completion(rows,manifest)

    def test_partial_review_requires_explicit_opt_in(self):
        manifest=[dict(sample_id='SYNTHETIC_A'),dict(sample_id='SYNTHETIC_B')]
        rows=[dict(sample_id='SYNTHETIC_A',review_decision='CORRECT',reviewer='SYNTHETIC_TEST',updated_utc='test',corrected_labels=''),
              dict(sample_id='SYNTHETIC_B',review_decision='',reviewer='',updated_utc='',corrected_labels='')]
        with self.assertRaisesRegex(ValueError,'Complete blinded review'):
            analysis.validate_completion(rows,manifest)
        self.assertEqual(len(analysis.validate_completion(rows,manifest,True)),1)

    def test_wilson_boundary_and_small_n_uncertainty(self):
        low,high=analysis.wilson(0,20)
        self.assertAlmostEqual(low,0)
        self.assertGreater(high,.1)
        self.assertEqual(analysis.wilson(0,0),(None,None))

    def test_bootstrap_reproducible_on_synthetic_only(self):
        mapping=[dict(sample_id='SYNTHETIC_A',group='fixture_group',session_id='fixture_recording_A',episode_proxy_id='fixture_episode_A'),
                 dict(sample_id='SYNTHETIC_B',group='fixture_group',session_id='fixture_recording_B',episode_proxy_id='fixture_episode_B')]
        rows=[dict(sample_id='SYNTHETIC_A',review_decision='CORRECT'),dict(sample_id='SYNTHETIC_B',review_decision='CONFIRMED_ERROR')]
        a=analysis.calculate(rows,mapping,replicates=100)
        b=analysis.calculate(rows,mapping,replicates=100)
        self.assertEqual(a,b)
        self.assertEqual(a[0]['distinct_episode_proxies_reviewed'],2)
        self.assertEqual(a[0]['parent_sessions_reviewed'],2)


if __name__=='__main__':
    unittest.main(verbosity=2)
