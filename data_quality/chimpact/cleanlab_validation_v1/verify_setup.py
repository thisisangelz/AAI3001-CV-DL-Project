"""Read-only real-package verification. Never submits a decision or outcomes."""
import csv
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def main():
    manifest=read_csv(ROOT/'blinded_review_manifest.csv')
    mapping=read_csv(ROOT/'review_group_mapping.csv')
    decisions=read_csv(ROOT/'review_decisions.csv')
    proof=json.loads((ROOT/'asset_verification.json').read_text())
    provenance=json.loads((ROOT/'setup_provenance.json').read_text())
    assert len(manifest)==len(mapping)==len(decisions)==len(proof)==80
    assert len({r['sample_id'] for r in manifest})==len({r['blind_id'] for r in manifest})==80
    assert len({r['episode_proxy_id'] for r in mapping})==80
    assert {g:sum(r['group']==g for r in mapping) for g in ('HIGH','MEDIUM','RANDOM_CONTROL')}=={'HIGH':20,'MEDIUM':20,'RANDOM_CONTROL':40}
    assert [r['sample_id'] for r in manifest]==[r['sample_id'] for r in decisions]==[r['sample_id'] for r in mapping]
    assert all(all(r[k]=='' for k in ('review_decision','corrected_labels','notes','reviewer','updated_utc')) and r['revision']=='0' for r in decisions)
    minimum=min(abs(float(a['absolute_time_seconds'])-float(b['absolute_time_seconds']))
                for i,a in enumerate(mapping) for b in mapping[i+1:] if a['session_id']==b['session_id'])
    assert minimum>=10
    for name,expected in provenance['output_sha256'].items():
        assert digest(ROOT/name)==expected,name
    for row,asset in zip(manifest,proof):
        assert row['sample_id']==asset['sample_id']
        assert len(asset['exact_context_frames'])==9
        assert asset['exact_context_frames'][4]['frame']==int(row['frame'])
        times=[r['timestamp_seconds'] for r in asset['exact_context_frames']]
        assert times==sorted(times) and times[4]==float(row['timestamp_seconds'])
        assert digest(ROOT/row['context_asset'])==asset['context_sha256']
        assert digest(ROOT/row['excerpt_asset'])==asset['excerpt']['sha256']
        assert asset['excerpt']['center_pixel_mae']<15
        assert 0<=float(row['excerpt_center_seconds'])<float(row['excerpt_duration_seconds'])<=20
    base='http://127.0.0.1:8765'
    bootstrap=json.loads(urlopen(base+'/api/bootstrap').read())
    assert len(bootstrap['samples'])==80
    forbidden=('group','rank','flag','quality','probab','score')
    assert all(not any(term in key.lower() for term in forbidden) for row in bootstrap['samples'] for key in row)
    assert all(not r['review_decision'] for r in bootstrap['decisions'])
    blocked=['/review_group_mapping.csv','/VALIDATION_SETUP_REPORT.md','/private_sampling_design.json',
             '/private_sampling_distribution.csv','/setup_provenance.json','/source_integrity_before.json',
             '/setup_attempt_01_fps_guard/setup_runtime.log','/review_decisions.csv','/analyse_validation.py',
             '/assets/../review_group_mapping.csv','/%2e%2e/review_group_mapping.csv']
    for route in blocked:
        try:
            urlopen(base+route)
            raise AssertionError('Private route was accessible: '+route)
        except HTTPError as error:
            assert error.code==404
    video=manifest[0]['excerpt_asset']
    response=urlopen(Request(base+'/'+video,headers={'Range':'bytes=0-255'}))
    assert response.status==206 and len(response.read())==256
    assert not (ROOT/'post_review_analysis_v1').exists()
    assert not (ROOT/'decision_history.jsonl').exists()
    result=dict(status='PASS',unique_training_samples=80,unique_episode_proxies=80,
                minimum_same_recording_seconds=minimum,manifest_decision_mapping_alignment=True,
                all_real_decisions_blank=True,original_output_hashes_verified=len(provenance['output_sha256']),
                verified_nine_frame_strips=80,verified_longer_excerpts=80,
                public_api_hides_private_fields=True,private_routes_denied=len(blocked),
                video_byte_ranges_pass=True,human_outcomes_calculated=False,
                source_integrity_pass=json.loads((ROOT/'source_integrity_after.json').read_text())['passed'])
    destination=ROOT/'interface_verification.json'
    with destination.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
