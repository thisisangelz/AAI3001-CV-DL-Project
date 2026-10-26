"""Rebuild text/label reports from current inputs and existing sampled reports.

This avoids repeating video decoding when adding human visual-review notes.
It fails if any original input fingerprint differs from the sampled run.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from annotation_audit import check_mapping, distributions, load_annotations
from common import AUDIT, ROOT, file_hash, parse_actions, relative, write_csv, write_json
from discovery import discover
from report import write_report
from run_audit import fingerprint
from split_analysis import analyse_splits


def read_rows(path, *, ints=(), floats=(), booleans=()):
    with path.open(encoding='utf-8',newline='') as handle:
        rows=list(csv.DictReader(handle))
    for row in rows:
        for key in ints:
            if row.get(key) not in ('',None):row[key]=int(row[key])
            else:row[key]=None
        for key in floats:
            if row.get(key) not in ('',None):row[key]=float(row[key])
            else:row[key]=None
        for key in booleans:
            row[key]=row.get(key)=='True'
    return rows


def main():
    config=json.loads((AUDIT/'manifests/run_config.json').read_text(encoding='utf-8'))
    previous=read_rows(AUDIT/'manifests/input_fingerprints.csv',ints=('size','mtime_ns'))
    current=fingerprint([ROOT/r['path'] for r in previous])
    old_by_path={r['path']:r for r in previous}
    verification=[{'path':r['path'],'unchanged':r==old_by_path.get(r['path']),'sha256_before':old_by_path.get(r['path'],{}).get('sha256'),'sha256_after':r['sha256']} for r in current]
    if not all(r['unchanged'] for r in verification):
        raise RuntimeError('Source inputs changed since sampled run. Rerun the full audit instead.')
    inputs=discover(ROOT/config['input_paths']['dataset'])
    videos=read_rows(AUDIT/'manifests/video_manifest.csv',ints=('frame_count','width','height','file_size','clip_start','clip_end'),floats=('fps','duration'),booleans=('opened',))
    split_stats=analyse_splits(videos)
    samples,issues=load_annotations(inputs,videos)
    mapping=check_mapping(inputs,samples,parse_actions(inputs['action_path']))
    label_stats=distributions(samples,parse_actions(inputs['action_path']),mapping)
    primary=read_rows(AUDIT/'manifests/sampled_frame_manifest.csv')
    dense=read_rows(AUDIT/'manifests/dense_sampled_frame_manifest.csv')
    exact=read_rows(AUDIT/'duplicate_reports/exact_duplicates.csv',booleans=('cross_split','exact_pixels','low_information'))
    near=read_rows(AUDIT/'duplicate_reports/near_duplicates.csv',booleans=('cross_split','exact_pixels','low_information'))
    video_issues=read_rows(AUDIT/'manifests/video_read_anomalies.csv')
    config['report_refreshed_at']=datetime.now(ZoneInfo('Asia/Singapore')).isoformat()
    config['audit_script_sha256']={relative(p):file_hash(p) for p in sorted((AUDIT/'scripts').glob('*.py'))}
    write_json(AUDIT/'manifests/run_config.json',config)
    write_csv(AUDIT/'manifests/input_integrity_verification.csv',verification)
    write_report(inputs,videos,split_stats,label_stats,mapping,issues,video_issues,primary,dense,exact,near,config,True)
    summary=json.loads((AUDIT/'manifests/audit_summary.json').read_text())
    summary['raw_annotation_schema_flags']=len(issues)
    summary['source_inputs_unchanged']=True
    write_json(AUDIT/'manifests/audit_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
