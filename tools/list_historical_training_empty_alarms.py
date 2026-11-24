"""Separate historical RF-DETR training-subset annotation-review candidates."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/fit_gap/0bc45b1a73015ece'
    out=ROOT/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/empty_frame_annotation_review_v1/historical_training'
    out.mkdir(exist_ok=True)
    selection=json.loads((source/'selection_identity.json').read_text())
    identity=json.loads((source/'train_predictions/identity.json').read_text())
    conn=sqlite3.connect((ROOT/'data/chimp_merge_v3/builds/c94a42ccc5d176c515e19327656287bc67e18b180f907108293194b1188efa6d/manifest.sqlite').as_uri()+'?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row
    events=[];seen=set();covered=collections.Counter();empty_covered=collections.Counter();hashes={}
    for path in sorted((source/'train_predictions').glob('chunk_*.json')):
        payload=json.loads(path.read_text());assert payload['identity']==identity
        with path.open('rb') as stream:hashes[path.name]=hashlib.file_digest(stream,'sha256').hexdigest()
        for r in payload['records']:
            v=conn.execute('select * from videos where video_uid=?',(r['video_id'],)).fetchone()
            assert v and v['split']=='train' and (v['width'],v['height'])==(r['width'],r['height'])
            frame=int(r.get('frame',r.get('centre_frame')));key=r['video_id'],frame
            assert key not in seen;seen.add(key);covered[r['video_id']]+=1
            f=conn.execute('select * from frames where video_uid=? and frame_index=?',key).fetchone();assert f
            boxes=[json.loads(b[0]) for b in conn.execute('select bbox_xyxy_json from instances where frame_uid=? and deleted=0 and bbox_valid=1',(f['frame_uid'],))]
            a,b=sorted(boxes),sorted(r['gt_boxes']);assert len(a)==len(b)
            assert all(abs(x-y)<1e-3 for aa,bb in zip(a,b) for x,y in zip(aa,bb)),key
            if boxes or not f['explicit_empty'] or f['coverage_quarantined'] or not f['annotation_scope'].startswith('full_scene'):continue
            empty_covered[r['video_id']]+=1
            scores=[float(s) for s in r['scores'] if float(s)>=.5]
            if scores:events.append(dict(video_uid=r['video_id'],native_video_id=v['native_video_id'],split='train',
                recording_group=v['source_group'],frame_index=frame,timestamp_seconds=f['timestamp_seconds'],
                model='historical_rfdetr_small_draw75',threshold=.5,FP_boxes=len(scores),max_score=max(scores)))
    conn.close()
    events.sort(key=lambda r:(r['video_uid'],r['frame_index']))
    grouped=collections.defaultdict(list)
    for e in events:grouped[e['video_uid']].append(e['frame_index'])
    rows=[dict(video_uid=v,native_video_id=v.split('/',1)[1],split='train',alarm_frames=len(frames),
        exact_frames_json=json.dumps(frames),sampled_frames=covered[v],sampled_empty_frames=empty_covered[v]) for v,frames in sorted(grouped.items())]
    for name,data in [('flagged_videos.csv',rows),('frame_events.csv',events)]:
        with (out/name).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=list(data[0]) if data else ['video_uid'],lineterminator='\n');w.writeheader();w.writerows(data)
    summary=dict(checkpoint=selection['checkpoint_sha256'],selection_identity=selection,chunk_sha256=hashes,
        current_split_geometry_checked=True,frames=len(seen),videos=len(covered),empty_frames=sum(empty_covered.values()),
        flagged_videos=len(rows),flagged_frames=len(events),threshold=.5,
        note='Historical detector evaluated on its own training subset; review proposals only, not current-model or held-out performance.')
    (out/'provenance.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Checked historical training subset:',{k:summary[k] for k in ['frames','videos','empty_frames','flagged_videos','flagged_frames']},flush=True)
    for row in rows:print(row['native_video_id'],row['alarm_frames'],row['exact_frames_json'],flush=True)


if __name__=='__main__':main()
