"""Review queue from saved detector caches, never new inference or GT edits."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parents[1]
ANALYSIS=ROOT/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b'


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def main():
    comparison=json.loads((ANALYSIS/'comparison_provenance.json').read_text('utf-8'))
    hard=json.loads((ANALYSIS/'difficult_video_cases_v2/provenance.json').read_text('utf-8'))
    thresholds={r['model']:float(r['selected_threshold']) for r in csv.DictReader((ANALYSIS/'operating_points.csv').open())}
    files={k:Path(v)/'validation_predictions.json' for k,v in comparison['sources'].items()}
    files.update({k:Path(v['path']) for k,v in hard['cache_sources'].items()})
    models=sorted(files)
    build_id=hard['config']['dataset']['build_id']
    database=ROOT/'data/chimp_merge_v3/builds'/build_id/'manifest.sqlite'
    conn=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True);conn.row_factory=sqlite3.Row
    videos={r['video_uid']:dict(r) for r in conn.execute(
        "select video_uid,native_video_id,source_id,split,source_group,fps_num,fps_den from videos where split in ('train','validation') order by video_uid")}
    empty={}
    for r in conn.execute("""select f.video_uid,f.frame_index,f.timestamp_seconds from frames f join videos v on v.video_uid=f.video_uid
        where v.split in ('train','validation') and f.explicit_empty=1 and f.coverage_quarantined=0
        and f.annotation_scope like 'full_scene%' and not exists
        (select 1 from instances i where i.frame_uid=f.frame_uid and i.bbox_valid=1 and i.deleted=0)"""):
        empty[r['video_uid'],r['frame_index']]=r['timestamp_seconds']
    conn.close()
    processed=collections.Counter();empty_processed=collections.Counter();events=[];provenance={}
    for model in models:
        path=files[model]
        if not path.is_file():raise FileNotFoundError(path)
        payload=json.loads(path.read_text('utf-8'))
        expected=comparison['audits'][model]['best_sha256']
        assert payload['identity']['checkpoint']==expected,(model,'Wrong checkpoint')
        provenance[model]=dict(path=str(path),sha256=digest(path),identity=payload['identity'],threshold=thresholds[model])
        seen=set()
        for record in payload['records']:
            video=record['video_id'];frame=int(record.get('centre_frame',record.get('frame')))
            if video not in videos:continue
            key=video,frame
            assert key not in seen,(model,'Duplicate frame',key)
            seen.add(key);processed[video,model]+=1
            if key not in empty:continue
            assert not record['gt_boxes'],(model,'Cache/current GT conflict',key)
            empty_processed[video,model]+=1
            assert len(record['pred_boxes'])==len(record['scores'])
            scores=[float(s) for s in record['scores'] if float(s)>=thresholds[model]]
            if not scores:continue
            info=videos[video]
            events.append(dict(video_uid=video,native_video_id=info['native_video_id'],split=info['split'],
                source_id=info['source_id'],recording_group=info['source_group'],model=model,
                frame_index=frame,timestamp_seconds=empty[key],confidence_threshold=thresholds[model],
                predicted_boxes=len(scores),max_score=max(scores)))
        print(model,':',len(seen),'cached train/validation frames;',sum(e['model']==model for e in events),'GT-empty alarms',flush=True)
        del payload
    out=ANALYSIS/'empty_frame_annotation_review_v1';out.mkdir(exist_ok=True)
    identity=dict(build_id=build_id,master_sha256=digest(database),script_sha256=digest(__file__),models=provenance)
    existing=out/'provenance.json'
    if existing.is_file() and json.loads(existing.read_text('utf-8'))['inputs']!=identity:
        raise ValueError('Inputs changed; use a new output version instead of mixing reports.')
    events.sort(key=lambda r:(r['video_uid'],r['frame_index'],r['model']))
    frame_models=collections.defaultdict(set);by_video_model=collections.defaultdict(list)
    for row in events:
        frame_models[row['video_uid'],row['frame_index']].add(row['model'])
        by_video_model[row['video_uid'],row['model']].append(row['frame_index'])
    for row in events:row['models_flagging_frame']=len(frame_models[row['video_uid'],row['frame_index']])
    counts=collections.Counter(video for video,frame in empty)
    coverage=[];summary=[]
    for video,info in videos.items():
        row=dict(video_uid=video,native_video_id=info['native_video_id'],split=info['split'],source_id=info['source_id'],
            recording_group=info['source_group'],native_empty_frames=counts[video])
        for model in models:
            row[model+'_processed_frames']=processed[video,model]
            row[model+'_empty_processed_frames']=empty_processed[video,model]
        row['coverage_status']='cached_predictions_available' if any(processed[video,m] for m in models) else 'not_scanned_by_these_caches'
        coverage.append(row)
        flagged={f for v,f in frame_models if v==video}
        if not flagged:continue
        result={k:row[k] for k in ['video_uid','native_video_id','split','source_id','recording_group','native_empty_frames']}
        result['flagged_empty_frames_any_model']=len(flagged)
        result['multi_model_flagged_frames']=sum(len(frame_models[video,f])>=2 for f in flagged)
        for model in models:
            result[model+'_alarm_frames']=len(by_video_model[video,model])
            result[model+'_frames_json']=json.dumps(by_video_model[video,model],separators=(',',':'))
        summary.append(result)
    summary.sort(key=lambda r:(-r['fasterrcnn_mobile_alarm_frames'],-r['flagged_empty_frames_any_model'],r['video_uid']))
    write_csv(out/'flagged_videos.csv',summary,list(summary[0]) if summary else ['video_uid'])
    write_csv(out/'frame_events.csv',events,list(events[0]) if events else ['video_uid'])
    write_csv(out/'prediction_coverage.csv',coverage,list(coverage[0]))
    lines=['# GT-empty-frame prediction review queue','',
        'These are predictions on native full-scene-candidate GT-empty frames, not confirmed annotation errors. Missing/quarantined/focal-only GT is excluded. No inference or annotation changes were made. Test was excluded.','',
        'All seven comparison models use their own section-9 selected thresholds. No new threshold was fitted for this review. Adjacent frames and model agreement are correlated; review original video before relabelling.','',
        '| Video | Split | MobileNet alarm frames | Any-model alarm frames | Models flagging |',
        '| --- | --- | ---: | ---: | --- |']
    for r in summary:
        names=', '.join(m for m in models if r[m+'_alarm_frames'])
        lines.append(f"| {r['native_video_id']} | {r['split']} | {r['fasterrcnn_mobile_alarm_frames']} | {r['flagged_empty_frames_any_model']} | {names} |")
    coverage_totals=collections.Counter((r['split'],r['coverage_status']) for r in coverage)
    lines+=['','## Coverage','']+[f'- {split}: {status}: {n} videos' for (split,status),n in sorted(coverage_totals.items())]
    lines+=['','`flagged_videos.csv` contains exact per-model frame lists; `frame_events.csv` contains frame timestamps, scores and detection counts; `prediction_coverage.csv` includes every train/validation video, including those without inference. No predictions means unknown, not zero false positives.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    output_names=['flagged_videos.csv','frame_events.csv','prediction_coverage.csv','README.md']
    existing.write_text(json.dumps(dict(inputs=identity,files={n:digest(out/n) for n in output_names}),indent=2)+'\n',encoding='utf-8')
    print('OUTPUT',out,flush=True)
    for r in summary:print(r['native_video_id'],r['split'],r['fasterrcnn_mobile_alarm_frames'],r['flagged_empty_frames_any_model'],flush=True)
    print('COVERAGE',dict(coverage_totals),flush=True)


if __name__=='__main__':main()
