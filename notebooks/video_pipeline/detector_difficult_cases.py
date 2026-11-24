"""Validation-only difficult-video diagnostics and a client for the shared viewer.

All model outputs come from audited saved prediction caches. No inference or
training occurs, and original datasets/checkpoints are read-only inputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import detector_benchmark as bench, detector_compat as compat
from .comparison import detection_ap
from .detection import greedy_iou_match

DEFAULT_MODELS = ('fasterrcnn_mobile', 'yolo26n', 'fasterrcnn_resnet', 'rfdetr_small')
MODEL_LABELS = dict(fasterrcnn_mobile='MobileNet', yolo26n='YOLO26 Nano',
                    fasterrcnn_resnet='ResNet-50 v2', rfdetr_small='RF-DETR Small')
DIFFICULTIES = {
    'small': 'Small boxes without box overlap',
    'crowded': 'Crowded scenes (3+ separated boxes)',
    'overlap': 'Overlapping boxes (contact/occlusion proxy)',
    'edge': 'Animals at image edges',
    'low_light': 'Low-light/monochrome footage (proxy)',
    'empty': 'Empty-frame false alarms',
}

# Visually reviewed replacements. The two small examples use different recording
# components; BpmRf39Jin and lZ92AFz6sT both belong to SET-09.
CLEAR_CASES = {
    'SM01': ('BpmRf39Jin', 1),
    'SM02': ('iHoQnejOQm', 0),
    'CR01': ('Azibo_ObsChimp_2017_05_27_b_clip_4000_5000', 600),
    'CR02': ('pbMMPocj0m', 299),
}


def _save_csv(frame, path):
    bench.rf.atomic_write(path, lambda p: frame.to_csv(p, index=False, lineterminator='\n'))


def load_context(analysis_root, models=DEFAULT_MODELS):
    analysis = Path(analysis_root).resolve()
    root = analysis.parent.parent
    provenance = compat.read(analysis / 'comparison_provenance.json')
    frames = bench.data.load_manifest(root / 'frame_manifest.csv')
    pin = compat.read(root / 'dataset_pin.json')
    config = compat.read(root / 'suite_config.json')['config']
    val = frames.loc[frames.split.eq('val')].reset_index(drop=True)
    bench.require(set(frames.split) == {'train', 'val'} and not val.empty, 'Use frozen development frames only')
    bench.require(set(frames.loc[frames.split.eq('train'), 'component_uid']).isdisjoint(val.component_uid), 'Component leakage')
    bench.require(compat.pool_fingerprint(frames) == pin['dataset']['selected_frames_sha256'], 'Frozen pool changed')
    points = pd.read_csv(analysis / 'operating_points.csv').set_index('model')
    audits = {}
    for key in models:
        bench.require(key in provenance['sources'], 'Missing comparison source: ' + key)
        audits[key] = compat.audit_model(provenance['sources'][key], key, frames, pin, config)
        bench.require(audits[key]['best_sha256'] == provenance['audits'][key]['best_sha256'], 'Checkpoint changed: ' + key)
        bench.require(key in points.index and np.isfinite(points.loc[key, 'selected_threshold']), 'Run section 9 first: ' + key)
    return dict(analysis=analysis, root=root, frames=frames, val=val, pin=pin,
                config=config, audits=audits, points=points, models=tuple(models))


def cached_records(context, key):
    """Load and fully validate original coverage/GT; never construct a model."""
    analysis, audit = context['analysis'], context['audits'][key]
    candidates = [analysis/'models'/key/'prediction_cache'/(audit['best_sha256']+'.json'),
                  Path(audit['source'])/'validation_predictions.json']
    candidates += sorted(analysis.parent.glob('*/models/'+key+'/prediction_cache/'+audit['best_sha256']+'.json'))
    for path in dict.fromkeys(candidates):
        if not path.is_file():continue
        saved = compat.read(path);identity = saved['identity']
        if identity.get('checkpoint') != audit['best_sha256']:
            del saved;continue
        bench.require(identity['config'] == context['config'], 'Prediction settings changed')
        bench.require(identity['samples'] == compat.pool_fingerprint(context['val']), 'Prediction frame pool changed')
        bench.require(identity['code'] in compat.hash_forms(Path(bench.__file__)).values(), 'Unknown prediction implementation')
        bench.require(identity.get('reference_adapter') == audit.get('reference_adapter_sha256'), 'Reference adapter changed')
        records = compat.validate_predictions(saved['records'], context['frames'])
        return records, dict(path=str(path.resolve()), sha256=bench.rf.file_hash(path), identity=identity)
    raise FileNotFoundError('No compatible saved predictions for ' + key + '; run section 9 first.')


def box_flags(boxes, width, height):
    """Geometry only: overlap does not assert true visibility or occlusion."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    n = len(boxes)
    small = np.zeros(n, dtype=bool);overlap = small.copy();edge = small.copy();intersects = small.copy()
    if n:
        areas = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
        small = areas < .01*width*height
        edge = ((boxes[:, 0] <= .01*width) | (boxes[:, 1] <= .01*height)
                | (boxes[:, 2] >= .99*width) | (boxes[:, 3] >= .99*height))
        if n > 1:
            lo = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
            hi = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
            intersection = np.clip(hi-lo, 0, None).prod(axis=2)
            np.fill_diagonal(intersection, 0)
            intersects = (intersection > 0).any(axis=1)
            ratio = intersection / np.maximum(np.minimum(areas[:, None], areas[None, :]), 1e-12)
            np.fill_diagonal(ratio, 0)
            overlap = (ratio >= .30).any(axis=1)
    return dict(small=small, crowded=np.full(n, n >= 3, dtype=bool), overlap=overlap,
                edge=edge, intersects=intersects)


def case_frame_mask(rows, difficulty):
    """Isolate small/crowded geometry on exact native scored frames only."""
    keep = []
    for row in rows:
        flags = box_flags(row['gt_boxes'], row['width'], row['height'])
        disjoint = not flags['intersects'].any()
        n = len(row['gt_boxes'])
        if difficulty == 'small':
            eligible = n <= 2 and disjoint and flags['small'].any() and not (flags['small'] & flags['edge']).any()
        elif difficulty == 'crowded':
            eligible = n >= 3 and disjoint
        else:
            eligible = True
        keep.append(bool(eligible))
    return np.asarray(keep, dtype=bool)


def refine_cases(cases, videos, frames):
    """Replace four confounded examples and record exactly which frames count."""
    result = []
    for original in cases.to_dict('records'):
        case = dict(original)
        case_id, tag = case['case_id'], case['difficulty']
        if case_id in CLEAR_CASES:
            native_id, start = CLEAR_CASES[case_id]
            candidates = videos.loc[videos.native_video_id.eq(native_id)]
            bench.require(len(candidates) == 1, 'Missing/ambiguous reviewed video: '+native_id)
            case = dict(candidates.iloc[0].to_dict(), case_id=case_id, difficulty=tag,
                difficulty_label=DIFFICULTIES[tag], recommended_frame=start,
                selection_reason='Visually reviewed clearer case; exact non-intersecting-box frame subset',
                prior_case_group=False)
            case['recommended_seconds'] = start / case['fps']
        available = frames.loc[frames.video_id.eq(case['video_id'])].sort_values('centre_frame')
        mask = case_frame_mask(available.to_dict('records'), tag)
        evaluated = available.loc[mask]
        bench.require(not evaluated.empty, 'No eligible case frames: '+case_id)
        bench.require(case['recommended_frame'] in set(evaluated.centre_frame), 'Start is outside case subset: '+case_id)
        if tag in {'small', 'crowded'}:
            bench.require(len(evaluated) >= 30, 'Too few low-overlap frames: '+case_id)
        case.update(available_scored_frames=len(available), scored_frames=len(evaluated),
            scored_fraction=len(evaluated)/case['source_frames'],
            evaluation_scope=tag+'_nonoverlap' if tag in {'small','crowded'} else 'whole_video',
            evaluation_rule=('1–2 GT boxes; no positive box intersections; small targets away from image edges'
                if tag == 'small' else '3+ GT boxes; no positive box intersections'
                if tag == 'crowded' else 'All native scored frames in this video'))
        result.append(case)
    refined = pd.DataFrame(result)
    bench.require(refined.video_id.nunique() == 12, 'Refined videos must remain unique')
    for _, pair in refined.groupby('difficulty'):
        bench.require(pair.component_uid.nunique() == 2, 'Use distinct recording groups within each case pair')
    refined['pair_independent'] = True
    return refined


def frame_counts(row, record, threshold):
    boxes = [b for b,s in zip(record['pred_boxes'], record['scores'], strict=True) if s >= threshold]
    matches, extra, missed = greedy_iou_match(boxes, row['gt_boxes'], min_iou=.5)
    matched = {g for _,g,_ in matches}
    result = dict(TP=len(matches), FP=len(extra), FN=len(missed), GT=len(row['gt_boxes']),
                  empty=int(not row['gt_boxes']), empty_alarm=int(not row['gt_boxes'] and bool(extra)),
                  matched_IoU_sum=sum(v for _,_,v in matches))
    flags = box_flags(row['gt_boxes'], row['width'], row['height'])
    for tag, mask in flags.items():
        target = set(np.flatnonzero(mask))
        result.update({tag+'_GT': len(target), tag+'_TP': len(target & matched),
                       tag+'_frames': int(bool(target))})
    return result


def inventory(context, mobile_records):
    """All validation videos: GT difficulty, fixed-threshold errors and photo proxies."""
    by_id = {r['sample_id']: r for r in mobile_records}
    threshold = float(context['points'].loc['fasterrcnn_mobile', 'selected_threshold'])
    # The frozen reference image ledger is authoritative for sampled JPEG payloads.
    project = next(p for p in context['analysis'].parents if (p/'notebooks/video_pipeline').is_dir())
    image_reference = project / context['pin']['reference']
    ledger = compat.read(image_reference/'data/image_index.json')
    videos, errors = [], []
    for video_id, frame in context['val'].groupby('video_id', sort=True):
        frame = frame.sort_values('centre_frame');rows = frame.to_dict('records')
        total = defaultdict(float)
        for row in rows:
            counts = frame_counts(row, by_id[row['sample_id']], threshold)
            for k,v in counts.items():total[k] += v
            errors.append(dict(sample_id=row['sample_id'], video_id=video_id,
                               centre_frame=row['centre_frame'], **counts))
        luminance, chroma = [], []
        for position in sorted(set(np.linspace(0,len(rows)-1,min(3,len(rows)),dtype=int))):
            row = rows[position];path = Path(row['image_path'])
            bench.require(bench.rf.file_hash(path) == ledger[row['sample_id']], 'Sampled image changed: '+row['sample_id'])
            with Image.open(path) as image:
                image = image.convert('RGB');image.thumbnail((128,128))
                array = np.asarray(image, dtype=float)
                luminance.append(float((array @ np.array([.299,.587,.114])).mean()))
                chroma.append(float((array.max(axis=2)-array.min(axis=2)).mean()))
        first = rows[0];gaps = np.diff(frame.centre_frame.to_numpy(int))
        item = dict(video_id=video_id, native_video_id=first['native_video_id'], source_id=first['source_id'],
            component_uid=first['component_uid'], video_path=first['video_path'],
            video_sha256=first['video_sha256'], fps=float(first['fps']), source_frames=int(first['frame_count']),
            video_seconds=int(first['frame_count'])/float(first['fps']), scored_frames=len(rows),
            scored_fraction=len(rows)/int(first['frame_count']), median_scored_stride=float(np.median(gaps)) if len(gaps) else np.nan,
            photo_luma_median=float(np.median(luminance)), photo_chroma_median=float(np.median(chroma)),
            mobile_threshold=threshold, **total)
        item['mobile_recall'] = total['TP']/total['GT'] if total['GT'] else np.nan
        item['mobile_FP_per_frame'] = total['FP']/len(rows)
        item['empty_alarm_rate'] = total['empty_alarm']/total['empty'] if total['empty'] else np.nan
        videos.append(item)
    return pd.DataFrame(videos), pd.DataFrame(errors)


def select_cases(videos, frame_errors, per_type=2):
    """Purposeful error review: eligible GT conditions, then MobileNet failure rate.

    Prefer one video per source for geometric cases, unique videos overall, and
    distinct recording components within a pair. This is not an unbiased test.
    """
    bench.require(per_type == 2, 'This review protocol selects two videos per difficulty')
    chosen, used = [], set()
    prefixes = dict(small='SM', crowded='CR', overlap='OV', edge='ED', low_light='LL', empty='BG')
    for tag in DIFFICULTIES:
        if tag in {'small', 'crowded', 'overlap', 'edge'}:
            minimum = 30 if tag == 'crowded' else 10
            pool = videos.loc[videos.GT.ge(30) & videos[tag+'_GT'].ge(minimum)].copy()
            pool['hard_GT'] = pool[tag+'_GT']
            pool['failure_rate'] = 1-pool[tag+'_TP']/pool[tag+'_GT']
        elif tag == 'low_light':
            pool = videos.loc[videos.GT.ge(30) & (videos.photo_luma_median.lt(65) |
                (videos.photo_chroma_median.lt(2) & videos.photo_luma_median.lt(105)))].copy()
            pool['hard_GT'] = pool.GT
            pool['failure_rate'] = 1-pool.mobile_recall
        else:
            pool = videos.loc[videos['empty'].ge(30)].copy()
            pool['hard_GT'] = 0
            pool['failure_rate'] = pool.empty_alarm_rate
        pool = pool.loc[~pool.video_id.isin(used)].copy()
        pool['severity'] = pool.failure_rate*np.log1p(pool['empty'] if tag == 'empty' else pool.hard_GT)
        pool = pool.sort_values(['severity', 'failure_rate', 'video_id'], ascending=[False, False, True])
        pair_components = set()
        for position in range(2):
            available = pool.loc[~pool.video_id.isin(used)]
            independent = available.loc[~available.component_uid.isin(pair_components)]
            if len(independent):available = independent
            if tag in {'small','crowded','overlap','edge'}:
                preferred = 'chimpact' if position == 0 else 'panaf500_chimp'
                specific = available.loc[available.source_id.eq(preferred)]
                if len(specific):available = specific
            bench.require(len(available) > 0, 'Insufficient distinct eligible videos for ' + tag)
            row = available.iloc[0].to_dict()
            event = frame_errors.loc[frame_errors.video_id.eq(row['video_id'])].copy()
            if tag in {'small','crowded','overlap','edge'}:
                event = event.loc[event[tag+'_GT'].gt(0)].copy()
                event['target_FN'] = event[tag+'_GT']-event[tag+'_TP']
                event = event.sort_values(['target_FN',tag+'_GT','FN','centre_frame'], ascending=[False,False,False,True])
            elif tag == 'empty':
                event = event.loc[event['empty'].eq(1)].sort_values(['FP','centre_frame'], ascending=[False,True])
            else:
                event = event.sort_values(['FN','GT','centre_frame'], ascending=[False,False,True])
            bench.require(not event.empty, 'Selected clip has no supporting scored difficulty frame: '+row['video_id'])
            first = event.iloc[0]
            row.update(case_id=prefixes[tag]+f'{position+1:02d}', difficulty=tag,
                difficulty_label=DIFFICULTIES[tag], recommended_frame=int(first.centre_frame),
                recommended_seconds=float(first.centre_frame)/row['fps'],
                pair_independent=row['component_uid'] not in pair_components,
                prior_case_group=row['component_uid'] in {'panaf500_chimp/AUTO-029','panaf500_chimp/SINGLE-096'},
                selection_reason='Eligible ground-truth/photometric condition; high MobileNet error; video/source/recording diversity preferences.')
            chosen.append(row);used.add(row['video_id']);pair_components.add(row['component_uid'])
    result = pd.DataFrame(chosen)
    bench.require(len(result) == 12 and result.video_id.nunique() == 12, 'Expected twelve distinct clips')
    return result


def score_video(rows, records, threshold, tag, ap):
    counts = [frame_counts(row, record, threshold) for row,record in zip(rows,records,strict=True)]
    total = {key:sum(c[key] for c in counts) for key in counts[0]}
    tp,fp,fn = (total[k] for k in ('TP','FP','FN'))
    if tag in {'small','crowded','overlap','edge'}:
        hard_gt, hard_tp, hard_frames = (total[tag+s] for s in ('_GT','_TP','_frames'))
        hard_scope = 'GT objects matching the geometric rule; all GT used for matching first'
    elif tag == 'low_light':
        hard_gt,hard_tp,hard_frames = total['GT'],tp,len(rows)
        hard_scope = 'Whole scored video; lighting classified from three sampled frames, not per-frame labels'
    else:
        hard_gt,hard_tp,hard_frames = 0,0,total['empty']
        hard_scope = 'Native GT-empty scored frames; target recall is undefined'
    return dict(scored_frames=len(rows), GT=total['GT'], TP=tp, FP=fp, FN=fn,
        precision_pct=100*tp/(tp+fp) if tp+fp else np.nan,
        recall_pct=100*tp/(tp+fn) if tp+fn else np.nan,
        F1_pct=200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
        FP_per_frame=fp/len(rows), mean_matched_IoU=total['matched_IoU_sum']/tp if tp else np.nan,
        empty_frames=total['empty'], empty_alarm_frames=total['empty_alarm'],
        empty_alarm_pct=100*total['empty_alarm']/total['empty'] if total['empty'] else np.nan,
        empty_FP_per_frame=sum(c['FP'] for c in counts if c['empty'])/total['empty'] if total['empty'] else np.nan,
        hard_frames=hard_frames, hard_GT=hard_gt, hard_TP=hard_tp, hard_FN=hard_gt-hard_tp,
        hard_recall_pct=100*hard_tp/hard_gt if hard_gt else np.nan, hard_scope=hard_scope,
        low_hard_support=bool(0 < hard_gt < 30), confidence=threshold,
        **{k:100*v if np.isfinite(v) and v >= 0 else np.nan for k,v in ap.items()})


def build_report(analysis_root, output_dir=None, models=DEFAULT_MODELS, per_type=2):
    """Compute/cache a reproducible diagnostic bundle; CPU only, validation only."""
    bench.require('fasterrcnn_mobile' in models, 'Include MobileNet for case discovery')
    context = load_context(analysis_root, models)
    out = Path(output_dir or context['analysis']/'difficult_video_cases_v2').resolve()
    bench.require(out.is_relative_to(context['analysis']), 'Keep outputs inside this analysis folder')
    out.mkdir(parents=True, exist_ok=True)
    policy = dict(schema=2, helper_sha256=bench.rf.file_hash(__file__), per_type=per_type,
        models=list(models), checkpoint_sha256={k:a['best_sha256'] for k,a in context['audits'].items()},
        dataset=context['pin']['dataset'], confidence=context['points'].loc[list(models),'selected_threshold'].to_dict(),
        definitions=dict(small_area_fraction=.01, crowded_count=3, overlap_intersection_over_smaller=.30,
                         edge_margin_fraction=.01, photo_samples=3, low_luma=65, monochrome_chroma=2, monochrome_luma=105),
        clear_cases={k:list(v) for k,v in CLEAR_CASES.items()},
        clean_frame_rules=dict(small='1–2 boxes, no positive intersections, small non-edge target',
                              crowded='3+ boxes, no positive intersections'),
        selection='Visually reviewed small/crowded replacements; retain prior other cases; geometry-filtered metrics for small/crowded')
    bench.rf.guard_config(out/'report_config.json',policy)
    if (out/'provenance.json').is_file():
        return load_report(out)
    mobile,cache = cached_records(context,'fasterrcnn_mobile')
    videos,errors = inventory(context,mobile)
    cases = refine_cases(select_cases(videos, errors, per_type), videos, context['val'])
    selected = context['val'].loc[context['val'].video_id.isin(cases.video_id)].copy()
    selected = selected.sort_values(['video_id','centre_frame']).reset_index(drop=True)
    evaluated = pd.concat([selected.loc[selected.video_id.eq(c['video_id'])].loc[
        case_frame_mask(selected.loc[selected.video_id.eq(c['video_id'])].to_dict('records'),c['difficulty'])]
        for c in cases.to_dict('records')],ignore_index=True)
    _save_csv(videos,out/'video_inventory.csv');_save_csv(errors,out/'frame_inventory.csv')
    _save_csv(cases,out/'cases.csv');bench.data.save_manifest(selected,out/'selected_frames.csv')
    bench.data.save_manifest(evaluated,out/'evaluation_frames.csv')
    summaries, whole_summaries, cache_meta, prediction_files = [], [], {}, {}
    for key in models:
        if key == 'fasterrcnn_mobile':records,meta = mobile,cache
        else:records,meta = cached_records(context,key)
        lookup = {r['sample_id']:r for r in records}
        cache_meta[key] = meta;prediction_files[key] = {}
        for case in cases.to_dict('records'):
            rows = selected.loc[selected.video_id.eq(case['video_id'])].to_dict('records')
            predictions = [lookup[r['sample_id']] for r in rows]
            mask = case_frame_mask(rows,case['difficulty'])
            case_rows = [r for r,keep in zip(rows,mask,strict=True) if keep]
            case_predictions = [p for p,keep in zip(predictions,mask,strict=True) if keep]
            whole_ap = detection_ap(predictions) if any(r['gt_boxes'] for r in rows) else {k:np.nan for k in ('AP50_95','AP50','AP75','AP_small','AR100')}
            case_ap = whole_ap if mask.all() else detection_ap(case_predictions)
            for scope, frame_rows, pred_rows, ap, destination in [
                (case['evaluation_scope'],case_rows,case_predictions,case_ap,summaries),
                ('whole_video',rows,predictions,whole_ap,whole_summaries)]:
                for mode,threshold in [('selected',float(context['points'].loc[key,'selected_threshold'])),('common_0.5',.5)]:
                    destination.append(dict(case_id=case['case_id'], difficulty=case['difficulty'],
                        difficulty_label=case['difficulty_label'], model=key, operating_point=mode,
                        source_id=case['source_id'], video_id=case['video_id'], native_video_id=case['native_video_id'],
                        component_uid=case['component_uid'],evaluation_scope=scope,available_scored_frames=len(rows),
                        **score_video(frame_rows,pred_rows,threshold,case['difficulty'],ap)))
            relative = Path('predictions')/key/(case['case_id']+'.json')
            bench.atomic_json(dict(metadata=dict(model=key,checkpoint_sha256=context['audits'][key]['best_sha256'],
                source_cache=meta, scope='Selected validation video; low-score predictions retained'),records=predictions),out/relative)
            prediction_files[key][case['case_id']] = relative.as_posix()
            print(key+' / '+case['case_id']+': assessed '+str(len(case_rows))+'/'+str(len(rows))+' native scored frames',flush=True)
        del lookup, records
        if key == 'fasterrcnn_mobile':mobile = None
        gc.collect()
    metrics = pd.DataFrame(summaries);_save_csv(metrics,out/'metrics.csv')
    _save_csv(pd.DataFrame(whole_summaries),out/'whole_video_metrics.csv')
    overview = metrics.loc[metrics.model.eq('fasterrcnn_mobile') & metrics.operating_point.eq('selected')]
    overview = overview.merge(cases[['case_id','fps','video_seconds','source_frames','scored_fraction','median_scored_stride','recommended_frame','recommended_seconds']],on='case_id',validate='one_to_one')
    _save_csv(overview,out/'mobilenet_summary.csv')
    source_checks = []
    for case in cases.to_dict('records'):
        bench.require(bench.rf.file_hash(case['video_path']) == case['video_sha256'], 'Source video changed: '+case['video_id'])
        source_checks.append(dict(video_id=case['video_id'],sha256=case['video_sha256']))
    files = ['cases.csv','metrics.csv','whole_video_metrics.csv','mobilenet_summary.csv','selected_frames.csv',
             'evaluation_frames.csv','video_inventory.csv','frame_inventory.csv']
    files += [p for paths in prediction_files.values() for p in paths.values()]
    provenance = dict(schema=2, config=policy, cache_sources=cache_meta,prediction_files=prediction_files,
        checked_source_videos=source_checks, files={str(p):bench.rf.file_hash(out/p) for p in files},
        stats_scope='SM/CR use exact low-overlap frame subsets; other cases use all native scored video frames. Whole-video metrics saved separately.',
        AP_scope='All saved low-score predictions; fixed-threshold counts and hard-object recall are separate',
        note='Purposively selected error cases for diagnosis; not an independent estimate of overall model quality')
    bench.atomic_json(provenance,out/'provenance.json')
    _write_readme(out,cases,overview)
    return load_report(out)


def load_report(path, verify=True):
    out = Path(path).resolve();provenance = compat.read(out/'provenance.json')
    if verify:
        for name,digest in provenance['files'].items():
            target = (out/name).resolve()
            bench.require(target.is_relative_to(out) and bench.rf.file_hash(target) == digest, 'Changed/missing diagnostic file: '+name)
    return dict(directory=out, provenance=provenance, cases=pd.read_csv(out/'cases.csv'),
        metrics=pd.read_csv(out/'metrics.csv'), mobile=pd.read_csv(out/'mobilenet_summary.csv'),
        frames=bench.data.load_manifest(out/('evaluation_frames.csv' if (out/'evaluation_frames.csv').is_file() else 'selected_frames.csv')),
        whole_metrics=pd.read_csv(out/('whole_video_metrics.csv' if (out/'whole_video_metrics.csv').is_file() else 'metrics.csv')))


def _write_readme(out,cases,overview):
    lines = ['# Difficult validation videos','',
        'Twelve distinct clips: two per difficulty. Geometry is not a true visibility, age or occlusion label. Low-light classification is a sampled photometric proxy. Cases prefer high MobileNet error, so this is diagnostic selection, not an unbiased test score.','',
        'SM/CR main statistics use exact low-overlap frame subsets, not the whole video. SM: 1–2 GT boxes, no positive box intersections, and a small target away from image edges. CR: 3+ GT boxes with no positive intersections. Other categories retain all native scored video frames. Whole-video statistics are saved separately in whole_video_metrics.csv.','',
        'All statistics cover frozen scored frames only. The viewer loads the same case subset; optional raw context outside it has no loaded labels or predictions. No interpolated labels or predictions are created. Previous mixed examples remain in difficult_video_cases_v1.','',
        'MobileNet counts use its selected confidence (0.90 for this run). Other models use their own selected thresholds. The 0.20 equal-source mean FP/frame budget is illustrative and does not apply independently to each video. AP uses all saved low-score predictions, not just the displayed threshold.','',
        '| Case | Difficulty | Source video | Scored frames | MobileNet recall | FP/frame | Hard-object recall |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for row in overview.to_dict('records'):
        value=lambda x:'—' if pd.isna(x) else f'{x:.1f}%'
        lines.append(f'| {row["case_id"]} | {row["difficulty_label"]} | {row["native_video_id"]} | {row["scored_frames"]} | {value(row["recall_pct"])} | {row["FP_per_frame"]:.3f} | {value(row["hard_recall_pct"])} |')
    lines += ['', 'For empty-frame cases use empty_alarm_pct and empty_FP_per_frame; hard-object recall is undefined. Low hard-object support (<30 box observations) is flagged. Adjacent frames and related clips are correlated.', '',
        'Open the notebook section 12A to inspect the cases with video_pipeline.viewer. The viewer supports full raw context with honest missing-annotation/prediction coverage, exact shared-frame navigation, FN/FP jumps, crops, screenshots and clip exports.', '',
        'BG01 frame 29 contains apparent animal/body-part content despite no native GT boxes. Its unmatched predictions require annotation review before being called background mistakes. LL01 is visibly monochrome night footage; zero recall at a strict threshold is compatible with nonzero AP.','',
        'Files: cases.csv (IDs, paths, timestamps and selection evidence); mobilenet_summary.csv; metrics.csv (case subsets); whole_video_metrics.csv (all native scored frames); evaluation_frames.csv (exact assessed frames); selected_frames.csv (all available case-video scored frames); predictions/; inventories; provenance.json.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def viewer_inputs(report, case_id, *, full_context=True, selected_thresholds=True):
    """Frame-indexed viewer inputs; unscored context gets no GT or predictions."""
    from .viewer import dataset_from_manifest, prediction_source_from_records
    cases = report['cases'].set_index('case_id')
    bench.require(case_id in cases.index, 'Unknown case ID: '+str(case_id))
    case = cases.loc[case_id]
    scored = report['frames'].loc[report['frames'].video_id.eq(case.video_id)].sort_values('centre_frame')
    # This is detector review: do not manufacture/reuse ambiguous tracking IDs or actions.
    rows = scored[['video_id','video_path','centre_frame','width','height','split','gt_boxes']].to_dict('records')
    if full_context:
        lookup = {r['centre_frame']:r['gt_boxes'] for r in rows}
        first = rows[0]
        rows = [dict(video_id=first['video_id'],video_path=first['video_path'],centre_frame=f,
                     width=first['width'],height=first['height'],split='val',gt_boxes=lookup.get(f))
                for f in range(int(case.source_frames))]
    dataset = dataset_from_manifest(rows,class_names={0:'chimpanzee'})
    actual = dataset.info[case.video_id]
    bench.require(actual['count'] == int(case.source_frames), 'Source frame count changed')
    bench.require(abs(actual['fps']-case.fps) < .02, 'Source FPS differs from frozen metadata')
    sources, names = {}, {}
    for key, files in report['provenance']['prediction_files'].items():
        payload = compat.read(report['directory']/files[case_id])
        records = payload['records']
        threshold = float(report['provenance']['config']['confidence'][key])
        name = MODEL_LABELS.get(key,key)
        if selected_thresholds:
            name += f' ≥{threshold:.2f}'
            filtered = []
            for record in records:
                keep = [(b,s) for b,s in zip(record['pred_boxes'],record['scores'],strict=True) if s >= threshold]
                filtered.append(dict(record,pred_boxes=[b for b,_ in keep],scores=[s for _,s in keep]))
            records = filtered
        sources[name] = prediction_source_from_records(records,name=name,kind='detector',
            frame_manifest=scored,class_names={0:'chimpanzee'},metadata=dict(payload['metadata'],
                score_floor=threshold if selected_thresholds else report['provenance']['config'].get('min_score',.001),
                threshold_mode='per-model selected, prefiltered' if selected_thresholds else 'common slider; exploratory'))
        names[key] = name
    return dataset,sources,names


class DifficultVideoReview:
    """Case selector around video_pipeline.viewer; one decoder, no inference."""
    def __init__(self, report, *, video_case=None, full_context=False, display_width=1120):
        import ipywidgets as W
        self.W = W
        self.report = report if isinstance(report,dict) else load_report(report)
        self.display_width = display_width
        self.viewer = None;self.source_names = {};self._closed = False
        rows = self.report['cases'].to_dict('records')
        options = [(f'{r["case_id"]} | {r["difficulty_label"]} | {r["native_video_id"]}',r['case_id']) for r in rows]
        self.case_select = W.Dropdown(description='Case',options=options,value=video_case or rows[0]['case_id'],
                                     layout=W.Layout(width='100%'))
        self.mode = W.Dropdown(description='Scores',options=[('Reported per-model thresholds','selected'),
            ('Common confidence slider (explore)','common')],value='selected',layout=W.Layout(width='420px'))
        self.context = W.Checkbox(description='Allow raw context outside case subset',value=full_context,indent=False)
        self.info = W.HTML();self.stats = W.HTML();self.panel = W.VBox()
        previous = W.Button(description='Previous case');next_case = W.Button(description='Next case')
        previous.on_click(lambda _:self._step(-1));next_case.on_click(lambda _:self._step(1))
        details = W.Accordion(children=[self.stats],titles=('Saved statistics at reported thresholds',),selected_index=None)
        self.ui = W.VBox([self.case_select,W.HBox([previous,next_case]),
            W.HBox([self.mode,self.context],layout=W.Layout(flex_flow='row wrap')),self.info,details,self.panel])
        for widget in (self.case_select,self.mode,self.context):widget.observe(self._open,names='value')
        self._open()

    def _open(self, change=None):
        if self._closed:return
        from .viewer import compare_video
        left,right = 'ground_truth','fasterrcnn_mobile'
        if self.viewer is not None:
            reverse = {v:k for k,v in self.source_names.items()}
            left = reverse.get(self.viewer.controls['left'].value,self.viewer.controls['left'].value)
            right = reverse.get(self.viewer.controls['right'].value,self.viewer.controls['right'].value)
            self.viewer.close()
        case_id = self.case_select.value
        case = self.report['cases'].set_index('case_id').loc[case_id]
        selected = self.mode.value == 'selected'
        dataset,sources,self.source_names = viewer_inputs(self.report,case_id,
            full_context=self.context.value,selected_thresholds=selected)
        left = self.source_names.get(left,left);right = self.source_names.get(right,right)
        self.viewer = compare_video(dataset=dataset,sources=sources,video_id=case.video_id,
            left=left,right=right,confidence=0 if selected else .5,hold_max=0,
            display_width=self.display_width,output_dir=self.report['directory']/'viewer_exports')
        self.viewer.configure(show_ids=False,show_actions=False,show_scores=True,diagnostic_overlay=True)
        if selected:
            # Each detector has its own saved threshold, avoiding an unfair common score cutoff.
            self.viewer.controls['confidence'].disabled = True
            self.viewer.controls['confidence'].layout.display = 'none'
        self.viewer.seek(int(case.recommended_frame))
        self.panel.children = (self.viewer.ui,)
        text = (f'<b>{html.escape(case_id)} · {html.escape(case.native_video_id)}</b><br>'
            f'{html.escape(case.component_uid)} | {case.fps:g} FPS | {case.video_seconds:.2f} s | '
            f'{int(case.scored_frames)} assessed / {int(case.get("available_scored_frames",case.scored_frames))} native scored / '
            f'{int(case.source_frames)} source frames. '
            f'Starts at source frame {int(case.recommended_frame)} ({case.recommended_seconds:.2f} s).<br>')
        text += ('Reported per-model thresholds are applied before display. ' if selected else
                 'Exploratory common-threshold view; saved tables retain their explicitly named operating points. ')
        text += html.escape(str(case.get('evaluation_rule','All native scored video frames')))+'. '
        text += 'Outside the assessed subset, raw context has no loaded GT/predictions; native annotations may exist but are excluded here. Use watch-original for continuous motion. Whole-video statistics are saved separately.'
        self.info.value = text
        stats = self.report['metrics'].loc[self.report['metrics'].case_id.eq(case_id) &
            self.report['metrics'].operating_point.eq('selected'),
            ['model','confidence','AP50_95','recall_pct','precision_pct','TP','FP','FN','FP_per_frame','hard_recall_pct','empty_alarm_pct']]
        self.stats.value = stats.to_html(index=False,na_rep='—',float_format=lambda x:f'{x:.2f}')

    def _step(self, amount):
        ids = [v for _,v in self.case_select.options]
        index = max(0,min(len(ids)-1,ids.index(self.case_select.value)+amount))
        self.select_case(ids[index])

    def select_case(self, case_id):
        bench.require(not self._closed,'Review viewer is closed')
        bench.require(case_id in self.report['cases'].case_id.values,'Unknown case ID')
        if self.case_select.value == case_id:
            self.viewer.seek(int(self.report['cases'].set_index('case_id').loc[case_id,'recommended_frame']))
        else:self.case_select.value = case_id
        return self

    def show_model(self, model):
        name = self.source_names[model]
        self.viewer.configure(left='ground_truth',right=name,diagnostic_source=name)
        return self

    def compare_models(self, left, right):
        self.viewer.configure(left=self.source_names[left],right=self.source_names[right],
                              diagnostic_source=self.source_names[right])
        return self

    def close(self):
        if self._closed:return
        self._closed = True
        if self.viewer is not None:self.viewer.close()
        for widget in (self.case_select,self.mode,self.context):widget.unobserve(self._open,names='value')
        self.ui.close()
