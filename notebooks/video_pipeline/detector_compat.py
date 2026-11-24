"""Checked, non-destructive imports and explicit cross-GPU continuations.

The original detector_benchmark.py and all source model directories stay intact.
Only byte-identical code or its exact LF/CRLF representation is accepted. This
module does not provide a general switch to ignore incompatible fingerprints.
"""
from __future__ import annotations

from copy import deepcopy
from functools import partial
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from . import detector_benchmark as bench
from . import detector_reference as reference


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def hash_forms(path):
    raw=Path(path).read_bytes()
    lf=raw.replace(b'\r\n',b'\n')
    return {name:hashlib.sha256(value).hexdigest()
            for name,value in [('exact',raw),('LF',lf),('CRLF',lf.replace(b'\n',b'\r\n'))]}


def checked_code(identity):
    """Reproduce the recorded byte fingerprint without changing any source file."""
    module=Path(bench.__file__)
    checks={}
    recorded={'detector_benchmark':identity['helper_sha256'],**identity['dependencies']}
    expected={'detector_benchmark','comparison','detection','pilot','rfdetr_baseline','rfdetr_merged_data'}
    bench.require(set(recorded)==expected,'Unexpected code dependency inventory')
    for name,fingerprint in recorded.items():
        variants=hash_forms(module.with_name(name+'.py'))
        matches=[kind for kind,value in variants.items() if value==fingerprint]
        bench.require(matches,f'{name}: source differs beyond verified LF/CRLF line endings')
        checks[name]='exact' if 'exact' in matches else 'line_endings_only'
    return checks


def pool_fingerprint(rows):
    return bench.rf.digest(rows.drop(columns=['image_path','video_path']).to_dict('records'))


def audit_model(source,key,rows,pin,config):
    """Read-only audit. A changed master is accepted only for the same task pool."""
    source=Path(source).resolve()
    if key=='rfdetr_small' and reference.checkpoint(source).is_file():
        result=reference.audit(source,key,rows,pin,config)
        result['compatibility_helper_sha256']=bench.rf.file_hash(__file__)
        return result
    identity=read(source/'run_config.json')
    status=read(source/'status.json')
    signature=bench.rf.digest(identity)
    bench.require(identity['key']==key and identity['model']==bench.MODELS[key], 'Model configuration mismatch: '+key)
    bench.require(identity['config']==config,'Training settings differ: '+key)
    bench.require(status['signature']==signature,'Run configuration and status signature disagree: '+key)
    code=checked_code(identity)
    expected=pin['dataset'];actual=identity['dataset']['dataset']
    required=('schema_version','protocol_name','split_sha256','sources','annotation_policy',
              'recording_unit','panaf_train_gap_seconds','selected_frames_sha256','available_counts','validation')
    for field in required:
        bench.require(actual.get(field)==expected.get(field),'Dataset task/split differs: '+field)
    bench.require(pool_fingerprint(rows)==actual['selected_frames_sha256'],'Actual frame/box pool fingerprint differs')
    bench.require(set(rows.split)=={'train','val'},'Development pool must contain train/val only')
    train=rows.loc[rows.split.eq('train')];val=rows.loc[rows.split.eq('val')]
    bench.require(set(train.component_uid).isdisjoint(val.component_uid),'Recording component crosses train/validation')
    bench.require(identity['runtime']['packages']==bench.runtime()['packages'],'Package versions differ; review separately')
    bench.require(identity['protocol']=='controlled_square_resize_flip_native_loss_live_weights_no_ema_v1','Unknown training protocol')
    best=source/'best.pt'
    bench.require(best.is_file(),'Selected checkpoint missing: '+key)
    stages=[dict(start_epoch=1,end_epoch=status['completed_epochs'],runtime=identity['runtime'])]
    migration=source.parent.parent/'migration_manifest.json'
    corrections=source.parent.parent/'training_corrections.json'
    if migration.is_file():
        manifest=read(migration)
        bench.require(manifest['derived_signature']==signature,'Migration provenance/configuration mismatch')
        stages=[dict(start_epoch=1,end_epoch=manifest['parent_completed_epochs'],runtime=manifest['parent_runtime'])]
        if status['completed_epochs']>manifest['parent_completed_epochs']:
            stages.append(dict(start_epoch=manifest['parent_completed_epochs']+1,
                end_epoch=status['completed_epochs'],runtime=identity['runtime']))
    return dict(model=key,source=str(source),signature=signature,code_checks=code,training_stages=stages,
                completed_epochs=status['completed_epochs'],status=status['status'],best_epoch=status['best_epoch'],
                best_sha256=bench.rf.file_hash(best),config_sha256=bench.rf.file_hash(source/'run_config.json'),
                source_training_runtime=identity['runtime'],current_runtime=bench.runtime(),
                equivalent_task_pool=True,full_master_identity_equal=actual==expected,
                training_corrections=read(corrections) if corrections.is_file() else None,
                compatibility_helper_sha256=bench.rf.file_hash(__file__))


def audit_sources(sources,rows,pin,config):
    return {key:audit_model(path,key,rows,pin,config) for key,path in sources.items()}


def audit_table(audits):
    return pd.DataFrame([dict(model=key,status=a['status'],completed_epochs=a['completed_epochs'],
        best_epoch=a['best_epoch'],code=a.get('code_description',
            'exact' if all(v=='exact' for v in a['code_checks'].values()) else 'LF/CRLF equivalent'),
        task_pool='verified',training_GPU=' -> '.join(dict.fromkeys(s['runtime']['device'] for s in a['training_stages'])))
        for key,a in audits.items()])


def dashboard(analysis_root,audits,*,fp_budget=.2):
    """Add training provenance to the existing report without claiming matched speed."""
    frame=bench.dashboard(analysis_root,fp_budget=fp_budget)
    frame=frame.loc[frame.model.isin(audits)].copy()
    frame['training_GPU']=frame.model.map({k:' -> '.join(dict.fromkeys(s['runtime']['device']
        for s in a['training_stages'])) for k,a in audits.items()})
    frame['mixed_GPU_training']=frame.model.map({k:len({s['runtime']['device'] for s in a['training_stages']})>1
        for k,a in audits.items()})
    frame['training_time_note']='Recorded cost on each training GPU; use local common latency for speed comparison'
    frame['comparison_role']=frame.model.map({k:a.get('comparison_role','comparison_suite') for k,a in audits.items()})
    frame['training_recipe']=frame.model.map({k:a.get('training_recipe_label','controlled native-loss recipe') for k,a in audits.items()})
    frame.to_csv(Path(analysis_root)/'comparison.csv',index=False)
    return frame


def report_directory(source,analysis_root,key,audit):
    """Derived reports never overwrite input checkpoints, configuration or reports."""
    source=Path(source).resolve();analysis_root=Path(analysis_root).resolve()
    target=analysis_root/'models'/key
    bench.require(not target.is_relative_to(source) and not source.is_relative_to(target),
                  'Analysis directory must be separate from the source model directory')
    if (target/'import_audit.json').is_file():
        previous=read(target/'import_audit.json')
        bench.require(previous['best_sha256']==audit['best_sha256'] and previous['signature']==audit['signature'],
                      'Analysis inputs changed: rerun section 8A/8B to select a new fingerprinted report directory')
    target.mkdir(parents=True,exist_ok=True)
    if audit.get('comparison_role')=='existing_native_reference':
        reference.export_history(source,target,audit)
    else:
        for name in ['history.csv','status.json']:
            if (source/name).is_file():shutil.copy2(source/name,target/name)
    bench.atomic_json(audit,target/'import_audit.json')
    return target


def validate_predictions(records,rows):
    expected={r['sample_id']:r for r in rows.loc[rows.split.eq('val')].to_dict('records')}
    bench.require(len(records)==len(expected),'Prediction cache has incomplete validation coverage')
    actual={r['sample_id']:r for r in records}
    bench.require(len(actual)==len(records) and set(actual)==set(expected),'Missing/duplicate/foreign validation frame')
    for sample,r in actual.items():
        e=expected[sample]
        for key in ['source_id','video_id','centre_frame','component_uid','width','height','gt_boxes']:
            bench.require(r[key]==e[key],f'Cached ground truth/identity differs: {sample}/{key}')
        bench.require(len(r['pred_boxes'])==len(r['scores']),'Unaligned prediction arrays')
        for box,score in zip(r['pred_boxes'],r['scores'],strict=True):
            bench.require(len(box)==4 and all(math.isfinite(v) for v in box) and math.isfinite(score),'Nonfinite prediction')
            x1,y1,x2,y2=box
            bench.require(0<=score<=1 and 0<=x1<x2<=e['width'] and 0<=y1<y2<=e['height'],'Invalid prediction bounds')
    return [actual[r['sample_id']] for r in rows.loc[rows.split.eq('val')].to_dict('records')]


def load_selected(source,key,rows,pin,config,device='cuda'):
    audit=audit_model(source,key,rows,pin,config)
    if audit.get('comparison_role')=='existing_native_reference':
        adapter,path=reference.load(source,config,audit,device)
        return adapter,path,audit
    path=Path(source)/'best.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False)
    bench.require(saved['signature']==audit['signature'] and saved['config']==config,'Checkpoint metadata mismatch')
    bench.require(saved['key']==key and saved['epoch']==audit['best_epoch'],'Selected checkpoint epoch/model mismatch')
    adapter=bench.Adapter(key,config,pretrained=False,device=device)
    adapter.model.load_state_dict(saved['model'],strict=True)
    adapter.model.eval()
    return adapter,path,audit


def evaluate(source,analysis_root,key,rows,pin,config,*,device='cuda',run=False):
    """Validate source caches fully; re-score on CPU without rewriting their identity."""
    source=Path(source);audit=audit_model(source,key,rows,pin,config)
    target=report_directory(source,analysis_root,key,audit)
    val=rows.loc[rows.split.eq('val')].reset_index(drop=True)
    sample_hash=pool_fingerprint(val)
    local_cache=target/'prediction_cache'/f'{audit["best_sha256"]}.json'
    source_cache=source/'validation_predictions.json'
    candidates=[local_cache,source_cache]
    # Continued models may have predictions only in a previous analysis folder.
    candidates+=sorted(Path(analysis_root).parent.glob(
        '*/models/'+key+'/prediction_cache/'+audit['best_sha256']+'.json'))
    records=None
    for cache in dict.fromkeys(candidates):
        if not cache.is_file():continue
        saved=read(cache);identity=saved['identity']
        # A stale parent cache after continued training is retained, never deleted.
        if identity.get('checkpoint')==audit['best_sha256']:
            bench.require(identity['config']==config and identity['samples']==sample_hash,'Prediction cache settings/frames differ')
            bench.require(identity['code'] in hash_forms(Path(bench.__file__)).values(),'Unknown cache implementation')
            if identity.get('reference_adapter')!=audit.get('reference_adapter_sha256'):
                continue  # A new native-reference adapter needs its own predictions.
            records=validate_predictions(saved['records'],rows)
            audit['prediction_cache_source']=str(cache.resolve())
            break
    if records is None and run:
        adapter,_,_=load_selected(source,key,rows,pin,config,device)
        try:records=bench.infer(adapter,val,config)
        finally:
            del adapter;gc.collect()
            if str(device).startswith('cuda'):torch.cuda.empty_cache()
        records=validate_predictions(records,rows)
        bench.atomic_json(dict(identity=dict(checkpoint=audit['best_sha256'],config=config,
            samples=sample_hash,code=bench.rf.file_hash(bench.__file__),
            reference_adapter=audit.get('reference_adapter_sha256')),records=records),local_cache)
        audit['prediction_cache_source']=str(local_cache.resolve())
    if records is None:
        print(key+': no compatible predictions for the selected checkpoint; enable RUN_EVALUATION to create them.')
        return None
    macro,report=bench.scores(records)
    report.append(dict(source='source_macro',frames=len(records),AP50_95=macro))
    pd.DataFrame(report).assign(model=key).to_csv(target/'validation_metrics.csv',index=False)
    pd.DataFrame(bench.recall_diagnostics(records,.5)).to_csv(target/'recall_diagnostics_at_050.csv',index=False)
    sweep=[]
    for threshold in np.arange(.05,1.,.05):
        per=[bench.detection_counts([r for r in records if r['source_id']==s],float(threshold))
             for s in sorted({r['source_id'] for r in records})]
        sweep.append(dict(threshold=float(threshold),macro_recall=float(np.mean([r['recall50'] for r in per])),
            macro_F1=float(np.mean([r['F1_50'] for r in per])),macro_FP_per_frame=float(np.mean([r['FP_per_frame'] for r in per]))))
    pd.DataFrame(sweep).to_csv(target/'confidence_sweep.csv',index=False)
    bench.atomic_json(audit,target/'import_audit.json')
    return records


def benchmark(source,analysis_root,key,rows,pin,config,*,device='cuda',count=100,warmup=10):
    bench.require(count>=5 and warmup>=1,'Use >=5 frames/source and >=1 warmup')
    adapter,path,audit=load_selected(source,key,rows,pin,config,device)
    target=report_directory(source,analysis_root,key,audit)
    pool=rows.loc[rows.split.eq('val')].sort_values(['source_id','sample_id'])
    chosen=pd.concat([g.iloc[np.linspace(0,len(g)-1,min(count,len(g)),dtype=int)] for _,g in pool.groupby('source_id')])
    images=[];disk=[]
    for r in chosen.itertuples():
        start=time.perf_counter()
        with Image.open(r.image_path) as image:images.append(image.convert('RGB').copy())
        disk.append((time.perf_counter()-start)*1000)
    def call(image):
        arr=np.array(image.resize((config['resolution'],)*2,Image.Resampling.BILINEAR),copy=True)
        tensor=torch.from_numpy(arr).permute(2,0,1).float().unsqueeze(0)/255
        with bench.autocast(config,device):return adapter.predict(tensor)
    try:
        for i in range(warmup):call(images[i%len(images)])
        bench.sync(device)
        if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        measured=[]
        for row,image,decode in zip(chosen.to_dict('records'),images,disk,strict=True):
            bench.sync(device);start=time.perf_counter();call(image);bench.sync(device)
            measured.append(dict(source=row['source_id'],sample_id=row['sample_id'],latency_ms=(time.perf_counter()-start)*1000,jpeg_decode_ms=decode))
        hardware=bench.runtime()
        if not str(device).startswith('cuda'):hardware={**hardware,'device':'cpu','gpu_bytes':0}
        result=dict(model=key,checkpoint_sha256=audit['best_sha256'],runtime=hardware,config=config,
            protocol='batch1 eager; PIL resize/tensor/H2D/forward/native postprocess/D2H; JPEG decode separate; no video/tracker/classifier',
            warmup=warmup,count=len(measured),parameters=sum(p.numel() for p in adapter.model.parameters()),
            checkpoint_bytes=path.stat().st_size,peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0,
            mean_ms=float(np.mean([r['latency_ms'] for r in measured])),p50_ms=float(np.median([r['latency_ms'] for r in measured])),
            p95_ms=float(np.percentile([r['latency_ms'] for r in measured],95)),source_training_runtime=audit['source_training_runtime'])
        bench.require(bench.rf.file_hash(path)==audit['best_sha256'],'Checkpoint changed during benchmark')
        pd.DataFrame(measured).to_csv(target/'latency_frames.csv',index=False)
        bench.atomic_json(result,target/'benchmark.json')
        return result
    finally:
        del adapter;gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()


def prepare_migration(source,migration_root,key,rows,pin,config,weight):
    """Create a derivative recovery checkpoint; never edit the parent signature."""
    source=Path(source).resolve();migration_root=Path(migration_root).resolve()
    bench.require(key=='fasterrcnn_mobile','This migration cell is scoped to MobileNet')
    bench.require(not migration_root.is_relative_to(source),'Migration must be outside the parent model directory')
    audit=audit_model(source,key,rows,pin,config)
    parent_last=source/'last.pt';parent_best=source/'best.pt'
    bench.require(parent_last.is_file(),'Full recovery checkpoint is required, not just best weights')
    parent_hash=bench.rf.file_hash(parent_last)
    identity=bench.model_identity(key,config,pin,weight)
    original_identity=read(source/'run_config.json')
    bench.require(identity['weight_sha256']==original_identity['weight_sha256'],'Released initialization differs')
    manifest_path=migration_root/'migration_manifest.json'
    if manifest_path.is_file():
        manifest=read(manifest_path)
        bench.require(manifest['parent_last_sha256']==parent_hash and manifest['parent_best_sha256']==audit['best_sha256'],
                      'Parent checkpoint changed; choose a new continuation name')
        bench.require(manifest['derived_identity']==identity,'Continuation environment/settings changed')
        bench.require((migration_root/'models'/key/'last.pt').is_file(),'Incomplete migration; preserve/review it before retrying')
        return manifest
    bench.require(not migration_root.exists(),'Continuation directory already exists without a valid manifest; choose a new name')
    latest=torch.load(parent_last,map_location='cpu',weights_only=False)
    best=torch.load(parent_best,map_location='cpu',weights_only=False)
    for payload in [latest,best]:
        bench.require(payload['signature']==audit['signature'],'Parent checkpoint/configuration signature mismatch')
    bench.require(best['config']==config and best['key']==key,'Best checkpoint settings mismatch')
    bench.require(not latest['finished'],'This run already finished; continuation is unnecessary')
    needed={'model','optimizer','scheduler','scaler','rng','history','completed','best','bad','reference','finished'}
    bench.require(needed<=set(latest),'Full recovery state is incomplete')
    bench.require([h['epoch'] for h in latest['history']]==list(range(1,latest['completed']+1)),'Non-contiguous recovery history')
    bench.require(latest['completed']==audit['completed_epochs'] and best['epoch']==audit['best_epoch'],'Stale sidecar/checkpoint epoch')
    signature=bench.rf.digest(identity)
    derived=deepcopy(latest);derived['signature']=signature
    derived_best=deepcopy(best);derived_best['signature']=signature
    if derived.get('best_on_commit') is not None:derived['best_on_commit']['signature']=signature
    manifest=dict(schema=1,model=key,parent_source=str(source),parent_signature=audit['signature'],
        parent_last_sha256=parent_hash,parent_best_sha256=audit['best_sha256'],
        parent_config_sha256=audit['config_sha256'],parent_completed_epochs=latest['completed'],
        parent_best_epoch=best['epoch'],parent_bad_checks=latest['bad'],parent_reference=latest['reference'],
        parent_scheduler=latest['scheduler'],parent_runtime=original_identity['runtime'],
        derived_identity=identity,derived_signature=signature,code_checks=audit['code_checks'],
        compatibility_helper_sha256=bench.rf.file_hash(__file__),
        note='Explicit derived checkpoint identity for audited equivalent code and a recorded hardware change; parent files unchanged.')
    bench.require(bench.rf.file_hash(parent_last)==parent_hash and bench.rf.file_hash(parent_best)==audit['best_sha256']
                  and bench.rf.file_hash(source/'run_config.json')==audit['config_sha256'],
                  'Parent files changed during migration preparation; retry after training stops')
    target=migration_root/'models'/key;target.mkdir(parents=True)
    # Retain small original records verbatim alongside the untouched source weights.
    originals=migration_root/'parent_metadata';originals.mkdir()
    for name in ['run_config.json','status.json','history.csv']:
        if (source/name).is_file():shutil.copy2(source/name,originals/name)
    bench.atomic_json(identity,target/'run_config.json')
    bench.atomic_save(derived_best,target/'best.pt')
    bench.atomic_save(derived,target/'last.pt')
    pd.DataFrame(latest['history']).to_csv(target/'history.csv',index=False)
    status={**read(source/'status.json'),'signature':signature,'status':'interrupted'}
    bench.atomic_json(status,target/'status.json')
    bench.atomic_json(manifest,manifest_path)
    return manifest


def _empty_roi_safe_loss(native_loss,stats,class_logits,box_regression,labels,regression_targets):
    """Empty sampled RoIs contribute zero; all nonempty batches use the native loss.

    Torchvision appends ground-truth boxes before sampling, so a valid foreground
    target would supply an RoI. This branch requires every sampled target tensor
    and both prediction tensors to be empty. The RPN losses remain untouched.
    """
    if (labels and class_logits.shape[0]==0 and box_regression.shape[0]==0
            and all(label.numel()==0 for label in labels)
            and all(target.numel()==0 for target in regression_targets)):
        stats['empty_roi_batches']+=1
        if stats['empty_roi_batches']==1:
            print('Empty background RoIs: zero RoI losses; native RPN background loss retained.')
        # Empty sums are differentiable zeros, with zero gradients for the RoI head.
        return class_logits.sum(),box_regression.sum()
    return native_loss(class_logits,box_regression,labels,regression_targets)


def resume_migration(migration_root,key,rows,pin,config,weight,*,device='cuda',session_hours=2.,stop_after=None):
    """Resume MobileNet with the empty-RoI correction scoped to this call only."""
    from torchvision.models.detection import roi_heads

    bench.require(key=='fasterrcnn_mobile','This corrected continuation is scoped to MobileNet')
    migration_root=Path(migration_root)
    manifest=read(migration_root/'migration_manifest.json')
    bench.require(manifest['derived_identity']==bench.model_identity(key,config,pin,weight),
                  'Continuation identity changed; preserve this run and choose a new migration')
    correction_path=migration_root/'training_corrections.json'
    correction=read(correction_path) if correction_path.is_file() else dict(
        schema=1,correction='mobilenet_empty_roi_loss_v1',sessions=[])
    bench.require(correction['schema']==1 and correction['correction']=='mobilenet_empty_roi_loss_v1',
                  'Unknown continuation correction record')
    session=dict(start_completed_epoch=bench.state(migration_root,key)['completed_epochs'],
        helper_sha256=bench.rf.file_hash(__file__),empty_roi_batches=0,outcome='running')
    correction['sessions'].append(session)
    bench.atomic_json(correction,correction_path)
    guarded_loss=partial(_empty_roi_safe_loss,roi_heads.fastrcnn_loss,session)
    try:
        # RoIHeads calls this function only during training. Restore it even on errors.
        with patch.object(roi_heads,'fastrcnn_loss',guarded_loss):
            result=bench.fit(migration_root,key,rows,pin,config,weight,device=device,
                             session_hours=session_hours,stop_after=stop_after)
        session['outcome']=result['status']
        return result
    except BaseException as error:
        session['outcome']=type(error).__name__
        session['error']=str(error)
        raise
    finally:
        # Keep stages separate: summing mixed-GPU timing is not a single-GPU speed claim.
        current=bench.state(migration_root,key)
        session['end_completed_epoch']=current.get('completed_epochs',session['start_completed_epoch'])
        bench.atomic_json(correction,correction_path)
        bench.atomic_json(dict(model=key,parent_epochs=[1,manifest['parent_completed_epochs']],
            parent_runtime=manifest['parent_runtime'],continuation_start_epoch=manifest['parent_completed_epochs']+1,
            continuation_completed_epoch=current.get('completed_epochs',manifest['parent_completed_epochs']),
            continuation_runtime=bench.runtime()),migration_root/'execution_stages.json')
