"""PanAf500 chimp-only Cleanlab: Stage 1 stops; Stage 2 requires explicit approval.

Default: inspect, resume frozen features/fresh grouped heads, threshold sweep, STOP.
--analyse-only: reuse saved OOF; never load PriVi or retrain.
--analyse-only --frac-noise X: evaluate explicitly requested extra fraction, STOP.
--generate-review --frac-noise 0.1375: approved Stage 2; saved computations only.
--check-review: read-only completion checker; no computations or CSV changes.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import csv, gc, hashlib, inspect, io, json, math, os
from pathlib import Path
import sys, threading, time, warnings, random, subprocess

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
RAW=PROJECT/'data/PanAf500'
CHIMP=PROJECT/'data/PanAf500_chimp'
CHECKPOINT=PROJECT/'notebooks/work/shared_privi/privi_original_with_epoch.pth'
CHECKPOINT_SHA='7e2b918d679a3c7e5c09976e61248b0cf98d63ea0507e00401ff04204bdf7211'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(PROJECT))
import cv2
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
    precision_recall_fscore_support, confusion_matrix, log_loss, accuracy_score)
import sklearn, cleanlab
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from notebooks.video_pipeline.video import sample_frame_indices, crop_rgb_frames, preprocess_frames_for_privi

NAMES=['walking','standing','sitting','climbing_up','hanging','climbing_down',
       'running','camera_interaction','sitting_on_back']
SEED=20261028
FRACS=[1.,.5,.25,.1,.05,.025,.01,.005,.002,.001,.0005]
FILTER=dict(filter_by='prune_by_noise_rate',min_examples_per_class=1,n_jobs=1,verbose=False)
SETTINGS=dict(seed=SEED,folds=4,epochs=60,batch_size=128,lr=.001,weight_decay=.001,
    head='LayerNorm(1024) -> Linear(1024,9)',loss='unweighted CrossEntropyLoss',activation='softmax',
    calibration=False,early_stopping=False,tuning=False,
    unit='derived non-overlapping <=64-frame native consecutive track/action clip',
    frames=16,resolution=224,context_scale=1.25,
    crop='enclosing union of all native target boxes in the clip, then expand/clip for tensors only',
    sampling='16 uniformly spaced real annotated frames; repeat real frames for short clips',
    gap_policy='break at every missing native track frame or action change; no gap filling',
    wrapper_frames_per_clip=8,feature_layer=23,pooling='mean of tokens',embedding_dim=1024,
    extraction_batch_size=4,extraction_dtype='float16',feature_dtype='float32')
PAPER='https://link.springer.com/article/10.1007/s11263-024-02003-z'
PRIVI_PAPER='https://arxiv.org/html/2511.09675v1'
THREAD=threading.local()
REVIEW_OUTPUTS_ALLOWED=False
REVIEW_DECISIONS=['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE']
EXPECTED_REVIEW_CLASSES={'walking':9,'hanging':6,'running':3,'sitting_on_back':2,
    'climbing_up':2,'standing':2,'camera_interaction':2,'sitting':1}
WORKING_DESCRIPTIONS={
    'walking':'Travelling on foot with a walking gait.',
    'standing':'A stationary standing posture.',
    'sitting':'A stationary seated posture.',
    'climbing_up':'Ascending a structure.',
    'hanging':'Suspended from a support.',
    'climbing_down':'Descending a structure.',
    'running':'Travelling with a running gait.',
    'camera_interaction':'Interacting with the camera.',
    'sitting_on_back':'The passenger sitting on another ape\'s back; the target is not the carrier.'}


def need(ok,message):
    if not ok:raise RuntimeError(message)


def log(message):print(f'[{datetime.now().astimezone().isoformat(timespec="seconds")}] {message}',flush=True)


def out(name):
    p=(ROOT/name).resolve()
    need(p.is_relative_to(ROOT) and p!=ROOT,'Output outside experiment refused')
    need(REVIEW_OUTPUTS_ALLOWED or 'review' not in p.relative_to(ROOT).parts,'Stage 1 must not create review files/folders')
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(name,rows,fields=None):
    with out(name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def write_json(name,value):
    p=out(name);q=p.with_name(p.name+'.partial')
    q.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');q.replace(p)


def write_npz(name,**arrays):
    p=out(name);q=p.with_name(p.name+'.partial')
    with q.open('wb') as f:np.savez_compressed(f,**arrays)
    q.replace(p)


def guard():
    h=hashlib.sha256();count=0;critical={}
    for base,dirs,files in os.walk(PROJECT):
        dirs[:]=sorted(d for d in dirs if d not in ('.git','.venv','__pycache__','.pytest_cache')
                       and (Path(base)/d).resolve()!=ROOT)
        for name in sorted(files):
            p=Path(base)/name;st=p.stat();rel=p.relative_to(PROJECT).as_posix();count+=1
            entry=[st.st_size,st.st_mtime_ns]
            h.update(json.dumps([rel,*entry]).encode())
            if rel.startswith(('data/PanAf500/','data/PanAf500_chimp/','data_quality/chimpact_cleanlab_redo/')):
                critical[rel]=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
    return dict(outside_file_count=count,outside_metadata_digest=h.hexdigest(),byte_hashed_inputs=critical)


def native_runs(observations):
    ordered=sorted(observations,key=lambda r:r['frame_id']);runs=[]
    need(len({r['frame_id'] for r in ordered})==len(ordered),'Duplicate same-ID/frame native detection')
    for r in ordered:
        if not runs or r['frame_id']!=runs[-1][-1]['frame_id']+1 or r['label']!=runs[-1][-1]['label']:runs.append([])
        runs[-1].append(r)
    return runs


def windows(run):return [run[i:i+64] for i in range(0,len(run),64)]


def inspect_data(meta,snapshot):
    stats={};all_videos={};rows=[];species=Counter();schema=Counter();track_species=defaultdict(set)
    groups=defaultdict(list);oob=0;jumps=[];native_keys=set();derived_keys=set();all_actions=set()
    for split in ['train','validation','test']:
        actions=Counter();tracks_set=set();frame_count=with_chimps=chimp_videos=run_count=0
        raw_paths=sorted((RAW/'annotations'/split).glob('*.json'))
        filtered={p.stem:p for p in (CHIMP/'annotations'/split).glob('*.json')};seen_filtered=set()
        for path in raw_paths:
            d=load_json(path);video=d['video'];need(video==path.stem and video not in all_videos,'Repeated/wrong native video ID')
            vp=RAW/'videos'/f'{video}.mp4';need(vp.is_file(),'Missing original video')
            cap=cv2.VideoCapture(str(vp));need(cap.isOpened(),'Source video cannot open')
            fps=float(cap.get(cv2.CAP_PROP_FPS));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
            need(fps>0 and total>0 and width>0 and height>0,'Invalid native video header')
            video_sha=snapshot['byte_hashed_inputs'][vp.relative_to(PROJECT).as_posix()]['sha256'];groups[video_sha].append((video,split))
            fd=load_json(filtered[video]) if video in filtered else None
            if fd is not None:
                seen_filtered.add(video)
                need(fd['video']==video and len(fd['annotations'])==len(d['annotations']),'Raw/filtered frame count differs')
                need((PROJECT/fd['source_video_path']).resolve()==vp.resolve(),'Filtered reference is not native video')
            tracks=defaultdict(list);frame_ids=set();nchimp=ngorilla=0
            for position,f in enumerate(d['annotations']):
                fid=f['frame_id'];need(type(fid) is int and 1<=fid<=total and fid not in frame_ids,'Invalid native frame ID')
                frame_ids.add(fid);expected=[];frame_track=set()
                for index,a in enumerate(f['detections']):
                    schema[','.join(sorted(a))]+=1;sp=a.get('species');species[sp]+=1
                    need(sp in ['chimpanzee','gorilla'],'Unknown species; no appearance guess allowed')
                    track_species[(video,a.get('ape_id'))].add(sp)
                    if sp=='gorilla':ngorilla+=1;continue
                    nchimp+=1;expected.append(a);label=a.get('behaviour');all_actions.add(label)
                    need(isinstance(label,str) and label in NAMES,'Missing/unknown/non-single native behaviour')
                    ape=a.get('ape_id');need(type(ape) is int and ape not in frame_track,'Invalid/repeated native ape ID (zero is valid)')
                    frame_track.add(ape);box=a['bbox']
                    need(len(box)==4 and np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1],'Invalid native XYXY bbox')
                    need(box[2]>0 and box[3]>0 and box[0]<width and box[1]<height,'Native box entirely outside video')
                    oob+=int(box[0]<0 or box[1]<0 or box[2]>width or box[3]>height)
                    native_keys.add((split,video,fid,index));actions[label]+=1;tracks_set.add((video,ape))
                    tracks[ape].append(dict(frame_id=fid,index=index,label=label,bbox=box))
                with_chimps+=bool(expected)
                if fd is not None:
                    actual=fd['annotations'][position]
                    need(actual['frame_id']==fid and actual['detections']==expected,'Raw/filtered chimp annotations disagree')
                    need(actual['frame_contains_gorilla']==any(a['species']=='gorilla' for a in f['detections']),'Species context flag mismatch')
                    derived_keys.update((split,video,fid,i) for i,a in enumerate(f['detections']) if a['species']=='chimpanzee')
            need((fd is not None)==(nchimp>0),'Wrong chimp-only retained/excluded source')
            frame_count+=len(frame_ids);chimp_videos+=int(nchimp>0)
            all_videos[video]=dict(split=split,frames=total,fps=fps,duration_seconds=total/fps,width=width,height=height,
                chimp_instances=nchimp,gorilla_instances=ngorilla,sha256=video_sha)
            for ape,obs in sorted(tracks.items()):
                runs=native_runs(obs);run_count+=len(runs)
                for a,b in zip(obs,obs[1:]):
                    if b['frame_id']==a['frame_id']+1:
                        delta=math.hypot((a['bbox'][0]+a['bbox'][2]-b['bbox'][0]-b['bbox'][2])/2,
                                         (a['bbox'][1]+a['bbox'][3]-b['bbox'][1]-b['bbox'][3])/2)
                        if delta>math.hypot(width,height)*.25:jumps.append(dict(video=video,split=split,ape_id=ape,frame_index=b['frame_id']-1))
                if split!='train':continue
                for run in runs:
                    run_id=f'{video}__ape{ape}__run{run[0]["frame_id"]:06d}_{run[-1]["frame_id"]:06d}'
                    for window in windows(run):
                        start=window[0]['frame_id'];end=window[-1]['frame_id'];anchor=window[(len(window)-1)//2]
                        need(len(window)==end-start+1 and len({r['label'] for r in window})==1,'Mixed/gapped target clip')
                        boxes=np.asarray([r['bbox'] for r in window]);union=[float(boxes[:,0].min()),float(boxes[:,1].min()),float(boxes[:,2].max()),float(boxes[:,3].max())]
                        rows.append(dict(sample_id=f'PanAf500__train__{video}__ape{ape}__f{start:06d}_{end:06d}',split='train',
                            video=video,group_id=video_sha,track_id=ape,run_id=run_id,source_video_path=str(vp),
                            source_annotation=str(path),filtered_annotation=str(filtered[video]),
                            start_frame_index=start-1,end_frame_index=end-1,frame_index=anchor['frame_id']-1,
                            source_frame_id=anchor['frame_id'],source_detection_index=anchor['index'],
                            timestamp_seconds=(anchor['frame_id']-1)/fps,source_fps=fps,annotated_instances=len(window),
                            original_action=anchor['label'],model_class_index=NAMES.index(anchor['label']),
                            native_numeric_action_id='',anchor_bbox_xyxy=json.dumps(anchor['bbox']),union_bbox_xyxy=json.dumps(union),fold=-1))
        need(seen_filtered==set(filtered),'Unmatched filtered annotation file')
        stats[split]=dict(source_videos=len(raw_paths),chimp_videos=chimp_videos,annotated_frames=frame_count,
            frames_with_chimps=with_chimps,chimp_instances=sum(actions.values()),native_video_local_tracks=len(tracks_set),
            consecutive_action_runs=run_count,behaviours=dict(actions))
    need(native_keys==derived_keys and set(all_actions)==set(NAMES),'Chimp derivative/native taxonomy differs')
    need(all(len(s)==1 for s in track_species.values()),'Native track species changes; discrepancy requires review')
    need(len(all_videos)==500 and len(rows)==2261 and sum(r['annotated_instances'] for r in rows)==112104,'Unexpected dataset size')
    need(len(list((RAW/'videos').glob('*.mp4')))==500,'Extra/missing source MP4 filenames')
    meta['dataset']=dict(stats=stats,source_videos=all_videos,species_counts=dict(species),schema=dict(schema),
        chimp_derivative_instances=len(derived_keys),gorilla_samples_included=0,unknown_species=0,unknown_behaviours=0,
        multi_label_instances=0,native_numeric_action_ids='Not provided; source stores strings only.',
        model_index_mapping={str(i):name for i,name in enumerate(NAMES)},chimp_out_of_bounds_boxes=oob,
        native_track_jump_candidates=jumps,exact_duplicate_source_groups=[v for v in groups.values() if len(v)>1],
        verified_camera_session_map=False,verified_chimp_lineage=True,training_clips=len(rows),
        covered_training_instances=sum(r['annotated_instances'] for r in rows),
        shorter_than_16_frames=sum(r['annotated_instances']<16 for r in rows),
        one_frame_clips=sum(r['annotated_instances']==1 for r in rows))
    return rows


def folds(rows,meta):
    y=np.asarray([r['model_class_index'] for r in rows],np.int64);g=np.asarray([r['group_id'] for r in rows]);f=np.full(len(y),-1,np.int64)
    support=[];members=[]
    for fold,(train,test) in enumerate(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y,g)):
        need(not set(g[train])&set(g[test]),'Source/exact duplicate group leakage')
        tv={rows[i]['video'] for i in train};hv={rows[i]['video'] for i in test};need(not tv&hv,'Video overlap')
        f[test]=fold;members.append(dict(fold=fold,train_clips=len(train),held_out_clips=len(test),train_videos=sorted(tv),held_out_videos=sorted(hv)))
        for j,name in enumerate(NAMES):
            ix=train[y[train]==j];videos={rows[i]['video'] for i in ix}
            support.append(dict(fold=fold,action=name,model_class_index=j,training_clips=len(ix),positive_training_videos=len(videos),
                                held_out_clips=int((y[test]==j).sum()),supported=len(videos)>=2))
    need((f>=0).all() and all(r['supported'] for r in support),'Insufficient producing-fold class support; cannot invent probabilities')
    for r,fold in zip(rows,f):r['fold']=int(fold)
    meta['fold_membership']=members;meta['class_support']=support
    write_csv('artifacts/samples.csv',rows)
    return y,f


class Reader:
    def __init__(self):self.path=None;self.cap=None;self.cache=OrderedDict()
    def read(self,path,indices):
        if path!=self.path:
            if self.cap is not None:self.cap.release()
            self.cap=cv2.VideoCapture(path);self.path=path;self.cache.clear();need(self.cap.isOpened(),'Feature video cannot open')
        result=[]
        for index in indices:
            if index not in self.cache:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(index));ok,bgr=self.cap.read();need(ok,'Native feature decode failed')
                self.cache[index]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                if len(self.cache)>160:self.cache.popitem(last=False)
            result.append(self.cache[index])
        return np.stack(result)


def prepare(row):
    if not hasattr(THREAD,'reader'):THREAD.reader=Reader()
    indices=[row['start_frame_index']+i for i in sample_frame_indices(row['annotated_instances'],16)]
    rgb=THREAD.reader.read(row['source_video_path'],indices)
    return preprocess_frames_for_privi(crop_rgb_frames(rgb,json.loads(row['union_bbox_xyxy']),context_scale=1.25),image_size=224)


def features(rows,meta):
    need(sha(CHECKPOINT)==CHECKPOINT_SHA,'Frozen checkpoint changed')
    utility_paths=['notebooks/video_pipeline/video.py','notebooks/privi-main/privi/backbones/vjepa.py',
        'notebooks/privi-main/privi/jepa/src/utils/model_loader.py','notebooks/privi-main/privi/jepa/src/models/vision_transformer.py']
    config=dict(settings=SETTINGS,checkpoint=str(CHECKPOINT),checkpoint_sha256=CHECKPOINT_SHA,
        sources={p:sha(PROJECT/p) for p in utility_paths},manifest_sha256=sha(ROOT/'artifacts/samples.csv'),
        extraction_implementation_sha256=hashlib.sha256((inspect.getsource(Reader)+inspect.getsource(prepare)).encode()).hexdigest())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();ids=np.asarray([r['sample_id'] for r in rows])
    x=np.full((len(rows),1024),np.nan,np.float32);path=ROOT/'artifacts/features.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            need(str(z['config_sha256'])==signature and np.array_equal(z['sample_ids'],ids),'Feature resume provenance/row alignment differs')
            x=z['features'].copy();need(x.shape==(len(rows),1024),'Feature dimension mismatch')
    missing=np.flatnonzero(~np.isfinite(x).all(1))
    previous=meta.get('features',{})
    meta['features']=dict(previous,config=config,config_sha256=signature,rows=len(rows),reused_this_run=len(rows)-len(missing),
        missing_this_run=len(missing),frozen=True,
        label_dependence='Native action-run boundaries and enclosing crops depend on original labels/boxes. Revalidate if annotations change.',
        upstream_exposure='Original PriVi checkpoint; prior target/related-data exposure is not certified absent. Supervised OOF video separation does not certify entire upstream pipeline leakage-free.')
    if not len(missing):return x
    need(torch.cuda.is_available(),'CUDA required for frozen PriVi extraction')
    torch.set_num_threads(4);torch.manual_seed(SEED);sys.path.insert(0,str(PROJECT/'notebooks/privi-main'))
    from privi.backbones.vjepa import VJEPA
    captured=io.StringIO();started=time.perf_counter()
    with redirect_stdout(captured),redirect_stderr(captured):
        model=VJEPA(dict(pretrained_path=str(CHECKPOINT),training_mode='frozen',out_layers=[23],dtype='float16',frames_per_clip=8),device='cuda')
    model.eval();model.requires_grad_(False)
    need(model.mixed_precision and model.dtype==torch.float16 and not any(p.requires_grad for p in model.parameters()),'Encoder must be frozen FP16')
    meta['features']['model_loading_seconds']=time.perf_counter()-started
    observed={};hook=model.encoder.blocks[0].attn.qkv.register_forward_hook(lambda module,args,result:observed.update(dtype=str(result.dtype)))
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter();done=0;preprocess_seconds=0.
    log(f'Frozen PriVi: {len(missing)} clips to extract; batch 4; checkpoint hash verified')
    with ThreadPoolExecutor(max_workers=2) as pool,torch.inference_mode():
        for offset in range(0,len(missing),4):
            ix=missing[offset:offset+4];t=time.perf_counter();batch=list(pool.map(prepare,[rows[i] for i in ix]));preprocess_seconds+=time.perf_counter()-t
            with torch.autocast('cuda',dtype=torch.float16):tokens=model(torch.stack(batch).to('cuda'))[23]
            emb=tokens.mean(1).float().cpu().numpy()
            need(observed.get('dtype')=='torch.float16' and emb.shape==(len(ix),1024) and np.isfinite(emb).all(),'Invalid feature/precision')
            x[ix]=emb;done+=len(ix)
            if done%64==0 or done==len(missing):
                write_npz('artifacts/features.npz',sample_ids=ids,features=x,config_sha256=np.asarray(signature))
                elapsed=time.perf_counter()-started;log(f'Features {done}/{len(missing)}; {done/elapsed:.2f} clips/s; ETA {(len(missing)-done)*elapsed/done/60:.1f} min')
    meta['features'].update(extraction_seconds=time.perf_counter()-started,decode_preprocess_seconds=preprocess_seconds,
        attention_dtype=observed['dtype'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    hook.remove();del model;gc.collect();torch.cuda.empty_cache();return x


def head():return nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,9))


def train_oof(x,y,f,rows,meta):
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    device='cuda' if torch.cuda.is_available() else 'cpu';tensor=torch.from_numpy(x).to(device);targets=torch.from_numpy(y).to(device)
    model_path=ROOT/'artifacts/models.pt';states=[];history=[];feature_sha=sha(ROOT/'artifacts/features.npz')
    if model_path.exists():
        saved=torch.load(model_path,weights_only=True,map_location='cpu')
        need(saved['settings']==SETTINGS and saved['native_class_names']==NAMES and saved['feature_sha256']==feature_sha,'Head checkpoint feature/config provenance differs')
        states=saved['states'];history=saved['training_history'];need(len(states)<=4,'Bad producing-model checkpoint')
    p=np.full((len(y),9),np.nan,np.float32)
    for fold in range(4):
        torch.manual_seed(SEED+fold);model=head().to(device);train=np.flatnonzero(f!=fold);held=np.flatnonzero(f==fold)
        if fold<len(states):model.load_state_dict(states[fold]);log(f'Reusing verified producing head {fold+1}/4')
        else:
            optimizer=torch.optim.AdamW(model.parameters(),lr=SETTINGS['lr'],weight_decay=SETTINGS['weight_decay'])
            train_tensor=torch.as_tensor(train,device=device)
            for epoch in range(60):
                model.train();order=torch.randperm(len(train),device=device);losses=[]
                for offset in range(0,len(train),128):
                    ix=train_tensor[order[offset:offset+128]];optimizer.zero_grad(set_to_none=True)
                    loss=nn.functional.cross_entropy(model(tensor[ix]),targets[ix]);loss.backward();optimizer.step();losses.append(float(loss.detach()))
                history.append(dict(fold=fold,epoch=epoch+1,training_loss=float(np.mean(losses))))
            states.append({k:v.detach().cpu() for k,v in model.state_dict().items()})
            torch.save(dict(states=states,settings=SETTINGS,native_class_names=NAMES,feature_sha256=feature_sha,training_history=history),out('artifacts/models.pt'))
            log(f'Fresh head {fold+1}/4: training clips {len(train)}, held-out clips {len(held)}, final training CE {history[-1]["training_loss"]:.4f}')
        model.eval()
        with torch.inference_mode():p[held]=model(tensor[held]).softmax(1).cpu().numpy()
    saved=torch.load(model_path,weights_only=True,map_location='cpu');replayed=np.empty_like(p)
    with torch.inference_mode():
        for fold,state in enumerate(saved['states']):
            model=head().to(device);model.load_state_dict(state);model.eval();held=np.flatnonzero(f==fold)
            replayed[held]=model(tensor[held]).softmax(1).cpu().numpy()
    need(np.array_equal(p,replayed),'Producing-checkpoint held-out replay differs')
    need(p.shape==(len(rows),9) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6),'Invalid multiclass OOF probabilities')
    write_npz('artifacts/oof.npz',sample_ids=np.asarray([r['sample_id'] for r in rows]),labels=y,probabilities=p,folds=f,native_class_names=np.asarray(NAMES))
    meta['oof']=dict(rows=len(y),columns=9,activation='softmax',row_sums_verified=True,producing_checkpoint_replay_bitwise=True,
                     feature_sha256=feature_sha,model_sha256=sha(model_path),oof_sha256=sha(ROOT/'artifacts/oof.npz'))
    del model,tensor,targets;gc.collect();torch.cuda.empty_cache();return p


def diagnostics(y,p,rows,meta):
    pred=p.argmax(1);pr,rec,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(9),zero_division=0);table=[]
    for j,name in enumerate(NAMES):
        binary=y==j;prevalence=float(binary.mean());brier=float(np.mean((binary-p[:,j])**2));base=np.mean((binary-prevalence)**2)
        table.append(dict(model_class_index=j,action=name,clips=int(support[j]),positive_videos=len({rows[i]['video'] for i in np.flatnonzero(binary)}),
            precision=float(pr[j]),recall=float(rec[j]),f1=float(f1[j]),average_precision=float(average_precision_score(binary,p[:,j])),
            auroc=float(roc_auc_score(binary,p[:,j])),label_prevalence=prevalence,mean_probability=float(p[:,j].mean()),
            brier=brier,brier_skill_vs_pooled_prevalence=float(1-brier/base)))
    write_csv('results/class_diagnostics.csv',table);cm=confusion_matrix(y,pred,labels=np.arange(9))
    write_csv('results/confusion_matrix.csv',[dict(original_action=name,**{n:int(cm[j,k]) for k,n in enumerate(NAMES)}) for j,name in enumerate(NAMES)])
    confidence=p.max(1);correct=pred==y;bins=[];ece=0.
    for j in range(10):
        ix=(confidence>=j/10)&(confidence<((j+1)/10) if j<9 else confidence<=1);count=int(ix.sum())
        acc=float(correct[ix].mean()) if count else None;mean=float(confidence[ix].mean()) if count else None
        if count:ece+=count/len(y)*abs(acc-mean)
        bins.append(dict(lower=j/10,upper=(j+1)/10,count=count,accuracy=acc,mean_confidence=mean))
    meta['diagnostics']=dict(accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(rec.mean()),macro_f1=float(f1.mean()),
        macro_ap=float(np.mean([r['average_precision'] for r in table])),log_loss=float(log_loss(y,p,labels=np.arange(9))),
        multiclass_brier=float(np.mean(np.sum((np.eye(9)[y]-p)**2,axis=1))),top_label_ECE_10bins=ece,
        calibration_bins=bins,class_metrics=table)


def choose_provisional(fracs,masks):
    eligible=[i for i,m in enumerate(masks) if 0<int(m.sum())<30]
    return max(eligible,key=lambda i:(int(masks[i].sum()),fracs[i])) if eligible else None


def temporal_repetition(indices,rows):
    exact=overlap=context_overlap=same_run=0
    for position,i in enumerate(indices):
        a=rows[i]
        for k in indices[position+1:]:
            b=rows[k]
            if a['sample_id']==b['sample_id']:exact+=1
            if a['video']!=b['video'] or a['track_id']!=b['track_id']:continue
            same_run+=int(a['run_id']==b['run_id'])
            overlap+=int(max(a['start_frame_index'],b['start_frame_index'])<=min(a['end_frame_index'],b['end_frame_index']))
            context_overlap+=int(abs(a['frame_index']-b['frame_index'])/a['source_fps']<=8)
    return dict(duplicate_sample_pairs=exact,same_target_clip_interval_overlap_pairs=overlap,
                same_native_track_action_run_pairs=same_run,potential_plus_minus_4s_review_context_overlap_pairs=context_overlap,
                note='Pair counts, not independent events. No cases discarded. Clip windows do not overlap, but native runs/videos/context can be shared.')


def threshold_analysis(y,p,rows,meta,explicit=None):
    need(np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6),'Not valid single-label OOF probabilities')
    scores=get_label_quality_scores(y,p,method='self_confidence');need(np.array_equal(scores,p[np.arange(len(y)),y]),'Quality score alignment mismatch')
    fracs=[];masks=[];table=[];captured=[];cached={};old_additional=[]
    old=meta.get('cleanlab');cache_path=ROOT/'artifacts/issue_arrays.npz'
    if old is not None and cache_path.exists():
        need(old['probability_file_sha256']==sha(ROOT/'artifacts/oof.npz') and old['filter']==FILTER and old['version']==cleanlab.__version__,
             'Saved issue arrays have different OOF/config/library provenance')
        with np.load(cache_path,allow_pickle=False) as saved:
            need(saved['sample_ids'].tolist()==[r['sample_id'] for r in rows] and np.array_equal(saved['self_confidence'],scores),'Saved issue-score/sample alignment differs')
            cached={float(f):mask.copy() for f,mask in zip(saved['frac_noise'],saved['masks'])}
        old_additional=[r for r in old['thresholds'] if r['kind']!='initial']
        captured=list(old.get('warnings',[]))
    def evaluate(frac,kind):
        need(0<frac<=1,'frac_noise must be in (0,1]')
        if frac in fracs:return
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            mask=cached[frac].copy() if frac in cached else find_label_issues(y,p,frac_noise=frac,**FILTER)
        need(mask.dtype==bool and mask.shape==y.shape,'Invalid Cleanlab mask')
        captured.extend(dict(frac_noise=frac,message=str(w.message)) for w in ws)
        fracs.append(float(frac));masks.append(mask)
        table.append(dict(frac_noise=frac,kind=kind,flagged_annotations=int(mask.sum()),unique_samples=int(mask.sum()),
            source_videos=len({rows[i]['video'] for i in np.flatnonzero(mask)}),
            original_class_counts=json.dumps(dict(Counter(NAMES[y[i]] for i in np.flatnonzero(mask)))),
            alternative_class_counts=json.dumps(dict(Counter(NAMES[p[i].argmax()] for i in np.flatnonzero(mask))))))
        log(f'frac_noise={frac:.12g}: {int(mask.sum())} flagged annotation clips / {int(mask.sum())} unique target samples ({kind})')
    for frac in FRACS:evaluate(frac,'initial')
    for previous in old_additional:evaluate(float(previous['frac_noise']),previous['kind'])
    # Explicit user-requested refinement can resume from OOF, without encoder/head work.
    if explicit is not None:
        for frac in explicit:evaluate(float(frac),'explicit_user_requested')
        selected=fracs.index(float(explicit[-1]))
    else:
        selected=choose_provisional(fracs,masks)
        if selected is None or int(masks[selected].sum())<20:
            # At most eight extra fractions, bounded to the closest observed bracket around 30.
            for _ in range(8):
                lower=[f for f,m in zip(fracs,masks) if int(m.sum())<30]
                higher=[f for f,m in zip(fracs,masks) if int(m.sum())>=30]
                lo=max(lower) if lower else 0.;hi=min([f for f in higher if f>lo],default=1.)
                middle=(lo+hi)/2
                if middle<=0 or middle in fracs or hi-lo<1e-9:break
                evaluate(middle,'bounded_budget_refinement')
                selected=choose_provisional(fracs,masks)
                if selected is not None and 20<=int(masks[selected].sum())<=29:break
        selected=choose_provisional(fracs,masks)
    order=sorted(range(len(fracs)),key=lambda i:fracs[i],reverse=True);previous=None;nesting=[]
    for i in order:
        added=int((masks[i]&~masks[previous]).sum()) if previous is not None else 0
        nesting.append(dict(frac_noise=fracs[i],previous_frac_noise=fracs[previous] if previous is not None else None,newly_flagged_vs_previous=added,nested=added==0))
        table[i].update(newly_flagged_vs_previous=added,nested_in_previous=added==0);previous=i
    write_npz('artifacts/issue_arrays.npz',frac_noise=np.asarray(fracs),masks=np.stack(masks),self_confidence=scores,sample_ids=np.asarray([r['sample_id'] for r in rows]))
    write_csv('results/threshold_counts.csv',table)
    primary=sorted(np.flatnonzero(masks[0]),key=lambda i:(float(scores[i]),rows[i]['sample_id']));class_rank=Counter();global_ranks={};within={}
    for rank,i in enumerate(primary,1):global_ranks[i]=rank;class_rank[int(y[i])]+=1;within[i]=class_rank[int(y[i])]
    def record(i,rank):
        r=rows[i];alt=int(p[i].argmax())
        return dict(rank=rank,sample_id=r['sample_id'],video=r['video'],track_id=r['track_id'],frame_index=r['frame_index'],
            timestamp_seconds=r['timestamp_seconds'],start_frame_index=r['start_frame_index'],end_frame_index=r['end_frame_index'],run_id=r['run_id'],
            original_class=NAMES[y[i]],suggested_alternative=NAMES[alt],issue='QUESTION_ORIGINAL_LABEL',
            quality_score=float(scores[i]),probability_original=float(p[i,y[i]]),probability_alternative=float(p[i,alt]),
            model_probabilities=json.dumps(p[i].tolist()),primary_global_rank=global_ranks.get(i,''),within_primary_class_rank=within.get(i,''))
    fields=['rank','sample_id','video','track_id','frame_index','timestamp_seconds','start_frame_index','end_frame_index','run_id','original_class','suggested_alternative','issue','quality_score','probability_original','probability_alternative','model_probabilities','primary_global_rank','within_primary_class_rank']
    write_csv('results/all_flagged_samples.csv',[record(i,k) for k,i in enumerate(primary,1)],fields)
    provisional=None
    if selected is not None:
        indices=sorted(np.flatnonzero(masks[selected]),key=lambda i:(float(scores[i]),rows[i]['sample_id']))
        records=[record(i,k) for k,i in enumerate(indices,1)]
        write_csv('results/provisional_flags.csv',records,fields)
        quality=scores[indices]
        provisional=dict(frac_noise=fracs[selected],flagged_annotations=len(indices),unique_samples=len(indices),
            source_videos=len({rows[i]['video'] for i in indices}),class_counts=dict(Counter(NAMES[y[i]] for i in indices)),
            lowest=float(quality.min()) if len(indices) else None,median=float(np.median(quality)) if len(indices) else None,
            highest=float(quality.max()) if len(indices) else None,flags=records,
            temporal_repetition=temporal_repetition(indices,rows),approved=False,
            choice='Explicitly requested fraction' if explicit else 'Largest tested nonzero flag count below 30; prefer 20–29; no rows removed or top-25 reselection')
    meta['cleanlab']=dict(version=cleanlab.__version__,filter=FILTER,ranking='self_confidence',
        signatures=dict(filter=str(inspect.signature(find_label_issues)),rank=str(inspect.signature(get_label_quality_scores))),
        thresholds=table,nesting=nesting,all_nested=all(r['nested'] for r in nesting),warnings=captured,
        primary_flags=len(primary),provisional=provisional,probability_file_sha256=sha(ROOT/'artifacts/oof.npz'))
    return meta


def report(meta):
    d=meta['dataset'];c=meta['cleanlab'];p=c['provisional'];diag=meta['diagnostics']
    lines=['# PanAf500 chimp-only Cleanlab — Stage 1','',
        'Status: **STAGE 1 COMPLETE — AWAITING USER DECISION**. No manual-review files generated. No labels changed.',
        '', '## Dataset, native labels and units','',
        'Fresh inspection checks all 500 source videos/JSONs and the 359 chimp-only filtered JSONs. Exact raw-to-filtered chimp detection lineage is verified. Source species are literal chimpanzee/gorilla strings. No unknown species/behaviour, invalid action list, or gorilla is included in the modelling population.',
        'One native behaviour STRING per chimp per annotated frame: SINGLE-LABEL. Multiple apes in a frame are different targets, not co-labels. Use multiclass Cleanlab, integer targets, cross-entropy and softmax. There are no publisher numeric action IDs in the local JSONs. Explicit model order follows the existing PriVi PanAf500 evaluator (not a +1/-1 conversion):', '',
        '| Model index | Native behaviour |','|---:|---|']
    lines += [f'| {i} | {name} |' for i,name in enumerate(NAMES)]
    lines += ['',f'[PanAf publication, Sect.3.2/Fig.4]({PAPER}) confirms per-frame boxes, within-video IDs and the nine-class vocabulary. No formal per-class inclusion/exclusion ethogram was found in the checked paper/local files. Working glosses: walking/running are respective travel gaits; standing/sitting are postures; climbing_up/down are directional climbing; hanging is suspension; camera_interaction is camera interaction; sitting_on_back concerns the passenger, not the carrier. These glosses are not invented publisher exclusion rules. No ChimpACT/harmonised mapping is used.',
        '', '| Official split | Chimp videos | Chimp instances | Frames with chimps | Native video-local tracks |','|---|---:|---:|---:|---:|']
    lines += [f"| {s} | {v['chimp_videos']} | {v['chimp_instances']} | {v['frames_with_chimps']} | {v['native_video_local_tracks']} |" for s,v in d['stats'].items()]
    videos=list(d['source_videos'].values())
    lines += ['',f"Original species counts: {d['species_counts']}. Header FPS values: {sorted({v['fps'] for v in videos})}; duration range {min(v['duration_seconds'] for v in videos):.3f}–{max(v['duration_seconds'] for v in videos):.3f} seconds. Exact source-file duplicate groups: {d['exact_duplicate_source_groups']}. Raw/derived paths referencing the same original video are intentional lineage.",
        f"Native frame_id is one-based; video index=frame_id-1. Native ape_id 0 is legitimate and video-local, not a biological identity across videos. Boxes are native XYXY pixels. {d['chimp_out_of_bounds_boxes']} chimp boxes extend beyond image edges: only model tensor crops are clipped; no raw box is changed. Large consecutive native-box jump candidates (not proved identity changes): {d['native_track_jump_candidates']}.",
        f"Primary unit: {d['training_clips']} derived non-overlapping clips covering all {d['covered_training_instances']:,} official-training chimp/frame instances exactly once. Each clip contains <=64 consecutive annotated frames with the SAME native track and action; split on EVERY gap or label change. Each has a real lower-median anchor/detection reference in artifacts/samples.csv. These are derived clips, not publisher segment IDs, and not independent behavioural events. There are {d['shorter_than_16_frames']} clips shorter than 16 frames, including {d['one_frame_clips']} one-frame clips. Short clips repeat real frames; motion evidence can be weak.",
        'Cleanlab flag counts refer to these clip annotation units. There are NOT 112,104 separate frame-level OOF decisions. Clip construction is label/box-dependent and may need revalidation/re-extraction after source corrections. All related clips from one source video/exact duplicate hash remain in one fold. No native box/label gaps are interpolated or filled. The existing converter that fills gaps is NOT called.',
        '', '## Frozen PriVi and fresh grouped OOF','',
        f"Verified checkpoint: {CHECKPOINT}; SHA256 {CHECKPOINT_SHA}. Frozen PriVi/V-JEPA ViT-L, FP16, layer 23 mean-token pooling to 1024-D, 16 RGB frames, 224×224. Union of native target boxes across each clip, expanded by 25%; existing OpenCV INTER_AREA / ImageNet-normalization utilities reused. No detector/tracker is run. Enclosing crops preserve target movement but can include other chimps/background. Wrapper frames_per_clip=8 retains the existing checkpoint positional-interpolation convention while the input has 16 frames. Output embeddings are FP32.",
        f"[PriVi publication]({PRIVI_PAPER}) describes domain pretraining and optional target-dataset adaptation. The local original checkpoint does not certify absence of PanAf/related/YouTube pretraining exposure. Entire upstream pipeline is NOT certified leakage-free. Source-video/exact-duplicate groups are disjoint in each supervised OOF split. No verified camera/site/session map exists; opaque video names are not camera IDs. Existing audit PAIR028 and PAIR032 are unverified cross-official-split recording-adjacency candidates, not established group IDs. Validation/test are inventoried only, never used for features, fitting, tuning or calibration.",
        'Head: LayerNorm(1024) -> Linear(1024,9); unweighted CrossEntropyLoss; softmax. Four StratifiedGroupKFold folds, seed 20261028. AdamW lr=.001, weight decay=.001, batch=128, 60 fixed epochs. No early stopping or held-out tuning/calibration. Every producing fold requires >=2 positive training videos for each class; otherwise execution fails rather than fabricating supported predictions. camera_interaction has only 3 training videos and remains particularly limited. The test subset has no sitting_on_back positives; no test metrics are computed.',
        'Saved features include stable IDs/config/manifest hashes; producing head states and config are saved; held-out probabilities are replayed bitwise from saved models and each row sums to one. Feature cache is independent of the supervised head but depends on native crop/clip construction. No prior ChimpACT head/cache/OOF is reused.',
        '', '| Fold | Train clips | Held-out clips | Train videos | Held-out videos |','|---:|---:|---:|---:|---:|']
    lines += [f"| {f['fold']} | {f['train_clips']} | {f['held_out_clips']} | {len(f['train_videos'])} | {len(f['held_out_videos'])} |" for f in meta['fold_membership']]
    lines += ['',f"OOF accuracy={diag['accuracy']:.4f}; balanced accuracy={diag['balanced_accuracy']:.4f}; macro F1={diag['macro_f1']:.4f}; macro AP={diag['macro_ap']:.4f}; log loss={diag['log_loss']:.4f}; multiclass Brier={diag['multiclass_brier']:.4f}; ECE (10 top-label bins)={diag['top_label_ECE_10bins']:.4f}.",
        'Class precision/recall/F1/AP/AUROC/prevalence/Brier diagnostics: results/class_diagnostics.csv. Confusions: results/confusion_matrix.csv. Calibration bin data, class/fold support, checkpoint/source hashes and exact memberships: artifacts/run_metadata.json. These metrics compare with given native annotations, not independently verified truth. Poor class discrimination/calibration can generate model-error flags.',
        '', '## Cleanlab threshold analysis','',
        f"Installed Cleanlab {cleanlab.__version__}; find_label_issues(filter_by='prune_by_noise_rate', min_examples_per_class=1, n_jobs=1); self_confidence=get_label_quality_scores(method='self_confidence'). Function signatures and warnings are recorded. SAME saved OOF matrix for all fractions. A flag questions the original label; argmax alternative is only a model suggestion. Scores are NOT calibrated probabilities that annotations are wrong, and class scales may differ.",
        '', '| frac_noise | Kind | Flagged annotations/clips | Unique samples | Source videos | Original class counts |','|---:|---|---:|---:|---:|---|']
    lines += [f"| {r['frac_noise']:.12g} | {r['kind']} | {r['flagged_annotations']} | {r['unique_samples']} | {r['source_videos']} | {r['original_class_counts']} |" for r in c['thresholds']]
    lines += ['',f"Masks nested across descending tested fractions: {c['all_nested']}. Added flags vs preceding fraction and all differences are saved in metadata and threshold_counts.csv. Very small fractions may yield zero via integer pruning; zeros are actual results. Warnings: {json.dumps(c['warnings'])}.",
        '', '## PROVISIONAL threshold — NOT APPROVED','']
    if p is None:lines += ['No tested usable nonzero flag count below 30. Inspect the closest outcomes above; STOP, no review generated.']
    else:
        lines += [f"frac_noise={p['frac_noise']:.12g}; flagged annotations={p['flagged_annotations']}; distinct target samples={p['unique_samples']}; source videos={p['source_videos']}; class counts={p['class_counts']}.",
            f"Quality score lowest/median/highest: {p['lowest']} / {p['median']} / {p['highest']}.",
            p['choice']+'. This is a review-budget rule, not statistical threshold validation. It does not force 25 and does not establish that lower frac_noise improves precision.',
            'ALL flags at this provisional fraction are retained, sorted ascending self_confidence in results/provisional_flags.csv. No class/direction/diversity quotas or top-25 reselection. Primary-pool global/within-class ranks and full probabilities are preserved where applicable in the CSV and saved arrays.',
            f"Repeated/temporal flags: {p['temporal_repetition']}."]
    lines += ['', '## Mandatory stop, preservation and continuation','',
        'STAGE 1 STATUS: COMPLETE. MANUAL REVIEW GENERATED: NO. AWAITING USER DECISION: YES.',
        'No review directory, placeholder template, HTML, video or anchor image is generated. No human outcome or automatic correction is generated. Original datasets, labels, official splits, ChimpACT/ChimpBehave work, audits, harmonisation and prior reviews remain unchanged. No staging, commit or push.',
        'Preservation: '+meta.get('preservation','PENDING')+'. Byte hashes protect raw/filtered PanAf inputs and the completed ChimpACT redo; path/size/mtime digest protects other project files. Necessary source/feature/model/config provenance is saved in artifacts/run_metadata.json.',
        'Resume threshold analysis WITHOUT PriVi loading, extraction or training: `.venv/Scripts/python.exe -B data_quality/PanAf500_cleanlabs/run.py --analyse-only`. For a user-authorized additional fraction, add `--frac-noise VALUE`; this also stops with no review files. Review generation is a separate future action requiring explicit approval of the exact fraction and must include ALL its flagged samples. No review-generation path is executed by this Stage 1 program.', '']
    out('SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')


def print_final(meta):
    p=meta['cleanlab']['provisional'];d=meta['dataset']
    print('\nPANAF500 CHIMP-ONLY CLEANLAB — STAGE 1 COMPLETE\n\nDATASET')
    print(f"Verified chimpanzee samples: {d['training_clips']} training clips covering {d['covered_training_instances']} native instances")
    print('Gorilla samples included: 0\nNative behaviour classes:',', '.join(NAMES))
    print('\nPRIVI\nFrozen encoder: YES\nCheckpoint:',CHECKPOINT)
    print('Features extracted:',meta['features']['rows'],'\nOOF predictions validated: YES\n\nCLEANLAB THRESHOLD SWEEP\nfrac_noise | Flagged annotations | Unique samples')
    for r in meta['cleanlab']['thresholds']:
        if r['kind']=='initial':print(f"{r['frac_noise']:<12g} | {r['flagged_annotations']:<19} | {r['unique_samples']}")
    print('\nAdditional refined thresholds (if evaluated):\nfrac_noise | Flagged annotations | Unique samples')
    for r in meta['cleanlab']['thresholds']:
        if r['kind']!='initial':print(f"{r['frac_noise']:<12.10g} | {r['flagged_annotations']:<19} | {r['unique_samples']}")
    print('\nPROVISIONAL FINAL THRESHOLD')
    if p is None:print('None: no tested usable nonzero count below 30; inspect closest outcomes.')
    else:
        for key in ['frac_noise','flagged_annotations','unique_samples','source_videos','class_counts']:print(key+':',p[key])
        print('\nLabel-quality score range:\nLowest:',p['lowest'],'\nMedian:',p['median'],'\nHighest:',p['highest'])
        print('\nFlag counts by class:',p['class_counts'],'\nRepeated/overlapping flags:',json.dumps(p['temporal_repetition']))
        print('\nRank | Sample ID | Original label | Suggested alternative | Quality score')
        for r in p['flags']:print(f"{r['rank']} | {r['sample_id']} | {r['original_class']} | {r['suggested_alternative']} | {r['quality_score']:.10g}")
    print('\nThese are model-label disagreement scores, NOT probabilities of confirmed annotation errors.')
    print('\nSTAGE 1 STATUS: COMPLETE\nMANUAL REVIEW GENERATED: NO\nAWAITING USER DECISION: YES',flush=True)


def main(analyse_only=False,extra=None):
    need(not (ROOT/'review').exists(),'A review directory already exists; Stage 1 will not overwrite it')
    log('Stage 1 ONLY: snapshotting original data/existing work; no review output is authorized')
    before=guard();path=ROOT/'artifacts/run_metadata.json'
    meta=load_json(path) if path.exists() else dict(created_at=datetime.now().astimezone().isoformat(),settings=SETTINGS)
    meta.update(status='RUNNING',source_snapshot=before,versions=dict(torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,sklearn=sklearn.__version__,cleanlab=cleanlab.__version__))
    write_json('artifacts/run_metadata.json',meta)
    try:
        if analyse_only:
            log('Loading saved OOF only: no PriVi encoder or classification-head training')
            rows=read_csv(ROOT/'artifacts/samples.csv')
            for r in rows:
                for key in ['track_id','start_frame_index','end_frame_index','frame_index','annotated_instances','model_class_index','fold']:r[key]=int(r[key])
                r['source_fps']=float(r['source_fps']);r['timestamp_seconds']=float(r['timestamp_seconds'])
            with np.load(ROOT/'artifacts/oof.npz',allow_pickle=False) as z:
                need(z['native_class_names'].tolist()==NAMES and z['sample_ids'].tolist()==[r['sample_id'] for r in rows],'Saved OOF native alignment differs')
                y=z['labels'];p=z['probabilities']
            need(sha(ROOT/'artifacts/oof.npz')==meta['oof']['oof_sha256'],'Saved OOF fingerprint changed')
        else:
            rows=inspect_data(meta,before);y,f=folds(rows,meta);write_json('artifacts/run_metadata.json',meta)
            log(f'Native species/single-label/fold checks PASS: {len(rows)} derived training clips')
            x=features(rows,meta);write_json('artifacts/run_metadata.json',meta)
            p=train_oof(x,y,f,rows,meta);diagnostics(y,p,rows,meta);write_json('artifacts/run_metadata.json',meta)
        threshold_analysis(y,p,rows,meta,explicit=extra)
        log('Mandatory stop gate: verifying preservation; no review files will be created')
        need(before==guard(),'Protected source/project files changed during execution')
        need(not (ROOT/'review').exists(),'Forbidden Stage 1 review directory created')
        meta.update(status='STAGE_1_COMPLETE_AWAITING_USER',preservation='PASS',manual_review_generated=False,awaiting_user_decision=True,script_sha256=sha(__file__))
        report(meta);meta['artifact_sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name!='run_metadata.json'}
        write_json('artifacts/run_metadata.json',meta);print_final(meta)
    except BaseException as exc:
        meta.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAIL',failure=dict(type=type(exc).__name__,message=str(exc)))
        write_json('artifacts/run_metadata.json',meta);raise


def load_approved_review(frac):
    """Read saved Stage 1 arrays only: no encoder, torch.load, scoring or fitting."""
    need(frac==.1375,'Only the explicitly approved frac_noise=0.1375 is authorized for Stage 2')
    meta=load_json(ROOT/'artifacts/run_metadata.json')
    need(meta['status']=='STAGE_1_COMPLETE_AWAITING_USER' and meta['preservation']=='PASS','Stage 1 is not complete/valid')
    need(meta['dataset']['model_index_mapping']=={str(i):name for i,name in enumerate(NAMES)},'Native model class mapping differs')
    need(meta['dataset']['training_clips']==2261 and meta['dataset']['covered_training_instances']==112104,'Saved prediction unit changed')
    for relative,expected in meta['artifact_sha256'].items():
        if relative.startswith(('artifacts/','results/')):
            need(sha(ROOT/relative)==expected,'Stage 1 artifact changed: '+relative)
    rows=read_csv(ROOT/'artifacts/samples.csv')
    for row in rows:
        for key in ['track_id','start_frame_index','end_frame_index','frame_index','source_frame_id',
                    'source_detection_index','annotated_instances','model_class_index','fold']:row[key]=int(row[key])
        row['source_fps']=float(row['source_fps']);row['timestamp_seconds']=float(row['timestamp_seconds'])
    with np.load(ROOT/'artifacts/oof.npz',allow_pickle=False) as z:
        ids=z['sample_ids'];labels=z['labels'];probabilities=z['probabilities']
        need(z['native_class_names'].tolist()==NAMES,'Saved OOF columns differ from native mapping')
    need(ids.tolist()==[r['sample_id'] for r in rows] and len(set(ids.tolist()))==2261,'Saved sample/OOF row alignment differs')
    need(probabilities.shape==(2261,9) and np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1),1,atol=1e-6),'Invalid saved softmax matrix')
    with np.load(ROOT/'artifacts/issue_arrays.npz',allow_pickle=False) as z:
        where=np.flatnonzero(z['frac_noise']==frac);need(len(where)==1,'Approved saved issue mask missing/duplicated')
        mask=z['masks'][where[0]];scores=z['self_confidence'];need(z['sample_ids'].tolist()==ids.tolist(),'Saved issue/sample alignment differs')
    need(mask.dtype==bool and mask.shape==(2261,) and int(mask.sum())==27,'Approved mask does not contain exactly 27 flags')
    need(np.array_equal(scores,probabilities[np.arange(2261),labels]),'Saved native self-confidence alignment differs')
    flags=read_csv(ROOT/'results/provisional_flags.csv');by_id={r['sample_id']:i for i,r in enumerate(rows)}
    need(len(flags)==27 and len({r['sample_id'] for r in flags})==27,'Saved provisional list has missing/duplicate cases')
    need({r['sample_id'] for r in flags}==set(ids[mask].tolist()),'Provisional cases differ from approved saved mask; stop')
    need(meta['cleanlab']['provisional']['frac_noise']==frac and meta['cleanlab']['provisional']['flagged_annotations']==27,'Saved provisional threshold differs')
    selected=[]
    for rank,flag in enumerate(flags,1):
        i=by_id[flag['sample_id']];row=rows[i];j=int(labels[i]);alt=int(probabilities[i].argmax())
        need(int(flag['rank'])==rank and flag['original_class']==row['original_action']==NAMES[j],'Saved native class/rank differs')
        need(float(flag['quality_score'])==float(scores[i]) and flag['suggested_alternative']==NAMES[alt], 'Saved score/alternative differs')
        need(np.array_equal(np.asarray(json.loads(flag['model_probabilities']),dtype=np.float32),probabilities[i]),'Saved probability vector differs')
        need(flag['video']==row['video'] and int(flag['track_id'])==row['track_id'],'Saved target identity differs')
        for key in ['start_frame_index','end_frame_index','frame_index']:need(int(flag[key])==row[key],'Saved clip interval differs')
        need(row['frame_index']==row['start_frame_index']+(row['annotated_instances']-1)//2,'Saved real lower-median anchor differs')
        need(row['source_frame_id']==row['frame_index']+1 and row['annotated_instances']==row['end_frame_index']-row['start_frame_index']+1,'Native frame numbering/coverage differs')
        selected.append(dict(flag,row_index=i,model_class_index=j,alternative_class_index=alt))
    need([float(s['quality_score']) for s in selected]==sorted(float(s['quality_score']) for s in selected),'Original score ranking was reordered')
    need(Counter(s['original_class'] for s in selected)==EXPECTED_REVIEW_CLASSES,'Approved original class distribution differs')
    need(len({s['video'] for s in selected})==22,'Approved source-video count differs')
    count_row=[r for r in read_csv(ROOT/'results/threshold_counts.csv') if float(r['frac_noise'])==frac]
    need(len(count_row)==1 and int(count_row[0]['flagged_annotations'])==27 and int(count_row[0]['unique_samples'])==27,'Threshold CSV differs')
    return meta,rows,selected


def native_review_frames(row,meta):
    raw_path=Path(row['source_annotation']);filtered_path=Path(row['filtered_annotation']);vp=Path(row['source_video_path'])
    for path in [raw_path,filtered_path,vp]:
        need(path.is_file(),'Missing native review source')
        expected=meta['source_snapshot']['byte_hashed_inputs'][path.relative_to(PROJECT).as_posix()]['sha256']
        need(sha(path)==expected,'Native source changed since Stage 1: '+str(path))
    raw=load_json(raw_path);filtered=load_json(filtered_path)
    need(raw['video']==filtered['video']==row['video'],'Wrong source video annotation')
    need((PROJECT/filtered['source_video_path']).resolve()==vp.resolve(),'Filtered video reference differs')
    need(len(raw['annotations'])==len(filtered['annotations']),'Raw/filtered native frame count differs')
    frames={}
    for original,derived in zip(raw['annotations'],filtered['annotations']):
        need(original['frame_id']==derived['frame_id'],'Raw/filtered frame ID mismatch')
        chimp=[(i,a) for i,a in enumerate(original['detections']) if a['species']=='chimpanzee']
        need([a for i,a in chimp]==derived['detections'],'Native filtered chimp boxes/IDs/actions differ')
        need(len({a['ape_id'] for i,a in chimp})==len(chimp),'Repeated native chimp ID in frame')
        frames[original['frame_id']-1]=chimp
    return frames


def validate_native_clip(row,frames):
    boxes=[]
    for index in range(row['start_frame_index'],row['end_frame_index']+1):
        targets=[(di,a) for di,a in frames.get(index,[]) if a['ape_id']==row['track_id']]
        need(len(targets)==1,'Missing or nonunique native target inside questioned clip')
        di,a=targets[0]
        need(a['species']=='chimpanzee' and a['behaviour']==row['original_action'],'Native clip label/species changes from saved Stage 1')
        boxes.append(a['bbox'])
        if index==row['frame_index']:
            need(di==row['source_detection_index'] and a['bbox']==json.loads(row['anchor_bbox_xyxy']),'Saved anchor detection/bbox differs')
    box=np.asarray(boxes)
    union=[float(box[:,0].min()),float(box[:,1].min()),float(box[:,2].max()),float(box[:,3].max())]
    need(union==json.loads(row['union_bbox_xyxy']),'Saved native clip box provenance differs')


def display_box(box,width,height,offset):
    """Display-only integer enclosure/clipping; preserve original floats separately."""
    x1,y1,x2,y2=map(float,box)
    need(np.isfinite(box).all() and x2>x1 and y2>y1,'Invalid native render bbox')
    return [max(0,min(width-1,math.floor(x1))),max(0,min(height-1,math.floor(y1)))+offset,
            max(0,min(width-1,math.ceil(x2))),max(0,min(height-1,math.ceil(y2)))+offset]


def review_bounds(row,total):
    return max(0,row['start_frame_index']-round(2*row['source_fps'])), min(total-1,row['end_frame_index']+round(2*row['source_fps']))


def render_review(case,row,frames,meta):
    import imageio_ffmpeg
    cap=cv2.VideoCapture(row['source_video_path']);need(cap.isOpened(),'Native review video cannot open')
    fps=float(cap.get(cv2.CAP_PROP_FPS));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));bar=126
    need(fps==row['source_fps'] and total==meta['dataset']['source_videos'][row['video']]['frames'],'Native video timing changed')
    need(width%2==0 and (height+bar)%2==0,'Source geometry incompatible with H.264 display')
    first,last=review_bounds(row,total);start=row['start_frame_index'];end=row['end_frame_index'];anchor=row['frame_index']
    need(first<=start<=anchor<=end<=last,'Excerpt omits questioned annotation interval')
    vp=out(f'review/media/{case}.mp4');jp=out(f'review/media/{case}.jpg')
    need(not vp.exists() and not jp.exists(),'Existing evidence will not be overwritten')
    encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-n',
        '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height+bar}','-r',str(fps),'-i','-',
        '-an','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(vp)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    events=[];target_frames=0;target_inside=0;count=0;anchor_written=False;cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    jump_frames=[r['frame_index'] for r in meta['dataset']['native_track_jump_candidates']
                 if r['video']==row['video'] and r['ape_id']==row['track_id'] and first<=r['frame_index']<=last]
    try:
        for index in range(first,last+1):
            ok,bgr=cap.read();need(ok and bgr.shape[:2]==(height,width),'Native context decode failure')
            inside=start<=index<=end;canvas=np.zeros((height+bar,width,3),np.uint8);canvas[bar:]=bgr;target=False
            for di,a in frames.get(index,[]):
                need(a['species']=='chimpanzee','Nonchimp review annotation would be drawn')
                is_target=a['ape_id']==row['track_id'];target|=is_target
                coords=display_box(a['bbox'],width,height,bar);colour=(0,255,255) if is_target else (145,145,145)
                cv2.rectangle(canvas,tuple(coords[:2]),tuple(coords[2:]),colour,3 if is_target else 1)
                text=('TARGET ape_id=' if is_target else 'OTHER ape_id=')+str(a['ape_id'])
                cv2.putText(canvas,text,(max(0,coords[0]),max(bar+16,coords[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.48,colour,2 if is_target else 1)
                events.append(dict(source_frame_index=index,source_frame_id=index+1,source_detection_index=di,
                    native_ape_id=a['ape_id'],species=a['species'],role='TARGET' if is_target else 'OTHER',
                    native_bbox_xyxy=a['bbox'],rendered_canvas_bbox_xyxy=coords,inside_questioned_interval=inside))
            target_frames+=int(target);target_inside+=int(target and inside)
            cv2.putText(canvas,f'{case} | {row["video"]} | TARGET ape_id={row["track_id"]}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            tags=[]
            if index==start:tags.append('INTERVAL START')
            if index==end:tags.append('INTERVAL END')
            if index==anchor:tags.append('ANCHOR')
            cv2.putText(canvas,f'Source frame {index} | {index/fps:.3f}s'+(' | '+' / '.join(tags) if tags else ''),(8,43),cv2.FONT_HERSHEY_SIMPLEX,.49,(0,255,255) if tags else (255,255,255),1)
            cv2.putText(canvas,('QUESTIONED INTERVAL: '+row['original_action']) if inside else 'CONTEXT ONLY: surrounding actions may differ',(8,65),cv2.FONT_HERSHEY_SIMPLEX,.49,(0,255,255) if inside else (185,185,185),1)
            cv2.putText(canvas,'Native target box shown' if target else 'No native target annotation; target identity is not verified by a box here.',(8,86),cv2.FONT_HERSHEY_SIMPLEX,.43,(190,220,220),1)
            cv2.putText(canvas,'Yellow = TARGET; gray = OTHER | Original annotation frames '+str(start)+'..'+str(end),(8,106),cv2.FONT_HERSHEY_SIMPLEX,.42,(190,190,190),1)
            span=max(1,last-first);left=round((start-first)/span*(width-1));right=round((end-first)/span*(width-1))
            cv2.line(canvas,(0,119),(width-1,119),(70,70,70),5);cv2.line(canvas,(left,119),(max(left,right),119),(0,180,240),5)
            cv2.circle(canvas,(round((index-first)/span*(width-1)),119),4,(255,255,255),-1)
            if index==anchor:need(target and cv2.imwrite(str(jp),canvas),'Native anchor image failed');anchor_written=True
            encoder.stdin.write(canvas.tobytes());count+=1
    finally:
        cap.release();encoder.stdin.close();error=encoder.stderr.read().decode(errors='replace');code=encoder.wait()
    need(code==0 and count==last-first+1 and anchor_written,'Review media encoding failed: '+error)
    need(target_inside==row['annotated_instances'],'Native target missing inside questioned clip')
    check=cv2.VideoCapture(str(vp));decoded=0
    while True:
        ok,frame=check.read()
        if not ok:break
        need(frame.shape[:2]==(height+bar,width),'Encoded context dimensions differ');decoded+=1
    output_fps=check.get(cv2.CAP_PROP_FPS);check.release()
    need(decoded==count and abs(output_fps-fps)<1e-6 and cv2.imread(str(jp)) is not None,'Review files failed full decode/anchor verification')
    for e in events:
        original=next(a for di,a in frames[e['source_frame_index']] if di==e['source_detection_index'])
        need(original['bbox']==e['native_bbox_xyxy'] and original['ape_id']==e['native_ape_id'],'Fabricated native box provenance')
        need((e['role']=='TARGET')==(original['ape_id']==row['track_id']),'Wrong native target boxed')
        need(e['rendered_canvas_bbox_xyxy']==display_box(original['bbox'],width,height,bar),'Rendered box transformation differs')
    warning=('INSUFFICIENT_TARGET_IDENTIFICATION_EVIDENCE: native ID has large box-jump candidates in this excerpt; continuity is unverified. ' if jump_frames else '')
    warning+='Only exact native boxes establish annotated target position. No tracker/interpolation. If identity or action cannot be established, use INSUFFICIENT_VISUAL_EVIDENCE. Judge the entire marked interval; context may have other actions.'
    return dict(first_frame=first,last_frame=last,fps=fps,decoded_frames=decoded,width=width,height=height,header_pixels=bar,
        anchor_frame=anchor,interval_start=start,interval_end=end,interval_target_frames=target_inside,
        target_box_frames=target_frames,target_box_coverage=target_frames/count,native_id_jump_frames=jump_frames,
        target_identification_evidence='INSUFFICIENT_TARGET_IDENTIFICATION_EVIDENCE' if jump_frames else 'NATIVE_ID_AND_BOXES; biological identity not independently verified',
        evidence_warning=warning,video_sha256=sha(vp),anchor_sha256=sha(jp),native_box_events=events,
        display_clipping='floor x1/y1, ceil x2/y2, clip to valid display pixels; original floats unchanged',
        original_video_sha256=sha(row['source_video_path']),original_annotation_sha256=sha(row['source_annotation']),
        filtered_annotation_sha256=sha(row['filtered_annotation']),detector_used=False,tracker_used=False,interpolation_used=False)


def make_review_html(public):
    payload=json.dumps(public,ensure_ascii=False).replace('</','<\\/')
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PanAf500 annotation review</title><style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 18px;background:#f3f4f6;color:#182534}header,main{background:white;border-radius:12px;padding:22px;margin-bottom:18px}video,img{width:100%;background:#111}button,select{font:inherit;padding:9px;margin:4px}dt{font-weight:650;margin-top:11px}dd{margin:4px 0;overflow-wrap:anywhere}aside{background:#fff2cd;padding:12px;line-height:1.5}.track{height:16px;position:relative;background:#dce1e8;margin:16px 0}.interval{position:absolute;background:#d89a00;height:100%}summary{padding:12px;cursor:pointer}.help{font-size:15px;line-height:1.5}a{color:#154a8c}</style>
<header><h1>PanAf500: review the original annotation</h1><p>Record decisions in <a href="review_template.csv" download>review_template.csv</a>, opened in Excel or a CSV editor. <b>This viewer does not save decisions.</b> Save your CSV regularly and preserve case IDs.</p>
<div class="help"><b>FLAG_CORRECT:</b> the original annotation is wrong.<br><b>FLAG_INCORRECT:</b> the original annotation is supported.<br><b>AMBIGUOUS:</b> target visible, but behaviour/policy unresolved.<br><b>INSUFFICIENT_VISUAL_EVIDENCE:</b> identity, visibility or motion evidence is inadequate.<p>The questioned label normally matches the original label: that is the annotation being challenged. Judge the complete marked interval for the yellow TARGET, not unrelated actions in surrounding context. If behaviour changes inside the interval, describe the frames in your notes. A valid flag does not establish a replacement label.</p></div>
<button id="prev">Previous case</button><select id="choose" aria-label="Case"></select><button id="next">Next case</button></header><main id="case"></main>
<script>const cases=__CASES__;let position=0;const choose=document.getElementById('choose');function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}cases.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.case_id;choose.append(o);});
function seek(seconds){const v=document.getElementById('video');v.currentTime=Math.max(0,seconds);}
function show(i){position=Math.max(0,Math.min(cases.length-1,i));choose.value=position;const r=cases[position];document.getElementById('case').innerHTML=`<h2>${esc(r.case_id)} (${position+1}/${cases.length})</h2><dl><dt>Original source video / native ape_id</dt><dd>${esc(r.source_video)} / ${r.native_ape_id} (video-local)</dd><dt>Original behaviour label</dt><dd>${esc(r.original_label)}</dd><dt>Cleanlab questioned label</dt><dd>Is the original “${esc(r.questioned_label)}” annotation incorrect?</dd><dt>Questioned annotation interval — inclusive source frames</dt><dd>${r.clip_start_frame}–${r.clip_end_frame} (${r.clip_start_timestamp.toFixed(3)}–${r.clip_end_timestamp.toFixed(3)} seconds)</dd><dt>Anchor</dt><dd>Frame ${r.anchor_frame}, ${r.anchor_timestamp.toFixed(3)} seconds</dd><dt>Working description</dt><dd>${esc(r.class_definition)}<br>Plain-language description from Stage 1, not a formal publisher inclusion/exclusion rule.</dd></dl><aside>${esc(r.evidence_warning)}</aside><div class="track" aria-label="Gold shows the questioned interval"><span class="interval" style="left:${100*r.interval_start_in_excerpt/r.excerpt_duration}%;width:${100*(r.interval_end_exclusive_in_excerpt-r.interval_start_in_excerpt)/r.excerpt_duration}%"></span></div><p>Gold marks the questioned interval. The video header marks its START, END and ANCHOR frames.</p><button id="jumpstart">Jump to interval start</button><button id="jumpanchor">Jump to anchor</button><button id="jumpend">Jump to interval end</button><video id="video" controls preload="metadata" src="${esc(r.video_path)}"></video><p>Anchor within excerpt: ${r.anchor_in_excerpt.toFixed(3)} seconds. Target native boxes: ${(100*r.native_target_box_coverage).toFixed(1)}% of excerpt frames. Original raw frame_id = displayed source frame + 1.</p><details open><summary>Anchor image — identify the target</summary><img src="${esc(r.anchor_image_path)}" alt="Yellow native target box at the anchor"></details>`;document.getElementById('jumpstart').onclick=()=>seek(r.interval_start_in_excerpt);document.getElementById('jumpanchor').onclick=()=>seek(r.anchor_in_excerpt);document.getElementById('jumpend').onclick=()=>seek(r.interval_end_in_excerpt);}
choose.onchange=()=>show(Number(choose.value));document.getElementById('prev').onclick=()=>show(position-1);document.getElementById('next').onclick=()=>show(position+1);if(cases.length)show(0);</script></html>'''.replace('__CASES__',payload)


def verify_review_html(public):
    """Exercise inline JS with a minimal DOM, all 27 pages, seek/navigation/links."""
    node=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
    need(node.is_file(),'Bundled Node runtime missing for HTML JavaScript verification')
    script=r'''
const fs=require('fs'),vm=require('vm'),path=require('path');const root=process.argv[2];
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');
const source=html.match(/<script>([\s\S]*?)<\/script>/)[1];const nodes={};
function element(){return {children:[],innerHTML:'',value:'',currentTime:0,append(o){this.children.push(o);}};}
const document={getElementById(id){return nodes[id] ||= element();},createElement(){return element();}};
const ctx=vm.createContext({document});vm.runInContext(source,ctx);const cases=vm.runInContext('cases',ctx);
if(cases.length!==27||nodes.choose.children.length!==27)throw Error('Wrong HTML case count');
for(let i=0;i<27;i++){vm.runInContext(`show(${i})`,ctx);const r=cases[i];
 if(!nodes.case.innerHTML.includes(r.case_id)||!nodes.case.innerHTML.includes(r.video_path)||!nodes.case.innerHTML.includes(r.anchor_image_path))throw Error('Incorrect case-media mapping');
 for(const key of ['video_path','anchor_image_path'])if(!fs.statSync(path.join(root,r[key])).size)throw Error('Missing local media');
 for(const [button,field]of [['jumpstart','interval_start_in_excerpt'],['jumpanchor','anchor_in_excerpt'],['jumpend','interval_end_in_excerpt']]){
   nodes[button].onclick();if(nodes.video.currentTime!==r[field])throw Error('Incorrect interval/anchor seek');}
}
nodes.next.onclick();if(vm.runInContext('position',ctx)!==26)throw Error('Next boundary');
nodes.prev.onclick();if(vm.runInContext('position',ctx)!==25)throw Error('Previous');
nodes.choose.value='0';nodes.choose.onchange();if(vm.runInContext('position',ctx)!==0)throw Error('Case selector');
nodes.prev.onclick();if(vm.runInContext('position',ctx)!==0)throw Error('Previous boundary');
if(html.includes('fetch(')||html.includes('localStorage')||html.includes('<script src='))throw Error('Unexpected network/storage dependency');
console.log('PASS: all 27 HTML case views, navigation, interval/anchor seeking, and 54 local media links verified with DOM harness.');
'''
    result=subprocess.run([str(node),'-',str(ROOT/'review')],input=script,text=True,capture_output=True)
    need(result.returncode==0,'HTML JavaScript verification failed: '+result.stderr);log(result.stdout.strip())
    page=(ROOT/'review/index.html').read_text(encoding='utf-8')
    for private in ['quality_score','model_confidence','primary_global_rank','model_probabilities',
                    'suggested_alternative','alternative_class_index','probability_alternative','frac_noise']:
        need(private not in page,'Coordinator metadata leaked into reviewer page: '+private)
        need(all(private not in r for r in public),'Coordinator metadata leaked into public case CSV')


def generate_review(frac):
    global REVIEW_OUTPUTS_ALLOWED
    need(not (ROOT/'review').exists(),'Review already exists; refusing to overwrite any human evidence or decisions')
    log('Stage 2: verifying saved arrays/mask/candidates; no PriVi loading, training, scoring or threshold search')
    meta,rows,selected=load_approved_review(frac)
    before_guard=guard();checkpoint_before=sha(CHECKPOINT);need(checkpoint_before==CHECKPOINT_SHA,'Frozen checkpoint changed')
    protected={p.relative_to(ROOT).as_posix():sha(p) for base in ['artifacts','results'] for p in (ROOT/base).rglob('*') if p.is_file()}
    summary_before=(ROOT/'SUMMARY.md').read_bytes();cache={}
    for s in selected:
        row=rows[s['row_index']]
        if row['video'] not in cache:cache[row['video']]=native_review_frames(row,meta)
        validate_native_clip(row,cache[row['video']])
    log('Approved saved set PASS: 27 clips, 27 unique samples, 22 videos; all native interval/target labels verified')
    REVIEW_OUTPUTS_ALLOWED=True
    presented=[dict(s) for s in selected];random.Random(SEED).shuffle(presented)
    public=[];hidden=[];proofs={};lookup={}
    for number,s in enumerate(presented,1):
        case=f'case_{number:03d}';row=rows[s['row_index']];lookup[case]=row
        log(f'Review media {number}/27: {case}, source {row["video"]}, native ape_id={row["track_id"]}')
        proof=render_review(case,row,cache[row['video']],meta);proofs[case]=proof;fps=row['source_fps']
        public.append(dict(case_id=case,source_video=row['video'],native_ape_id=row['track_id'],
            original_label=row['original_action'],questioned_label=row['original_action'],
            clip_start_frame=row['start_frame_index'],clip_end_frame=row['end_frame_index'],anchor_frame=row['frame_index'],
            clip_start_timestamp=row['start_frame_index']/fps,clip_end_timestamp=row['end_frame_index']/fps,
            anchor_timestamp=row['timestamp_seconds'],class_definition=WORKING_DESCRIPTIONS[row['original_action']],
            video_path=f'media/{case}.mp4',anchor_image_path=f'media/{case}.jpg',evidence_warning=proof['evidence_warning'],
            excerpt_first_frame=proof['first_frame'],excerpt_last_frame=proof['last_frame'],
            interval_start_in_excerpt=(row['start_frame_index']-proof['first_frame'])/fps,
            interval_end_in_excerpt=(row['end_frame_index']-proof['first_frame'])/fps,
            interval_end_exclusive_in_excerpt=(row['end_frame_index']-proof['first_frame']+1)/fps,
            anchor_in_excerpt=(row['frame_index']-proof['first_frame'])/fps,
            excerpt_duration=proof['decoded_frames']/fps,native_target_box_coverage=proof['target_box_coverage']))
        hidden.append(dict(case_id=case,sample_id=row['sample_id'],approved_frac_noise=frac,
            provisional_score_rank=int(s['rank']),cleanlab_global_rank=int(s['primary_global_rank']),
            within_original_class_rank=int(s['within_primary_class_rank']),label_quality_score=float(s['quality_score']),
            original_class_index=s['model_class_index'],original_class=row['original_action'],
            suggested_alternative_class=s['suggested_alternative'],suggested_alternative_index=s['alternative_class_index'],
            suggested_alternative_probability=float(s['probability_alternative']),model_probabilities=s['model_probabilities'],
            source_annotation=row['source_annotation'],filtered_annotation=row['filtered_annotation'],
            source_video_path=row['source_video_path'],native_ape_id=row['track_id'],
            native_interval_provenance=json.dumps({k:row[k] for k in ['sample_id','run_id','start_frame_index','end_frame_index','frame_index','source_frame_id','source_detection_index','annotated_instances','source_fps','fold','group_id']},separators=(',',':')),
            native_bbox_provenance=json.dumps(proof,separators=(',',':')),potential_temporal_redundancy='',verification_provenance=''))
    for record in hidden:
        case=record['case_id'];a=lookup[case];pa=proofs[case];links=[]
        for other in hidden:
            other_case=other['case_id'];b=lookup[other_case];pb=proofs[other_case]
            if case==other_case or a['video']!=b['video']:continue
            links.append(dict(other_case_id=other_case,other_sample_id=b['sample_id'],same_native_target=a['track_id']==b['track_id'],
                same_native_action_run=a['run_id']==b['run_id'],
                actual_excerpt_overlap=max(pa['first_frame'],pb['first_frame'])<=min(pa['last_frame'],pb['last_frame']),
                questioned_interval_overlap=max(a['start_frame_index'],b['start_frame_index'])<=min(a['end_frame_index'],b['end_frame_index'])))
        record['potential_temporal_redundancy']=json.dumps(dict(stage1_pair_counts=meta['cleanlab']['provisional']['temporal_repetition'],related_cases=links),separators=(',',':'))
    write_csv('review/review_cases.csv',public)
    write_csv('review/review_template.csv',[dict(case_id=r['case_id'],reviewer_name='',decision='',short_reason='',optional_notes='') for r in public])
    out('review/index.html').write_text(make_review_html(public),encoding='utf-8')
    verify_review_html(public)
    expected_ids={f'case_{i:03d}' for i in range(1,28)}
    need({r['case_id'] for r in public}=={r['case_id'] for r in hidden}==expected_ids,'CSV/HTML case IDs differ')
    template=read_csv(ROOT/'review/review_template.csv')
    need(len(template)==27 and {r['case_id'] for r in template}==expected_ids,'Review template missing/extra IDs')
    need(all(not r[k] for r in template for k in ['reviewer_name','decision','short_reason','optional_notes']),'Human decisions must be blank')
    need({r['sample_id'] for r in hidden}=={s['sample_id'] for s in selected},'A saved flag was omitted or a new case added')
    need(len(list((ROOT/'review/media').glob('*.mp4')))==27 and len(list((ROOT/'review/media').glob('*.jpg')))==27,'Wrong media count')
    need(protected=={p.relative_to(ROOT).as_posix():sha(p) for base in ['artifacts','results'] for p in (ROOT/base).rglob('*') if p.is_file()},'Stage 1 computations/results changed')
    need(checkpoint_before==sha(CHECKPOINT),'PriVi checkpoint changed')
    log('Verifying protected source data, other experiments and workspace files remain unchanged')
    need(before_guard==guard(),'Original dataset/other project files changed during Stage 2')
    verification=dict(approved_frac_noise=frac,samples=27,source_videos=22,seed=SEED,
        stage1_artifact_sha256=protected,checkpoint_sha256=checkpoint_before,
        original_class_counts=dict(EXPECTED_REVIEW_CLASSES),source_and_workspace_preserved=True,
        entire_questioned_intervals_verified=True,all_frames_decoded=True,all_native_boxes_verified=True,
        html_verification='27-page JavaScript DOM harness, navigation, seek controls and local links; actual Chrome/Edge playback not automated',
        stage1_summary_prefix_sha256=hashlib.sha256(summary_before).hexdigest())
    hidden[0]['verification_provenance']=json.dumps(verification,separators=(',',':'))
    write_csv('review/hidden_metadata.csv',hidden)
    section=('\n\n## Stage 2 — approved 27-case manual review\n\n'
        'Status: **PASS — READY FOR HUMAN REVIEW**. The historical Stage 1 pending-approval status above is preserved; the project owner subsequently approved frac_noise=0.1375. Stage 1 artifacts/results and their metadata were NOT rewritten.\n\n'
        'Exactly all 27 saved flags / unique samples from 22 videos are included, with no top-25 limit, re-ranking selection, new cutoff or diversity/class quotas. Source class counts: '+json.dumps(EXPECTED_REVIEW_CLASSES)+'. Presentation is shuffled with seed '+str(SEED)+'. Original provisional/primary/per-class ranks, model alternatives/probabilities and temporal links are only in review/hidden_metadata.csv. Scores and model suggestions are hidden from initial review.\n\n'
        'Every excerpt covers the ENTIRE questioned native clip and up to two seconds of context on either side, at source FPS. Original full-frame footage is retained with a separate header, native target yellow / other chimp gray boxes, inclusive clip START/END labels, anchor marker, and a marked interval bar. Only exact native frame/ape_id annotations are drawn; ID 0 is valid. Rendered boxes are clipped to valid pixels while original XYXY floats and source detection positions are retained in coordinator provenance. No detector, tracker, interpolation, model crop, role swap or manufactured native box is used. Missing context boxes display an identity warning. Native large-box-jump candidates are explicitly flagged as insufficient target-identification evidence without inventing human decisions.\n\n'
        'All 27 videos were fully decoded, all 27 JPEG anchors opened, all questioned intervals/targets verified against raw and filtered native records, and every rendered native box traced to its source. The 27 HTML views, selector/navigation, seek controls and 54 local media references passed a JavaScript DOM harness. Actual interactive Chrome/Edge playback was not automated; files use H.264/yuv420p and an offline static page with no network dependency.\n\n'
        'Stage 1 features, OOF, models, issue arrays, scores, thresholds, provisional flags and run_metadata.json are byte-identical. Frozen checkpoint SHA unchanged. Original PanAf data, prior ChimpACT work, other experiments, audits/harmonisation and workspace files were checked unchanged. Verification hashes are embedded in the first coordinator metadata row, not in a duplicate report/cache.\n\n'
        'Open review/index.html in Chrome/Edge, and save your human decisions in review/review_template.csv. No autosave is claimed. All 27 reviewer fields start blank. FLAG_CORRECT means the original annotation is wrong; FLAG_INCORRECT means it is supported. The model alternative is not a confirmed replacement. Judge the complete interval, not only the anchor/context. Remaining outcomes: AMBIGUOUS and INSUFFICIENT_VISUAL_EVIDENCE.\n\n'
        'Read-only completion check: `.venv/Scripts/python.exe -B -u data_quality/PanAf500_cleanlabs/run.py --check-review`. No annotations were corrected. **STOP: Awaiting human adjudication.**\n')
    with (ROOT/'SUMMARY.md').open('ab') as f:f.write(section.encode('utf-8'))
    need((ROOT/'SUMMARY.md').read_bytes().startswith(summary_before),'Stage 1 summary was not preserved')
    readme=ROOT/'README.md';instructions=('\n\n## Stage 2 manual review\n\n'
        'Open `review/index.html` locally in Chrome or Edge. No server, account or internet is needed. '
        'Keep the entire review folder together. Use the selector/Previous/Next and the interval-start/anchor/end buttons. '
        'Gold marks the complete annotation interval; the surrounding context may contain other actions. '
        'Check the yellow TARGET ape_id, including ID 0, and read any identity warning.\n\n'
        'Open `review/review_template.csv` in Excel/a CSV editor, preserve all case IDs, and save reviewer_name, decision and short_reason for each case; optional_notes can record changed behaviour frames or a proposed correction. '
        '**The HTML does not autosave. The CSV is authoritative.** Do not open coordinator-only `hidden_metadata.csv` before independent judgement.\n\n'
        '- `FLAG_CORRECT`: original label is wrong.\n- `FLAG_INCORRECT`: original label is supported.\n'
        '- `AMBIGUOUS`: visible target, unresolved behaviour/policy.\n- `INSUFFICIENT_VISUAL_EVIDENCE`: target/visibility/motion evidence inadequate.\n\n'
        'The questioned label equals the original label because that is the label being challenged. '
        'Do not infer that a model-suggested replacement must be correct. Working descriptions are not formal publisher exclusion rules. '
        'For sitting_on_back, judge the native passenger target, not the carrier. '
        'All 27 approved cases are retained, including correlated clips; there are no human decisions yet.\n\n'
        'Check completion from the project root: `.venv/Scripts/python.exe -B -u data_quality/PanAf500_cleanlabs/run.py --check-review`. '
        'This only reads and validates decisions; it does not train, score, correct labels or overwrite the CSV.\n')
    if readme.exists():
        with readme.open('ab') as f:f.write(instructions.encode('utf-8'))
    else:readme.write_text('# PanAf500 chimp-only Cleanlab\n\nStage 1 methods/results: SUMMARY.md. Saved computations remain in artifacts/ and results/.\n'+instructions,encoding='utf-8')
    size=sum(p.stat().st_size for p in (ROOT/'review').rglob('*') if p.is_file())
    print('\nPANAF500 CLEANLAB — STAGE 2\n\nApproved frac_noise: 0.1375\n\nOriginal flagged samples: 27\nCases selected for review: 27\nSource videos represented: 22\n\nSTAGE 1 PRESERVATION\nPriVi features unchanged: YES\nOOF probabilities unchanged: YES\nClassification models unchanged: YES\nCleanlab flags unchanged: YES\nThreshold results unchanged: YES\n\nREVIEW OUTPUTS\nVideos generated: 27/27\nAnchor images generated: 27/27\nNative bbox provenance verified: YES\nOriginal chimp-only source verified: YES\nHTML review interface verified: YES (data/navigation/links/seek harness; interactive browser not automated)\nCSV case alignment verified: YES')
    print(f'\nReview interface:\n{ROOT/"review/index.html"}\n\nReview template:\n{ROOT/"review/review_template.csv"}\n\nSUMMARY.md:\n{ROOT/"SUMMARY.md"}\n\nReview package size: {size/1024**2:.2f} MiB')
    print('\nSTAGE 2 STATUS: PASS\nREADY FOR HUMAN REVIEW: YES\n\nSTOP: Awaiting human adjudication.',flush=True)
    REVIEW_OUTPUTS_ALLOWED=False


def check_review_records(records):
    expected={f'case_{i:03d}' for i in range(1,28)};ids=[r.get('case_id','') for r in records]
    required={'case_id','reviewer_name','decision','short_reason','optional_notes'}
    structure=len(ids)==27 and len(set(ids))==27 and set(ids)==expected and all(required.issubset(r) for r in records)
    complete=0;invalid=[];blank=[]
    for row in records:
        decision=row.get('decision','').strip();name=row.get('reviewer_name','').strip();reason=row.get('short_reason','').strip()
        if decision in REVIEW_DECISIONS and name and reason:complete+=1
        elif any(row.get(k,'').strip() for k in ['reviewer_name','decision','short_reason','optional_notes']):invalid.append(row.get('case_id','(missing)'))
        else:blank.append(row.get('case_id','(missing)'))
    return dict(valid_case_structure=structure,complete=complete,expected=27,invalid_rows=invalid,blank_rows=blank,
                missing_case_ids=sorted(expected-set(ids)),unexpected_case_ids=sorted(set(ids)-expected))


def check_review():
    path=ROOT/'review/review_template.csv';before=sha(path);result=check_review_records(read_csv(path));need(before==sha(path),'Checker changed human CSV')
    print('PANAF500 MANUAL REVIEW — READ-ONLY COMPLETION CHECK')
    print(f'Completed rows: {result["complete"]}/27\nValid case structure: {result["valid_case_structure"]}\nInvalid/incomplete populated rows: {result["invalid_rows"]}\nBlank rows: {result["blank_rows"]}\nMissing IDs: {result["missing_case_ids"]}\nUnexpected IDs: {result["unexpected_case_ids"]}')
    ready=result['valid_case_structure'] and result['complete']==27 and not result['invalid_rows']
    print('COMPLETE' if ready else 'INCOMPLETE — exactly 27 rows; exact allowed decision, reviewer name and short reason required.')
    return 0 if ready else 1


def dispatch(args):
    if args.check_review:
        need(not args.frac_noise,'Completion checking does not accept a threshold');return check_review()
    if args.generate_review:
        need(args.frac_noise==[.1375],'Stage 2 requires the exact approved --frac-noise 0.1375')
        generate_review(args.frac_noise[0]);return 0
    need(not args.frac_noise or args.analyse_only,'Additional user-requested thresholds require --analyse-only')
    main(args.analyse_only,args.frac_noise);return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--analyse-only',action='store_true',help='Reuse saved OOF, no extraction/training; stop after threshold reporting')
    mode.add_argument('--generate-review',action='store_true',help='Approved Stage 2: all 27 saved flags at 0.1375, no model/scoring work')
    mode.add_argument('--check-review',action='store_true',help='Read-only completion validation; no decisions or computations generated')
    parser.add_argument('--frac-noise',type=float,action='append',help='Requested analysis fraction, or exact approved 0.1375 for --generate-review')
    sys.exit(dispatch(parser.parse_args()))
