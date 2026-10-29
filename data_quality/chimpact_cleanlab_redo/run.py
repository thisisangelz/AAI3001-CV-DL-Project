"""Isolated native-label ChimpACT OOF/Cleanlab redo. Run with python -B run.py.

Only this directory is writable. Existing flags, probabilities and human outcomes
are never inputs. The only old experimental input is a hash-verified feature cache.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import csv
import gc
import hashlib
import html
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import tempfile
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
RAW = PROJECT / 'data/ChimpACT_release_v1'
OLD = PROJECT / 'data_quality/chimpact/full_oof_v1'
OOF = 'artifacts/required_oof_outputs/'
CL = 'artifacts/cleanlab_outputs/'
META = CL + 'run_metadata.json'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(PROJECT))
import cv2
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
import sklearn
import cleanlab
from cleanlab.multilabel_classification import filter as ml_filter, rank as ml_rank
from cleanlab.count import get_confident_thresholds
import imageio_ffmpeg
from notebooks.video_pipeline.video import (
    sample_centered_frame_indices, crop_rgb_frames, preprocess_frames_for_privi,
)

SEED = 20261027
SETTINGS = dict(seed=SEED, folds=4, epochs=20, batch_size=256, learning_rate=3e-4,
                weight_decay=1e-3, loss='unweighted BCEWithLogitsLoss',
                head='LayerNorm(1024) -> Linear(1024,23)',
                calibration=False, early_stopping=False, threshold_tuning=False,
                support='all outer folds: >=3 positive training sessions; both training polarities')
FRACS = (1.0, .5, .25, .1, .05, .025, .01)
SOURCE = 'https://arxiv.org/html/2310.16447v1#A1.T1'
NAMES = ['moving','climbing','resting','sleeping','solitary object playing','eating',
         'manipulating object','grooming','being groomed','aggressing','embracing',
         'begging','being begged from','taking object','losing object','carrying',
         'being carried','nursing','being nursed','playing','touching','erection','displaying']
# Short paraphrases of official Table A1; no inferred co-label inheritance.
DEFINITIONS = [
    'Horizontal travel, including walking or running.',
    'Vertical movement up or down structures.',
    'Stationary standing, sitting, or lying.',
    'Resting with eyes kept closed.',
    'Non-social, non-goal-directed object play or exploration.',
    'Consuming or processing food.',
    'Handling inanimate objects, excluding eating.',
    'Cleaning another chimpanzee\'s fur or body.',
    'Receiving fur or body cleaning.',
    'Agonistic charging, chasing, hitting, or biting.',
    'Arm-based embrace, distinct from carrying.',
    'Requesting another chimpanzee\'s food or object.',
    'Receiving a food or object request.',
    'Acquiring another chimpanzee\'s possession.',
    'Having one\'s possession taken.',
    'Transporting another chimpanzee for over two steps.',
    'Being transported for over two steps.',
    'Female breastfeeding an infant or juvenile.',
    'Infant or juvenile receiving breastfeeding.',
    'Friendly, teasing, or mock-fighting physical interaction.',
    'Social body contact outside other defined social categories.',
    'Having an erect penis.',
    'Male dominance display involving swagger and escalating gestures/calls.',
]
DECISIONS = ['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE']
FILTER = dict(filter_by='prune_by_noise_rate', min_examples_per_class=1,
              return_indices_ranked_by=None, n_jobs=1, verbose=False, low_memory=False)
MATRIX_SHA = 'e12195a6e5ad5688a4bd16cd18628f9ed6033942d626815880470116b6d33fe4'
THREAD = threading.local()


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def out(name):
    p = (ROOT / name).resolve()
    need(p.is_relative_to(ROOT) and p != ROOT, 'Output escapes isolated experiment')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(name, value):
    p = out(name)
    tmp = p.with_name(p.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(p)


def save_npz(name, **values):
    p = out(name)
    tmp = p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(p)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(name, rows, fields=None):
    with out(name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def log(message):
    print(f'[{datetime.now().astimezone().isoformat(timespec="seconds")}] {message}', flush=True)


def fingerprint_tree(base, full_hash):
    h = hashlib.sha256()
    count = size = 0
    for p in sorted(Path(base).rglob('*')):
        if p.is_file():
            stat = p.stat(); count += 1; size += stat.st_size
            value = (str(p.relative_to(PROJECT)), stat.st_size, stat.st_mtime_ns,
                     sha(p) if full_hash else '')
            h.update(json.dumps(value).encode())
    return dict(files=count, bytes=size, digest=h.hexdigest(), byte_hashes=full_hash)


def guard_snapshot():
    # Hash original data and ALL old ChimpACT experiments, including human files.
    critical = {'original_chimpact': fingerprint_tree(RAW, True),
                'old_chimpact_experiments': fingerprint_tree(PROJECT/'data_quality/chimpact', True)}
    h = hashlib.sha256(); count = 0
    for base, dirs, files in os.walk(PROJECT):
        dirs[:] = sorted(d for d in dirs if d not in ('.git','.venv','__pycache__','.pytest_cache')
                         and (Path(base)/d).resolve() != ROOT)
        for name in sorted(files):
            p = Path(base)/name; stat = p.stat(); count += 1
            h.update(json.dumps((p.relative_to(PROJECT).as_posix(), stat.st_size, stat.st_mtime_ns)).encode())
    critical['outside_experiment_workspace'] = dict(files=count, digest=h.hexdigest())
    return critical


def raw_video(video):
    payload = read_json(RAW/'labels'/f'{video}.json')
    images = {r['id']:r for r in payload['images']}
    need(len(images) == len(payload['images']), 'Duplicate image IDs')
    indexed = defaultdict(list)
    for pos, a in enumerate(payload['annotations']):
        image = images[a['image_id']]
        frame = int(Path(image['file_name'].replace('\\','/')).stem)*10
        uuid = str(a['bbox_id_ori']).strip()
        need(uuid, 'Missing native target UUID')
        indexed[frame].append((pos, a, image))
    return indexed


def reconstruct():
    text = (RAW/'action_list.txt').read_text()
    entries = {}
    for block in re.findall(r'item\s*\{(.*?)\}', text, re.S):
        entries[int(re.search(r'\bid\s*:\s*(\d+)', block)[1])] = re.search(r'name:\s*"([^"]+)"',block)[1]
    need([entries[i+1] for i in range(23)] == NAMES, 'Native action list/index mismatch')
    split_root = PROJECT/'data/old_stuff/ChimpACT_processed/annotations/action'
    splits = {}
    for s in ['train','val','test']:
        with (split_root/f'{s}_action.ava.csv').open(newline='', encoding='utf-8-sig') as f:
            splits[s] = {Path(r[0]).stem for r in csv.reader(f) if r}
    need(not splits['train'] & (splits['val'] | splits['test']), 'Official video partitions overlap')
    rows = []
    for video in sorted(splits['train']):
        path = RAW/'videos_full'/f'{video}.mp4'
        need(path.is_file(), f'Missing training video {video}')
        probe=cv2.VideoCapture(str(path));need(probe.isOpened(),'Cannot probe source video')
        source_fps=float(probe.get(cv2.CAP_PROP_FPS));probe.release()
        need(math.isfinite(source_fps) and source_fps>0,'Invalid native video frame rate')
        match = re.fullmatch(r'(.+)_clip_(\d+)_(\d+)', video)
        need(match is not None, 'Unparseable parent session')
        for frame, annotations in sorted(raw_video(video).items()):
            for position, a, image in annotations:
                ids = a.get('behaviors')
                need(isinstance(ids,list) and all(type(j) is int and 0<=j<23 for j in ids), 'Missing/unknown/invalid native labels')
                need(not any(k in a for k in ['unknown_behaviors','behavior_mask','ignore_behaviors']), 'Explicit unknown mask needs interpretation')
                uuid = str(a['bbox_id_ori']); x,y,w,h = map(float,a['bbox'])
                box = [max(0.,x),max(0.,y),min(float(image['width']),x+w),min(float(image['height']),y+h)]
                need(w>0 and h>0 and box[2]>box[0] and box[3]>box[1], 'Invalid native box')
                rows.append(dict(sample_id=f'{video}__f{frame:06d}__chimp{uuid}', video=video,
                    session_id=match[1], parent_frame=int(match[2])+frame, frame_index=frame,source_fps=source_fps,
                    chimp_id=uuid, source_video_path=str(path.resolve()), source_annotation=str((RAW/'labels'/f'{video}.json').resolve()),
                    raw_annotation_position=position, raw_annotation_id=a['id'], raw_image_id=a['image_id'],
                    raw_behavior_ids=json.dumps(ids), given_labels=json.dumps([NAMES[j] for j in ids]),
                    raw_bbox_xywh=json.dumps(a['bbox']), bbox_xyxy=json.dumps(box), bbox_visibility=a['bbox_vis']))
    by_id = {r['sample_id']:r for r in rows}
    need(len(by_id)==len(rows)==44668 and len(splits['train'])==127, 'Official-training raw population changed/ambiguous')
    # Cache supplies order only, not labels or membership. Every identity is re-derived above.
    cache = torch.load(OLD/'features/full_training_features_v1.pt', weights_only=True, map_location='cpu')
    ids = list(cache['sample_ids'])
    need(len(ids)==len(set(ids)) and set(ids)==set(by_id), 'Raw/cache sample set mismatch')
    rows = [by_id[sid] for sid in ids]
    y = np.zeros((len(rows),23), np.uint8)
    for i,r in enumerate(rows):
        y[i,json.loads(r['raw_behavior_ids'])] = 1
    need(y[:,0].sum()==2640 and (y.sum(1)==0).sum()==2, 'Raw moving/empty indexing regression')
    need(len({r['session_id'] for r in rows})==19, 'Unexpected sessions')
    return rows, y, cache


class FrameReader:
    def __init__(self):
        self.video = None; self.cap = None; self.cache = OrderedDict()

    def read(self, path, centre):
        if path != self.video:
            if self.cap is not None: self.cap.release()
            self.cap = cv2.VideoCapture(path); need(self.cap.isOpened(), f'Cannot open {path}')
            self.video = path; self.cache.clear()
        indices = sample_centered_frame_indices(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), centre,16,64)
        frames = []
        for index in indices:
            if index not in self.cache:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES,index); ok,bgr = self.cap.read()
                need(ok, 'Native video frame decode failed')
                self.cache[index] = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                if len(self.cache)>96: self.cache.popitem(last=False)
            self.cache.move_to_end(index); frames.append(self.cache[index])
        return np.stack(frames)

    def __del__(self):
        if self.cap is not None: self.cap.release()


def prepare_clip(row):
    if not hasattr(THREAD,'reader'): THREAD.reader = FrameReader()
    frames = THREAD.reader.read(row['source_video_path'],row['frame_index'])
    return preprocess_frames_for_privi(crop_rgb_frames(frames,json.loads(row['bbox_xyxy']),context_scale=1.4),image_size=224)


def verified_features(rows, cache, meta):
    config_path = OLD/'features/fp16_v1/extraction_config.json'
    provenance_path = OLD/'features/fp16_v1/feature_provenance.json'
    config = read_json(config_path); provenance = read_json(provenance_path)
    need(config == provenance['config'], 'Frozen extraction configuration differs from provenance')
    need(sha(OLD/'features/full_training_features_v1.pt')==MATRIX_SHA, 'Cached feature matrix hash mismatch')
    need(sha(OLD/'features/feature_index.csv')==provenance['feature_index_sha256'], 'Feature index hash mismatch')
    checkpoint = Path(config['checkpoint_path'])
    need(sha(checkpoint)==config['checkpoint_sha256'], 'Frozen encoder checkpoint changed')
    need(sha(PROJECT/'notebooks/video_pipeline/video.py')==config['preprocessing_source_sha256'], 'Preprocessing source changed')
    for relative,expected in config['vendor_source_hashes'].items():
        need(sha(PROJECT/'notebooks/privi-main/privi'/relative)==expected, 'Vendor source changed: '+relative)
    features = cache['features'].float().clone()
    need(features.shape==(44668,1024) and torch.isfinite(features).all(), 'Invalid cache tensor')
    index = read_csv(OLD/'features/feature_index.csv')
    need([r['sample_id'] for r in index]==[r['sample_id'] for r in rows], 'Feature row order mismatch')
    reuse = defaultdict(list); refresh = []
    for i,r in enumerate(index):
        need(int(r['matrix_row'])==i, 'Cache matrix index mismatch')
        if r['feature_origin']=='current_foreground_extraction': reuse[r['source_file']].append(i)
        else: refresh.append(i)
    config_hash = sha(config_path)
    for source, positions in reuse.items():
        p = Path(source); relative = str(p.relative_to(OLD))
        need(relative in provenance['feature_chunks'] and sha(p)==provenance['feature_chunks'][relative], 'Unverified cache chunk')
        chunk = torch.load(p,weights_only=True,map_location='cpu')
        need(chunk['extraction_config_sha256']==config_hash, 'Cache chunk semantic mismatch')
        for i in positions:
            j = int(index[i]['source_row'])
            need(chunk['sample_ids'][j]==rows[i]['sample_id'] and torch.equal(chunk['features'][j].float(),features[i]), 'Cache chunk/sample mismatch')
    need(len(refresh)==5145 and sum(map(len,reuse.values()))==39523, 'Unexpected cache provenance populations')
    details = dict(meta.get('features',{}))
    details.update(dict(reused=39523,regenerated=len(refresh),reason='All historical/benchmark rows refreshed; only complete FP16 chunk lineage reused.',
        source_matrix_sha256=MATRIX_SHA,checkpoint_sha256=config['checkpoint_sha256'],config=config,
        cache_sources={str(Path(s).relative_to(PROJECT)):sha(s) for s in reuse},
        pretraining_leakage_limit='Frozen upstream representation; supervised heads are strictly session held out. Upstream pretraining exposure is not certified session-disjoint.'))
    meta['features']=details
    path = out(OOF+'refreshed_features.npz')
    ids = np.asarray([rows[i]['sample_id'] for i in refresh])
    fresh = np.full((len(refresh),1024), np.nan,np.float32)
    if path.exists():
        saved = np.load(path,allow_pickle=False)
        need(np.array_equal(saved['sample_ids'],ids) and str(saved['config_sha256'])==config_hash, 'Refresh resume configuration changed')
        fresh = saved['features']; need(fresh.shape==(len(refresh),1024), 'Invalid resumed feature shape')
    missing = np.flatnonzero(~np.isfinite(fresh).all(1))
    if len(missing):
        need(torch.cuda.is_available(), 'CUDA needed for historical feature refresh')
        sys.path.insert(0,str(PROJECT/'notebooks/privi-main'))
        from privi.backbones.vjepa import VJEPA
        torch.manual_seed(SEED); captured = io.StringIO(); started=time.perf_counter()
        with redirect_stdout(captured),redirect_stderr(captured):
            model=VJEPA(dict(pretrained_path=str(checkpoint),training_mode='frozen',out_layers=[23],dtype='float16'),device='cuda')
        model.eval(); model.requires_grad_(False)
        need(model.mixed_precision and model.dtype==torch.float16 and not any(p.requires_grad for p in model.parameters()), 'Backbone not frozen FP16')
        observed = {}
        def projection_dtype(module, inputs, result):
            observed['qkv_dtype'] = str(result.dtype)
        hook = model.encoder.blocks[0].attn.qkv.register_forward_hook(projection_dtype)
        meta['features']['model_loading_seconds']=time.perf_counter()-started
        meta['features']['model_loading_output_sha256']=hashlib.sha256(captured.getvalue().encode()).hexdigest()
        log(f'Feature refresh: {len(missing):,} missing / 5,145, batch=4; 39,523 verified cached rows reused')
        t=time.perf_counter(); last=0
        with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
            for start in range(0,len(missing),4):
                positions=missing[start:start+4]
                clips=list(pool.map(prepare_clip,[rows[refresh[j]] for j in positions]))
                with torch.autocast('cuda',dtype=torch.float16):
                    tokens=model(torch.stack(clips).to('cuda'))[23]
                    values=tokens.mean(1).float().cpu().numpy()
                need(observed.get('qkv_dtype')=='torch.float16', 'Encoder attention projection FP16 inactive')
                need(values.shape==(len(positions),1024) and np.isfinite(values).all(), 'Bad regenerated embedding')
                fresh[positions]=values
                done=min(start+len(positions),len(missing))
                if done-last>=128 or done==len(missing):
                    save_npz(OOF+'refreshed_features.npz',sample_ids=ids,features=fresh,config_sha256=np.asarray(config_hash))
                    elapsed=time.perf_counter()-t
                    log(f'  feature refresh {done:,}/{len(missing):,}; {done/elapsed:.2f} samples/s; ETA {(len(missing)-done)*elapsed/max(1,done)/60:.1f} min')
                    last=done
        meta['features']['refresh_seconds']=time.perf_counter()-t
        meta['features']['precision_check']=dict(attention_projection_dtype=observed['qkv_dtype'],token_output_dtype=str(tokens.dtype),embedding_storage='float32')
        meta['features']['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
        hook.remove()
        del model; gc.collect(); torch.cuda.empty_cache()
    need(np.isfinite(fresh).all(), 'Incomplete refreshed features')
    features[refresh]=torch.from_numpy(fresh)
    meta['features']['refreshed_file_sha256']=sha(path)
    return features


def support_and_folds(rows,y):
    groups=np.asarray([r['session_id'] for r in rows])
    folds=list(GroupKFold(4).split(np.zeros(len(rows)),groups=groups))
    fold_ids=np.full(len(rows),-1,np.int16); support=[]; membership=[]
    for f,(train,held) in enumerate(folds):
        a,b=set(groups[train]),set(groups[held]); need(not a&b,'Session leakage')
        need((fold_ids[held]==-1).all(),'Duplicate held-out assignment'); fold_ids[held]=f
        membership.append(dict(fold=f,training_samples=len(train),held_out_samples=len(held),training_sessions=sorted(a),held_out_sessions=sorted(b)))
        for j,name in enumerate(NAMES):
            pos=int(y[train,j].sum()); neg=len(train)-pos
            ps=len(set(groups[train][y[train,j]==1]))
            support.append(dict(fold=f,native_class_index=j,action=name,training_positives=pos,
                training_negatives=neg,positive_training_sessions=ps,held_out_positives=int(y[held,j].sum()),
                supported=bool(ps>=3 and pos>0 and neg>0)))
    supported=np.asarray([all(r['supported'] for r in support if r['native_class_index']==j) for j in range(23)])
    need((fold_ids>=0).all(),'Missing held-out probabilities')
    return groups,folds,fold_ids,supported,support,membership


class Head(nn.Module):
    def __init__(self):
        super().__init__(); self.norm=nn.LayerNorm(1024); self.linear=nn.Linear(1024,23)

    def forward(self,x):
        return self.linear(self.norm(x))


def tensor_state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def predict(model,x,indices,device):
    model.eval(); result=[]
    with torch.inference_mode():
        for start in range(0,len(indices),512):
            result.append(torch.sigmoid(model(x[indices[start:start+512]].to(device))).cpu().numpy())
    return np.concatenate(result)


def train_oof(x,y,rows,folds,fold_ids,meta):
    probs=np.full(y.shape,np.nan,np.float32); models=[]; summaries=[]
    device='cuda' if torch.cuda.is_available() else 'cpu'; truth=torch.from_numpy(y.astype(np.float32))
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    for f,(train,held) in enumerate(folds):
        seed=SEED+f; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device=='cuda':torch.cuda.manual_seed_all(seed)
        model=Head().to(device); initial=tensor_state_hash(model.state_dict())
        optimizer=torch.optim.AdamW(model.parameters(),lr=SETTINGS['learning_rate'],weight_decay=SETTINGS['weight_decay'])
        generator=torch.Generator().manual_seed(seed); history=[]; started=time.perf_counter()
        log(f'Fresh OOF head {f+1}/4 on {device}: {len(train):,} training; {len(held):,} held out')
        for epoch in range(SETTINGS['epochs']):
            model.train(); order=train[torch.randperm(len(train),generator=generator).numpy()]; total=0.
            for start in range(0,len(order),SETTINGS['batch_size']):
                ix=order[start:start+SETTINGS['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.binary_cross_entropy_with_logits(model(x[ix].to(device)),truth[ix].to(device))
                need(torch.isfinite(loss).item(),'Nonfinite training loss'); loss.backward(); optimizer.step()
                total+=loss.item()*len(ix)
            history.append(total/len(train))
            if epoch in [0,4,9,14,19]:log(f'  fold {f}, epoch {epoch+1}/20, BCE={history[-1]:.6f}')
        pred=predict(model,x,held,device); probs[held]=pred
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        # Reload/replay the actual producing checkpoint, not a second fitted model.
        clone=Head().to(device); clone.load_state_dict(state)
        replay=predict(clone,x,held,device)
        need(np.allclose(pred,replay,atol=1e-7,rtol=1e-6),'Saved producing model replay failed')
        record=dict(fold=f,seed=seed,fresh_initialization=True,initial_state_sha256=initial,
                    final_state_sha256=tensor_state_hash(state),training_samples=len(train),held_out_samples=len(held),
                    training_id_sha256=hashlib.sha256('\n'.join(rows[i]['sample_id'] for i in train).encode()).hexdigest(),
                    held_out_id_sha256=hashlib.sha256('\n'.join(rows[i]['sample_id'] for i in held).encode()).hexdigest(),
                    loss_by_epoch=history,seconds=time.perf_counter()-started,replay_max_abs_error=float(np.max(abs(pred-replay))))
        models.append(dict(state=state,metadata=record)); summaries.append(record)
        del model,clone,optimizer
    need(probs.shape==(44668,23) and np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all(),'Invalid fresh OOF matrix')
    torch.save(dict(settings=SETTINGS,class_names=NAMES,models=models,fold_ids=torch.from_numpy(fold_ids.copy()),
                    feature_cache_sha256=MATRIX_SHA,refreshed_feature_sha256=meta['features']['refreshed_file_sha256']),out(OOF+'models.pt'))
    meta['training']=dict(device=device,folds=summaries,epochs_chosen_before_training=True,
                          official_val_test_used=False,old_predictions_or_heads_loaded=False)
    return probs


def diagnostic(y,p):
    result=[]
    for j,name in enumerate(NAMES):
        a=y[:,j]; b=p[:,j]; prevalence=float(a.mean()); pos=int(a.sum())
        ece=0.
        for lower in np.arange(0,1,.1):
            m=(b>=lower)&(b<(lower+.1) if lower<.9 else b<=1)
            if m.any():ece+=float(m.mean()*abs(float(a[m].mean())-float(b[m].mean())))
        brier=float(np.mean((b-a)**2)); base=prevalence*(1-prevalence)
        result.append(dict(native_class_index=j,action=name,positive_count=pos,prevalence=prevalence,
            average_precision=float(average_precision_score(a,b)) if pos else None,
            auroc=float(roc_auc_score(a,b)) if 0<pos<len(a) else None,mean_probability=float(b.mean()),
            brier=brier,brier_skill=1-brier/base if base else None,ece_10_equal_bins=ece))
    return result


def cleanlab_analysis(rows,y,p,supported,meta):
    supported_ix=np.flatnonzero(supported); compact_y=y[:,supported]; compact_p=p[:,supported]
    need(len(supported_ix)>0,'No adequately supported classes')
    labels=[np.flatnonzero(r).tolist() for r in compact_y]
    scores=np.full(p.shape,np.nan,np.float64)
    scored=ml_rank.get_label_quality_scores_per_class(labels,compact_p,method='self_confidence',adjust_pred_probs=False)
    need(scored.shape==compact_y.shape and np.allclose(scored,np.where(compact_y==1,compact_p,1-compact_p)), 'Per-class self-confidence direction/orientation error')
    scores[:,supported]=scored
    masks=[]; counts=[]; captured=[]
    previous=None
    for frac in FRACS:
        log(f'Cleanlab per-class prune_by_noise_rate, frac_noise={frac:g}; {len(supported_ix)} supported classes')
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            compact=ml_filter.find_multilabel_issues_per_class(labels,compact_p,frac_noise=frac,**FILTER)
        captured.extend(dict(frac_noise=frac,message=str(w.message)) for w in ws)
        need(compact.shape==compact_y.shape and compact.dtype==bool,'Unexpected Cleanlab issue API shape')
        mask=np.zeros(y.shape,bool);mask[:,supported]=compact;masks.append(mask)
        counts.append(dict(frac_noise=frac,flagged_pairs=int(mask.sum()),unique_samples=int(mask.any(1).sum()),
            missing_positive_flags=int((mask&(y==0)).sum()),questioned_existing_positive_flags=int((mask&(y==1)).sum()),
            represented_classes=json.dumps([NAMES[j] for j in np.flatnonzero(mask.any(0))]),
            supported_classes=json.dumps([NAMES[j] for j in supported_ix]),
            unsupported_classes=json.dumps([NAMES[j] for j in np.flatnonzero(~supported)]),
            overlap_with_primary_pairs=int((mask&masks[0]).sum()),
            outside_primary_pairs=int((mask&~masks[0]).sum()),
            outside_previous_pairs=0 if previous is None else int((mask&~previous).sum()),
            nested_in_previous=True if previous is None else bool(not (mask&~previous).any())))
        previous=mask
    mask=masks[0]; candidates=[]
    for i,j in zip(*np.where(mask)):
        candidates.append(dict(row_index=int(i),native_class_index=int(j),sample_id=rows[i]['sample_id'],
            action=NAMES[j],direction='MISSING_POSITIVE' if y[i,j]==0 else 'QUESTION_EXISTING_POSITIVE',
            quality_score=float(scores[i,j]),model_probability=float(p[i,j])))
    candidates.sort(key=lambda r:(r['quality_score'],r['sample_id'],r['native_class_index']))
    class_rank=Counter()
    for rank,r in enumerate(candidates,1):
        class_rank[r['action']]+=1;r['original_candidate_rank']=rank;r['within_class_flag_rank']=class_rank[r['action']]
    save_csv('results/all_flagged_pairs.csv',candidates,fields=['row_index','native_class_index','sample_id','action','direction','quality_score','model_probability','original_candidate_rank','within_class_flag_rank'])
    save_csv('results/threshold_counts.csv',counts)
    save_npz(CL+'issue_arrays.npz',frac_noise=np.asarray(FRACS),masks=np.asarray(masks),per_class_quality_scores=scores,supported=supported)
    class_counts=[]
    for j,name in enumerate(NAMES):
        class_counts.append(dict(native_class_index=j,action=name,original_positive_count=int(y[:,j].sum()),
            status='EVALUATED' if supported[j] else 'CLEANLAB_NOT_EVALUATED',
            missing_positive_flags=int((mask[:,j]&(y[:,j]==0)).sum()) if supported[j] else None,
            questioned_existing_positive_flags=int((mask[:,j]&(y[:,j]==1)).sum()) if supported[j] else None,
            total_flagged=int(mask[:,j].sum()) if supported[j] else None))
    meta['cleanlab']=dict(version=cleanlab.__version__,filter=FILTER,primary_frac_noise=1.,rank_method='self_confidence',
        adjust_pred_probs=False,compact_column_to_native_index=supported_ix.tolist(),warnings=captured,
        counts=counts,per_class=class_counts,old_issue_masks_flags_rankings_or_reviews_loaded=False)
    meta['cleanlab']['binary_confident_thresholds']=[dict(native_class_index=int(j),action=NAMES[j],
        thresholds_absent_present=get_confident_thresholds(y[:,j],np.column_stack([1-p[:,j],p[:,j]])).tolist()) for j in supported_ix]
    print_counts(meta,rows)
    return candidates,mask,scores


def print_counts(meta,rows):
    c=meta['cleanlab']; primary=c['counts'][0]
    print(f'\nTotal ChimpACT training samples: {len(rows)}\nTotal parent sessions: {len({r["session_id"] for r in rows})}\nTotal native classes: 23',flush=True)
    print('Cleanlab-supported classes:',[r['action'] for r in c['per_class'] if r['status']=='EVALUATED'])
    print('Unsupported classes:',[r['action'] for r in c['per_class'] if r['status']!='EVALUATED'])
    print('Total flagged sample-class pairs:',primary['flagged_pairs']);print('Total unique samples flagged:',primary['unique_samples'])
    print('Potential missing-positive flags:',primary['missing_positive_flags']);print('Potential incorrect-existing-positive flags:',primary['questioned_existing_positive_flags'])
    print('Class | Original positives | Missing positive | Question existing positive | Total flagged')
    for r in c['per_class']:
        print(r['action'],'|',r['original_positive_count'],'|',r['missing_positive_flags'],'|',r['questioned_existing_positive_flags'],'|',r['total_flagged'],r['status'])


def shortlist(candidates,rows):
    selected=[];skipped=[];seen=set();videos=set();contexts=defaultdict(list)
    for r in candidates:
        a=rows[r['row_index']]; reason=None
        if r['sample_id'] in seen:reason='SAME_EXACT_SAMPLE'
        elif a['video'] in videos:reason='SAME_VIDEO_ALREADY_SELECTED'
        elif any(abs(a['parent_frame']/a['source_fps']-f)<8 for f in contexts[a['session_id']]):reason='WITHIN_8_SECONDS_SAME_PARENT_CONTEXT_PROXY'
        if reason:
            skipped.append(dict(original_candidate_rank=r['original_candidate_rank'],sample_id=r['sample_id'],action=r['action'],reason=reason));continue
        selected.append(dict(r));seen.add(r['sample_id']);videos.add(a['video']);contexts[a['session_id']].append(a['parent_frame']/a['source_fps'])
        if len(selected)==25:break
    # No weak-class quota and no inspection of video or previous human outcomes.
    rng=random.Random(SEED);rng.shuffle(selected)
    for i,r in enumerate(selected,1):r['case_id']=f'case_{i:03d}'
    return selected,dict(target=25,selected=len(selected),primary='ascending per-class self_confidence',
        deterministic_tie_break='sample ID, native index',presentation_seed=SEED,
        one_class_per_exact_sample=True,one_case_per_video=True,parent_context_separation_seconds=8,
        episode_note='Temporal nonredundancy proxy only; not an independent biological episode count.',
        class_composition=dict(Counter(r['action'] for r in selected)),
        skipped_stronger_flags=skipped,empirical_review_selection_cutoff=max((r['quality_score'] for r in selected),default=None),
        cutoff_interpretation='Budget/diversity selection cutoff, not a validated noise threshold',
        fallback='Return actual count if constraints exhaust pool; never synthesize cases')


def media_one(candidate,row,media_directory=None):
    case=candidate['case_id']; cap=cv2.VideoCapture(row['source_video_path'])
    need(cap.isOpened(),'Cannot open original review video')
    fps=float(cap.get(cv2.CAP_PROP_FPS));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    need(fps>0 and abs(fps-row['source_fps'])<.001,'Native source frame rate changed')
    anchor=row['frame_index'];first=max(0,anchor-round(4*fps));last=min(total-1,anchor+round(4*fps))
    native=raw_video(row['video']); matches=[t for t in native.get(anchor,[]) if str(t[1]['bbox_id_ori'])==row['chimp_id']]
    need(len(matches)==1 and matches[0][0]==row['raw_annotation_position'],'Anchor target annotation mismatch')
    original_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));original_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale=min(1.,960/original_width);width=int(original_width*scale)//2*2;height=int(original_height*scale)//2*2
    sx=width/original_width;sy=height/original_height;bar=80
    if media_directory is None:
        video=out('review/media/'+case+'.mp4'); anchor_path=out('review/media/'+case+'.jpg')
    else:
        directory=Path(media_directory).resolve()
        need(re.fullmatch(r'case_\d{3}',case) is not None,'Invalid staged case filename')
        video=directory/(case+'.mp4');anchor_path=directory/(case+'.jpg')
        need(video.parent==directory and anchor_path.parent==directory,'Staged media escaped temporary directory')
    if video.exists():video.unlink()  # Only this experiment's selected derived media; rebuild after interruption.
    encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-n',
        '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height+bar}','-r',str(fps),'-i','-',
        '-an','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],
        stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    events=[];covered=0;frames=0;anchor_written=False
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    try:
        for frame in range(first,last+1):
            ok,bgr=cap.read();need(ok,'Review context frame decode failed')
            image=cv2.resize(bgr,(width,height));canvas=np.zeros((height+bar,width,3),np.uint8);canvas[bar:]=image
            target_on_frame=False
            entries=native.get(frame,[])
            for pos,a,raw_image in entries:
                target=str(a['bbox_id_ori'])==row['chimp_id'];x,y,w,h=map(float,a['bbox'])
                coords=(int(x*sx),int(y*sy)+bar,int((x+w)*sx),int((y+h)*sy)+bar)
                colour=(0,255,255) if target else (150,150,150)
                cv2.rectangle(canvas,coords[:2],coords[2:],colour,3 if target else 1)
                cv2.putText(canvas,('TARGET ' if target else 'OTHER ')+str(a['bbox_id_ori'])[:8],
                    (max(0,coords[0]),max(bar+14,coords[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,colour,2 if target else 1)
                events.append(dict(source_frame=frame,annotation_position=pos,annotation_id=a['id'],
                    target_uuid=str(a['bbox_id_ori']),role='TARGET' if target else 'OTHER',raw_bbox_xywh=a['bbox'],
                    drawn_xyxy=list(coords)))
                if target:target_on_frame=True
            covered+=int(target_on_frame)
            label=f'{case} | source frame {frame} | {frame/fps:.2f}s'+(' | ANCHOR' if frame==anchor else '')
            cv2.putText(canvas,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255) if frame==anchor else (255,255,255),1)
            notice='Native TARGET box shown' if target_on_frame else 'No native target box on this frame; identity is NOT tracked/interpolated'
            cv2.putText(canvas,notice,(10,49),cv2.FONT_HERSHEY_SIMPLEX,.46,(200,230,230),1)
            cv2.putText(canvas,'Yellow = TARGET; gray = OTHER; full frame retained',(10,69),cv2.FONT_HERSHEY_SIMPLEX,.43,(200,200,200),1)
            if frame==anchor:
                need(target_on_frame,'No native target box at anchor')
                need(cv2.imwrite(str(anchor_path),canvas),'Anchor image write failed');anchor_written=True
            encoder.stdin.write(canvas.tobytes());frames+=1
    finally:
        cap.release();encoder.stdin.close();error=encoder.stderr.read().decode(errors='replace');code=encoder.wait()
    need(code==0 and anchor_written and frames==last-first+1,'Review encoding failed: '+error)
    # Decode every generated frame, not merely inspect container headers.
    check=cv2.VideoCapture(str(video));decoded=0
    while True:
        ok,frame=check.read()
        if not ok:break
        need(frame.shape[:2]==(height+bar,width),'Review dimensions mismatch');decoded+=1
    actual_fps=check.get(cv2.CAP_PROP_FPS);check.release()
    need(decoded==frames and abs(actual_fps-fps)<.01,'Generated review media cannot decode completely')
    need(cv2.imread(str(anchor_path)) is not None,'Anchor cannot open')
    for event in events:
        matches=[(pos,a) for pos,a,_ in native.get(event['source_frame'],[]) if pos==event['annotation_position']]
        need(len(matches)==1 and matches[0][1]['bbox']==event['raw_bbox_xywh'],'Fabricated native box event')
        need((event['role']=='TARGET')==(event['target_uuid']==row['chimp_id']),'Wrong target animal boxed')
    return dict(case_id=case,clip_first_frame=first,clip_last_frame=last,fps=fps,frames=frames,
                target_native_box_frames=covered,native_bbox_coverage=covered/frames,
                evidence_warning='Sparse native boxes; no continuous identity guarantee. Choose INSUFFICIENT_VISUAL_EVIDENCE if needed.',
                video_sha256=sha(video),anchor_sha256=sha(anchor_path),decoded_frames=decoded,
                annotation_source_sha256=sha(row['source_annotation']),drawn_box_provenance=events,
                source_to_output_scale=[sx,sy],output_vertical_offset=bar,model_detector_or_tracker_used=False)


def make_review(selected,rows,mask,scores,meta,prepared_evidence=None):
    public=[];hidden=[];proof=[]
    for k,r in enumerate(selected,1):
        i=r['row_index'];j=r['native_class_index'];a=rows[i]
        need(mask[i,j] and math.isfinite(scores[i,j]),'Selected case not a genuine eligible flag')
        need(r['direction']==('MISSING_POSITIVE' if j not in json.loads(a['raw_behavior_ids']) else 'QUESTION_EXISTING_POSITIVE'),'Question direction reversed')
        log(f'Review media {k}/{len(selected)}: {r["case_id"]}, UUID {a["chimp_id"][:8]}')
        evidence=prepared_evidence[r['case_id']] if prepared_evidence is not None else media_one(r,a)
        proof.append(evidence)
        public.append(dict(case_id=r['case_id'],source_video=a['video'],anchor_frame=a['frame_index'],
            anchor_timestamp_seconds=a['frame_index']/evidence['fps'],target_uuid=a['chimp_id'],
            given_chimpact_labels='; '.join(json.loads(a['given_labels'])) or '(empty native annotation)',
            questioned_class=r['action'],question_direction=r['direction'],class_definition=DEFINITIONS[j],
            definition_source=SOURCE,video_path=f'media/{r["case_id"]}.mp4',anchor_image=f'media/{r["case_id"]}.jpg',
            clip_anchor_seconds=(a['frame_index']-evidence['clip_first_frame'])/evidence['fps'],
            native_bbox_coverage=evidence['native_bbox_coverage'],evidence_warning=evidence['evidence_warning']))
        hidden.append(dict(case_id=r['case_id'],sample_id=r['sample_id'],native_class_index=j,
            original_candidate_rank=r['original_candidate_rank'],within_class_flag_rank=r['within_class_flag_rank'],
            quality_score=r['quality_score'],model_probability=r['model_probability'],frac_noise=1.,
            filter_by='prune_by_noise_rate',session_id=a['session_id'],raw_annotation_position=a['raw_annotation_position']))
    save_csv('review/review_cases.csv',public)
    save_csv('review/hidden_metadata.csv',hidden)
    save_csv('review/review_template.csv',[dict(case_id=r['case_id'],reviewer_name='',decision='',short_reason='',optional_notes='') for r in public])
    payload=json.dumps(public,ensure_ascii=False).replace('</','<\\/')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChimpACT native-label manual review</title><style>body{font:16px system-ui;background:#f3f4f6;color:#18212f;max-width:1150px;margin:24px auto;padding:0 20px}header,main{background:white;padding:22px;border-radius:12px;margin-bottom:18px}video{width:100%;max-height:70vh;background:#111}img{width:100%}dt{font-weight:650;margin-top:9px}dd{margin:2px 0;overflow-wrap:anywhere}button,select{font:inherit;padding:9px;margin:5px}aside{padding:12px;background:#fff2cc}summary{cursor:pointer;padding:12px}a{color:#174d9c}</style>
<header><h1>ChimpACT: review one questioned class</h1><p>Decisions are recorded in <a href="review_template.csv" download>review_template.csv</a>. This static page does not save decisions. Open the CSV in Excel or another CSV editor; preserve case IDs.</p>
<aside>Yellow boxes mark the requested target only where native annotations exist. Unboxed frames are context, not a tracked identity. No extra labels should be inferred automatically.</aside>
<p><b>FLAG_CORRECT:</b> the suspected annotation issue is real. For MISSING_POSITIVE, the class should be added; for QUESTION_EXISTING_POSITIVE, the original positive is wrong.<br><b>FLAG_INCORRECT:</b> the given annotation for this class is valid.<br><b>AMBIGUOUS:</b> visible but ethogram judgement uncertain.<br><b>INSUFFICIENT_VISUAL_EVIDENCE:</b> target/action/context cannot be judged. A completed CSV row needs reviewer name, decision and a reason.</p>
<button id="prev">Previous</button><select id="choose"></select><button id="next">Next</button></header><main id="case"></main>
<script>const cases=__CASES__;let position=0;const choose=document.getElementById('choose');function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}cases.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.case_id;choose.append(o);});
function show(i){position=Math.max(0,Math.min(cases.length-1,i));choose.value=position;const r=cases[position];document.getElementById('case').innerHTML=`<h2>${esc(r.case_id)} (${position+1}/${cases.length})</h2><dl><dt>Source video / anchor</dt><dd>${esc(r.source_video)} | frame ${r.anchor_frame} | ${r.anchor_timestamp_seconds.toFixed(2)} seconds</dd><dt>Target UUID</dt><dd>${esc(r.target_uuid)}</dd><dt>Given ChimpACT labels</dt><dd>${esc(r.given_chimpact_labels)}</dd><dt>Questioned class / direction</dt><dd>${esc(r.questioned_class)} — ${esc(r.question_direction)}</dd><dt>Official definition (paraphrased)</dt><dd>${esc(r.class_definition)} <a href="${esc(r.definition_source)}" target="_blank">Table A1</a></dd></dl><video controls preload="metadata" src="${esc(r.video_path)}"></video><p>Anchor within this excerpt: ${r.clip_anchor_seconds.toFixed(2)} s. Native target-box coverage: ${(100*r.native_bbox_coverage).toFixed(1)}% of frames.</p><aside>${esc(r.evidence_warning)}</aside><details open><summary>Anchor frame — verify the target chimp</summary><img src="${esc(r.anchor_image)}" alt="Native target box at the annotation anchor"></details>`;}
choose.onchange=()=>show(Number(choose.value));document.getElementById('prev').onclick=()=>show(position-1);document.getElementById('next').onclick=()=>show(position+1);if(cases.length)show(0);</script></html>'''.replace('__CASES__',payload)
    # Scores, probabilities and original selection ranks never enter this page/public CSV.
    for name in ['original_candidate_rank','quality_score','model_probability','frac_noise','within_class_flag_rank']:
        need(name not in page,'Coordinator selection metadata exposed to reviewer')
    out('review/index.html').write_text(page,encoding='utf-8')
    meta['review']=dict(cases=len(public),videos=len(proof),anchors=len(proof),all_frames_decoded=True,
                       native_bbox_provenance_verified=True,reviewer_fields_initially_blank=True,
                       viewer='Static local HTML; CSV is authoritative; no browser persistence claimed',media=proof)
    return public


def reports(meta,rows,supported,public):
    counts=meta['cleanlab']['counts'];primary=counts[0]
    lines=['# ChimpACT Cleanlab redo','',f"Status: **{meta['status']}**. Potential issues only; no adjudication or annotation changes.",
        '',f'Official training only: {len(rows):,} chimp/frame instances, 127 videos, 19 parent sessions, 23 native classes.',
        'Raw JSON was re-read independently. Raw index = model index 0..22; action-list display ID = raw+1. Moving index 0 has 2,640 positives; two explicit empty native lists remain empty.',
        '', '## Native definitions and observation assumptions',
        f'Official source: [ChimpACT Appendix A.1, Table A1]({SOURCE}).',
        'Definitions are context, not co-label-generation rules. No sleeping/resting inheritance, playing/object-play inheritance, role swapping, nearby-object inference or new touching policy is applied.',
        'All raw records have explicit behavior lists; no per-action unknown/observability masks are supplied. bbox_vis is box visibility, not a proven action-observation mask. Cleanlab operationally encodes unlisted classes as GIVEN ABSENT, not independently confirmed true negatives. Incomplete annotation and poor visibility can therefore produce candidates; counts are conditional on this observation assumption. Invalid/missing behavior lists fail rather than becoming negatives.',
        '', '## Frozen features and fresh OOF',
        '39,523 fully fingerprinted FP16 features were reused after checkpoint/config/source/chunk/row equality checks. All 5,145 historical or benchmark rows were regenerated from raw training videos with frozen PriVi/V-JEPA ViT-L; old unknown fingerprints were not accepted.',
        '16 RGB frames over 64 video frames; 224x224; native anchor box expanded 1.4x, INTER_AREA resize, ImageNet normalization; target_encoder layer 23 mean pooling; historical wrapper 8-frame positional encoding/interpolation retained. These are anchor-box crops over a temporal window, not verified per-frame target tracking.',
        'The frozen upstream encoder is not refit on these labels. Its pretraining exposure is not certified session-disjoint. Social/context attribution remains a model limitation.',
        f"Fresh 23-logit heads: {SETTINGS}. Independent sigmoid probabilities; no softmax, positive-class loss weighting, calibration, early stopping, or held-out tuning. Seeds {list(range(SEED,SEED+4))}. No old supervised head/prediction/flag/human decision was read.",
        'Four fixed GroupKFold folds were declared before fitting, using parent recordings; no official validation/test labels are read for fitting or selection. Producing checkpoints were reloaded and all held-out predictions replayed.',
        '', '| Fold | Train samples | Held-out samples | Train sessions | Held-out sessions |','|---|---:|---:|---:|---:|']
    for r in meta['fold_membership']:lines.append(f"| {r['fold']} | {r['training_samples']} | {r['held_out_samples']} | {len(r['training_sessions'])} | {len(r['held_out_sessions'])} |")
    lines += ['', 'Class support requires >=3 positive outer-training sessions and both training polarities in EVERY producing fold. Classes failing this conservative whole-class rule are CLEANLAB_NOT_EVALUATED, not zero-error classes. Numeric predictions for those columns are saved only to preserve the 23-column contract and are not used in Cleanlab.',
        '', '## Class support, diagnostics and primary flags',
        '| Class | Given + | AP | AUROC | Brier skill | Mean p | Missing + | Question given + | Total / status |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r,d in zip(meta['cleanlab']['per_class'],meta['diagnostics']):
        fmt=lambda v:'N/A' if v is None else f'{v:.3f}'
        lines.append(f"| {r['action']} | {r['original_positive_count']} | {fmt(d['average_precision'])} | {fmt(d['auroc'])} | {fmt(d['brier_skill'])} | {fmt(d['mean_probability'])} | {r['missing_positive_flags']} | {r['questioned_existing_positive_flags']} | {r['total_flagged'] if supported[r['native_class_index']] else 'CLEANLAB_NOT_EVALUATED'} |")
    lines += ['', 'Detailed per-fold positive/negative/session support and reasons are in artifacts/cleanlab_outputs/run_metadata.json. AP is prevalence-dependent, rare classes remain unstable, and unweighted BCE does not guarantee calibrated posteriors. Frozen-feature linear heads can miss temporal/interaction subtleties and attend to neighboring chimps. A low score can indicate model error.',
        '', '## Cleanlab method and sensitivity',
        f"Installed Cleanlab {cleanlab.__version__}; actual API signatures and source hashes recorded before use. Per-class one-vs-rest find_multilabel_issues_per_class with {FILTER}; primary frac_noise=1.0. Scores: get_label_quality_scores_per_class(method='self_confidence', adjust_pred_probs=False). Supported columns are compacted for the API and mapped explicitly back to native indices.",
        'Binary inputs are [1-p,p]; self-confidence is p for a given positive and 1-p for a given absence. MISSING_POSITIVE means originally absent; QUESTION_EXISTING_POSITIVE means originally present. No sample-aggregated score is used for review ranking.',
        f"Primary flags: **{primary['flagged_pairs']:,} sample-class pairs**, **{primary['unique_samples']:,} unique samples**; missing-positive={primary['missing_positive_flags']:,}, questioned-existing-positive={primary['questioned_existing_positive_flags']:,}.",
        '', '| frac_noise | Pairs | Unique samples | Missing + | Question given + | Outside previous mask |','|---:|---:|---:|---:|---:|---:|']
    for c in counts:lines.append(f"| {c['frac_noise']} | {c['flagged_pairs']} | {c['unique_samples']} | {c['missing_positive_flags']} | {c['questioned_existing_positive_flags']} | {c['outside_previous_pairs']} |")
    lines += ['', 'All settings use the exact same fresh predictions and native targets. frac_noise is a pruning fraction, not confidence or an error probability. Mask overlap/nesting and represented classes are saved in results/threshold_counts.csv; actual masks and per-class scores are in issue_arrays.npz. No setting is selected to force 25 flags.',
        '', '## Shortlist and review readiness',
        f"Selected {len(public)} primary-mask pairs without visual screening, ordered initially by ascending per-class self-confidence, deterministic sample/class ties. No class quota. At most one class per exact sample, one case per video, and eight seconds between selected parent-context proxies, using each native video's recorded FPS. Native sources include 25 and 50 fps; timestamps/context lengths do not assume a universal frame rate. Presentation shuffled with seed {SEED}. The complete skipped-stronger-candidate reasons, composition and empirical budget cutoff are in run_metadata.json; original and within-class ranks are in coordinator-only review/hidden_metadata.csv.",
        'Per-class scores need not share comparable scales. Diversity exclusions can skip stronger flags; they do not prove independence of biological episodes. Unsupported classes never enter the pool. Old human-review outcomes were neither inspected nor used.',
        'Selected class composition: '+json.dumps(meta['selection']['class_composition'])+'.',
        'Selected direction composition: '+json.dumps(dict(Counter(r['question_direction'] for r in public)))+'. This is the actual score-ranked result, not an imposed direction quota.',
        f"Native target-box coverage ranges from {100*min(r['native_bbox_coverage'] for r in meta['review']['media']):.2f}% to {100*max(r['native_bbox_coverage'] for r in meta['review']['media']):.2f}% of output frames. This is annotation coverage, not the fraction of time the animal is visible.",
        f"{sum(d['brier_skill'] is not None and d['brier_skill']<0 for j,d in enumerate(meta['diagnostics']) if supported[j])} of {int(supported.sum())} support-eligible classes have negative pooled Brier skill versus constant prevalence. Support eligibility does not certify good prediction quality; some extreme flags may be model errors.",
        '', 'Selected cases: '+', '.join(r['case_id'] for r in public)+'.',
        'Videos retain the full frame and interaction context. Yellow target boxes and subdued other boxes use exact native annotation UUID/frame matches only, with no detector, tracker, interpolation or extrapolation. An anchor image is included. Every drawn box has raw annotation position/ID/coordinates in coordinator provenance. Sparse boxes do not establish continuous identity; all cases carry an insufficient-evidence warning.',
        'All generated video frames and anchor images were decoded/opened. The viewer script and all 25 navigation states/media paths were tested in a local DOM harness. Actual browser playback was not independently previewed: the in-app browser blocks file:// URLs by protocol policy; no bypass or alternate server was used. Open index.html directly in Chrome/Edge for reviewing. Public materials omit scores, ranks, probabilities, thresholds and previous outcomes. The static HTML viewer does not save edits; review_template.csv is the authoritative editable record. reviewer_name, decision and short_reason must be filled; no decisions were preloaded.',
        '', '## Integrity and limitations',
        f"Original raw data and old experiments byte-hash trees unchanged: {meta.get('integrity_verified',False)}. Outside-experiment workspace metadata tree unchanged: {meta.get('integrity_verified',False)}. No annotation, old artifact, .gitignore, Git index, branch, dataset split or final model was modified. No dependency was installed. Optional PyAV was absent; the existing imageio-ffmpeg binary produces browser-compatible H.264 instead.",
        'Potential issue counts are not confirmed-error counts. Unknown true labels, sparse native boxes, upstream representation exposure, low class support, context leakage, uncalibrated probabilities and annotation-policy uncertainty remain. Do not automatically relabel or claim a validated error-detection threshold.',
        '', '**STOP: ready for human review only. No human adjudication has been performed.**']
    out('SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    out('README.md').write_text(r'''# ChimpACT Cleanlab redo

This isolated experiment regenerates native targets, refreshes unproven features,
trains fresh session-held-out heads and reruns per-class Cleanlab. No labels are changed.

From the project root:
```powershell
.\.venv\Scripts\python.exe -B -u data_quality/chimpact_cleanlab_redo/run.py
```
Feature refresh checkpoints resume inside artifacts/required_oof_outputs/. Completed
OOF predictions within THIS experiment are replayed on resume, not replaced by old-run outputs.
Dependencies are the existing environment; no new installation is required.

Read SUMMARY.md for results. Double-click review/index.html in Chrome/Edge to view
the 25 cases locally. Keep review/media/ beside it. The page is a static viewer:
it DOES NOT autosave. Edit review/review_template.csv in a CSV editor and save it;
that CSV, keyed by case_id, is the authoritative review record. Leave case IDs intact.
Use one of FLAG_CORRECT, FLAG_INCORRECT, AMBIGUOUS, INSUFFICIENT_VISUAL_EVIDENCE;
complete reviewer_name, decision and short_reason. optional_notes is optional.
Never treat FLAG_CORRECT as a request to automatically modify native annotations.

After manually entering decisions, check completion without analysing outcomes:
```powershell
.\.venv\Scripts\python.exe -B data_quality/chimpact_cleanlab_redo/run.py --check-review
```
Blank initial rows intentionally produce INCOMPLETE; no decisions are generated.

review/hidden_metadata.csv, results/ and artifacts/ are coordinator-only. Share only
review/index.html, review/review_cases.csv, review/review_template.csv and review/media/
for initial review. No web service is required. Open the HTML locally rather than a
cloud-drive preview. The official definitions are linked in each case.

The reusable frozen cache and encoder remain at their original recorded project paths;
they are external inputs, not duplicated into this folder. Only regenerated feature
rows, fresh models, producing-fold metadata, new probabilities, masks and necessary
review media are retained. No other experiment is written.
''',encoding='utf-8')


def main():
    need(ROOT==PROJECT/'data_quality/chimpact_cleanlab_redo','Mandatory experiment path mismatch')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    meta=read_json(out(META)) if out(META).exists() else dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),settings=SETTINGS)
    need(meta['settings']==SETTINGS,'Settings changed during resume')
    if meta['status']=='FAIL':
        meta.setdefault('recovered_attempts',[]).append(meta.pop('failure',{}))
        meta['status']='RUNNING'
    if 'source_guard_before' not in meta:
        log('Fingerprinting original ChimpACT and old experiments; no earlier outcomes are analysed')
        meta['source_guard_before']=guard_snapshot();save_json(META,meta)
    else:need(guard_snapshot()==meta['source_guard_before'],'Protected sources changed before resume')
    save_json(META,meta)
    meta['environment']=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,numpy=np.__version__,sklearn=sklearn.__version__,cleanlab=cleanlab.__version__,dependency_changes=[])
    meta['api']=[]
    for fn in [ml_filter.find_multilabel_issues_per_class,ml_rank.get_label_quality_scores_per_class]:
        meta['api'].append(dict(function=fn.__module__+'.'+fn.__name__,signature=str(inspect.signature(fn)),source_sha256=sha(inspect.getfile(fn))))
    log('Reconstructing targets, native UUIDs, boxes and official-training membership directly from raw JSON')
    rows,y,cache=reconstruct();x=verified_features(rows,cache,meta);del cache
    groups,folds,fold_ids,supported,support,membership=support_and_folds(rows,y)
    meta.update(fold_membership=membership,class_support=support,native_class_names=NAMES,definitions=DEFINITIONS,definition_source=SOURCE)
    for j,name in enumerate(NAMES):
        if not supported[j]:
            log(name+': CLEANLAB_NOT_EVALUATED; '+str([dict(fold=r['fold'],positive_training_sessions=r['positive_training_sessions'],positives=r['training_positives']) for r in support if r['native_class_index']==j and not r['supported']]))
    if out(OOF+'fresh_oof.npz').exists():
        saved=np.load(out(OOF+'fresh_oof.npz'),allow_pickle=False)
        need(np.array_equal(saved['targets'],y) and np.array_equal(saved['fold_ids'],fold_ids) and np.array_equal(saved['sample_ids'],np.asarray([r['sample_id'] for r in rows])),'Resume OOF alignment mismatch')
        p=saved['probabilities'];bundle=torch.load(out(OOF+'models.pt'),weights_only=True,map_location='cpu')
        need(bundle['settings']==SETTINGS and bundle['refreshed_feature_sha256']==sha(out(OOF+'refreshed_features.npz')),'Resume producing model mismatch')
        for f,(_,held) in enumerate(folds):
            model=Head();model.load_state_dict(bundle['models'][f]['state'])
            need(np.allclose(p[held],predict(model,x,held,'cpu'),atol=1e-6,rtol=1e-5),'Resume producing head replay mismatch')
        need('training' in meta,'Missing fresh producing-head metadata')
    else:
        p=train_oof(x,y,rows,folds,fold_ids,meta)
        save_npz(OOF+'fresh_oof.npz',sample_ids=np.asarray([r['sample_id'] for r in rows]),targets=y,probabilities=p,fold_ids=fold_ids,supported=supported)
    save_json(META,meta)
    save_csv(OOF+'samples.csv',[dict(r,held_out_fold=int(fold_ids[i])) for i,r in enumerate(rows)])
    meta['diagnostics']=diagnostic(y,p)
    candidates,mask,scores=cleanlab_analysis(rows,y,p,supported,meta)
    selected,selection=shortlist(candidates,rows);meta['selection']=selection
    need(len({r['sample_id'] for r in selected})==len(selected),'Duplicate review sample')
    need(len(selected)>=20 or len(candidates)<20,'Fewer than 20 cases despite larger pool; explicit selection-policy review needed')
    save_json(META,meta)
    public=make_review(selected,rows,mask,scores,meta)
    # Verify immutable public CSVs and empty authoritative decision fields.
    decisions=read_csv(out('review/review_template.csv'))
    need(len(decisions)==len(selected) and all(not r[k] for r in decisions for k in ['reviewer_name','decision','short_reason','optional_notes']),'Preloaded human decisions')
    need({r['case_id'] for r in decisions}=={r['case_id'] for r in public},'Review IDs misaligned')
    log('Rehashing original data, old experiments and outside-experiment workspace')
    after=guard_snapshot();need(after==meta['source_guard_before'],'Original data/old experiment/outside workspace changed')
    meta['source_guard_after']=after;meta['integrity_verified']=True;meta['status']='PASS'
    meta['finished_utc']=datetime.now(timezone.utc).isoformat()
    meta['artifact_sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file() and p!=out(META) and p.name not in ['SUMMARY.md','README.md']}
    save_json(META,meta);reports(meta,rows,supported,public)
    primary=meta['cleanlab']['counts'][0]
    print('\nCHIMPACT CLEANLAB REDO — PASS\nDataset: ChimpACT official training')
    print('Training samples:',len(rows),'\nParent sessions:',len(set(groups)),'\nSupported classes:',int(supported.sum()),'\nUnsupported classes:',23-int(supported.sum()))
    print('Cleanlab flagged sample-class pairs:',primary['flagged_pairs'],'\nUnique flagged samples:',primary['unique_samples'],'\nMissing-positive flags:',primary['missing_positive_flags'],'\nQuestioned-existing-positive flags:',primary['questioned_existing_positive_flags'])
    print('Threshold comparison:\nfrac_noise | flagged pairs | unique samples')
    for c in meta['cleanlab']['counts']:print(c['frac_noise'],'|',c['flagged_pairs'],'|',c['unique_samples'])
    print('Selected for manual review:',len(public),'\nReview videos created:',len(public),'\nNative bbox provenance verified: YES')
    print('Main report:',ROOT/'SUMMARY.md','\nReview page:',ROOT/'review/index.html','\nReview CSV:',ROOT/'review/review_template.csv','\nReady for manual review: YES\nSTOP: no human adjudication or label correction performed.')


def require_blank_review():
    records=read_csv(ROOT/'review/review_template.csv')
    need(len(records)==25 and len({r['case_id'] for r in records})==25,'Unexpected existing review template')
    populated=[r['case_id'] for r in records if any(str(r.get(k,'') or '').strip()
               for k in ['reviewer_name','decision','short_reason','optional_notes'])]
    need(not populated,'STOP: existing human review entries must not be overwritten: '+str(populated))


def direction_balanced_shortlist(candidates,rows):
    quotas={'MISSING_POSITIVE':12,'QUESTION_EXISTING_POSITIVE':13}
    counts=Counter();seen=set();videos=set();uuids=set();contexts=defaultdict(list)
    selected=[];skips=[];direction_rank=Counter();quota_skips=Counter()
    for candidate in candidates:
        r=dict(candidate);direction=r['direction'];direction_rank[direction]+=1
        r['within_direction_flag_rank']=direction_rank[direction]
        if counts[direction]>=quotas[direction]:
            quota_skips[direction]+=1;continue
        a=rows[r['row_index']];seconds=a['parent_frame']/a['source_fps'];reason=None
        if r['sample_id'] in seen:reason='SAME_EXACT_SAMPLE'
        elif a['video'] in videos:reason='SAME_VIDEO_ALREADY_SELECTED'
        elif a['chimp_id'] in uuids:reason='SAME_NATIVE_TARGET_UUID_ALREADY_SELECTED'
        elif any(abs(seconds-t)<8 for t in contexts[a['session_id']]):reason='WITHIN_8_SECONDS_SAME_PARENT_CONTEXT_PROXY'
        if reason:
            skips.append(dict(original_candidate_rank=r['original_candidate_rank'],sample_id=r['sample_id'],
                              action=r['action'],direction=direction,reason=reason));continue
        selected.append(r);counts[direction]+=1;seen.add(r['sample_id']);videos.add(a['video'])
        uuids.add(a['chimp_id']);contexts[a['session_id']].append(seconds)
        if all(counts[d]==n for d,n in quotas.items()):break
    need(len(selected)==25 and all(counts[d]==n for d,n in quotas.items()),
         'Cannot satisfy direction quotas without weakening existing constraints: '+str(dict(counts)))
    random.Random(SEED).shuffle(selected)
    for i,r in enumerate(selected,1):r['case_id']=f'case_{i:03d}'
    return selected,dict(selection_policy='DIRECTION_BALANCED',quotas=quotas,seed=SEED,
        method='Saved global ascending self-confidence order with per-direction quota caps; combined sample/video/UUID/temporal constraints; then deterministic presentation shuffle.',
        constraints=dict(unique_sample=True,unique_video=True,unique_native_uuid=True,parent_context_separation_seconds=8),
        direction_counts=dict(counts),class_composition=dict(Counter(r['action'] for r in selected)),
        higher_ranked_diversity_skips=skips,quota_capped_candidates_skipped=dict(quota_skips),
        review_budget_cutoffs={d:max(r['quality_score'] for r in selected if r['direction']==d) for d in quotas},
        caveat='Direction-balanced purposive selection, not the globally strongest 25 and not a probability sample. Overall confirmation rate does not estimate precision of all Cleanlab flags.')


def refresh_review():
    """Option B: replace only existing review/docs/media using immutable saved flags."""
    need(ROOT==PROJECT/'data_quality/chimpact_cleanlab_redo','Mandatory existing experiment path mismatch')
    fixed=[OOF+'fresh_oof.npz',OOF+'models.pt',OOF+'refreshed_features.npz',OOF+'samples.csv',
           CL+'issue_arrays.npz',META,'results/all_flagged_pairs.csv','results/threshold_counts.csv']
    editable={'run.py','README.md','SUMMARY.md','review/index.html','review/review_cases.csv',
              'review/review_template.csv','review/hidden_metadata.csv'}
    editable.update('review/media/'+f'case_{i:03d}'+suffix for i in range(1,26) for suffix in ['.mp4','.jpg'])
    need(all((ROOT/name).is_file() for name in fixed+sorted(editable)),
         'Required existing files missing: '+str([name for name in fixed+sorted(editable) if not (ROOT/name).is_file()]))
    need(all((ROOT/name).resolve().is_relative_to(ROOT) for name in fixed+sorted(editable)),'Existing path escapes isolated experiment')
    require_blank_review()
    before={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file()}
    before_dirs={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_dir()}
    frozen_hashes={name:before[name] for name in fixed}
    # Fail on locked/unwritable destinations before publishing any replacement.
    for name in sorted(editable):
        with (ROOT/name).open('r+b'):pass
    log('Option B: hashing original data and outside-experiment workspace; all human fields are blank')
    source_guard=guard_snapshot()
    original_meta=read_json(ROOT/META)
    need(original_meta['native_class_names']==NAMES and original_meta['definitions']==DEFINITIONS,'Native class definitions changed')
    need(source_guard==original_meta['source_guard_after'],'Original dataset/previous experiments changed since the completed redo; investigate before refresh')
    # Read already-computed arrays. No model, feature extractor or Cleanlab callable is executed.
    with np.load(ROOT/(OOF+'fresh_oof.npz'),allow_pickle=False) as saved:
        ids=saved['sample_ids'];y=saved['targets'];p=saved['probabilities'];supported=saved['supported']
    with np.load(ROOT/(CL+'issue_arrays.npz'),allow_pickle=False) as saved:
        need(float(saved['frac_noise'][0])==1.,'Saved primary is not frac_noise=1')
        mask=saved['masks'][0];scores=saved['per_class_quality_scores']
        need(np.array_equal(saved['supported'],supported),'Saved class support mismatch')
    need(y.shape==p.shape==mask.shape==scores.shape==(44668,23),'Saved native array shape mismatch')
    rows=read_csv(ROOT/(OOF+'samples.csv'))
    need([r['sample_id'] for r in rows]==ids.tolist(),'Saved native row order mismatch')
    for r in rows:
        for k in ['frame_index','parent_frame','raw_annotation_position']:r[k]=int(r[k])
        r['source_fps']=float(r['source_fps'])
    candidates=read_csv(ROOT/'results/all_flagged_pairs.csv')
    need(len(candidates)==int(mask.sum())==42041 and int(mask.any(1).sum())==28977,'Original primary counts changed')
    need(int((mask&(y==0)).sum())==16531 and int((mask&(y==1)).sum())==25510,'Original direction counts changed')
    pairs=set()
    for expected_rank,r in enumerate(candidates,1):
        for k in ['row_index','native_class_index','original_candidate_rank','within_class_flag_rank']:r[k]=int(r[k])
        for k in ['quality_score','model_probability']:r[k]=float(r[k])
        i,j=r['row_index'],r['native_class_index']
        need((i,j) not in pairs and mask[i,j] and supported[j],'Duplicate or unsupported/non-flagged pool pair')
        pairs.add((i,j))
        need(r['sample_id']==rows[i]['sample_id'] and r['action']==NAMES[j],'Pool native index/name mismatch')
        need(r['original_candidate_rank']==expected_rank,'Saved global rank changed')
        need(math.isfinite(scores[i,j]) and r['quality_score']==float(scores[i,j]),'Saved per-class quality score changed')
        need(r['model_probability']==float(p[i,j]),'Saved probability changed')
        need(r['direction']==('MISSING_POSITIVE' if y[i,j]==0 else 'QUESTION_EXISTING_POSITIVE'),'Reversed saved direction')
    need(all(candidates[i]['quality_score']<=candidates[i+1]['quality_score'] for i in range(len(candidates)-1)), 'Saved pool not sorted by self-confidence')
    selected,policy=direction_balanced_shortlist(candidates,rows)
    need(len({r['sample_id'] for r in selected})==25 and len({(r['sample_id'],r['native_class_index']) for r in selected})==25,'Duplicate selected samples/pairs')
    log('Selection feasible: 12 MISSING_POSITIVE + 13 QUESTION_EXISTING_POSITIVE; 25 videos/UUIDs; unchanged eight-second context separation')
    # Verify every selected source/anchor/UUID/label before replacing ANY old media.
    for r in selected:
        a=rows[r['row_index']];anchor=raw_video(a['video']).get(a['frame_index'],[])
        target=[t for t in anchor if str(t[1]['bbox_id_ori'])==a['chimp_id']]
        need(len(target)==1 and target[0][0]==a['raw_annotation_position'],'Native anchor target not uniquely matched')
        annotation=target[0][1];expected=np.zeros(23,np.uint8);expected[annotation['behaviors']]=1
        need(np.array_equal(y[r['row_index']],expected),'Original given labels differ from native annotation')
        cap=cv2.VideoCapture(a['source_video_path'])
        need(cap.isOpened() and 0<=a['frame_index']<cap.get(cv2.CAP_PROP_FRAME_COUNT),'Selected source/anchor unavailable')
        need(abs(cap.get(cv2.CAP_PROP_FPS)-a['source_fps'])<.001,'Source FPS differs from original saved metadata');cap.release()
    evidence={}
    with tempfile.TemporaryDirectory(prefix='chimpact_option_b_') as temporary:
        staging=Path(temporary).resolve()
        need(staging.parent==Path(tempfile.gettempdir()).resolve() and staging.name.startswith('chimpact_option_b_'), 'Unexpected external encoder staging directory')
        for i,r in enumerate(selected,1):
            log(f'Staging verified native-box media {i}/25: {r["case_id"]}')
            evidence[r['case_id']]=media_one(r,rows[r['row_index']],media_directory=staging)
        need(all(sha(ROOT/name)==expected for name,expected in frozen_hashes.items()),'Protected computed artifact changed during staging')
        require_blank_review()  # Recheck immediately before overwriting human-review files.
        # Individual replacements are scoped to the already-existing 50 case paths.
        for r in selected:
            for suffix in ['.mp4','.jpg']:
                name=r['case_id']+suffix;dest=(ROOT/'review/media'/name).resolve()
                need(dest.is_relative_to(ROOT/'review/media') and dest.is_file(),'Missing/unsafe existing media destination')
                (staging/name).replace(dest)
    need(not staging.exists(),'External encoder temporary directory not cleaned')
    work=dict(original_meta)  # Review evidence only in memory, never overwrite original artifact provenance.
    work['selection']=policy
    public=make_review(selected,rows,mask,scores,work,prepared_evidence=evidence)
    hidden=read_csv(ROOT/'review/hidden_metadata.csv')
    selection_by_case={r['case_id']:r for r in selected}
    for r in hidden:
        candidate=selection_by_case[r['case_id']];e=evidence[r['case_id']]
        r.update(selection_policy='DIRECTION_BALANCED',question_direction=candidate['direction'],
            within_direction_flag_rank=candidate['within_direction_flag_rank'],
            native_bbox_provenance=json.dumps(e,separators=(',',':')),
            selection_context_json=json.dumps(policy,separators=(',',':')) if r['case_id']=='case_001' else '')
    save_csv('review/hidden_metadata.csv',hidden)
    directions=Counter(r['question_direction'] for r in public)
    need(directions==Counter(MISSING_POSITIVE=12,QUESTION_EXISTING_POSITIVE=13),'Final public direction counts wrong')
    body=['', 'Selection policy: **DIRECTION_BALANCED**', '',
          '- MISSING_POSITIVE: **12**', '- QUESTION_EXISTING_POSITIVE: **13**', '- Total selected: **25**', '',
          'Option B replaces only the manual-review selection. The original 42,041 flags across 28,977 samples (16,531 missing-positive; 25,510 questioned-existing-positive) and all computations remain unchanged.',
          f'Use the saved primary frac_noise=1.0 pool and original per-class self_confidence scores. Scan the existing ascending global score order, stopping admissions to each direction at its quota. Within each direction, the strongest eligible remaining candidates are admitted subject to joint constraints: one class per exact sample, distinct source videos and native target UUIDs, and eight seconds between parent-context proxies using native source FPS. Presentation is shuffled with unchanged seed {SEED}. No class quotas, visual cherry-picking, earlier human outcomes, training, extraction or Cleanlab rerun are used.',
          'The cases are deliberately direction-balanced, not the globally strongest 25. Scores across classes may not be directly comparable. Both direction-specific confirmation rates can be described after adjudication, but the combined confirmation rate will not estimate the overall precision of all Cleanlab flags; this purposive sample is not representative even within each direction. No model or Cleanlab accuracy improvement is claimed.',
          '', '| Native class | Missing positive | Question existing positive | Total |','|---|---:|---:|---:|']
    for name in NAMES:
        a=sum(r['questioned_class']==name and r['question_direction']=='MISSING_POSITIVE' for r in public)
        b=sum(r['questioned_class']==name and r['question_direction']=='QUESTION_EXISTING_POSITIVE' for r in public)
        if a+b:body.append(f'| {name} | {a} | {b} | {a+b} |')
    body+=['', 'Selected case IDs: '+', '.join(r['case_id'] for r in public)+'.',
        'Original global rank, within-class flag rank, within-direction rank, score and model probability are recorded only in review/hidden_metadata.csv. Its case_001 selection_context_json records quotas, skipped higher-ranked candidates, constraints and review-budget cutoffs. These are selection cutoffs, not validated noise thresholds.',
        f"Native target-box coverage: {100*min(e['native_bbox_coverage'] for e in evidence.values()):.2f}%–{100*max(e['native_bbox_coverage'] for e in evidence.values()):.2f}% of output frames; this is annotation coverage, not visible time. All drawn boxes have native UUID/frame/annotation-position/coordinate provenance in the same hidden CSV. No detector, tracker or interpolation is used; surrounding full-frame context remains visible. Sparse coverage carries an explicit insufficient-evidence warning.",
        'All 25 videos and anchors were regenerated into temporary storage outside the project and verified before replacing the existing filenames. Native FPS is used for timestamps and four-second context on each side where available. Every generated video frame was decoded. Public CSV, viewer, hidden metadata and blank template use the same case IDs; the static viewer does not autosave. A valid decision, reviewer name and short reason are required for completed review rows.',
        'The immutable artifacts/cleanlab_outputs/run_metadata.json remains the original computation/initial-review record; its original review fields and review-file hashes are historical, not the current Option B selection. Current review provenance is in hidden_metadata.csv. No computational artifact or threshold result was changed.',
        'Actual browser playback is not newly previewed: the in-app browser disallows file:// pages. The local viewer requires no server; open it directly in Chrome/Edge. Reviewer-facing material omits scores, ranks, probabilities, quotas and previous outcomes.', '']
    summary=ROOT/'SUMMARY.md';text=summary.read_text(encoding='utf-8')
    prefix,tail=text.split('## Shortlist and review readiness',1)
    old_body,suffix=tail.split('## Integrity and limitations',1)
    summary.write_text(prefix+'## Shortlist and review readiness\n'+'\n'.join(body)+'\n## Integrity and limitations'+suffix,encoding='utf-8')
    readme=ROOT/'README.md';text=readme.read_text(encoding='utf-8')
    marker='\n## Current review selection — Option B\n'
    text=text.split(marker,1)[0].rstrip()+'\n'
    text+=marker+r'''
Selection policy: DIRECTION_BALANCED
MISSING_POSITIVE: 12
QUESTION_EXISTING_POSITIVE: 13
Total selected: 25

The existing review files/media are the current direction-balanced package.
This samples both issue directions deliberately; its overall confirmation rate
will not estimate precision of the full Cleanlab pool. Model performance and
all original Cleanlab findings are unchanged. Scores/ranks remain coordinator-only.

For another in-place review-only refresh BEFORE any reviewer entries exist:
```powershell
.\.venv\Scripts\python.exe -B -u data_quality/chimpact_cleanlab_redo/run.py --refresh-review
```
This reads frozen results only; it does not extract features, train or invoke
Cleanlab. It refuses to overwrite any populated human-review fields. Do not
rerun the original full-pipeline command to change this review selection.
Use --check-review after filling the authoritative review/review_template.csv.
The original run_metadata.json retains initial-review provenance; current case
provenance and selection policy are in review/hidden_metadata.csv and SUMMARY.md.
'''
    readme.write_text(text,encoding='utf-8')
    # Mandatory case/media/label/provenance verification after publication.
    public=read_csv(ROOT/'review/review_cases.csv');hidden=read_csv(ROOT/'review/hidden_metadata.csv')
    template=read_csv(ROOT/'review/review_template.csv');expected_ids={f'case_{i:03d}' for i in range(1,26)}
    need(all(len(table)==25 and {r['case_id'] for r in table}==expected_ids for table in [public,hidden,template]),'Review case IDs not aligned')
    require_blank_review();need(Counter(r['question_direction'] for r in public)==directions,'Public direction distribution changed')
    for r in hidden:
        candidate=selection_by_case[r['case_id']];i=candidate['row_index'];j=int(r['native_class_index'])
        need(mask[i,j] and supported[j] and r['sample_id']==ids[i],'Selected pair outside frozen flag pool')
        need(r['quality_score']==str(float(scores[i,j])),'Selected score changed')
        e=json.loads(r['native_bbox_provenance']);a=rows[i];native=raw_video(a['video'])
        for event in e['drawn_box_provenance']:
            matches=[t for t in native[event['source_frame']] if t[0]==event['annotation_position']]
            need(len(matches)==1 and matches[0][1]['bbox']==event['raw_bbox_xywh'],'Non-native drawn box')
            need(event['target_uuid']==str(matches[0][1]['bbox_id_ori']) and (event['role']=='TARGET')==(event['target_uuid']==a['chimp_id']),'Wrong native target UUID/role')
        need(sha(ROOT/'review/media'/(r['case_id']+'.mp4'))==e['video_sha256'] and
             sha(ROOT/'review/media'/(r['case_id']+'.jpg'))==e['anchor_sha256'],'Published media do not match case provenance')
    need(all(sha(ROOT/name)==expected for name,expected in frozen_hashes.items()),'Frozen OOF/Cleanlab result changed')
    log('Verifying original datasets, previous experiments and final persistent file/directory counts')
    need(guard_snapshot()==source_guard,'File outside isolated experiment changed')
    after_files={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    after_dirs={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_dir()}
    need(after_files==set(before) and after_dirs==before_dirs,'Unexpected persistent files/directories created')
    changed={name for name,value in before.items() if sha(ROOT/name)!=value}
    need(changed<=editable,'File outside allowed existing review/docs/media list changed')
    print('\nCHIMPACT CLEANLAB BALANCED REVIEW — PASS\n\nOriginal Cleanlab flagged pairs: 42,041\n')
    print('New review selection:\nMISSING_POSITIVE: 12\nQUESTION_EXISTING_POSITIVE: 13\nTOTAL: 25\n')
    print('Selected candidate classes:')
    for name,count in policy['class_composition'].items():print(name+': '+str(count))
    print('\nReview videos verified: 25/25\n\nOOF predictions unchanged: YES\nCleanlab issue masks unchanged: YES\nThreshold results unchanged: YES\nOriginal dataset unchanged: YES\n')
    print('Existing files updated:\nrun.py\nREADME.md\nSUMMARY.md\nreview/index.html\nreview/review_cases.csv\nreview/review_template.csv\nreview/hidden_metadata.csv\nreview/media/case_001..case_025.mp4 and corresponding .jpg anchors')
    print('\nNew files created: 0\nNew directories created: 0\n\nReview interface:\n'+str(ROOT/'review/index.html'))
    print('\nReview template:\n'+str(ROOT/'review/review_template.csv')+'\n\nReady for manual review: YES')


def rank_top_flags(target_count=20):
    """Rank saved-prediction flags at lower pruning fractions; preserve all reviews."""
    required=['run.py','SUMMARY.md',OOF+'fresh_oof.npz',OOF+'samples.csv',CL+'issue_arrays.npz',META,
              'results/all_flagged_pairs.csv','results/threshold_counts.csv',
              'review/review_template.csv','review/hidden_metadata.csv','review/review_cases.csv']
    need(ROOT==PROJECT/'data_quality/chimpact_cleanlab_redo','Wrong experiment directory')
    need(all((ROOT/name).is_file() for name in required),
         'Required existing input missing: '+str([name for name in required if not (ROOT/name).is_file()]))
    before={p.relative_to(ROOT).as_posix():sha(p) for p in ROOT.rglob('*') if p.is_file()}
    before_dirs={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_dir()}
    summary_path=ROOT/'SUMMARY.md'; original_summary=summary_path.read_bytes()
    log('Top-flags ranking: snapshotting original data and existing project; no review files will be written')
    source_guard=guard_snapshot()
    metadata=read_json(ROOT/META)
    need(metadata['native_class_names']==NAMES,'Native class order differs from original run')
    need(metadata['cleanlab']['version']==cleanlab.__version__,'Installed Cleanlab version differs from saved configuration')
    filter_kwargs=dict(metadata['cleanlab']['filter'])
    need(filter_kwargs==FILTER and metadata['cleanlab']['primary_frac_noise']==1.,'Saved Cleanlab configuration changed')
    with np.load(ROOT/(OOF+'fresh_oof.npz'),allow_pickle=False) as data:
        ids=data['sample_ids'];y=data['targets'];probabilities=data['probabilities'];supported=data['supported']
    with np.load(ROOT/(CL+'issue_arrays.npz'),allow_pickle=False) as data:
        stored_fracs=data['frac_noise'];original_masks=data['masks'];scores=data['per_class_quality_scores']
        need(np.array_equal(supported,data['supported']),'Saved support arrays disagree')
    need(y.shape==probabilities.shape==scores.shape==(44668,23) and supported.shape==(23,),'Invalid saved native dimensions')
    need(np.isfinite(probabilities).all() and ((probabilities>=0)&(probabilities<=1)).all(),'Invalid saved OOF probabilities')
    need(len(set(ids.tolist()))==len(ids),'Duplicate saved sample IDs')
    structural=np.asarray([all(r['supported'] for r in metadata['class_support'] if r['native_class_index']==j)
                           for j in range(23)])
    need(np.array_equal(supported,structural),'Saved structural support no longer agrees')
    primary=original_masks[np.flatnonzero(stored_fracs==1.)[0]]
    need(int(primary.sum())==42041 and int(primary.any(1).sum())==28977,'Original primary results differ')
    pool=read_csv(ROOT/'results/all_flagged_pairs.csv');saved_pairs={}
    for row in pool:
        i=int(row['row_index']);j=int(row['native_class_index']);key=(i,j)
        need(key not in saved_pairs and primary[i,j] and supported[j],'Invalid/duplicate saved original flag')
        need(row['sample_id']==str(ids[i]) and row['action']==NAMES[j],'Original flag native alignment differs')
        need(float(row['quality_score'])==float(scores[i,j]),'Saved quality-score alignment differs')
        need(float(row['model_probability'])==float(probabilities[i,j]),'Saved probability alignment differs')
        need(row['direction']==('MISSING_POSITIVE' if y[i,j]==0 else 'QUESTION_EXISTING_POSITIVE'),'Original direction differs')
        saved_pairs[key]=row
    need(len(saved_pairs)==42041,'Original flag pool incomplete')
    hidden=read_csv(ROOT/'review/hidden_metadata.csv');review=read_csv(ROOT/'review/review_template.csv')
    by_case=defaultdict(list)
    for row in hidden:by_case[row['case_id'].strip()].append(row)
    id_to_row={str(sid):i for i,sid in enumerate(ids)}
    need(len({row['case_id'].strip() for row in review})==len(review),'Duplicate review case IDs; cannot identify completed reviews reliably')
    excluded=set();completed=0;matched=[];unmatched=[];incomplete=[]
    for row in review:
        # Normalize for recognition only. Never rewrite human-entered CSV literals.
        literal=str(row.get('decision','')).strip().strip('.:;,')
        decision=re.sub(r'[\s_-]+','_',literal.upper())
        if not (decision in DECISIONS and all(str(row.get(k,'')).strip() for k in ['reviewer_name','short_reason'])):
            if any(str(row.get(k,'')).strip() for k in ['reviewer_name','decision','short_reason','optional_notes']):
                incomplete.append(row['case_id'])
            continue
        completed+=1;case=row['case_id'].strip();matches=by_case.get(case,[])
        if len(matches)!=1:
            unmatched.append(dict(case_id=case,reason='No unique coordinator mapping'));continue
        mapping=matches[0]
        try:
            i=id_to_row[mapping['sample_id']];j=int(mapping['native_class_index'])
            need(0<=j<23 and (i,j) in saved_pairs,'Reviewed pair absent from saved original pool')
            need(mapping['question_direction']==saved_pairs[(i,j)]['direction'],'Reviewed direction does not match original flag')
        except (KeyError,ValueError,RuntimeError) as exc:
            unmatched.append(dict(case_id=case,reason=str(exc)));continue
        excluded.add((i,j));matched.append(case)
    log(f'Completed reviews: {completed}; reliably mapped exact pairs excluded: {len(excluded)}; unresolved mappings: {len(unmatched)}')
    compact_ix=np.flatnonzero(supported);compact_y=y[:,supported];compact_p=probabilities[:,supported]
    need(np.isfinite(scores[:,supported]).all(),'Nonfinite supported per-class scores')
    labels=[np.flatnonzero(row).tolist() for row in compact_y]
    # Deliberately local: FRACS and the persisted masks/threshold tables are immutable.
    tested_fracs=(.01,.005,.002,.001,.0005)
    measurements=[];masks={};captured_warnings=[]
    for frac in tested_fracs:
        log(f'In-memory sensitivity only: frac_noise={frac:g}')
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            compact=ml_filter.find_multilabel_issues_per_class(labels,compact_p,frac_noise=frac,**filter_kwargs)
        captured_warnings.extend(dict(frac_noise=frac,message=str(w.message)) for w in ws)
        need(compact.shape==compact_y.shape and compact.dtype==bool,'Unexpected Cleanlab mask shape')
        mask=np.zeros(y.shape,bool);mask[:,supported]=compact;masks[frac]=mask
        if frac==.01:
            stored=original_masks[np.flatnonzero(np.isclose(stored_fracs,.01,rtol=0,atol=1e-12))[0]]
            need(np.array_equal(mask,stored),'0.01 rerun does not reproduce existing mask bitwise')
        eligible=mask&primary
        need(not eligible[:,~supported].any(),'Unsupported class entered eligibility pool')
        reviewed_in_mask=sum(bool(eligible[i,j]) for i,j in excluded)
        for i,j in excluded:eligible[i,j]=False
        eligible&=np.isfinite(scores)
        measurements.append(dict(frac_noise=frac,flagged_pairs=int(mask.sum()),unique_samples=int(mask.any(1).sum()),
            outside_original_pool_pairs=int((mask&~primary).sum()),previously_reviewed_pairs_removed=reviewed_in_mask,
            eligible_unreviewed_pairs=int(eligible.sum()),eligible_unreviewed_samples=int(eligible.any(1).sum())))
    need(type(target_count) is int and target_count>0,'Review budget must be a positive integer')
    valid=[r for r in measurements if r['eligible_unreviewed_samples']>=target_count]
    need(valid,f'No tested setting has {target_count} eligible unreviewed distinct samples; no review work or summary was overwritten')
    chosen=min(valid,key=lambda r:r['frac_noise']);frac=chosen['frac_noise']
    mask=masks[frac]&primary
    for i,j in excluded:mask[i,j]=False
    ranked=[]
    for i,j in zip(*np.where(mask)):
        if not supported[j] or not math.isfinite(scores[i,j]):continue
        need((int(i),int(j)) in saved_pairs,'Selected candidate is not an original saved flag')
        ranked.append(dict(row_index=int(i),native_class_index=int(j),sample_id=str(ids[i]),
            action=NAMES[j],direction='MISSING_POSITIVE' if y[i,j]==0 else 'QUESTION_EXISTING_POSITIVE',
            quality_score=float(scores[i,j]),model_probability=float(probabilities[i,j]),
            original_primary_rank=int(saved_pairs[(int(i),int(j))]['original_candidate_rank'])))
    ranked.sort(key=lambda r:(r['quality_score'],r['sample_id'],r['native_class_index']))
    selected=[];seen=set();duplicate_samples_skipped=0
    for r in ranked:
        if r['sample_id'] in seen:duplicate_samples_skipped+=1;continue
        selected.append(r);seen.add(r['sample_id'])
        if len(selected)==target_count:break
    need(len(selected)==target_count and len(seen)==target_count,'Distinct-sample selection incomplete')
    need(all((r['row_index'],r['native_class_index']) not in excluded for r in selected),'Completed review repeated')
    need(all(selected[i]['quality_score']<=selected[i+1]['quality_score'] for i in range(target_count-1)),'Selected ordering is not ascending')
    class_counts=Counter(r['action'] for r in selected);direction_counts=Counter(r['direction'] for r in selected)
    current_media_samples={row['sample_id'] for row in hidden}
    new_media_samples=[r['sample_id'] for r in selected if r['sample_id'] not in current_media_samples]
    new_media_required=bool(new_media_samples)
    # All existing files except this source and the append-only summary are protected.
    unchanged=[name for name in before if name not in ['run.py','SUMMARY.md']]
    need(all(sha(ROOT/name)==before[name] for name in unchanged),'An existing review/computational file changed during analysis')
    log('Verifying original data and project state before appending only the additional analysis')
    need(guard_snapshot()==source_guard,'A file outside this experiment changed')
    heading=('## Top 25 strongest Cleanlab flags — additional analysis' if target_count==25 else
             f'### Updated ranking — {target_count} unreviewed samples (current selection)')
    lines=['',heading,'',
        f'The project owner accepted a review budget of {target_count} unreviewed samples. This is the current selection for the next review; any earlier 25-sample ranking above is preserved as historical analysis, not overwritten.',
        'This additional ranking uses the saved OOF targets/probabilities, native class support, per-class self_confidence scores and original primary flag pool. No features, heads, probabilities, saved masks, threshold results, review cases, decisions, case IDs, interface or media were regenerated or overwritten.',
        f'Cleanlab {cleanlab.__version__}; existing configuration {json.dumps(filter_kwargs,sort_keys=True)}. Only the additional pruning fractions are evaluated in memory. The 0.01 mask reproduces the persisted 0.01 mask bitwise. Original findings remain 42,041 sample-class pairs across 28,977 samples.',
        '', '| frac_noise | Flagged pairs | Unique samples | Eligible unreviewed pairs | Eligible unreviewed distinct samples | Reviewed pairs removed | Outside original pool |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in measurements:
        lines.append(f"| {r['frac_noise']:g} | {r['flagged_pairs']} | {r['unique_samples']} | {r['eligible_unreviewed_pairs']} | {r['eligible_unreviewed_samples']} | {r['previously_reviewed_pairs_removed']} | {r['outside_original_pool_pairs']} |")
    lines+=['',f"Selected frac_noise: **{frac:g}**, the smallest TESTED setting with at least {target_count} eligible unreviewed distinct samples. Eligible unreviewed samples: **{chosen['eligible_unreviewed_samples']}** ({chosen['eligible_unreviewed_pairs']} eligible pairs). This is a review-budget rule, not a statistically validated noise/confidence threshold; frac_noise is not an error probability.",
        f'Completed review records: {completed}; reliably matched exact sample-class pairs excluded: {len(excluded)}. Case IDs matched: '+', '.join(matched)+'.',
        'Human decision spellings were recognized case-insensitively with spaces/hyphens/underscores normalized IN MEMORY ONLY. Reviewer decisions and reasons were not used to score or prioritize candidates. All completed decision types are excluded equally. Exclusion is by exact sample-class pair; another questioned class on the same previously seen sample remains eligible.',
        'Unmatched completed review records: '+json.dumps(unmatched)+'. Incomplete or unrecognized populated review records: '+json.dumps(incomplete)+'.',
        'Eligible candidates must occur in both the new in-memory mask and the original saved primary pool, have structural class support and a finite saved per-class score, and not match a completed review. Unsupported classes remain CLEANLAB_NOT_EVALUATED.',
        f'Candidates are sorted by ascending per-class self_confidence, with deterministic sample-ID/native-index tie-breaking. Keep the first candidate per distinct sample until {target_count} are selected; {duplicate_samples_skipped} repeated-sample candidates were skipped before reaching {target_count}. There are NO direction, class, source-video, UUID or temporal quotas. The old direction-balanced selection constraints are not applied to this additional strongest-distinct-sample ranking.',
        '', '| Rank | Sample ID | Native index | Questioned class | Flag direction | Quality score | Model probability | Original primary rank |',
        '|---:|---|---:|---|---|---:|---:|---:|']
    for rank,r in enumerate(selected,1):
        lines.append(f"| {rank} | {r['sample_id']} | {r['native_class_index']} | {r['action']} | {r['direction']} | {r['quality_score']:.17g} | {r['model_probability']:.17g} | {r['original_primary_rank']} |")
    lines+=['','Selected class distribution: '+json.dumps(dict(class_counts))+'.',
        'Selected direction distribution: '+json.dumps(dict(direction_counts))+'.',
        f'These are the strongest eligible distinct samples BY THE SPECIFIED SCORE inside the selected tested mask after completed-review exclusion, not proof of the {target_count} most likely true annotation errors in the dataset. Per-class score scales are not necessarily comparable. Lower scores are not calibrated probabilities that an annotation is wrong. Existing model-quality and annotation-observation limitations remain; no improvement in model or Cleanlab accuracy is claimed.',
        f'New review media required: **{"YES" if new_media_required else "NO"}**. {len(new_media_samples)} selected sample IDs have no corresponding target/anchor media in the current 25-case package. '+
        ('A different review-media selection would be needed to review them; none is created under this task. ' if new_media_required else 'Existing target/anchor media cover these samples, but no case metadata is replaced. ')+
        'These table ranks are analysis rows, not new case IDs. Existing completed case IDs, review CSV rows, reviewer decisions, interface, videos and anchor images remain intact.',
        'Input hashes for reproducibility (existing files; no new artifact): '+json.dumps({name:before[name] for name in required if name not in ['run.py','SUMMARY.md']},sort_keys=True)+'.',
        'Cleanlab warnings: '+json.dumps(captured_warnings)+'.',
        f'Distinct annotated samples can be neighboring frames of the same chimp/video. This ranking does not establish {target_count} independent behavioral episodes or {target_count} independent annotation errors.','']
    addition='\n'.join(lines).encode('utf-8')
    if heading.encode('utf-8') in original_summary:
        need(original_summary.endswith(addition),'Additional analysis already exists with different inputs/results; refusing to replace previous findings or duplicate the section')
    else:
        with summary_path.open('ab') as f:f.write(addition)
        need(summary_path.read_bytes()==original_summary+addition,'Previous summary bytes were not preserved exactly')
    need(all(sha(ROOT/name)==before[name] for name in unchanged),'A protected file changed while appending analysis')
    after_files={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    after_dirs={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_dir()}
    need(after_files==set(before) and after_dirs==before_dirs,'Unexpected files or folders created')
    print(f'\nCHIMPACT CLEANLAB — TOP {target_count} STRONGEST UNREVIEWED FLAGS\n')
    print('frac_noise | Flagged pairs | Unique samples')
    for r in measurements:print(f"{r['frac_noise']:g} | {r['flagged_pairs']} | {r['unique_samples']}")
    print(f"\nSelected frac_noise: {frac:g}\nEligible unreviewed samples: {chosen['eligible_unreviewed_samples']}\n")
    print('Rank | Sample ID | Questioned class | Flag direction | Quality score | Model probability')
    for rank,r in enumerate(selected,1):
        print(f"{rank} | {r['sample_id']} | {r['action']} | {r['direction']} | {r['quality_score']:.10g} | {r['model_probability']:.10g}")
    print('\nSelected class distribution:',dict(class_counts),'\nSelected direction distribution:',dict(direction_counts))
    print(f'\nPreviously reviewed cases excluded: {len(excluded)} reliably matched completed sample-class pairs; {completed} completed records; {len(unmatched)} unmatched')
    print('\nExisting files modified:\n'+str(ROOT/'run.py')+'\n'+str(summary_path))
    print('\nNew files created: 0\nNew folders created: 0\n\nExisting manual review preserved: YES')
    print('New review media required: '+('YES' if new_media_required else 'NO'))
    print('Per-class scores are not necessarily comparable; lower scores are not calibrated probabilities of annotation error.')


def check_review():
    """Validate completion only; never interpret outcomes or modify annotations."""
    cases=read_csv(out('review/review_cases.csv'))
    records=read_csv(out('review/review_template.csv'))
    need(len(records)==len(cases) and {r['case_id'] for r in records}=={r['case_id'] for r in cases},'Missing, extra or duplicate review case IDs')
    complete=0; invalid=[]
    for r in records:
        filled=[r.get(k,'').strip() for k in ['reviewer_name','decision','short_reason']]
        if all(filled) and r['decision'].strip() in DECISIONS:
            complete+=1
        elif any(filled):
            invalid.append(r['case_id'])
    print(f'Review completion: {complete}/{len(records)}; invalid/incomplete populated rows: {invalid}')
    print('COMPLETE' if complete==len(records) and not invalid else 'INCOMPLETE — valid decision, reviewer name and reason required for every case.')
    return 0 if complete==len(records) and not invalid else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-review',action='store_true',help='Read-only completion validation; no analysis or label changes')
    parser.add_argument('--refresh-review',action='store_true',help='In-place Option B 12/13 selection using saved flags only; no training or Cleanlab')
    parser.add_argument('--rank-top-flags',action='store_true',help='In-memory lower-frac ranking with accepted budget 20; append SUMMARY only and preserve completed reviews/media')
    args=parser.parse_args()
    if args.rank_top_flags:
        try:
            rank_top_flags()
        except Exception as exc:
            print('CHIMPACT CLEANLAB — TOP 25 STRONGEST FLAGS — FAIL\n'+type(exc).__name__+': '+str(exc),flush=True)
            sys.exit(1)
        sys.exit(0)
    if args.refresh_review:
        try:
            refresh_review()
        except Exception as exc:
            print('CHIMPACT CLEANLAB BALANCED REVIEW — FAIL\n'+type(exc).__name__+': '+str(exc),flush=True)
            sys.exit(1)
        sys.exit(0)
    if args.check_review:
        sys.exit(check_review())
    if (ROOT/'SUMMARY.md').is_file() and 'DIRECTION_BALANCED' in (ROOT/'SUMMARY.md').read_text(encoding='utf-8'):
        sys.exit('Completed computations are frozen. Use --refresh-review for Option B selection only, or --check-review for completion checks.')
    try:
        main()
    except Exception as exc:
        log('CHIMPACT CLEANLAB REDO — FAIL: '+type(exc).__name__+': '+str(exc))
        if out(META).exists():
            meta=read_json(out(META));meta['status']='FAIL';meta['failure']=dict(type=type(exc).__name__,message=str(exc));save_json(META,meta)
        raise
