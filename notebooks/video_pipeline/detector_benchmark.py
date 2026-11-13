"""Controlled seven-model detector experiments; no work or downloads on import.

Each family retains its native network and detection loss. This is an explicit
common training recipe, not a reproduction of each author's full training recipe.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert
from tqdm.auto import tqdm

from . import rfdetr_baseline as rf, rfdetr_merged_data as data
from .comparison import detection_ap, detection_counts
from .pilot import atomic_json, atomic_save, rng_state, restore_rng

MODELS = {
    'yolo26n': dict(family='yolo', variant='yolo26n', batch=4, lr=.001),
    'yolo26s': dict(family='yolo', variant='yolo26s', batch=4, lr=.001),
    'yolo26m': dict(family='yolo', variant='yolo26m', batch=2, lr=.001),
    'fasterrcnn_mobile': dict(family='fasterrcnn', variant='mobile', batch=2, lr=.005),
    'fasterrcnn_resnet': dict(family='fasterrcnn', variant='resnet', batch=2, lr=.005),
    'rfdetr_nano': dict(family='rfdetr', variant='nano', batch=2, lr=.0001),
    'rfdetr_small': dict(family='rfdetr', variant='small', batch=2, lr=.0001),
}
DEFAULTS = dict(resolution=512, seed=42, max_epochs=30, draws_per_epoch=15264,
                effective_batch=16, val_batch=4, workers=0, precision='fp32',
                flip_probability=.5, patience=5, stop_after_epoch=5, min_delta=.001,
                ema_decay=.999, min_score=.001, max_detections=100, clip_grad=1.,
                lr_drop_epoch=15, lr_gamma=.1, source_balance=True)
PINNED = {'torch': '2.5.1+cu118', 'torchvision': '0.20.1+cu118',
          'ultralytics': '8.4.63', 'rfdetr': '1.11.2'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment(root, seed=42):
    root = Path(root).resolve()
    library = root / 'library_cache'
    for folder in ('matplotlib','ultralytics','rfdetr','huggingface','torch'):
        (library/folder).mkdir(parents=True,exist_ok=True)
    os.environ.update(MPLCONFIGDIR=str(library/'matplotlib'),
        YOLO_CONFIG_DIR=str(library/'ultralytics'), RF_HOME=str(library/'rfdetr'),
        HF_HOME=str(library/'huggingface'), HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')
    torch.hub.set_dir(str(library/'torch'))
    seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)
    return runtime()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def runtime():
    return dict(packages={p: importlib.metadata.version(p) for p in
        ('torch','torchvision','rfdetr','ultralytics','av','Pillow','numpy','pandas','pycocotools')},
        cuda=torch.version.cuda, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0)


def validate_config(config):
    require(set(config)==set(DEFAULTS), 'Unexpected/missing configuration keys')
    require(config['resolution']>=128 and config['resolution']%32==0, 'Resolution must be >=128 and divisible by 32')
    require(config['draws_per_epoch']>0 and config['draws_per_epoch']%config['effective_batch']==0,
            'Draw budget must contain complete effective batches')
    require(config['precision'] in ('fp32','fp16'), 'Choose fp32 or fp16 explicitly')
    require(config['max_epochs']>0 and config['patience']>0 and config['workers']>=0, 'Invalid epoch/worker budget')
    require(0<=config['flip_probability']<=1 and 0<=config['min_score']<1, 'Invalid probabilities')


def configure_suite(root,config):
    validate_config(config)
    # One suite cannot silently mix resolution, precision, recipes or implementation.
    rf.guard_config(Path(root)/'suite_config.json',dict(config=config,models=MODELS,
        helper_sha256=rf.file_hash(__file__),runtime=runtime()))


def load_pool(project, root, reference):
    """Pin the exact v3 pool used by the existing detector; never follow CURRENT later."""
    project, root, reference = Path(project).resolve(), Path(root).resolve(), Path(reference).resolve()
    build, rows, identity, old = data.load_frozen_dataset(project, reference)
    require(identity['annotation_policy'] in ('native_benchmark','approved_only'), 'Unknown annotation policy')
    require(set(rows.source_id)<= {'chimpact','panaf500_chimp','chimpbehave'}, 'Unknown source')
    require(not rows.split.isin(['test','holdout']).any(), 'Development must exclude held-out test')
    if rows.source_id.eq('chimpbehave').any():
        cb=rows.loc[rows.source_id.eq('chimpbehave')]
        require(cb.annotation_scope.eq('full_scene_reviewed').all() and cb.training_approved.eq(1).all(),
                'ChimpBehave needs reviewed full-scene coverage')
    # Reject files that accidentally point into source folders for output.
    require(root.is_relative_to(project/'notebooks/work'), 'Use a benchmark folder under notebooks/work')
    root.mkdir(parents=True, exist_ok=True)
    pin=dict(reference=reference.relative_to(project).as_posix(), build=build.relative_to(project).as_posix(),
        dataset=identity, manifest_sha256=rf.file_hash(reference/'frame_manifest.csv'),
        reference_config_sha256=rf.file_hash(reference/'run_config.json'))
    rf.guard_config(root/'dataset_pin.json',pin)
    data.save_manifest(rows,root/'frame_manifest.csv')
    data.frame_counts(rows).to_csv(root/'data_counts.csv',index=False)
    return rows, pin


def verify_images(rows, reference):
    """Verify original-resolution shared JPEGs against their existing ledger."""
    ledger=json.loads((Path(reference)/'data/image_index.json').read_text())
    for row in tqdm(rows.itertuples(),total=len(rows),desc='Verify shared JPEGs'):
        require(row.sample_id in ledger and Path(row.image_path).is_file(), 'Missing exported image: '+row.sample_id)
        require(rf.file_hash(row.image_path)==ledger[row.sample_id], 'Changed exported image: '+row.sample_id)
    return dict(images=len(rows), ledger_sha256=rf.file_hash(Path(reference)/'data/image_index.json'))


def relocate_images(rows, directory=None):
    """Optional relocated shared JPEG store; checksums still come from the frozen ledger."""
    rows=rows.copy()
    if directory is not None:
        directory=Path(directory).resolve()
        rows['image_path']=[str(directory/str(p).replace('\\','/').rsplit('/',1)[-1]) for p in rows.image_path]
    return rows


def weight_paths(project, root):
    """Use existing released checkpoints read-only; missing assets go in this benchmark."""
    project, root=Path(project),Path(root)
    old=project/'notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/library_cache'
    files={k:root/'weights'/(k+'.pt') for k in MODELS}
    for k in ('yolo26n','yolo26s','yolo26m'):
        candidates=[old/'ultralytics'/f'{k}.pt', *old.rglob(f'{k}.pt')]
        files[k]=next((p for p in candidates if p.is_file()),root/'weights'/f'{k}.pt')
    names={'rfdetr_nano':'rf-detr-nano.pth','rfdetr_small':'rf-detr-small.pth',
           'fasterrcnn_mobile':'fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth',
           'fasterrcnn_resnet':'fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'}
    for k,n in names.items():
        files[k]=next(iter(old.rglob(n)),root/'weights'/n)
    return files


def download_weights(paths, keys):
    """Explicit user-run download step; installs nothing and preserves existing files."""
    from rfdetr.assets.model_weights import ModelWeights
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights as MW
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as RW
    for key in keys:
        path=Path(paths[key])
        if path.is_file():
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        if key.startswith('yolo'):
            from ultralytics.utils.downloads import attempt_download_asset
            actual=Path(attempt_download_asset(str(path)))
            require(actual.resolve()==path.resolve() and path.is_file(), 'Download did not use requested output')
        else:
            if key.startswith('rfdetr'):
                asset=ModelWeights.from_filename(path.name)
                require(asset is not None, 'Unknown RF-DETR asset: '+path.name)
                url=asset.url
            else:
                url=(MW if key.endswith('mobile') else RW).DEFAULT.url
            temporary=path.with_suffix(path.suffix+'.partial')
            torch.hub.download_url_to_file(url,str(temporary),progress=True)
            temporary.replace(path)


def draw_indices(rows, count, seed, epoch, balanced=True):
    require(set(rows.split)=={'train'}, 'Sampler accepts training rows only')
    weights=(1./rows.groupby('source_id').sample_id.transform('size').to_numpy(float)
             if balanced else np.ones(len(rows)))
    return torch.multinomial(torch.tensor(weights,dtype=torch.double),count,replacement=True,
        generator=torch.Generator().manual_seed(seed+epoch)).tolist()


class Frames(Dataset):
    """One square RGB image; deterministic per-draw flip, all boxes preserved."""
    def __init__(self,rows,resolution,*,indices=None,seed=42,epoch=0,flip=0.):
        self.rows=rows.to_dict('records');self.resolution=resolution
        self.indices=list(range(len(rows))) if indices is None else indices
        self.seed,self.epoch,self.flip=seed,epoch,flip

    def __len__(self):return len(self.indices)

    def __getitem__(self,draw):
        row=self.rows[self.indices[draw]];size=self.resolution
        with Image.open(row['image_path']) as im:
            require(im.size==(row['width'],row['height']), 'JPEG geometry mismatch')
            im=im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
            tensor=torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255
        boxes=torch.tensor(row['gt_boxes'],dtype=torch.float32).reshape(-1,4)
        boxes=boxes/torch.tensor([row['width'],row['height']]*2)*size
        if random.Random(self.seed+1000003*self.epoch+draw).random()<self.flip:
            tensor=tensor.flip(2);boxes[:,[0,2]]=size-boxes[:,[2,0]]
        return tensor,boxes,row


def collate(batch):
    images,boxes,rows=zip(*batch)
    return torch.stack(images),list(boxes),list(rows)


class Adapter:
    """Native network/loss with explicit one-class conversions and RGB scaling."""
    def __init__(self,key,config,weight=None,*,pretrained=True,device='cuda'):
        self.key,self.spec,self.config,self.device=key,MODELS[key],config,torch.device(device)
        self.family=self.spec['family'];size=config['resolution'];self.post=None;self.criterion=None
        if pretrained:
            require(weight and Path(weight).is_file(), f'Missing released weights for {key}; run the explicit download cell')
        if self.family=='yolo':
            from ultralytics.nn.tasks import DetectionModel
            from ultralytics.cfg import get_cfg
            self.model=DetectionModel(self.spec['variant']+'.yaml',nc=1,verbose=False)
            if pretrained:
                from ultralytics import YOLO
                released=YOLO(str(weight)).model
                self.model.load(released,verbose=False)
                del released
            self.model.args=get_cfg(overrides={'epochs':config['max_epochs'],'imgsz':size})
            self.model.model[-1].max_det=config['max_detections']
            require(self.model.end2end, 'This adapter explicitly uses YOLO26 one-to-one inference')
            self.model=self.model.to(self.device)
            self.criterion=self.model.init_criterion()
        elif self.family=='fasterrcnn':
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn,fasterrcnn_resnet50_fpn_v2
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            factory=fasterrcnn_mobilenet_v3_large_fpn if key.endswith('mobile') else fasterrcnn_resnet50_fpn_v2
            # Build COCO architecture before replacing the one-class ROI head.
            self.model=factory(weights=None,weights_backbone=None,num_classes=91,
                min_size=size,max_size=size,box_score_thresh=config['min_score'],
                box_detections_per_img=config['max_detections'])
            if pretrained:self.model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
            self.model.roi_heads.box_predictor=FastRCNNPredictor(self.model.roi_heads.box_predictor.cls_score.in_features,2)
            self.model=self.model.to(self.device)
        else:
            from rfdetr.models.lwdetr import build_model_from_config,build_criterion_from_config,MODEL_DEFAULTS
            from rfdetr.config import RFDETRNanoConfig,RFDETRSmallConfig,TrainConfig
            mc=(RFDETRNanoConfig if key.endswith('nano') else RFDETRSmallConfig)(
                num_classes=1,resolution=size,positional_encoding_size=size//16,
                pretrain_weights='disabled',device=str(self.device))
            if pretrained:
                from rfdetr import RFDETRNano,RFDETRSmall
                owner=(RFDETRNano if key.endswith('nano') else RFDETRSmall)(
                    num_classes=1,resolution=size,positional_encoding_size=size//16,
                    pretrain_weights=str(weight),device=str(self.device))
                self.model=owner.model.model;mc=owner.model_config
            else:
                self.model=build_model_from_config(mc,defaults=replace(MODEL_DEFAULTS,force_no_pretrain=True))
            self.model=self.model.to(self.device)
            self.criterion,self.post=build_criterion_from_config(mc,TrainConfig(dataset_dir='unused',output_dir='unused'))
            self.criterion=self.criterion.to(self.device)
        self.model.train()

    def normalized(self,images):
        return (images-images.new_tensor([.485,.456,.406])[None,:,None,None])/images.new_tensor([.229,.224,.225])[None,:,None,None]

    def loss(self,images,boxes):
        images=images.to(self.device);boxes=[b.to(self.device) for b in boxes]
        if self.family=='fasterrcnn':
            losses=self.model(list(images),[{'boxes':b,'labels':torch.ones(len(b),device=self.device,dtype=torch.long)} for b in boxes])
            return sum(losses.values())
        if self.family=='rfdetr':
            targets=[{'boxes':box_convert(b,'xyxy','cxcywh')/images.shape[-1],
                      'labels':torch.zeros(len(b),device=self.device,dtype=torch.long)} for b in boxes]
            self.criterion.train()
            losses=self.criterion(self.model(self.normalized(images)),targets)
            return sum(v*self.criterion.weight_dict[k] for k,v in losses.items() if k in self.criterion.weight_dict)
        counts=[len(b) for b in boxes]
        batch={'img':images,'batch_idx':torch.repeat_interleave(torch.arange(len(boxes),device=self.device),torch.tensor(counts,device=self.device)),
               'cls':torch.zeros((sum(counts),1),device=self.device),
               'bboxes':torch.cat([box_convert(b,'xyxy','cxcywh')/images.shape[-1] for b in boxes])}
        loss,_=self.criterion(self.model(images),batch)
        return loss.sum()/len(boxes)  # Ultralytics loss is multiplied by batch size.

    def epoch(self,completed):
        # YOLO26's native progressive one-to-many/one-to-one loss schedule.
        if self.family=='yolo':
            self.criterion.updates=completed
            self.criterion.o2m=self.criterion.decay(completed)
            self.criterion.o2o=1.-self.criterion.o2m

    @torch.inference_mode()
    def predict(self,images):
        self.model.eval();images=images.to(self.device)
        if self.family=='fasterrcnn':
            result=self.model(list(images))
            result=[{'boxes':r['boxes'][r['labels']==1],'scores':r['scores'][r['labels']==1]} for r in result]
        elif self.family=='rfdetr':
            result=self.post(self.model(self.normalized(images)),torch.full((len(images),2),images.shape[-1],device=self.device))
            result=[{'boxes':r['boxes'][r['labels']==0],'scores':r['scores'][r['labels']==0]} for r in result]
        else:
            result=self.model(images)
            if isinstance(result,tuple):result=result[0]
            require(result.ndim==3 and result.shape[-1]==6,'YOLO26 output must be B x detections x 6')
            result=[{'boxes':r[r[:,5]==0,:4],'scores':r[r[:,5]==0,4]} for r in result]
        cleaned=[]
        for r in result:
            b=r['boxes'].float().clamp(0,images.shape[-1]);s=r['scores'].float()
            keep=torch.isfinite(b).all(1)&torch.isfinite(s)&(b[:,2]>b[:,0])&(b[:,3]>b[:,1])&(s>=self.config['min_score'])
            order=torch.argsort(s[keep],descending=True,stable=True)[:self.config['max_detections']]
            cleaned.append((b[keep][order].cpu().tolist(),s[keep][order].cpu().tolist()))
        return cleaned

    def optimizer(self):
        lr=self.spec['lr']
        if self.family=='fasterrcnn':return torch.optim.SGD(self.model.parameters(),lr=lr,momentum=.9,weight_decay=.0001)
        if self.family=='rfdetr':
            groups=[{'params':[p for n,p in self.model.named_parameters() if p.requires_grad and ('backbone' in n)==backbone],
                     'lr':lr*(.1 if backbone else 1.)} for backbone in (False,True)]
        else:groups=self.model.parameters()
        return torch.optim.AdamW(groups,lr=lr,weight_decay=.0001)


def model_identity(key,config,pin,weight):
    validate_config(config)
    for package,version in PINNED.items():
        require(importlib.metadata.version(package)==version, f'Expected {package}=={version}; change code/protocol deliberately for another environment')
    return dict(schema=1,key=key,model=MODELS[key],config=config,dataset=pin,
        weight_sha256=rf.file_hash(weight),runtime=runtime(),
        helper_sha256=rf.file_hash(__file__),
        dependencies={p:rf.file_hash(Path(__file__).with_name(p+'.py')) for p in
                      ('comparison','detection','pilot','rfdetr_baseline','rfdetr_merged_data')},
        protocol='controlled_square_resize_flip_native_loss_live_weights_no_ema_v1')


def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()


def autocast(config,device):
    return torch.autocast('cuda',dtype=torch.float16) if config['precision']=='fp16' and str(device).startswith('cuda') else nullcontext()


def scores(records):
    require(records, 'No validation records')
    output=[]
    for source in sorted({r['source_id'] for r in records}):
        subset=[r for r in records if r['source_id']==source]
        output.append(dict(source=source,frames=len(subset),**detection_ap(subset),**detection_counts(subset,.5)))
    macro=float(np.mean([r['AP50_95'] for r in output]))
    return macro,output


def recall_diagnostics(records,threshold=.5):
    """Match against ALL GT first; never turn other valid animals into false positives."""
    from .detection import greedy_iou_match
    counts={}
    for r in records:
        boxes=[b for b,s in zip(r['pred_boxes'],r['scores'],strict=True) if s>=threshold]
        matches,_,_=greedy_iou_match(boxes,r['gt_boxes'],min_iou=.5)
        matched={m[1] for m in matches}
        for j,(x1,y1,x2,y2) in enumerate(r['gt_boxes']):
            groups=['all_chimps']
            if (x2-x1)*(y2-y1)/(r['width']*r['height'])<.01:groups.append('small_under_1pct_image')
            if len(r['gt_boxes'])>=3:groups.append('frames_with_3plus_chimps')
            for group in groups:
                key=(r['source_id'],group);value=counts.setdefault(key,[0,0])
                value[0]+=int(j in matched);value[1]+=1
    return [dict(source=s,subset=g,threshold=threshold,matched=v[0],gt_boxes=v[1],recall=v[0]/v[1])
            for (s,g),v in sorted(counts.items())]


def infer(adapter,rows,config,*,progress=True):
    loader=DataLoader(Frames(rows,config['resolution']),batch_size=config['val_batch'],num_workers=config['workers'],collate_fn=collate)
    records=[]
    for images,_,batch in tqdm(loader,desc='Validation',disable=not progress):
        with autocast(config,adapter.device):predictions=adapter.predict(images)
        for row,(boxes,confidence) in zip(batch,predictions,strict=True):
            scale=np.array([row['width'],row['height']]*2)/config['resolution']
            records.append({**{k:row[k] for k in ('sample_id','source_id','video_id','centre_frame','component_uid','width','height','gt_boxes')},
                'pred_boxes':(np.asarray(boxes).reshape(-1,4)*scale).tolist(),'scores':confidence})
    return records


def state(root,key):
    path=Path(root)/'models'/key/'status.json'
    return json.loads(path.read_text()) if path.is_file() else dict(model=key,status='not_started',completed_epochs=0)


def fit(root,key,rows,pin,config,weight,*,device='cuda',session_hours=None,stop_after=None):
    """Commit complete epochs only. Interruptions restart the incomplete epoch."""
    root=Path(root);directory=root/'models'/key;directory.mkdir(parents=True,exist_ok=True)
    require(LOADED_SHA==rf.file_hash(__file__), 'Helper changed after import; restart/reload first')
    require(Path(weight).is_file(),'Missing released initialization')
    identity=model_identity(key,config,pin,weight);signature=rf.digest(identity)
    rf.guard_config(directory/'run_config.json',identity)
    train=rows.loc[rows.split.eq('train')].reset_index(drop=True)
    val=rows.loc[rows.split.eq('val')].reset_index(drop=True)
    require(len(train)>0 and len(val)>0,'Need training and validation frames')
    require(set(train.component_uid).isdisjoint(val.component_uid),'Component leakage')
    spec=MODELS[key];batch=spec['batch'];effective=config['effective_batch']
    require(effective%batch==0 and config['draws_per_epoch']%effective==0,'Batch does not divide effective batch')
    seed_all(config['seed']);adapter=Adapter(key,config,weight,device=device)
    optimizer=adapter.optimizer();scheduler=torch.optim.lr_scheduler.StepLR(optimizer,config['lr_drop_epoch'],gamma=config['lr_gamma'])
    scaler=torch.amp.GradScaler('cuda',enabled=config['precision']=='fp16' and str(device).startswith('cuda'))
    latest=directory/'last.pt';history=[];completed=0;best=-1.;bad=0;reference=-1.;finished=False
    if latest.is_file():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        require(saved['signature']==signature,'Checkpoint identity changed')
        adapter.model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        history=saved['history'];completed=saved['completed'];best=saved['best'];bad=saved['bad'];reference=saved['reference'];finished=saved['finished']
        if saved.get('best_on_commit') is not None:atomic_save(saved['best_on_commit'],directory/'best.pt')
        require((directory/'best.pt').is_file(),'Selected checkpoint missing; restore it before resuming')
        restore_rng(saved['rng'])
        # Recover a kill after last.pt was committed but before readable sidecars.
        pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
        atomic_json(dict(model=key,status='finished' if finished else 'interrupted',completed_epochs=completed,
            best_macro=best,best_epoch=int(max(history,key=lambda r:r['source_macro_AP50_95'])['epoch']),
            signature=signature,parameters=sum(p.numel() for p in adapter.model.parameters())),directory/'status.json')
    started=time.perf_counter()
    try:
        for epoch in range(completed,config['max_epochs']):
            if finished or (stop_after is not None and epoch>=stop_after):break
            if (directory/'STOP').exists():print('Stop file present; remove it to resume.');break
            seed_all(config['seed']+epoch);adapter.model.train();adapter.epoch(epoch)
            indices=draw_indices(train,config['draws_per_epoch'],config['seed'],epoch,config['source_balance'])
            loader=DataLoader(Frames(train,config['resolution'],indices=indices,seed=config['seed'],epoch=epoch,flip=config['flip_probability']),
                batch_size=batch,num_workers=config['workers'],collate_fn=collate)
            sync(device);t0=time.perf_counter();optimizer.zero_grad(set_to_none=True);total=0.
            if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
            for step,(images,boxes,_) in enumerate(tqdm(loader,desc=f'{key} epoch {epoch+1}'),1):
                with autocast(config,device):loss=adapter.loss(images,boxes)
                require(bool(torch.isfinite(loss)),'Nonfinite loss; previous checkpoint preserved')
                scaler.scale(loss/(effective//batch)).backward();total+=float(loss.detach())
                if step%(effective//batch)==0:
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(adapter.model.parameters(),config['clip_grad'])
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            sync(device);train_seconds=time.perf_counter()-t0;t0=time.perf_counter()
            records=infer(adapter,val,config);macro,per_source=scores(records)
            sync(device);val_seconds=time.perf_counter()-t0
            improved=macro>best;best=max(best,macro)
            if epoch+1<=config['stop_after_epoch']:reference=best;bad=0
            elif macro>=reference+config['min_delta']:reference=macro;bad=0
            else:bad+=1
            finished=epoch+1==config['max_epochs'] or bad>=config['patience']
            completed=epoch+1
            row=dict(epoch=completed,train_loss=total/len(loader),source_macro_AP50_95=macro,
                train_seconds=train_seconds,val_seconds=val_seconds,draws=len(indices),unique_frames=len(set(indices)),
                draw_sequence_sha256=rf.digest(indices),lr=optimizer.param_groups[0]['lr'],
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if str(device).startswith('cuda') else 0,
                **{r['source']+'_AP50_95':r['AP50_95'] for r in per_source})
            history.append(row);scheduler.step()
            best_payload=dict(signature=signature,key=key,model=deepcopy({k:v.detach().cpu() for k,v in adapter.model.state_dict().items()}),
                              epoch=completed,macro=macro,config=config) if improved else None
            atomic_save(dict(signature=signature,model=adapter.model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),history=history,
                completed=completed,best=best,bad=bad,reference=reference,finished=finished,best_on_commit=best_payload),latest)
            if improved:atomic_save(best_payload,directory/'best.pt')
            pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
            atomic_json(dict(model=key,status='finished' if finished else 'interrupted',completed_epochs=completed,
                best_macro=best,best_epoch=int(max(history,key=lambda r:r['source_macro_AP50_95'])['epoch']),
                stop_reason='early_stopping' if bad>=config['patience'] else 'max_epochs' if finished else 'session_or_manual',
                signature=signature,parameters=sum(p.numel() for p in adapter.model.parameters())),directory/'status.json')
            print(f'{key}: epoch {completed}, source-macro AP={macro:.4f}, best={best:.4f}; train {train_seconds/60:.1f}m, validation {val_seconds/60:.1f}m')
            typical=float(np.median([h['train_seconds']+h['val_seconds'] for h in history[-3:]]))
            print(f'Rolling maximum-budget estimate: {(config["max_epochs"]-completed)*typical/3600:.2f} hours remain; early stopping may finish sooner.')
            if session_hours is not None and (time.perf_counter()-started)/3600>=session_hours:break
        if finished:print(key+': completed; compatible runs are reused.')
    finally:
        del adapter,optimizer,scaler;gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return state(root,key)


def selected_adapter(root,key,config,device):
    directory=Path(root)/'models'/key;path=directory/'best.pt'
    require(path.is_file(),f'No selected checkpoint for {key}')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    require(saved['config']==config,'Evaluation configuration differs from checkpoint')
    identity=json.loads((directory/'run_config.json').read_text())
    require(saved['signature']==rf.digest(identity),'Selected checkpoint identity mismatch')
    require(identity['helper_sha256']==rf.file_hash(__file__),'Helper differs from training; use the pinned code or a new experiment')
    adapter=Adapter(key,config,pretrained=False,device=device)
    adapter.model.load_state_dict(saved['model']);adapter.model.eval()
    return adapter,path


def evaluate(root,key,rows,config,*,device='cuda',run=False):
    directory=Path(root)/'models'/key;cache=directory/'validation_predictions.json'
    checkpoint=directory/'best.pt'
    if not checkpoint.is_file():return None
    identity=dict(checkpoint=rf.file_hash(checkpoint),config=config,
                  samples=rf.digest(rows.loc[rows.split.eq('val')].drop(columns=['image_path','video_path']).to_dict('records')),
                  code=rf.file_hash(__file__))
    if cache.is_file():
        saved=json.loads(cache.read_text());require(saved['identity']==identity,'Stale prediction cache; use a new run name')
        records=saved['records']
    elif run:
        adapter,_=selected_adapter(root,key,config,device)
        try:records=infer(adapter,rows.loc[rows.split.eq('val')].reset_index(drop=True),config)
        finally:
            del adapter;gc.collect()
            if str(device).startswith('cuda'):torch.cuda.empty_cache()
        atomic_json(dict(identity=identity,records=records),cache)
    else:return None
    macro,report=scores(records)
    report.append(dict(source='source_macro',frames=len(records),AP50_95=macro))
    pd.DataFrame(report).assign(model=key).to_csv(directory/'validation_metrics.csv',index=False)
    pd.DataFrame(recall_diagnostics(records,.5)).to_csv(directory/'recall_diagnostics_at_050.csv',index=False)
    # Thresholds are independently selected on validation, using an explicit FP/frame budget.
    sweep=[]
    for threshold in np.arange(.05,1.,.05):
        per=[detection_counts([r for r in records if r['source_id']==s],float(threshold)) for s in sorted({r['source_id'] for r in records})]
        sweep.append(dict(threshold=float(threshold),macro_recall=float(np.mean([r['recall50'] for r in per])),
            macro_F1=float(np.mean([r['F1_50'] for r in per])),macro_FP_per_frame=float(np.mean([r['FP_per_frame'] for r in per]))))
    pd.DataFrame(sweep).to_csv(directory/'confidence_sweep.csv',index=False)
    return records


def training_plots(root,key):
    import matplotlib.pyplot as plt
    directory=Path(root)/'models'/key;path=directory/'history.csv'
    if not path.is_file():return None
    h=pd.read_csv(path);fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    axes[0].plot(h.epoch,h.train_loss,'o-');axes[0].set_title('Native training loss (within model)')
    for column in [c for c in h if c.endswith('_AP50_95')]:axes[1].plot(h.epoch,h[column]*100,'o-',label=column)
    axes[1].legend(fontsize=6);axes[1].set_title('Validation AP50–95')
    axes[2].plot(h.epoch,h.lr,'o-');axes[2].set_yscale('log');axes[2].set_title('First optimizer-group LR')
    for ax in axes:ax.set_xlabel('Committed epoch');ax.grid(alpha=.2)
    fig.suptitle(key);fig.tight_layout();target=directory/'training_curves.png';fig.savefig(target,dpi=150);plt.close(fig)
    return target


def benchmark(root,key,rows,config,*,device='cuda',count=100,warmup=10):
    """Batch-one CPU-preprocess + transfer + forward/postprocess + CPU results.

    Disk decode is measured separately. This is not complete video pipeline FPS.
    """
    require(count>=5 and warmup>=1,'Use >=5 measured frames and >=1 warmup')
    adapter,path=selected_adapter(root,key,config,device)
    pool=rows.loc[rows.split.eq('val')].sort_values(['source_id','sample_id'])
    chosen=pd.concat([g.iloc[np.linspace(0,len(g)-1,min(count,len(g)),dtype=int)] for _,g in pool.groupby('source_id')])
    images=[];disk=[]
    for r in chosen.itertuples():
        t=time.perf_counter()
        with Image.open(r.image_path) as im:images.append(im.convert('RGB').copy())
        disk.append((time.perf_counter()-t)*1000)
    def call(im):
        arr=np.array(im.resize((config['resolution'],)*2,Image.Resampling.BILINEAR),copy=True)
        tensor=torch.from_numpy(arr).permute(2,0,1).float().unsqueeze(0)/255
        with autocast(config,device):return adapter.predict(tensor)
    try:
        for i in range(warmup):call(images[i%len(images)])
        sync(device)
        if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        measured=[]
        for row,im,decode_ms in zip(chosen.to_dict('records'),images,disk,strict=True):
            sync(device);t=time.perf_counter();call(im);sync(device)
            measured.append(dict(source=row['source_id'],sample_id=row['sample_id'],latency_ms=(time.perf_counter()-t)*1000,jpeg_decode_ms=decode_ms))
        result=dict(model=key,checkpoint_sha256=rf.file_hash(path),runtime=runtime(),config=config,
            protocol='batch1 eager; PIL resize/tensor/H2D/forward/native postprocess/D2H; JPEG decode separate; no video/tracker/classifier',
            warmup=warmup,count=len(measured),parameters=sum(p.numel() for p in adapter.model.parameters()),
            checkpoint_bytes=path.stat().st_size,peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0,
            mean_ms=float(np.mean([r['latency_ms'] for r in measured])),p50_ms=float(np.median([r['latency_ms'] for r in measured])),
            p95_ms=float(np.percentile([r['latency_ms'] for r in measured],95)))
        directory=Path(root)/'models'/key
        pd.DataFrame(measured).to_csv(directory/'latency_frames.csv',index=False)
        atomic_json(result,directory/'benchmark.json')
        return result
    finally:
        del adapter;gc.collect()
        if str(device).startswith('cuda'):torch.cuda.empty_cache()


def dashboard(root,*,fp_budget=.2):
    import matplotlib.pyplot as plt
    root=Path(root);records=[]
    for key in MODELS:
        d=root/'models'/key;row=state(root,key)
        metrics=d/'validation_metrics.csv';hist=d/'history.csv';bench=d/'benchmark.json'
        if metrics.is_file():
            frame=pd.read_csv(metrics)
            row['source_macro_mAP']=float(frame.loc[frame.source.eq('source_macro'),'AP50_95'].iloc[0])*100
            for _,r in frame.loc[~frame.source.eq('source_macro')].iterrows():row[r['source']+'_mAP']=r.AP50_95*100
        if hist.is_file():
            h=pd.read_csv(hist);row['train_hours']=h.train_seconds.sum()/3600;row['validation_hours']=h.val_seconds.sum()/3600
            row['max_training_VRAM_GiB']=h.peak_allocated_bytes.max()/1024**3
        if bench.is_file():
            v=json.loads(bench.read_text());row.update(p50_ms=v['p50_ms'],p95_ms=v['p95_ms'],parameters_M=v['parameters']/1e6,
                benchmark_hardware=v['runtime']['device'],benchmark_precision=v['config']['precision'])
        sweep=d/'confidence_sweep.csv'
        if sweep.is_file():
            allowed=pd.read_csv(sweep).query('macro_FP_per_frame <= @fp_budget')
            if len(allowed):
                r=allowed.sort_values(['macro_recall','threshold'],ascending=[False,True]).iloc[0]
                row.update(selected_threshold=r.threshold,macro_recall_at_FP_budget=r.macro_recall)
        records.append(row)
    frame=pd.DataFrame(records);frame.to_csv(root/'comparison.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for key in MODELS:
        path=root/'models'/key/'history.csv'
        if path.exists():
            h=pd.read_csv(path);axes[0].plot((h.train_seconds+h.val_seconds).cumsum()/3600,h.source_macro_AP50_95*100,label=key)
    axes[0].set(xlabel='Recorded train + validation hours',ylabel='Source-macro mAP',title='Learning progress')
    # Do not silently combine timings collected on different GPUs/precisions.
    if {'benchmark_hardware','benchmark_precision'}<=set(frame):
        comparable=frame.dropna(subset=['benchmark_hardware','benchmark_precision'])
        if len(comparable[['benchmark_hardware','benchmark_precision']].drop_duplicates())>1:
            axes[1].text(.05,.5,'Mixed timing hardware/precision:\nrebenchmark before comparing.',transform=axes[1].transAxes)
            comparable=comparable.iloc[:0]
        if 'source_macro_mAP' in comparable:
            for _,r in comparable.dropna(subset=['source_macro_mAP']).iterrows():
                axes[1].scatter(r.p50_ms,r.source_macro_mAP);axes[1].annotate(r.model,(r.p50_ms,r.source_macro_mAP),fontsize=7)
    axes[1].set(xlabel='Batch-one median latency (ms)',ylabel='Source-macro mAP',title='Quality vs latency')
    if 'source_macro_mAP' in frame:
        ready=frame.dropna(subset=['source_macro_mAP']);axes[2].barh(ready.model,ready.source_macro_mAP)
    axes[2].set(xlabel='Source-macro mAP',title='Selected checkpoint quality')
    for ax in axes:ax.grid(alpha=.2)
    if axes[0].lines:axes[0].legend(fontsize=6)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=160);fig.savefig(root/'comparison.svg');plt.close(fig)
    return frame


def preview(root,key,rows,records,*,threshold=.5,count=6):
    """Saved original-pixel GT/prediction panels, with common confidence setting."""
    by_id={r['sample_id']:r for r in records};selected=rows.loc[rows.sample_id.isin(by_id)].groupby('source_id',sort=True).head(max(1,count//rows.source_id.nunique()))
    tiles=[]
    for r in selected.itertuples():
        with Image.open(r.image_path) as im:im=im.convert('RGB')
        draw=ImageDraw.Draw(im)
        for b in r.gt_boxes:draw.rectangle(b,outline='lime',width=3)
        p=by_id[r.sample_id]
        for b,s in zip(p['pred_boxes'],p['scores'],strict=True):
            if s>=threshold:draw.rectangle(b,outline='orange',width=3)
        im.thumbnail((640,400));tile=Image.new('RGB',(640,430),'black');tile.paste(im,(0,30))
        ImageDraw.Draw(tile).text((5,5),f'{key} | {r.source_id} | green GT / orange predictions',fill='white');tiles.append(tile)
    canvas=Image.new('RGB',(1280,430*math.ceil(len(tiles)/2)),'black')
    for i,tile in enumerate(tiles):canvas.paste(tile,(i%2*640,i//2*430))
    path=Path(root)/'models'/key/'prediction_preview.png';canvas.save(path);return path


LOADED_SHA=rf.file_hash(__file__)
