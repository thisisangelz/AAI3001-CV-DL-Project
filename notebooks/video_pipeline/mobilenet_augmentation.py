"""Portable augmentation experiments; native-loss recovery engine from the budget run.

All random transforms use a per-draw local RNG, independent of workers and model RNG.
Old notebooks/helpers and their checkpoint fingerprints remain untouched.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import shutil
import time
import uuid
from filelock import FileLock
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import torch
from tqdm.auto import tqdm
from . import detector_benchmark as bench, detector_compat as compat
from . import mobilenet_sampling_experiment as lean
from .pilot import atomic_json, atomic_save, atomic_write, cpu_state, rng_state, restore_rng

ARMS = ('obstruction', 'chimp_overlap', 'lighting', 'control')
EXPECTED_INITIAL = '360172b6a884344624a7aae6f60c0c715cdd7af19962c759944b335d0d606790'
DEFAULTS = dict(probability=.30, overlap_probability=.25, min_box_side=48,
    max_covered_box_fraction=.25, seed=42,
    donor_hflip_probability=.50, donor_scale_min=.35, donor_scale_max=.60,
    donor_max_upscale=1.5, overlap_photo_probability=.30,
    overlap_brightness_min=.90, overlap_brightness_max=1.10,
    overlap_contrast_min=.90, overlap_contrast_max=1.10,
    overlap_gamma_min=.95, overlap_gamma_max=1.05)
RUNTIME = {**lean.RUNTIME, 'checkpoint_updates':25}
read = lean.read


def environment(folder):
    import os, importlib.metadata
    cache=Path(folder)/'library_cache'; cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(MPLCONFIGDIR=str(cache/'matplotlib'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    bench.seed_all(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(False)
    return dict(packages={k:importlib.metadata.version(k) for k in ('torch','torchvision','numpy','pandas','Pillow','pycocotools','av')},
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')


def _csv(table, path):
    atomic_write(Path(path), lambda temporary: table.to_csv(temporary, index=False))


def _signature(context):
    return bench.rf.digest(context['identity'])


def make_loader(dataset, sampler, batch, runtime, seed):
    loader=lean._loader(dataset,sampler,batch,runtime,seed)
    if runtime['workers']: loader.timeout=120
    return loader


def dependencies():
    return {p.stem:bench.rf.file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def require_resume_identity(output, arm, signature):
    """Never silently start fresh when a trained run is already in this slot."""
    pointer=Path(output)/arm/'LATEST.json'
    if not pointer.exists(): return
    previous=read(pointer)['identity_sha256']
    if previous==signature: return
    last=Path(output)/arm/'runs'/previous[:16]/'models'/arm/'last.pt'
    bench.require(not last.exists(),
        'A recovery checkpoint exists for a different run identity. Restore the original settings, '
        'helper files and environment to resume. For an intentional new experiment use a NEW OUTPUT_ROOT. '
        'Previous checkpoint: '+str(last))


def export_shared(project, destination):
    """Create portable metadata and released weights; no image duplication."""
    project, destination = Path(project).resolve(), Path(destination).resolve()
    pointer = project/'notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/LATEST.json'
    source = Path(read(pointer)['directory']); identity = read(source/'identity.json')
    destination.mkdir(parents=True, exist_ok=True)
    config = deepcopy(identity['native_config']); config['max_epochs'] = 25
    files = {}
    for split in ('train', 'val'):
        rows = bench.data.load_manifest(source/'inputs'/f'{split}.csv')
        rows['image_path'] = [Path(p).name for p in rows.image_path]
        rows['video_path'] = ''  # Decoded JPEGs suffice; no original videos required.
        path = destination/f'{split}.csv'
        if path.exists():
            bench.require(compat.pool_fingerprint(bench.data.load_manifest(path))==compat.pool_fingerprint(rows), 'Different shared manifest; use a fresh folder')
        else: bench.data.save_manifest(rows, path)
        files[path.name] = bench.rf.file_hash(path)
    ledger = read(project/identity['dataset_pin']['reference']/'data/image_index.json')
    if (destination/'ledger.json').exists(): bench.require(read(destination/'ledger.json')==ledger, 'Different shared image ledger')
    else: atomic_json(ledger, destination/'ledger.json')
    files['ledger.json'] = bench.rf.file_hash(destination/'ledger.json')
    suite = project/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1'
    weight = bench.weight_paths(project, suite)['fasterrcnn_mobile']
    bench.require(bench.rf.file_hash(weight) == identity['pretrained_sha256'], 'Released weights changed')
    target = destination/'pretrained.pth'
    if target.exists(): bench.require(bench.rf.file_hash(target) == identity['pretrained_sha256'], 'Different shared weights')
    else: shutil.copy2(weight, target)
    files[target.name] = bench.rf.file_hash(target)
    recipe = dict(schema=1, config=config, files=files, initial_state=EXPECTED_INITIAL,
        train_frames=20326, validation_frames=22044,
        note='Portable original TRAIN/VAL pool; native annotation conventions retained, no external/test data.')
    bench.rf.guard_config(destination/'recipe.json', recipe)
    history_path=project/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/history.csv'
    if history_path.exists():
        history=pd.read_csv(history_path); best=history.sort_values(['source_macro_AP50_95','epoch'],ascending=[False,True]).iloc[0]
        reference=dict(epoch=int(best.epoch),history_sha256=bench.rf.file_hash(history_path),
            AP50_95={s:float(best[s+'_AP50_95']*100) for s in ('source_macro','chimpact','panaf500_chimp')},
            note='Historical control, different execution environment; not a matched current-code repeat.')
        if (destination/'historical_reference.json').exists(): bench.require(read(destination/'historical_reference.json')==reference,'Historical reference changed')
        else: atomic_json(reference,destination/'historical_reference.json')
    return recipe


def asset_bank(folder, train):
    """Only explicitly reviewed, TRAIN-derived, bounded foreground PNGs qualify."""
    folder = Path(folder); path = folder/'review.json'
    bench.require(path.exists(), 'Create and review chimp cutouts in section 4 first')
    records = read(path); lookup = train.set_index('sample_id'); approved = []
    for r in records:
        if not r.get('approved', False): continue
        bench.require(r['sample_id'] in lookup.index, 'Cutout must derive from TRAIN only')
        p = folder/r['file']; bench.require(p.resolve().is_relative_to(folder.resolve()), 'Asset path escapes bank')
        bench.require(bench.rf.file_hash(p) == r['sha256'], 'Reviewed cutout changed')
        with Image.open(p) as im:
            bench.require(im.mode == 'RGBA' and min(im.size) >= 16, 'Need an RGBA foreground mask')
            a = np.asarray(im)[:,:,3]; fraction = (a>127).mean()
            bench.require(.05 < fraction < .95, 'Foreground mask is empty or a rectangle')
        approved.append(r)
    bench.require(len(approved) >= 8, 'Approve at least eight good cutouts, preferably from several recordings')
    return approved


def make_cutout_candidates(shared, image_root, folder, count=24):
    """GrabCut supplies proposals ONLY; a person must reject poor masks."""
    import cv2
    rows = bench.data.load_manifest(Path(shared)/'train.csv')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    bench.require(not (folder/'review.json').exists(), 'Existing candidate bank preserved; use a new folder to regenerate')
    candidates = rows.loc[rows.num_chimps.eq(1)].copy()
    candidates = candidates.sample(frac=1, random_state=42).groupby('component_uid', sort=False).head(2)
    records = []
    ledger = read(Path(shared)/'ledger.json')
    for row in candidates.itertuples():
        box = np.asarray(row.gt_boxes[0]); w, h = box[2:]-box[:2]
        if min(w,h)<80 or min(box[:2])<10 or box[2]>row.width-10 or box[3]>row.height-10: continue
        path = Path(image_root)/Path(row.image_path).name
        bench.require(bench.rf.file_hash(path)==ledger[row.sample_id], 'TRAIN image changed')
        with Image.open(path) as im: rgb = np.asarray(im.convert('RGB')).copy()
        x1,y1,x2,y2 = np.rint(box).astype(int)
        # Include surrounding background, so initialization is not an all-FG crop.
        pad = max(8,int(.1*max(w,h))); left,top=max(0,x1-pad),max(0,y1-pad)
        right,bottom=min(rgb.shape[1],x2+pad),min(rgb.shape[0],y2+pad)
        crop = rgb[top:bottom,left:right].copy(); mask=np.zeros(crop.shape[:2],np.uint8)
        rect=(max(1,x1-left),max(1,y1-top),min(int(w),crop.shape[1]-2),min(int(h),crop.shape[0]-2))
        if rect[0]+rect[2]>=crop.shape[1] or rect[1]+rect[3]>=crop.shape[0]: continue
        cv2.grabCut(crop,mask,rect,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_RECT)
        alpha=np.uint8(np.isin(mask,[1,3]))*255
        if (alpha>0).mean()<.05: continue
        out=Image.fromarray(np.dstack([crop,alpha]),'RGBA')
        name=f'cutout_{len(records):03d}.png'; out.save(folder/name)
        records.append(dict(file=name,sample_id=row.sample_id,source_id=row.source_id,
            component_uid=row.component_uid,sha256=bench.rf.file_hash(folder/name),approved=False))
        if len(records)>=count: break
    atomic_json(records,folder/'review.json'); return records


def approve_cutouts(folder, filenames):
    folder=Path(folder); records=read(folder/'review.json')
    bench.require(set(filenames)<= {r['file'] for r in records}, 'Unknown cutout filename')
    for r in records:
        r['approved']=r['file'] in filenames
        r['sha256']=bench.rf.file_hash(folder/r['file'])
    atomic_json(records,folder/'review.json')


def prepare(shared, image_root, output, *, arm='obstruction', assets=None, settings=None, runtime=None, device='cuda'):
    shared, image_root, output = map(lambda p:Path(p).resolve(), (shared,image_root,output))
    bench.require(arm in ARMS, 'Unknown experiment selector')
    bench.require(device=='cuda' and torch.cuda.is_available(), 'Use a CUDA kernel for full training')
    recipe=read(shared/'recipe.json')
    for name,digest in recipe['files'].items():
        bench.require(bench.rf.file_hash(shared/name)==digest,'Shared input changed: '+name)
    config=deepcopy(recipe['config']); execution={**RUNTIME,**(runtime or {})}; settings={**DEFAULTS,**(settings or {})}
    bench.require(set(settings)==set(DEFAULTS) and set(execution)==set(RUNTIME), 'Unknown setting')
    bench.require(config['draws_per_epoch']==15264 and config['max_epochs']==25 and config['precision']=='fp32', 'Original full budget required')
    bench.require(0<=settings['probability']<=1 and 0<=settings['overlap_probability']<=1
        and 0<settings['max_covered_box_fraction']<=.3, 'Invalid augmentation bounds')
    bench.require(settings['seed']==config['seed']==42, 'Preserve the original seed')
    bench.require(0<=settings['donor_hflip_probability']<=1 and 0<=settings['overlap_photo_probability']<=1
        and 0<settings['donor_scale_min']<=settings['donor_scale_max']<=.60
        and 0<settings['donor_max_upscale']<=2., 'Invalid overlap diversity settings')
    for name in ('brightness','contrast','gamma'):
        bench.require(0<settings['overlap_'+name+'_min']<=settings['overlap_'+name+'_max']<=2.,
            'Invalid overlap photometric range: '+name)
    bench.require(execution['workers']>=0 and execution['validation_batch']==4 and execution['checkpoint_updates']>0
        and execution['prediction_shard_frames']%4==0, 'Invalid runtime settings')
    splits={s:bench.data.load_manifest(shared/f'{s}.csv') for s in ('train','val')}
    for s,rows in splits.items():
        bench.require(set(rows.split)=={s} and set(rows.source_id)=={'chimpact','panaf500_chimp'}, 'Wrong source/split')
        rows['image_path']=[str(image_root/Path(p).name) for p in rows.image_path]
        missing=[p for p in rows.image_path if not Path(p).is_file()]
        bench.require(not missing, f'{len(missing)} JPEGs missing, e.g. {missing[:1]}')
    bench.require(set(splits['train'].sample_id).isdisjoint(splits['val'].sample_id), 'Frame leakage')
    bench.require(set(splits['train'].component_uid).isdisjoint(splits['val'].component_uid), 'Recording leakage')
    bank=asset_bank(assets,splits['train']) if arm=='chimp_overlap' else []
    identity=dict(schema=1, arm=arm, config=config,runtime=execution, settings=settings,device=device,
        environment=environment(output), code=dependencies(),shared=bench.rf.file_hash(shared/'recipe.json'),
        train_sha256=compat.pool_fingerprint(splits['train']),val_sha256=compat.pool_fingerprint(splits['val']),
        assets=bank, policy='fixed25_fullval_every_epoch_strict_best_equal_source_AP50_95',
        initial_state=EXPECTED_INITIAL)
    require_resume_identity(output,arm,bench.rf.digest(identity))
    run=output/arm/'runs'/bench.rf.digest(identity)[:16]
    bench.rf.guard_config(run/'identity.json',identity)
    context=dict(shared=shared,pretrained=shared/'pretrained.pth',assets_dir=Path(assets).resolve() if assets else None,
        run_dir=run,identity=identity,config=config,runtime=execution,settings=settings,device=device,
        ledger=read(shared/'ledger.json'),**splits)
    initial=run/'initialisation/epoch_0000.pt'
    if not initial.exists():
        original=rng_state()
        try:
            bench.seed_all(42); adapter=bench.Adapter('fasterrcnn_mobile',config,context['pretrained'],device='cpu')
            model=cpu_state(adapter.model.state_dict())
            bench.require(lean.state_hash(model)==EXPECTED_INITIAL,'Initial weights/head do not match original control')
            atomic_save(dict(run=_signature(context),model=model),initial)
        finally: restore_rng(original)
    atomic_json(dict(directory=str(run),identity_sha256=_signature(context)),output/arm/'LATEST.json')
    return context


def check_context(context):
    i=context['identity']
    bench.require(read(context['run_dir']/'identity.json')==i and dependencies()==i['code'],'Settings/code changed; prepare again')
    for name in ('config','runtime','settings','device'): bench.require(context[name]==i[name], 'Changed '+name)
    for s in ('train','val'): bench.require(compat.pool_fingerprint(context[s])==i[s+'_sha256'], 'Changed manifest')
    if i['arm']=='chimp_overlap':
        bench.require(asset_bank(context['assets_dir'],context['train'])==i['assets'], 'Cutout review/bank changed')


def model_dir(context, arm):
    bench.require(arm==context['identity']['arm'], 'Select a matching prepared experiment')
    return context['run_dir']/'models'/arm


def epoch_draws(context, arm, epoch):
    indices=bench.draw_indices(context['train'],context['config']['draws_per_epoch'],42,epoch-1)
    payload=dict(run=_signature(context),epoch=epoch,indices=indices)
    path=context['run_dir']/'sampling'/f'epoch_{epoch:04d}.json'
    if path.exists(): bench.require(read(path)==payload,'Saved draws changed')
    else: atomic_json(payload,path)
    return indices


def build_adapter(context, state=None):
    with torch.random.fork_rng(devices=[0]):
        adapter=bench.Adapter('fasterrcnn_mobile',context['config'],pretrained=False,device=context['device'])
    if state is None:
        saved=torch.load(context['run_dir']/'initialisation/epoch_0000.pt',map_location='cpu',weights_only=True)
        bench.require(saved['run']==_signature(context) and lean.state_hash(saved['model'])==EXPECTED_INITIAL,'Initial state changed')
        state=saved['model']
    adapter.model.load_state_dict(state,strict=True); return adapter


def _augment_geometry(image, boxes, *, arm, settings, rng, donors=(), sample_id=''):
    """CPU uint8 transform; original bbox extrema must remain untouched by opaque masks.

    Existing visibility is unknown; box coverage is not visible-body coverage.
    Overlap pastes an entire smaller foreground within a host's interior. This
    conservative rule preserves original native visible/full-body box extents.
    """
    arr=np.array(image,copy=True); boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
    info=dict(applied=False,kind='unchanged',coverage=0.,added=0)
    probability=settings['overlap_probability'] if arm=='chimp_overlap' else settings['probability']
    if arm=='control' or rng.random()>=probability: return arr,boxes,info
    if arm=='lighting':
        # Smooth low-resolution noise: no expensive full-resolution exponentials.
        small=np.array([[rng.random() for _ in range(7)] for _ in range(7)],dtype=np.float32)
        field=np.asarray(Image.fromarray(small,mode='F').resize((512,512),Image.Resampling.BICUBIC))
        field=np.clip(field,0,1); strength=rng.uniform(.15,.40)
        gain=rng.uniform(.92,1.08)*(1-strength*field)
        gamma=rng.uniform(.90,1.10)
        arr=np.uint8(np.clip(((arr.astype(np.float32)/255)**gamma)*gain[:,:,None]*255,0,255))
        return arr,boxes,dict(applied=True,kind='lighting',coverage=0.,added=0)
    if not len(boxes): return arr,boxes,info
    wh=boxes[:,2:]-boxes[:,:2]
    candidates=[j for j in range(len(boxes)) if min(wh[j])>=settings['min_box_side'] and np.prod(wh[j])>=5000]
    if not candidates: return arr,boxes,info
    j=rng.choice(candidates); x1,y1,x2,y2=boxes[j]; bw,bh=x2-x1,y2-y1
    interior=(int(x1+.13*bw),int(y1+.13*bh),int(x2-.13*bw),int(y2-.13*bh))
    mask=np.zeros((512,512),bool); layer=np.zeros_like(arr)
    if arm=='obstruction':
        alpha=Image.new('L',(512,512)); draw=ImageDraw.Draw(alpha)
        cx=rng.uniform(x1+.35*bw,x2-.35*bw); cy=rng.uniform(y1+.35*bh,y2-.35*bh)
        kind=rng.choice(['branch','foliage'])
        if kind=='branch':
            thickness=rng.uniform(.08,.18)*bh
            draw.polygon([(interior[0],cy-thickness/2),(interior[2],cy-.1*bh),
                (interior[2],cy-.1*bh+thickness*.7),(interior[0],cy+thickness/2)],fill=255)
            colour=np.array([103,80,52])
        else:
            for k in range(rng.randint(5,10)):
                px=rng.uniform(interior[0],interior[2]); py=rng.uniform(interior[1],interior[3])
                radius=rng.uniform(.05,.1)*min(bw,bh)
                draw.ellipse((px-radius,py-radius*.55,px+radius,py+radius*.55),fill=255)
            colour=np.array([66,91,43])
        mask=np.asarray(alpha)>0
        allowed=np.zeros_like(mask); allowed[interior[1]:interior[3],interior[0]:interior[2]]=True; mask &= allowed
        # Protect extrema of ALL original targets. Avoid any near-total small-target occlusion.
        for a,b,c,d in boxes:
            a,b,c,d=np.clip(np.rint([a,b,c,d]),0,512).astype(int)
            mask[max(0,b-3):min(512,b+3),a:c]=False; mask[max(0,d-3):min(512,d+3),a:c]=False
            mask[b:d,max(0,a-3):min(512,a+3)]=False; mask[b:d,max(0,c-3):min(512,c+3)]=False
        pixels=int(mask.sum())
        if not pixels: return arr,boxes,info
        # Local seeded texture, generated only for changed pixels.
        nrng=np.random.default_rng(rng.randrange(2**32))
        arr[mask]=np.uint8(np.clip(colour+nrng.normal(0,8,(pixels,1)),0,255))
    else:
        options=[d for d in donors if d[0]['sample_id']!=sample_id]
        if not options: return arr,boxes,info
        record, donor=rng.choice(options)
        # Complete donor silhouette stays inside the host's extent: no guessed hidden-body boxes.
        donor=donor.copy()
        donor_hflip=rng.random()<settings['donor_hflip_probability']
        if donor_hflip: donor=donor.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        donor_scale=rng.uniform(settings['donor_scale_min'],settings['donor_scale_max'])
        fit=min(donor_scale*bw/donor.width,donor_scale*bh/donor.height,settings['donor_max_upscale'])
        size=(max(1,round(donor.width*fit)),max(1,round(donor.height*fit)))
        if min(size)<12: return arr,boxes,info
        # RGBA resize/flip transform the colour image and its alpha together.
        donor=donor.resize(size,Image.Resampling.LANCZOS)
        dw,dh=donor.size
        if dw>interior[2]-interior[0] or dh>interior[3]-interior[1]: return arr,boxes,info
        left=rng.randint(interior[0],interior[2]-dw); top=rng.randint(interior[1],interior[3]-dh)
        rgba=np.asarray(donor); mask[top:top+dh,left:left+dw]=rgba[:,:,3]>127
        layer[top:top+dh,left:left+dw]=rgba[:,:,:3]
        kind='chimp_overlap'
    # Coverage limits apply to every original target, not just selected host.
    for a,b,c,d in boxes:
        a,b,c,d=np.clip(np.rint([a,b,c,d]),0,512).astype(int)
        if mask[b:d,a:c].mean()>settings['max_covered_box_fraction']: return np.array(image,copy=True),boxes,info
        if arm=='chimp_overlap' and (mask[b:min(b+3,d),a:c].any() or mask[max(b,d-3):d,a:c].any()
            or mask[b:d,a:min(a+3,c)].any() or mask[b:d,max(a,c-3):c].any()): return np.array(image,copy=True),boxes,info
    if arm=='chimp_overlap':
        yy,xx=np.where(mask)
        if not len(xx): return arr,boxes,info
        arr[mask]=layer[mask]
        boxes=np.vstack([boxes,[xx.min(),yy.min(),xx.max()+1,yy.max()+1]])
    info=dict(applied=True,kind=kind,coverage=float(mask.sum()/(bw*bh)),added=int(arm=='chimp_overlap'))
    if arm=='chimp_overlap':
        info.update(donor_file=record.get('file',''),donor_hflip=donor_hflip,
            donor_scale_fraction=donor_scale,donor_width=dw,donor_height=dh,paste_left=left,paste_top=top)
    return arr,boxes,info


def augment(image, boxes, *, arm, settings, rng, donors=(), sample_id=''):
    """Overlap + independent donor geometry + occasional shared scene appearance.

    Photometric RNG is separate from placement/rejection decisions. Consequently
    ordinary frames, empty frames and rejected pastes can still receive the mild
    whole-image transform. Other experiment modes keep their existing behaviour.
    """
    if arm!='chimp_overlap':
        return _augment_geometry(image,boxes,arm=arm,settings=settings,rng=rng,donors=donors,sample_id=sample_id)
    photo_rng=random.Random(rng.getrandbits(64))
    use_photo=photo_rng.random()<settings['overlap_photo_probability']
    arr,gt,info=_augment_geometry(image,boxes,arm=arm,settings=settings,rng=rng,donors=donors,sample_id=sample_id)
    info={**info,'photometric_applied':use_photo}
    if use_photo:
        brightness=photo_rng.uniform(settings['overlap_brightness_min'],settings['overlap_brightness_max'])
        contrast=photo_rng.uniform(settings['overlap_contrast_min'],settings['overlap_contrast_max'])
        gamma=photo_rng.uniform(settings['overlap_gamma_min'],settings['overlap_gamma_max'])
        # One cheap 256-entry LUT is shared by all RGB channels and all scene
        # pixels, including the donor; never changes alpha, boxes or validation.
        values=np.arange(256,dtype=np.float32)/255
        values=np.clip((values-.5)*contrast+.5,0,1)
        lut=np.uint8(np.clip((values**gamma)*brightness*255,0,255).round())
        arr=lut[arr]
        info.update(applied=True,kind='chimp_overlap+photometric' if info['added'] else 'photometric',
            brightness=brightness,contrast=contrast,gamma=gamma)
    return arr,gt,info


class AugmentedFrames(lean.VerifiedFrames):
    def __init__(self, context, rows=None):
        super().__init__(context['train'] if rows is None else rows,512,context['ledger'],42,.5)
        self.arm=context['identity']['arm']; self.settings=context['settings']; self.donors=[]
        for r in context['identity']['assets']:
            with Image.open(context['assets_dir']/r['file']) as im:
                im=im.convert('RGBA'); box=im.getchannel('A').point(lambda p:255 if p>127 else 0).getbbox()
                self.donors.append((r,im.crop(box)))

    def __getitem__(self, index):
        item,draw,epoch=index if isinstance(index,tuple) else (index,index,0)
        image,boxes,row=super().__getitem__((item,draw,epoch))
        rng=random.Random(42+982451653*(epoch+1)+draw*1000003)
        state=rng.getstate()
        if self.arm=='chimp_overlap':
            photo_rng=random.Random(rng.getrandbits(64))
            use_photo=photo_rng.random()<self.settings['overlap_photo_probability']
            use_paste=rng.random()<self.settings['overlap_probability']
            skip=not (use_photo or use_paste)
        else:
            skip=self.arm=='control' or rng.random()>=self.settings['probability']
        if skip:
            return image,boxes,{**row,'augmentation':dict(applied=False,kind='unchanged',coverage=0.,added=0)}
        rng.setstate(state)
        arr=np.uint8(np.rint(image.permute(1,2,0).numpy()*255))
        arr,gt,info=augment(arr,boxes.numpy(),arm=self.arm,settings=self.settings,rng=rng,
            donors=self.donors,sample_id=row['sample_id'])
        return torch.from_numpy(arr.copy()).permute(2,0,1).float()/255,torch.tensor(gt,dtype=torch.float32),{**row,'augmentation':info}


def preview(context, count=12, force=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows=context['train'].loc[context['train'].num_chimps.gt(0)].sample(frac=1,random_state=41)
    rows=rows.groupby('component_uid',sort=False).head(2).head(count).reset_index(drop=True)
    local={**context,'settings':{**context['settings'],'probability':1.,'overlap_probability':1.}} if force else context
    ds=AugmentedFrames(local,rows); base=lean.VerifiedFrames(rows,512,context['ledger'],42,.5)
    fig,axes=plt.subplots(len(rows),2,figsize=(9,4*len(rows)),squeeze=False); meta=[]
    for i in range(len(rows)):
        original=base[(i,i,0)]; transformed=ds[(i,i,0)]
        meta.append(dict(sample_id=rows.iloc[i].sample_id,**transformed[2]['augmentation']))
        for col,(im,boxes,row) in enumerate((original,transformed)):
            ax=axes[i,col]; ax.imshow(im.permute(1,2,0)); ax.axis('off')
            for k,b in enumerate(boxes.numpy()): ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,edgecolor='cyan' if k<len(original[1]) else 'yellow'))
            if col==0: title='Original + shared flip'
            else:
                info=row['augmentation']; title=f"{info['kind']} | box coverage {info['coverage']:.0%}"
                if info['added']:
                    title+=f"\n{info.get('donor_file','')} | flip {info.get('donor_hflip')} | scale {info.get('donor_scale_fraction',0):.2f}"
            ax.set_title(title+'\n'+rows.iloc[i].source_id,fontsize=8)
    fig.tight_layout(); fig.savefig(context['run_dir']/'augmentation_preview.png',dpi=100)
    _csv(pd.DataFrame(meta),context['run_dir']/'preview_metadata.csv')
    return fig,pd.DataFrame(meta)


def preflight(context, reviewed=False):
    check_context(context); bench.require(reviewed, 'Inspect section 6 previews and set PREVIEWS_REVIEWED=True')
    original=rng_state(); adapter=loader=None
    try:
        rows=pd.concat([context['train'].loc[context['train'].num_chimps.gt(0)].head(3),
            context['train'].loc[context['train'].num_chimps.eq(0)].head(1)]).reset_index(drop=True)
        ds=AugmentedFrames(context,rows); sampler=lean.DrawSampler(); sampler.set(list(range(len(rows))),epoch=2)
        loader=make_loader(ds,sampler,2,context['runtime'],42); position=0; batch=None
        for images,boxes,records in loader:
            for j in range(len(records)):
                expected=ds[(position,position,2)]; position+=1
                bench.require(torch.equal(images[j],expected[0]) and torch.equal(boxes[j],expected[1]),'Worker/draw transform parity differs')
            batch=(images,boxes)
        lean._close_loader(loader); loader=None
        # Force augmentation for positive samples, including the overlap path.
        forced={**context,'settings':{**context['settings'],'probability':1.,'overlap_probability':1.}}
        fds=AugmentedFrames(forced,rows); checks=[fds[(i,i,0)] for i in range(len(rows))]
        for im,b,r in checks:
            bench.require(im.shape==(3,512,512) and torch.isfinite(im).all() and (im>=0).all() and (im<=1).all(), 'Invalid RGB')
            bench.require(b.ndim==2 and b.shape[1]==4 and torch.isfinite(b).all()
                and (b[:,2:]>b[:,:2]).all() and (b>=0).all() and (b<=512).all(),'Invalid boxes')
        adapter=build_adapter(context); adapter.model.train()
        images,boxes,_=bench.collate([checks[0],checks[-1]])
        with lean.native_loss_guard():
            loss=lean._loss(adapter,images,boxes); loss.backward()
        bench.require(torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in adapter.model.parameters() if p.grad is not None),'Nonfinite gradients')
        # Real empty TRAIN image must stay empty for obstruction/copy-paste.
        bench.require(len(checks[-1][1])==0, 'Unexpected empty-frame labels')
        result=dict(run=_signature(context),passed=True,worker_parity=True,finite_loss=float(loss.detach()),optimizer_updates=0,previews_reviewed=True)
        atomic_json(result,context['run_dir']/'preflight.json'); return result
    finally:
        if loader is not None: lean._close_loader(loader)
        del adapter,loader; restore_rng(original); gc.collect(); torch.cuda.empty_cache()


# Recovery/validation engine adapted from mobilenet_budget_experiment.py.

def epoch_payload(context, arm, epoch):
    saved = torch.load(model_dir(context, arm)/"epochs"/f"epoch_{epoch:04d}.pt", map_location="cpu", weights_only=False)
    bench.require(saved["run"] == _signature(context) and saved["arm"] == arm and saved["epoch"] == epoch
        and lean.state_hash(saved["model"]) == saved["weights_sha256"], "Foreign/corrupt epoch checkpoint")
    return saved



def predict(context, arm, epoch, *, adapter=None, state=None, max_new_shards=None, should_stop=None):
    """Full validation, atomically committed in shards; no repeated training."""
    rows = context["val"].reset_index(drop=True)
    directory = context["run_dir"]/"predictions"/arm/f"epoch_{epoch:04d}"/"val"
    if state is None: state = epoch_payload(context, arm, epoch)["weights_sha256"]
    identity = dict(run=_signature(context), arm=arm, epoch=epoch, scope="val", samples=compat.pool_fingerprint(rows), weights=state)
    bench.rf.guard_config(directory/"identity.json", identity)
    records, fresh, loader, owned = [], 0, None, adapter is None
    sampler = lean.DrawSampler()
    size = context["runtime"]["prediction_shard_frames"]
    try:
        for start in range(0, len(rows), size):
            part = rows.iloc[start:start+size].reset_index(drop=True)
            path = directory/"shards"/f"{start:08d}.json"
            if path.exists():
                payload = read(path)
                bench.require(payload["identity"] == bench.rf.digest(identity), "Foreign prediction shard")
                predictions = payload["records"]
            elif ((max_new_shards is None or fresh < max_new_shards) and not (should_stop and should_stop())):
                if adapter is None:
                    saved = epoch_payload(context, arm, epoch)
                    bench.require(saved["weights_sha256"] == state, "Validation weights changed")
                    adapter = build_adapter(context, saved["model"])
                if loader is None:
                    loader = make_loader(lean.VerifiedFrames(rows, context["config"]["resolution"], context["ledger"]),
                        sampler, context["runtime"]["validation_batch"], context["runtime"], 12345)
                sampler.set(list(range(start, min(start+size, len(rows)))))
                predictions = []
                for images, _, batch in loader:
                    output = adapter.predict(images)
                    for row, (boxes, scores) in zip(batch, output, strict=True):
                        scale = np.asarray([row["width"], row["height"]]*2)/context["config"]["resolution"]
                        predictions.append({k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame",
                            "component_uid", "width", "height", "gt_boxes")} |
                            dict(pred_boxes=(np.asarray(boxes).reshape(-1, 4)*scale).tolist(), scores=scores))
                lean._verify_records(predictions, part)
                atomic_json(dict(identity=bench.rf.digest(identity), records=predictions), path)
                fresh += 1
                print(f"{arm}: validation epoch {epoch}, shard {start//size+1}/{(len(rows)+size-1)//size}", flush=True)
            else: continue
            lean._verify_records(predictions, part); records.extend(predictions)
    finally:
        if loader is not None: lean._close_loader(loader)
        if owned:
            del adapter; gc.collect()
            if context["device"] == "cuda": torch.cuda.empty_cache()
    result = dict(complete=len(records) == len(rows), frames=len(records), required=len(rows), new_shards=fresh)
    atomic_json(result, directory/"status.json")
    metrics = pd.DataFrame()
    if result["complete"]:
        path = directory/"metrics.json"
        if path.exists():
            cached = read(path)
            bench.require(cached["identity"] == bench.rf.digest(identity), "Foreign metric cache")
            metrics = pd.DataFrame(cached["records"])
        else:
            metrics = lean.score(records)
            atomic_json(dict(identity=bench.rf.digest(identity), records=metrics.to_dict("records")), path)
        _csv(metrics, directory/"metrics.csv")
    return dict(status=result, records=records, metrics=metrics, directory=directory)



def _progress():
    return dict(completed_epochs=0, next_draw=0, pending_epoch=None, pending_hash=None, history=[],
        loss_sum=0., batches=0, train_seconds=0., validation_seconds=0., selection_seconds=0.,
        augmented_images=0, presented_images=0, added_chimps=0, photometric_images=0,
        source_exposure={s:dict(presented=0,augmented=0,added=0,photometric=0) for s in ('chimpact','panaf500_chimp')},
        finished=False, stop_reason="not_started", best_epoch=None, best_macro=-1.)



def _status(context, arm, progress):
    directory = model_dir(context, arm)
    history = pd.DataFrame(progress["history"])
    if history.empty: history = pd.DataFrame(columns=["epoch", "train_loss"])
    _csv(history, directory/"history.csv")
    fields = ("completed_epochs", "next_draw", "pending_epoch", "finished", "stop_reason", "best_epoch", "best_macro")
    result = dict(arm=arm, **{k: progress[k] for k in fields}, epochs_required=context["config"]["max_epochs"])
    atomic_json(result, directory/"status.json")
    return result



def _recovery(context, arm):
    path = model_dir(context, arm)/"last.pt"
    if not path.exists(): return None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bench.require(saved["run"] == _signature(context) and saved["arm"] == arm, "Foreign recovery checkpoint")
    bench.require(lean.state_hash(saved["model"]) == saved["weights_sha256"], "Recovery model checksum differs")
    cursor = saved["progress"]["next_draw"]
    bench.require(cursor % context["config"]["effective_batch"] == 0, "Recovery is not at an optimiser boundary")
    return saved



def train(context, arm, *, to_epoch=None, session_minutes=None, stop_after_updates=None, max_new_validation_shards=None):
    """Interrupt anywhere; replay only since the last durable optimiser boundary.

    KeyboardInterrupt NEVER commits partially accumulated gradients or modified
    BatchNorm buffers. STOP/session controls commit at the next safe boundary.
    Session journals include overhead and work replayed following an interrupt.
    """
    check_context(context)
    config, runtime = context["config"], context["runtime"]
    to_epoch = config["max_epochs"] if to_epoch is None else to_epoch
    bench.require(type(to_epoch) is int and 0 < to_epoch <= config["max_epochs"], "Invalid session epoch target")
    bench.require(session_minutes is None or session_minutes > 0, "Invalid session duration")
    bench.require(stop_after_updates is None or (type(stop_after_updates) is int and stop_after_updates > 0), "Invalid update limit")
    bench.require(max_new_validation_shards is None or (type(max_new_validation_shards) is int and max_new_validation_shards >= 0),
                  "Invalid validation shard limit")
    bench.require(config["effective_batch"] % 2 == 0 and config["draws_per_epoch"] % config["effective_batch"] == 0,
                  "Complete physical/effective batches required")
    preflight = context["run_dir"]/"preflight.json"
    bench.require(context["identity"].get("verification_only") or (preflight.exists() and read(preflight)["run"] == _signature(context)
        and read(preflight)["passed"]), "Run section 7 preflight first")
    directory = model_dir(context, arm); directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(context["run_dir"]/"active_training.lock"), timeout=0), FileLock(str(directory/"active.lock"), timeout=0):
        return _train_locked(context, arm, to_epoch, session_minutes, stop_after_updates, max_new_validation_shards)



def _train_locked(context, arm, to_epoch, session_minutes, stop_after_updates, max_new_validation_shards):
    config, runtime = context["config"], context["runtime"]
    directory = model_dir(context, arm)
    saved = _recovery(context, arm)
    progress = saved["progress"] if saved else _progress()
    if progress["finished"] or progress["completed_epochs"] >= to_epoch or (directory/"STOP").exists():
        return _status(context, arm, progress)
    started, updates, outcome = time.perf_counter(), 0, "running"
    session_path = directory/"sessions"/(uuid.uuid4().hex+".json")
    session = dict(run=_signature(context), arm=arm, started_utc=datetime.now(timezone.utc).isoformat(),
        finished=False, seconds=None, cursor_before=progress["next_draw"], epoch_before=progress["completed_epochs"])
    atomic_json(session, session_path)
    adapter = optimizer = scheduler = loader = None

    def should_stop():
        return (directory/"STOP").exists() or (session_minutes is not None and (time.perf_counter()-started)/60 >= session_minutes)

    def commit():
        model = cpu_state(adapter.model.state_dict())
        atomic_save(dict(run=_signature(context), arm=arm, model=model, weights_sha256=lean.state_hash(model),
            optimizer=cpu_state(optimizer.state_dict()), scheduler=scheduler.state_dict(), rng=rng_state(),
            progress=deepcopy(progress)), directory/"last.pt")
        _status(context, arm, progress)

    try:
        adapter = build_adapter(context, saved["model"] if saved else None)
        optimizer = adapter.optimizer()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["lr_drop_epoch"], gamma=config["lr_gamma"])
        if saved:
            optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
            restore_rng(saved["rng"])
            optimizer._opt_called = progress["next_draw"] > 0 or progress["completed_epochs"] > 0
        else:
            bench.seed_all(config["seed"])
            commit()  # An interrupt before the first periodic save can resume epoch 0.
        sampler = lean.DrawSampler()
        loader = make_loader(AugmentedFrames(context), sampler, 2, runtime, config["seed"]+9371)
        with lean.native_loss_guard():
            while progress["completed_epochs"] < to_epoch and not progress["finished"]:
                epoch = progress["completed_epochs"]+1
                if progress["pending_epoch"] is None:
                    tick = time.perf_counter()
                    indices = epoch_draws(context, arm, epoch)
                    progress["selection_seconds"] += time.perf_counter()-tick
                    if progress["next_draw"] == 0:
                        bench.seed_all(config["seed"]+epoch-1)
                        torch.empty((), dtype=torch.int64).random_()  # Same original-loader base-seed consumption.
                    sampler.set(indices, epoch-1, progress["next_draw"])
                    adapter.model.train(); optimizer.zero_grad(set_to_none=True)
                    accumulation = config["effective_batch"]//2
                    running = torch.tensor(progress["loss_sum"], dtype=torch.float64, device=adapter.device)
                    update_loss = torch.zeros((), device=adapter.device)
                    tick = time.perf_counter()
                    for micro, (images, boxes, batch_rows) in enumerate(tqdm(loader, desc=f"{arm} epoch {epoch}"), 1):
                        progress['presented_images'] += len(batch_rows)
                        progress['augmented_images'] += sum(r['augmentation']['applied'] for r in batch_rows)
                        progress['added_chimps'] += sum(r['augmentation']['added'] for r in batch_rows)
                        progress['photometric_images'] += sum(r['augmentation'].get('photometric_applied',False) for r in batch_rows)
                        for r in batch_rows:
                            exposure=progress['source_exposure'][r['source_id']]
                            exposure['presented']+=1
                            exposure['augmented']+=int(r['augmentation']['applied'])
                            exposure['added']+=int(r['augmentation']['added'])
                            exposure['photometric']+=int(r['augmentation'].get('photometric_applied',False))
                        loss = lean._loss(adapter, images, boxes)
                        (loss/accumulation).backward()
                        running += loss.detach().double(); update_loss += loss.detach(); progress["batches"] += 1
                        if micro % accumulation: continue
                        bench.require(bool(torch.isfinite(update_loss)), "Nonfinite loss; resume last durable update")
                        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_grad"], error_if_nonfinite=True)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True); update_loss.zero_()
                        progress["next_draw"] += config["effective_batch"]; updates += 1
                        number = progress["next_draw"]//config["effective_batch"]
                        stop = should_stop() or (stop_after_updates is not None and updates >= stop_after_updates)
                        if stop or number % runtime["checkpoint_updates"] == 0 or progress["next_draw"] == len(indices):
                            bench.sync(context["device"])
                            progress["train_seconds"] += time.perf_counter()-tick
                            progress["loss_sum"] = float(running)
                            if progress["next_draw"] == len(indices):
                                progress["pending_epoch"], progress["pending_hash"] = epoch, lean.state_hash(adapter.model.state_dict())
                            commit(); tick = time.perf_counter()
                        if number % runtime["log_every_updates"] == 0:
                            print(f"  update {number}/{len(indices)//config['effective_batch']}; native loss {float(running)/progress['batches']:.4f}", flush=True)
                        if stop:
                            progress["stop_reason"] = outcome = "session_stop"; commit()
                            return _status(context, arm, progress)
                    bench.require(progress["pending_epoch"] == epoch, "Partial effective batch at epoch end")
                tick = time.perf_counter()
                result = predict(context, arm, epoch, adapter=adapter, state=progress["pending_hash"],
                    max_new_shards=max_new_validation_shards, should_stop=should_stop)
                bench.sync(context["device"])
                progress["validation_seconds"] += time.perf_counter()-tick
                if not result["status"]["complete"]:
                    progress["stop_reason"] = outcome = "validation_partial"; commit()
                    return _status(context, arm, progress)
                metrics = result["metrics"]
                macro = float(metrics.set_index("source").loc["source_macro", "AP50_95"])/100
                if macro > progress["best_macro"]: progress["best_macro"], progress["best_epoch"] = macro, epoch
                row = dict(photometric_images=progress['photometric_images'],augmented_images=progress['augmented_images'], presented_images=progress['presented_images'],
                    added_chimps=progress['added_chimps'], epoch=epoch, train_loss=progress["loss_sum"]/progress["batches"],
                    lr=optimizer.param_groups[0]["lr"], train_seconds=progress["train_seconds"],
                    selection_seconds=progress["selection_seconds"], val_seconds=progress["validation_seconds"],
                    draws=config["draws_per_epoch"], updates=config["draws_per_epoch"]//config["effective_batch"],
                    weights_sha256=progress["pending_hash"], draw_sequence_sha256=bench.rf.digest(epoch_draws(context, arm, epoch)))
                for record in metrics.to_dict("records"):
                    for key in ("AP50_95", "AP50", "AP75", "AR100"):
                        row[f"val_{record['source']}_{key}"] = record[key]
                for source,exposure in progress['source_exposure'].items():
                    for key,value in exposure.items(): row[f'{key}_{source}']=value
                payload = dict(run=_signature(context), arm=arm, epoch=epoch, model=cpu_state(adapter.model.state_dict()),
                               weights_sha256=progress["pending_hash"])
                path = directory/"epochs"/f"epoch_{epoch:04d}.pt"
                if path.exists():
                    bench.require(epoch_payload(context, arm, epoch)["weights_sha256"] == progress["pending_hash"], "Epoch archive differs")
                else: atomic_save(payload, path)
                if progress["best_epoch"] == epoch: atomic_save(payload, directory/"best.pt")
                progress["history"].append(row); scheduler.step()
                progress.update(completed_epochs=epoch, next_draw=0, pending_epoch=None, pending_hash=None,
                    loss_sum=0., batches=0, train_seconds=0., validation_seconds=0., selection_seconds=0.,
                    augmented_images=0, presented_images=0, added_chimps=0, photometric_images=0,
                    source_exposure={s:dict(presented=0,augmented=0,added=0,photometric=0) for s in ('chimpact','panaf500_chimp')},
                    finished=epoch == config["max_epochs"],
                    stop_reason="fixed_budget_complete" if epoch == config["max_epochs"] else "session_target_reached")
                commit()
                print(f"{arm}: committed epoch {epoch}; best full-val epoch {progress['best_epoch']}; AP50:95 {macro*100:.3f}", flush=True)
                if should_stop(): break
        outcome = progress["stop_reason"]
        return _status(context, arm, progress)
    except KeyboardInterrupt:
        # Current weights, BN buffers, gradients and RNG may be half-updated.
        durable = _recovery(context, arm)
        progress = durable["progress"] if durable else _progress()
        outcome = "keyboard_interrupt_rolled_back_to_durable_checkpoint"
        progress["stop_reason"] = outcome
        print("Interrupted safely. Resume this arm from its last durable optimiser boundary; completed validation shards are retained.", flush=True)
        return _status(context, arm, progress)
    except BaseException:
        outcome = "error_last_checkpoint_retained"
        raise
    finally:
        if loader is not None: lean._close_loader(loader)
        del adapter, optimizer, scheduler, loader
        gc.collect()
        if context["device"] == "cuda": torch.cuda.empty_cache()
        session.update(finished=True, seconds=time.perf_counter()-started, outcome=outcome,
                       cursor_after=progress["next_draw"], epoch_after=progress["completed_epochs"])
        atomic_json(session, session_path)



def selected_epoch(context, arm, *, require_finished=True):
    directory = model_dir(context, arm)
    bench.require((directory/"history.csv").exists(), "Train the requested arm first")
    current = read(directory/"status.json")
    bench.require(not require_finished or current["finished"], "Finish all fixed-budget epochs before final comparison")
    history = pd.read_csv(directory/"history.csv")
    bench.require(len(history) > 0, "No completed full validation yet")
    return int(history.sort_values(["val_source_macro_AP50_95", "epoch"], ascending=[False, True]).iloc[0].epoch)



def status(context):
    arm=context['identity']['arm']; p=model_dir(context,arm)/'status.json'
    return pd.DataFrame([read(p) if p.exists() else dict(arm=arm,completed_epochs=0,next_draw=0,finished=False)])


def train_session(context, **kwargs):
    """Log lightweight telemetry in the background; always stop the collector."""
    import threading, subprocess, sys
    done=threading.Event(); records=[]
    path=context['run_dir']/'telemetry'/(uuid.uuid4().hex+'.json')
    def collect():
        while not done.is_set():
            item=dict(utc=datetime.now(timezone.utc).isoformat())
            try:
                import psutil
                item.update(cpu_percent=psutil.cpu_percent(),available_RAM=psutil.virtual_memory().available)
            except ImportError: pass
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,clocks.current.graphics,temperature.gpu,memory.used',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                item['gpu_util_power_clock_temp_memory']=result.stdout.strip()
            except (OSError,subprocess.TimeoutExpired): pass
            records.append(item); atomic_json(records,path)
            done.wait(10)
    atomic_json(dict(tracer=repr(sys.gettrace()),profiler=repr(sys.getprofile())),path.with_suffix('.process.json'))
    thread=threading.Thread(target=collect,daemon=True); thread.start()
    try: return train(context,context['identity']['arm'],**kwargs)
    finally: done.set(); thread.join(timeout=5)


def cutout_gallery(folder):
    import matplotlib.pyplot as plt
    records=read(Path(folder)/'review.json')
    fig,axes=plt.subplots((len(records)+3)//4,4,figsize=(12,3*((len(records)+3)//4)),squeeze=False)
    for ax in axes.flat: ax.axis('off'); ax.set_facecolor('#aaaaaa')
    for ax,r in zip(axes.flat,records):
        with Image.open(Path(folder)/r['file']) as im: ax.imshow(im)
        ax.set_title(r['file']+' / '+r['source_id'],fontsize=8)
    fig.tight_layout(); return fig


def report(context):
    arm=context['identity']['arm']; epoch=selected_epoch(context,arm)
    result=predict(context,arm,epoch)
    history=pd.read_csv(model_dir(context,arm)/'history.csv')
    rows=[]
    for condition in ('single','separated_multi','box_overlap_proxy'):
        selected=[]
        for r in result['records']:
            b=torch.tensor(r['gt_boxes'],dtype=torch.float32).reshape(-1,4)
            if len(b)==1: group='single'
            elif len(b)>1:
                from torchvision.ops import box_iou
                iou=box_iou(b,b); iou.fill_diagonal_(0)
                group='box_overlap_proxy' if float(iou.max())>.05 else 'separated_multi'
            else: group='empty'
            if group==condition: selected.append(r)
        if selected:
            table=lean.score(selected); table['condition']=condition; rows.append(table)
    directory=context['run_dir']/'results'; directory.mkdir(exist_ok=True)
    _csv(result['metrics'],directory/'full_validation.csv'); _csv(history,directory/'history.csv')
    reference=context['shared']/'historical_reference.json'
    if reference.exists():
        baseline=read(reference)
        comparison=result['metrics'][['source','AP50_95']].copy()
        comparison['historical_AP50_95']=comparison.source.map(baseline['AP50_95'])
        comparison['delta_points']=comparison.AP50_95-comparison.historical_AP50_95
        _csv(comparison,directory/'historical_AP50_95_comparison.csv')
    if rows: _csv(pd.concat(rows),directory/'condition_proxies.csv')
    recordings=[]
    for (source,component), group in context['val'].groupby(['source_id','component_uid']):
        ids=set(group.sample_id); records=[r for r in result['records'] if r['sample_id'] in ids]
        recordings.append(dict(source=source,component_uid=component,frames=len(records),
            **lean.ap_metrics(records)))
    _csv(pd.DataFrame(recordings),directory/'per_recording.csv')
    sessions=[read(p) for p in (model_dir(context,arm)/'sessions').glob('*.json')]
    _csv(pd.DataFrame(sessions),directory/'sessions.csv')
    atomic_json(dict(identity=context['identity'],selected_epoch=epoch,
        recorded_training_hours=float(history.train_seconds.sum()/3600),
        recorded_validation_hours=float(history.val_seconds.sum()/3600),
        recorded_session_hours=sum(s.get('seconds') or 0 for s in sessions)/3600,
        unfinished_sessions=sum(s.get('seconds') is None for s in sessions),
        session_timing_note='Session time includes save overhead and replay; excludes setup/preflight. Hard-killed unfinished sessions have unknown duration.',
        note='Historical comparisons are not matched current-code controls or seed uncertainty estimates.'),directory/'summary.json')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    history.plot(x='epoch',y='train_loss',ax=axes[0],legend=False,title='Augmented training loss')
    history.rename(columns={'val_source_macro_AP50_95':'Equal-source mean',
        'val_chimpact_AP50_95':'ChimpACT','val_panaf500_chimp_AP50_95':'PanAf'}).plot(
        x='epoch',y=['Equal-source mean','ChimpACT','PanAf'],ax=axes[1],title='Full-validation AP50:95 (%)')
    history.assign(Training=history.train_seconds/60,Validation=history.val_seconds/60).plot(
        x='epoch',y=['Training','Validation'],ax=axes[2],title='Recorded minutes per epoch')
    fig.tight_layout(); fig.savefig(directory/'learning_curves.png',dpi=130); plt.close(fig)
    return result['metrics'],pd.concat(rows) if rows else pd.DataFrame()


def make_share_package(project, shared, destination, assets=None):
    """Copy code/metadata/weights; large JPEG store is deliberately separate."""
    project,shared,destination=map(Path,(project,shared,destination))
    bench.require(not destination.exists(),'Use a new destination; existing packages are preserved')
    destination.mkdir(parents=True)
    shutil.copy2(project/'notebooks/mobilenet_augmentation.ipynb',destination/'mobilenet_augmentation.ipynb')
    shutil.copytree(project/'notebooks/video_pipeline',destination/'video_pipeline',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(shared,destination/'shared')
    if assets and Path(assets).exists(): shutil.copytree(assets,destination/'chimp_cutouts')
    (destination/'requirements.txt').write_text('torch==2.5.1+cu118\ntorchvision==0.20.1+cu118\nnumpy\npandas\nPillow\nmatplotlib\ntqdm\nfilelock\npycocotools\nav\nopencv-python\npsutil\n',encoding='utf-8')
    guide=project/'tools/mobilenet_augmentation_friend_instructions.txt'
    if guide.exists(): shutil.copy2(guide,destination/'START_HERE.txt')
    (destination/'README.txt').write_text('Open mobilenet_augmentation.ipynb. Set SHARED_INPUTS to shared, IMAGE_ROOT to the complete decoded JPEG store, and EXPERIMENT to your assigned arm. Use a compatible CUDA PyTorch kernel; install torch/torchvision following the official CUDA instructions, not a CPU-only pip default. No original videos, historical trained checkpoint or inventory are needed. Share/copy the decoded images separately, preserving filenames and bytes. Training is OFF by default. A reviewed chimp cutout bank is required only for chimp_overlap. Outputs stay local. Results/ contains metrics; keep the models/ folder for usable weights.\n',encoding='utf-8')
    return destination


def validation_gallery(context, count=8):
    """Unchanged real validation frames, sampled before inspecting outcomes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    arm=context['identity']['arm']; epoch=selected_epoch(context,arm)
    result=predict(context,arm,epoch); lookup={r['sample_id']:r for r in result['records']}
    rows=context['val'].sample(frac=1,random_state=707).groupby(['source_id','component_uid'],sort=False).head(1).head(count)
    fig,axes=plt.subplots((len(rows)+1)//2,2,figsize=(12,5*((len(rows)+1)//2)),squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax,row in zip(axes.flat,rows.itertuples()):
        bench.require(bench.rf.file_hash(row.image_path)==context['ledger'][row.sample_id],'Validation JPEG changed')
        with Image.open(row.image_path) as im: ax.imshow(im)
        r=lookup[row.sample_id]
        for b in r['gt_boxes']: ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,edgecolor='cyan'))
        for b,s in zip(r['pred_boxes'],r['scores']):
            if s>=.5:
                ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,edgecolor='magenta'))
                ax.text(b[0],b[1],f'{s:.2f}',color='magenta')
        ax.set_title(f'{row.source_id}: {row.sample_id}\nGT cyan; predictions magenta at score .5',fontsize=8)
    fig.tight_layout(); fig.savefig(context['run_dir']/'results/validation_examples.png',dpi=110)
    return fig
