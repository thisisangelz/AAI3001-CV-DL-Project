"""TRAIN-only mask annotation tools; keep original RGB and old bank files intact.

This tool is outside video_pipeline so it does not alter training fingerprints.
GrabCut masks are proposals, never automatic approval or invented hidden anatomy.
"""
from pathlib import Path
import sys
import random
import json
import re
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
from video_pipeline import mobilenet_augmentation as aug


def write_review(records,path):
    # OneDrive/antivirus can briefly hold the destination during replace.
    # Bounded retries never remove the previous complete review file.
    for attempt in range(6):
        try:
            aug.atomic_json(records,path); return
        except PermissionError:
            if attempt==5: raise
            time.sleep(.1*2**attempt)


def manifest(shared, image_root):
    rows=aug.bench.data.load_manifest(Path(shared)/'train.csv')
    assert set(rows.split)=={'train'}
    rows['image_path']=[str(Path(image_root)/Path(p).name) for p in rows.image_path]
    return rows,aug.read(Path(shared)/'ledger.json')


def crop_bounds(row, gt_index):
    b=np.asarray(row['gt_boxes'][gt_index]); x1,y1,x2,y2=np.rint(b).astype(int)
    pad=max(8,int(.1*max(b[2]-b[0],b[3]-b[1])))
    return list(map(int,[max(0,x1-pad),max(0,y1-pad),min(int(row['width']),x2+pad),min(int(row['height']),y2+pad)]))


def next_number(folder):
    numbers=[int(m.group(1)) for p in Path(folder).glob('cutout_*.png')
             if (m:=re.fullmatch(r'cutout_(\d+)\.png',p.name))]
    return max(numbers,default=-1)+1


def candidate_pool(rows, existing, min_side=72):
    """Filter size/isolation BEFORE per-recording limits, in square-512 units."""
    excluded={r['sample_id'] for r in existing}
    pool=[]
    for row in rows.to_dict('records'):
        if row['sample_id'] in excluded: continue
        boxes=np.asarray(row['gt_boxes'],float).reshape(-1,4)
        for j,b in enumerate(boxes):
            norm=b/np.array([row['width'],row['height']]*2)
            wh=(norm[2:]-norm[:2])*512
            if min(wh)<min_side or np.prod(wh)<.035*512**2: continue
            if min(norm[:2])<.015 or max(norm[2:])>.985: continue
            crop=np.asarray(crop_bounds(row,j))
            others=np.delete(boxes,j,axis=0)
            if len(others):
                intersection=np.minimum(crop[2:],others[:,2:])-np.maximum(crop[:2],others[:,:2])
                if (intersection.min(axis=1)>0).any(): continue
            pool.append(dict(row=row,gt_index=j,crop_xyxy=crop.tolist(),
                detail=float(min(wh)),area=float(np.prod(wh))))
    return sorted(pool,key=lambda p:(-p['detail'],-p['area'],p['row']['sample_id']))


def extend_candidates(shared,image_root,folder,count=24,max_per_recording=3):
    """Append new numbered proposals; never replace earlier cutouts or approvals."""
    import cv2
    rows,ledger=manifest(shared,image_root); folder=Path(folder)
    records=aug.read(folder/'review.json'); initial=len(records)
    pool=candidate_pool(rows,records)
    queues={}
    for p in pool:
        r=p['row']; queues.setdefault((r['source_id'],r['component_uid']),[]).append(p)
    keys=sorted(queues); rng=random.Random(1541); rng.shuffle(keys)
    # Alternate source queues while spreading recordings, rather than filling
    # the entire bank with the globally largest animals from one long video.
    sources=sorted({k[0] for k in keys}); ordered=[]
    grouped={s:[k for k in keys if k[0]==s] for s in sources}
    while any(grouped.values()):
        for source in sources:
            if grouped[source]: ordered.append(grouped[source].pop())
    accepted={k:sum(r.get('method')=='isolated_train_target_grabcut_v2'
        and (r.get('source_id'),r.get('component_uid'))==k for r in records) for k in keys}
    attempted={k:0 for k in keys}
    lookup=rows.set_index('sample_id')
    used={r['sample_id'] for r in records}
    times=[(lookup.loc[r['sample_id'],'video_id'],float(lookup.loc[r['sample_id'],'timestamp_seconds']))
           for r in records if r['sample_id'] in lookup.index]
    number=next_number(folder)
    diagnostics=[]
    while len(records)-initial<count and any(queues.values()):
        made_progress=False
        for key in ordered:
            if accepted[key]>=max_per_recording or attempted[key]>=15:
                queues[key]=[]; continue
            while queues[key]:
                if attempted[key]>=15: queues[key]=[]; break
                p=queues[key].pop(0); r=p['row']; attempted[key]+=1
                if r['sample_id'] in used: continue
                if any(v==r['video_id'] and abs(t-float(r['timestamp_seconds']))<2 for v,t in times): continue
                made_progress=True
                path=Path(r['image_path']); expected=ledger[r['sample_id']]
                aug.bench.require(aug.bench.rf.file_hash(path)==expected,'TRAIN JPEG changed')
                with Image.open(path) as im: rgb=np.asarray(im.convert('RGB').crop(p['crop_xyxy'])).copy()
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var())
                if gray.mean()>225 or (gray>248).mean()>.45 or gray.std()<12 or sharpness<18:
                    diagnostics.append(dict(sample_id=r['sample_id'],reason='exposure/contrast/detail proxy'));continue
                h,w=rgb.shape[:2]; scale=min(1.,640/max(h,w))
                working=cv2.resize(rgb,(max(16,round(w*scale)),max(16,round(h*scale))))
                box=np.asarray(r['gt_boxes'][p['gt_index']])-np.array(p['crop_xyxy'][:2]*2)
                a,b,c,d=np.rint(box*scale).astype(int)
                a=max(1,a); b=max(1,b);c=min(working.shape[1]-1,c);d=min(working.shape[0]-1,d)
                if c<=a or d<=b:continue
                labels=np.zeros(working.shape[:2],np.uint8)
                cv2.grabCut(working,labels,(a,b,c-a,d-b),np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_RECT)
                alpha=np.uint8(np.isin(labels,[1,3]))*255
                alpha=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_NEAREST)
                fraction=float((alpha>0).mean())
                if not .08<fraction<.90:
                    diagnostics.append(dict(sample_id=r['sample_id'],reason='mask-size proxy'));continue
                name=f'cutout_{number:03d}.png'; number+=1
                Image.fromarray(np.dstack([rgb,alpha]),'RGBA').save(folder/name)
                records.append(dict(file=name,sample_id=r['sample_id'],source_id=r['source_id'],
                    component_uid=r['component_uid'],gt_index=p['gt_index'],crop_xyxy=p['crop_xyxy'],
                    timestamp_seconds=float(r['timestamp_seconds']),video_id=r['video_id'],
                    sha256=aug.bench.rf.file_hash(folder/name),source_image_sha256=expected,
                    approved=False,method='isolated_train_target_grabcut_v2',detail_512=p['detail'],
                    sharpness_proxy=sharpness))
                accepted[key]+=1; used.add(r['sample_id']);times.append((r['video_id'],float(r['timestamp_seconds'])))
                write_review(records,folder/'review.json')
                print('Proposed',name,r['source_id'],'GT',p['gt_index'],flush=True)
                break
            if len(records)-initial>=count: break
        if not made_progress: break
    aug.atomic_json(dict(pool_targets=len(pool),new_candidates=len(records)-initial,
        recording_counts={str(k):v for k,v in accepted.items() if v},rejections=diagnostics),folder/'candidate_round2.json')
    return records[initial:]


def source_crop(record, rows, ledger):
    row=rows.set_index('sample_id').loc[record['sample_id']].to_dict()
    path=Path(row['image_path'])
    assert aug.bench.rf.file_hash(path)==ledger[record['sample_id']]
    bounds=list(map(int,record.get('crop_xyxy',crop_bounds(row,record.get('gt_index',0)))))
    with Image.open(path) as im: rgb=np.asarray(im.convert('RGB').crop(bounds)).copy()
    return rgb,bounds


def gallery(shared,image_root,folder,start=0,count=8):
    import matplotlib.pyplot as plt
    rows,ledger=manifest(shared,image_root); folder=Path(folder)
    records=aug.read(folder/'review.json')[start:start+count]
    if not records: print('No candidates in this page.'); return None
    fig,axes=plt.subplots(len(records),2,figsize=(9,3*len(records)),squeeze=False)
    for axrow,r in zip(axes,records):
        rgb,_=source_crop(r,rows,ledger)
        with Image.open(folder/r['file']) as im: rgba=np.asarray(im)
        checker=(np.indices(rgba.shape[:2]).sum(0)//12%2)*.25+.5
        axrow[0].imshow(rgb);axrow[1].imshow(np.repeat(checker[:,:,None],3,2));axrow[1].imshow(rgba)
        for ax,title in zip(axrow,['original crop','proposed foreground']):
            ax.axis('off'); ax.set_title(r['file']+' | '+title,fontsize=9)
    fig.tight_layout();return fig


def record_review(folder,approved=(),rejected=(),notes=None):
    """Merge decisions, keeping unrelated approvals and images intact."""
    folder=Path(folder); records=aug.read(folder/'review.json'); names={r['file'] for r in records}
    assert set(approved)|set(rejected)<=names
    for r in records:
        if r['file'] in approved:
            r.update(approved=True,reviewer='user',sha256=aug.bench.rf.file_hash(folder/r['file']))
        if r['file'] in rejected:r.update(approved=False,reviewer='user')
        if notes and r['file'] in notes:r['review_note']=notes[r['file']]
    write_review(records,folder/'review.json');return records


def save_refined(folder,parent,rgb,alpha,bounds):
    """New mask version with untouched original pixels; never replaces parent."""
    folder=Path(folder);records=aug.read(folder/'review.json')
    old=next(r for r in records if r['file']==parent)
    number=1; stem=Path(parent).stem
    while (folder/f'{stem}_refined_{number}.png').exists():number+=1
    name=f'{stem}_refined_{number}.png'
    Image.fromarray(np.dstack([rgb,np.uint8(alpha)]),'RGBA').save(folder/name)
    record={**old,'file':name,'sha256':aug.bench.rf.file_hash(folder/name),
        'approved':False,'parent_cutout':parent,'crop_xyxy':list(map(int,bounds)),'method':'human_guided_grabcut'}
    record.pop('reviewer',None);record.pop('review_note',None)
    records.append(record);write_review(records,folder/'review.json');return name


def edit_mask(shared,image_root,folder,filename):
    """Optional local OpenCV annotation window. Never launched on import.

    Left-drag=foreground; right-drag=background. R=refit, C=clear strokes,
    +/-=brush size, S=save a NEW unapproved mask, Esc=cancel.
    This annotates alpha only; it cannot restore occluded anatomy.
    """
    import cv2
    folder=Path(folder); rows,ledger=manifest(shared,image_root)
    record=next(r for r in aug.read(folder/'review.json') if r['file']==filename)
    rgb,bounds=source_crop(record,rows,ledger)
    with Image.open(folder/filename) as im: alpha=np.array(im.getchannel('A'))
    assert rgb.shape[:2]==alpha.shape
    initial=np.where(alpha>127,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype(np.uint8)
    initial[:2]=initial[-2:]=cv2.GC_BGD;initial[:,:2]=initial[:,-2:]=cv2.GC_BGD
    labels=initial.copy(); marks=np.zeros_like(labels); radius=3; h,w=alpha.shape
    scale=min(2.,min(600/w,750/h)); ww,hh=round(w*scale),round(h*scale)
    title='Mask annotation: left=chimp, right=background | R refit S save Esc cancel'
    def mouse(event,x,y,flags,param):
        if x>=ww:return
        if flags&cv2.EVENT_FLAG_LBUTTON: value=1
        elif flags&cv2.EVENT_FLAG_RBUTTON:value=0
        else:return
        x=int(x/scale);y=int(y/scale)
        cv2.circle(labels,(x,y),radius,value,-1);cv2.circle(marks,(x,y),radius,value+1,-1)
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(title,mouse)
    try:
        while True:
            source=rgb.copy(); source[marks==1]=[255,60,60];source[marks==2]=[60,255,60]
            check=(np.indices((h,w)).sum(0)//10%2)*55+145
            preview=np.repeat(check[:,:,None],3,2).astype(np.uint8); preview[alpha>127]=rgb[alpha>127]
            panel=np.concatenate([cv2.resize(source,(ww,hh)),cv2.resize(preview,(ww,hh))],axis=1)
            cv2.imshow(title,cv2.cvtColor(panel,cv2.COLOR_RGB2BGR));key=cv2.waitKey(30)&255
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:return None
            if key in (ord('+'),ord('=')):radius=min(30,radius+1)
            if key==ord('-'):radius=max(1,radius-1)
            if key==ord('c'): labels=initial.copy();marks.fill(0);alpha=np.uint8(np.isin(labels,[1,3]))*255
            if key==ord('r'):
                cv2.grabCut(rgb,labels,None,np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_MASK)
                alpha=np.uint8(np.isin(labels,[1,3]))*255
            if key==ord('s'):return save_refined(folder,filename,rgb,alpha,bounds)
    finally:
        try: cv2.destroyWindow(title)
        except cv2.error: pass
