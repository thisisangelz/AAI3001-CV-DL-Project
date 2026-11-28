"""Scientific annotation overlays from original pixels and saved predictions."""
import csv
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/detector_presentation/gt_prediction_pairs'
OUT.mkdir(exist_ok=True)
W=ROOT/'notebooks/work'
def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def match(boxes,gt):
    candidates=[]
    for p,a in enumerate(boxes):
        for g,b in enumerate(gt):
            intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
            iou=intersection/union if union else 0
            if iou>=.5:candidates.append((iou,p,g))
    ps,gs=set(),set()
    for iou,p,g in sorted(candidates,reverse=True):
        if p not in ps and g not in gs:ps.add(p);gs.add(g)
    return ps,gs
def overlay(rgb,boxes,labels,colours,path):
    h,w=rgb.shape[:2]
    fig=plt.figure(figsize=(w/160,h/160),dpi=160)
    ax=fig.add_axes([0,0,1,1]);ax.imshow(rgb,interpolation='nearest');ax.axis('off')
    for b,label,col in zip(boxes,labels,colours):
        ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=col,lw=1.8))
        at_top=b[1]<32
        ax.text(b[0]+2,b[1]+5 if at_top else b[1]-4,label,color=col,fontsize=12,va='top' if at_top else 'bottom',
                bbox=dict(facecolor='black',alpha=.85,edgecolor='none',pad=1.4))
    ax.set_xlim(0,w);ax.set_ylim(h,0)
    fig.savefig(path,dpi=160);plt.close(fig)

cases=[]
base=W/'chimp_detector_tracker_baseline_artifacts'
video='Azibo_ObsNatascha_2018_06_29_a_clip_17000_17712';frame=600
row=next(r for r in csv_rows(base/'frame_detection_manifest.csv') if r['video_id']==video and int(r['centre_frame'])==frame)
pred=[r for r in csv_rows(base/'detector_tracker_predictions.csv') if r['video_id']==video and int(r['frame'])==frame]
cases.append(dict(key='baseline',slide=5,video=video,frame=frame,gt=json.loads(row['gt_boxes']),
    boxes=[[float(r[k]) for k in ['x1','y1','x2','y2']] for r in pred],scores=[float(r['detector_confidence']) for r in pred],cutoff=.85,
    source=str(base/'detector_tracker_predictions.csv'),image_path=None,
    note='The saved tracker export retains every thresholded detector box before association filtering, as verified against track_detector_boxes in the notebook. Track IDs are not displayed.'))
rf=W/'chimp_rfdetr_tuning_artifacts/full_baseline_v1'
video='Azibo_ObsNatascha_2018_06_29_a_clip_16000_17000';frame=170
r=next(r for r in json.loads((rf/'predictions/full_baseline_val.json').read_text(encoding='utf-8'))['records'] if r['video_id']==video and r['frame']==frame)
row=next(x for x in csv_rows(rf/'frame_manifest.csv') if x['sample_id']==r['sample_id'])
keep=[(b,s) for b,s in zip(r['pred_boxes'],r['scores']) if s>=.5]
cases.append(dict(key='rfdetr_full',slide=8,video=video,frame=frame,gt=r['gt_boxes'],boxes=[b for b,s in keep],scores=[s for b,s in keep],cutoff=.5,
    source=str(rf/'predictions/full_baseline_val.json'),image_path=row['image_path'],
    note='Uses the exact saved evaluation JPEG when available. All predictions at the recorded threshold are shown.'))
for c in cases:
    if c['image_path'] and Path(c['image_path']).is_file():
        with Image.open(c['image_path']) as im:rgb=np.asarray(im.convert('RGB'))
    else:
        cap=cv2.VideoCapture(str(ROOT/'data/ChimpACT_release_v1/videos_full'/f"{c['video']}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES,c['frame']);ok,bgr=cap.read();cap.release()
        if not ok:raise RuntimeError(c['video'])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    ps,gs=match(c['boxes'],c['gt'])
    c['counts']=dict(GT=len(c['gt']),TP=len(ps),FP=len(c['boxes'])-len(ps),FN=len(c['gt'])-len(gs))
    if c['key']=='baseline':assert c['counts']==dict(GT=3,TP=1,FP=3,FN=2)
    c['panels']=[]
    for role in ['gt','predictions']:
        path=OUT/f"{c['key']}_{role}.png"
        if role=='gt':boxes=c['gt'];labels=[f'G{i+1}' for i in range(len(boxes))];colours=['#4afa45']*len(boxes)
        else:boxes=c['boxes'];labels=[f"{'TP' if i in ps else 'FP'} {s:.2f}" for i,s in enumerate(c['scores'])];colours=['#21ecfa' if i in ps else '#ff46ee' for i in range(len(boxes))]
        overlay(rgb,boxes,labels,colours,path)
        c['panels'].append(dict(path=str(path),label='Ground truth' if role=='gt' else f"Detector predictions (score ≥ {c['cutoff']:.2f})",width=rgb.shape[1],height=rgb.shape[0]))
(OUT/'evidence.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
print(json.dumps([{k:c[k] for k in ['slide','key','counts']} for c in cases]))
