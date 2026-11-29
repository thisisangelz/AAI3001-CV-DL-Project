from pathlib import Path
import json,sys,hashlib
import pandas as pd
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'notebooks'))
OUT=ROOT/'docs/detector_presentation/followup_assets';OUT.mkdir(exist_ok=True)
R=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def matching(boxes,gt):
 from video_pipeline.mobilenet_condition_comparison import iou_matrix
 m=iou_matrix(boxes,gt);pairs=sorted([(float(m[p,g]),p,g) for p in range(len(boxes)) for g in range(len(gt)) if m[p,g]>=.5],reverse=True);ps=set();gs=set()
 for _,p,g in pairs:
  if p not in ps and g not in gs:ps.add(p);gs.add(g)
 return ps,gs,m
def render(name,rec,image_path,gt=False):
 im=np.array(Image.open(image_path).convert('RGB'));h,w=im.shape[:2]
 fig=plt.figure(figsize=(w/160,h/160),dpi=160);ax=fig.add_axes([0,0,1,1]);ax.imshow(im);ax.axis('off');ax.set(xlim=(0,w),ylim=(h,0))
 kept=[(b,s) for b,s in zip(rec['pred_boxes'],rec['scores']) if s>=.5];boxes=[b for b,s in kept];ps,gs,m=matching(boxes,rec['gt_boxes'])
 shown=rec['gt_boxes'] if gt else boxes
 for i,b in enumerate(shown):
  col='#4afa45' if gt else ('#21ecfa' if i in ps else '#ff46ee');label=f'G{i+1}' if gt else f"{'TP' if i in ps else 'FP'} {kept[i][1]:.2f}"
  ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=col,lw=2))
  ax.text(b[0]+2,max(5,b[1]-5),label,color=col,fontsize=12,va='bottom' if b[1]>30 else 'top',bbox=dict(facecolor='black',alpha=.8,edgecolor='none',pad=1))
 path=OUT/(name+'.png');fig.savefig(path,dpi=160);plt.close(fig)
 return dict(path=str(path),width=w,height=h,TP=len(ps),FP=len(boxes)-len(ps),FN=len(rec['gt_boxes'])-len(gs),GT=len(rec['gt_boxes']))
errors=pd.read_csv(R/'merged512_v3_contextcrop20_v1/metrics/frame_errors.csv');print('models',errors.model.unique(),flush=True)
pivot=errors.pivot(index='sample_id',columns='model',values=['TP','FP','FN'])
models=list(errors.model.unique());b=next(x for x in models if 'baseline' in x);c=next(x for x in models if x!=b)
gain=pivot['TP'][c]-pivot['TP'][b]
candidates=gain[(gain>=1)&(pivot['FP'][c]<=pivot['FP'][b])].sort_values(ascending=False)
manifest=pd.read_csv(R/'merged512_v3_draw75_v1/frame_manifest.csv').set_index('sample_id')
ids=[sid for sid in candidates.index if 2<=manifest.loc[sid,'num_chimps']<=5][:8]
paths={'control':R/'merged512_v3_draw75_v1/predictions/merged_512_val.json','crop':R/'merged512_v3_contextcrop20_v1/predictions/contextcrop_512_val.json'}
cache={}
panids=manifest[(manifest.source_id=='panaf500_chimp')&(manifest.centre_frame.isin([144,243,316]))].index
for key,path in paths.items():
 records=read(path)['records'];cache[key]={x['sample_id']:x for x in records if x['sample_id'] in set(ids)|set(panids)};del records
ctx=[]
for k,sid in enumerate(ids):
 image_path=manifest.loc[sid,'image_path'];a=cache['control'][sid];z=cache['crop'][sid];assert a['gt_boxes']==z['gt_boxes']
 ctx.append(dict(sample_id=sid,video=a['video_id'],frame=a['frame'],panels=[render(f'ctx{k}_gt',a,image_path,True),render(f'ctx{k}_control',a,image_path),render(f'ctx{k}_crop',z,image_path)]))
contact=Image.new('RGB',(1200,len(ctx)*250),'white');draw=ImageDraw.Draw(contact)
for i,row in enumerate(ctx):
 for j,p in enumerate(row['panels']):
  im=Image.open(p['path']);im.thumbnail((390,220));contact.paste(im,(j*400,i*250+25));draw.text((j*400+5,i*250+3),f"{i} {['GT','control','crop'][j]}: {p['TP']} TP {p['FP']} FP {p['FN']} FN",fill='black')
contact.save(OUT/'context_candidates.jpg');(OUT/'context_candidates.json').write_text(json.dumps(ctx,indent=2))
print('context candidates saved',flush=True)
# Original ChimpACT-only model, on three previously reviewed later-v3 PanAf validation frames.
chosen=[]
for video,frame in [('panaf500_chimp/HgfBn8AhP0',316),('panaf500_chimp/oBepd90ZRt',243),('panaf500_chimp/pbMMPocj0m',144)]:
 rows=manifest[(manifest.video_id==video)&(manifest.centre_frame==frame)];assert len(rows)==1;chosen.append((rows.index[0],rows.iloc[0]))
checkpoint=ROOT/'notebooks/work/chimp_rfdetr_tuning_artifacts/full_baseline_v1/models/rfdetr_small/checkpoint_best_total.pth'
import torch
from rfdetr import RFDETRSmall
from video_pipeline.rfdetr_baseline import _predict
device='cuda' if torch.cuda.is_available() else 'cpu';print('loading original RF checkpoint',device,flush=True)
model=RFDETRSmall.from_checkpoint(str(checkpoint),trust_checkpoint=True,device=device)
probes=[]
with torch.inference_mode():
 for sid,row in chosen:
  im=np.array(Image.open(row.image_path).convert('RGB'));boxes,scores=_predict(model,im,.01,100)
  rec=dict(sample_id=sid,video_id=row.video_id,frame=int(row.centre_frame),gt_boxes=json.loads(row.gt_boxes),pred_boxes=boxes,scores=scores)
  probes.append(dict(record=rec,panels=[render('panaf_'+sid+'_gt',rec,row.image_path,True),render('panaf_'+sid+'_pred',rec,row.image_path)]));print('PanAf',sid,probes[-1]['panels'][1],flush=True)
identity=dict(checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),scope='New cross-dataset illustrative inference only. PanAf later-v3 validation; not original ChimpACT validation or a full PanAf evaluation.',threshold=.5,device=device,probes=probes)
(OUT/'panaf_probe.json').write_text(json.dumps(identity,indent=2),encoding='utf8')
