"""Select review candidates from frozen predictions, without model inference."""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/detector_presentation/journey_image_evidence';OUT.mkdir(exist_ok=True)
EXT=ROOT/'notebooks/work/mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1'
SOFT=ROOT/'notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/mobilenet_stage_diagnostic_v1/00ac7ea0df42c0d8/soft_nms_control_v1/c0a99c4ff6322727'
DATA=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def ious(boxes,gt):
 a=np.asarray(boxes,dtype=float).reshape(-1,4);b=np.asarray(gt,dtype=float).reshape(-1,4)
 lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:]);inter=np.maximum(hi-lo,0).prod(2)
 union=np.maximum(a[:,2:]-a[:,:2],0).prod(1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(1)[None,:]-inter
 return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def match(rec,cut=.5,threshold=.5):
 keep=[i for i,s in enumerate(rec['scores']) if s>=cut];m=ious([rec['pred_boxes'][i] for i in keep],rec['gt_boxes']);pairs=sorted([(m[p,g],p,g) for p in range(m.shape[0]) for g in range(m.shape[1]) if m[p,g]>=threshold],reverse=True);ps=set();gs=set()
 for _,p,g in pairs:
  if p not in ps and g not in gs:ps.add(p);gs.add(g)
 return keep,ps,gs
def preview(rec,path,destination):
 im=Image.open(path).convert('RGB');w,h=im.size;im.thumbnail((960,540));sx=im.width/w;sy=im.height/h;draw=ImageDraw.Draw(im)
 for b in rec['gt_boxes']:draw.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='#32ff32',width=3)
 keep,ps,gs=match(rec)
 for j,i in enumerate(keep):
  b=rec['pred_boxes'][i];draw.rectangle([b[0]*sx+2,b[1]*sy+2,b[2]*sx+2,b[3]*sy+2],outline='#36ddff' if j in ps else '#ff36dc',width=3)
 im.save(destination)
manifest=pd.read_csv(EXT/'external_manifest.csv').set_index('sample_id');candidates=[]
for path in sorted((EXT/'predictions/external').glob('*.json')):
 for rec in read(path).get('records',[]):
  if rec['centre_frame']%50 or not 1<=len(rec['gt_boxes'])<=7:continue
  keep,ps,gs=match(rec);_,_,tight=match(rec,threshold=.75);row=manifest.loc[rec['sample_id']]
  candidates.append(dict(record=rec,image_path=row.image_path,reviewer=row.reviewer,TP=len(ps),FP=len(keep)-len(ps),FN=len(rec['gt_boxes'])-len(gs),tight=len(tight),parent_frame=int(row.parent_frame)))
selected=[]
for reviewer in ['Friend 1','Friend 2']:
 pool=[x for x in candidates if x['reviewer']==reviewer];used=set()
 for kind,condition in [('mixed',lambda x:x['TP']>0 and x['FN']>0),('allmiss',lambda x:x['TP']==0),('loose',lambda x:x['FN']==0 and x['tight']<x['TP']),('success',lambda x:x['FN']==0 and x['FP']==0)]:
  count=0
  for x in sorted(pool,key=lambda x:(x['FP'],-len(x['record']['gt_boxes']),x['record']['sample_id'])):
   if x['record']['video_id'] in used or not condition(x):continue
   x.update(kind=kind,index=len(selected));selected.append(x);used.add(x['record']['video_id']);count+=1
   if count==2:break
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
sheet=Image.new('RGB',(1600,((len(selected)+3)//4)*255),'white');draw=ImageDraw.Draw(sheet)
for x in selected:
 i=x['index'];path=OUT/f'external_candidate_{i}.jpg';preview(x['record'],x['image_path'],path);im=Image.open(path);im.thumbnail((395,222));cx=(i%4)*400;cy=(i//4)*255;sheet.paste(im,(cx,cy+30));draw.text((cx+3,cy+3),f"{i} {x['reviewer']} {x['kind']} {x['TP']}TP {x['FP']}FP {x['FN']}FN",font=font,fill='black')
sheet.save(OUT/'external_candidates.jpg');(OUT/'external_candidates.json').write_text(json.dumps(selected,indent=2),encoding='utf8');print('external candidates',len(selected),flush=True)
hard=read(SOFT/'predictions/native_hard_nms.json');soft=read(SOFT/'predictions/soft_linear.json');lookup={x['sample_id']:x for x in soft['records']};rows=[]
for a in hard['records']:
 b=lookup[a['sample_id']];assert a['gt_boxes']==b['gt_boxes']
 ia=[i for i,s in enumerate(a['scores']) if s>=.001];ib=[i for i,s in enumerate(b['scores']) if s>=.001]
 if not ia or not ib:continue
 ma=ious([a['pred_boxes'][i] for i in ia],a['gt_boxes']);mb=ious([b['pred_boxes'][i] for i in ib],b['gt_boxes'])
 for g in range(len(a['gt_boxes'])):
  p=ia[int(ma[:,g].argmax())];q=ib[int(mb[:,g].argmax())];qa=float(ma[:,g].max());qb=float(mb[:,g].max())
  if qa<.75 and qb>=.85 and b['scores'][q]>=.005:
   rows.append(dict(sample_id=a['sample_id'],gt_index=g,hard=a,soft=b,hard_index=p,soft_index=q,hard_iou=qa,soft_iou=qb,hard_score=a['scores'][p],soft_score=b['scores'][q]))
rows.sort(key=lambda r:(-r['soft_score'],-r['soft_iou']+r['hard_iou']));(OUT/'soft_candidates.json').write_text(json.dumps(rows[:12],indent=2),encoding='utf8');print('soft candidates',len(rows),flush=True)
for i,row in enumerate(rows[:6]):
 im=Image.open(DATA/(row['sample_id']+'.jpg')).convert('RGB');d=ImageDraw.Draw(im);g=row['hard']['gt_boxes'][row['gt_index']]
 d.rectangle(g,outline='#ffb42b',width=4);d.rectangle(row['hard']['pred_boxes'][row['hard_index']],outline='#ff3aca',width=4);d.rectangle(row['soft']['pred_boxes'][row['soft_index']],outline='#25e6ff',width=4);im.save(OUT/f'soft_candidate_{i}.jpg')
