"""Final scientific annotation panels from frozen records and reviewed assets."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'docs/detector_presentation/journey_image_evidence'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def ious(a,b):
 a=np.asarray(a).reshape(-1,4);b=np.asarray(b).reshape(-1,4);lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:]);inter=np.maximum(hi-lo,0).prod(2);union=((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter);return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def matched(rec,threshold=.5):
 ids=[i for i,s in enumerate(rec['scores']) if s>=.5];m=ious([rec['pred_boxes'][i] for i in ids],rec['gt_boxes']);pairs=sorted([(m[p,g],p,g) for p in range(m.shape[0]) for g in range(m.shape[1]) if m[p,g]>=threshold],reverse=True);ps=set();gs=set()
 for _,p,g in pairs:
  if p not in ps and g not in gs:ps.add(p);gs.add(g)
 return ids,ps,gs
def overlay(path,boxes,colour,labels,destination):
 im=Image.open(path).convert('RGB');w,h=im.size;fig=plt.figure(figsize=(w/160,h/160),dpi=160);ax=fig.add_axes((0,0,1,1));ax.imshow(im,interpolation='nearest');ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off')
 for b,c,label in zip(boxes,colour,labels):
  ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=c,lw=w/400))
  at_top=b[1]<h/12;ax.text(b[0]+w/500,b[1]+h/100 if at_top else b[1]-h/100,label,color=c,fontsize=w/100,va='top' if at_top else 'bottom',bbox=dict(facecolor='black',alpha=.85,edgecolor='none',pad=2))
 fig.savefig(destination,dpi=160);plt.close(fig);return dict(path=str(destination),width=w,height=h)
final={'external':[]}
selected=read(OUT/'external_candidates.json')
for index in [2,12]:
 row=selected[index];rec=row['record'];ids,ps,gs=matched(rec);_,_,tight=matched(rec,.75);panels=[]
 panels.append(overlay(row['image_path'],rec['gt_boxes'],['#4afa45']*len(rec['gt_boxes']),[f'G{i+1}' for i in range(len(rec['gt_boxes']))],OUT/f'external_{index}_gt.png'))
 panels.append(overlay(row['image_path'],[rec['pred_boxes'][i] for i in ids],['#21ecfa' if j in ps else '#ff46ee' for j in range(len(ids))],['TP' if j in ps else 'FP' for j in range(len(ids))],OUT/f'external_{index}_pred.png'))
 final['external'].append(dict(**row,panels=panels,cutoff=.5,IoU=.5,tight_hits=len(tight),image_sha256=hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()))
row=read(OUT/'soft_candidates.json')[0];gt=row['hard']['gt_boxes'][row['gt_index']];a=row['hard']['pred_boxes'][row['hard_index']];b=row['soft']['pred_boxes'][row['soft_index']]
all_boxes=np.array([gt,a,b]);lo=all_boxes[:,:2].min(0);hi=all_boxes[:,2:].max(0);centre=(lo+hi)/2;side=min(max(hi-lo)*1.2,row['hard']['height'],row['hard']['width']);left=max(0,min(row['hard']['width']-side,centre[0]-side/2));top=max(0,min(row['hard']['height']-side,centre[1]-side/2));crop=[left,top,left+side,top+side]
data=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images';im=np.array(Image.open(data/(row['sample_id']+'.jpg')).convert('RGB'));panels=[]
for name,box in [('hard',a),('soft',b)]:
 fig=plt.figure(figsize=(6,6),dpi=160);ax=fig.add_axes((0,0,1,1));ax.imshow(im,interpolation='nearest');ax.set(xlim=(crop[0],crop[2]),ylim=(crop[3],crop[1]));ax.axis('off')
 for rect,c,style in [(gt,'#ffad32','-'),(box,'#21ecfa','--')]:ax.add_patch(Rectangle((rect[0],rect[1]),rect[2]-rect[0],rect[3]-rect[1],fill=False,color=c,lw=2.5,linestyle=style))
 dst=OUT/f'soft_focus_{name}.png';fig.savefig(dst,dpi=160);plt.close(fig);panels.append(dict(path=str(dst),width=960,height=960))
final['soft']=dict(**row,panels=panels,crop=crop,display_scope='Only focus GT and highest-IoU retained box at the saved AP floor .001. This is geometric opportunity, not all detections or AP. Soft score .057 is below .5.')
# Simplify existing postmortem figures without changing their quantitative claims.
assets=read(ROOT/'docs/detector_presentation/review_assets/evidence.json')
for key,labels in [('sampling',['Original epoch 12','Recording-balanced epoch 12']),('ranking',['Original control','Ranking-loss model'])]:
 fig,axes=plt.subplots(1,2,figsize=(10,4.9),layout='constrained')
 for ax,item,label in zip(axes,assets[key],labels):
  ax.imshow(Image.open(item['path']),interpolation='nearest');ax.axis('off');ax.set_title(label,fontsize=18)
 dst=OUT/(key+'_clean_pair.png');fig.savefig(dst,dpi=180,facecolor='white');plt.close(fig);final[key+'_replacement']=dict(path=str(dst),source=str(ROOT/'docs/detector_presentation/review_assets/evidence.json'))
(OUT/'final_evidence.json').write_text(json.dumps(final,indent=2),encoding='utf8');print('Saved final evidence panels and exact metadata')
