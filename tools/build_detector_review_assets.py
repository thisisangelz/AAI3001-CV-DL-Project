"""Readable scientific examples from saved images and traces; no inference."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/detector_presentation/review_assets'
OUT.mkdir(exist_ok=True)
DATA = ROOT / 'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
SAMPLE = ROOT / 'notebooks/work/mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot/runs/9aff61c73fec5e73/sampling_postmortem/9db552e55f40b1eb'
RANK = ROOT / 'notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/ranking_pipeline_audit/3cd4f3993d6172ea'
REPORT = ROOT / 'notebooks/work2/aug_test/aba6c64a63'
sys.path.insert(0, str(ROOT / 'notebooks'))
from video_pipeline.mobilenet_condition_comparison import match_targets, iou_matrix

evidence = {}

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def panel(name, image, crop, boxes=()):
    left, top, right, bottom = crop
    fig = plt.figure(figsize=(6, 6 * (bottom-top)/(right-left)), dpi=160)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, interpolation='nearest')
    ax.set(xlim=(left, right), ylim=(bottom, top)); ax.axis('off')
    for box, colour, style in boxes:
        x1,y1,x2,y2=box
        ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=colour,lw=2.5,linestyle=style))
    destination=OUT/(name+'.png')
    fig.savefig(destination, dpi=160, pad_inches=0); plt.close(fig)
    return str(destination)

def focused_crop(gt, width, height, padding=1.6):
    x1,y1,x2,y2=gt; side=min(max(x2-x1,y2-y1)*padding, width, height)
    cx=(x1+x2)/2;cy=(y1+y2)/2
    left=max(0,min(width-side,cx-side/2));top=max(0,min(height-side,cy-side/2))
    return [left,top,left+side,top+side]

# Sampling: the specific accurate candidate and the box that suppressed it.
sid='chimpact__de468933050d204962a71cbf'
sampling=[]
for model in ['original12','balanced12']:
    trace=read(SAMPLE/'traces'/model/(sid+'.json'))
    gt=trace['gt_boxes'][0]
    pre=trace['stages']['roi_before_nms']
    final=trace['stages']['final_conf_0.50']
    q=iou_matrix(pre['boxes'],[gt])[:,0];best=int(q.argmax())
    fq=iou_matrix(final['boxes'],[gt])[:,0];survivor=int(fq.argmax())
    image=np.array(Image.open(DATA/(sid+'.jpg')).convert('RGB'))
    crop=focused_crop(gt,trace['width'],trace['height'],1.65)
    path=panel('sampling_'+model,image,crop,[(gt,'#ffad32','-'),(pre['boxes'][best],'#26e4fa','--'),(final['boxes'][survivor],'#ec40c7','-.')])
    sampling.append(dict(model=model,path=path,crop=crop,gt=gt,best_box=pre['boxes'][best],best_iou=float(q[best]),best_score=pre['scores'][best],survivor_box=final['boxes'][survivor],survivor_iou=float(fq[survivor]),survivor_score=final['scores'][survivor]))
assert abs(sampling[1]['best_iou']-.880459)<1e-5
evidence['sampling']=sampling

# Ranking: use the recorded indices for the best box and its actual suppressor.
sid='chimpact__140ae558f777ac2740237c18'
crumbs=pd.read_csv(RANK/'visual_breadcrumbs.csv')
ranking=[]
for model in ['original_control','ranking']:
    trace=read(RANK/'eval_traces'/model/(sid+'.json'))
    gt=trace['gt_boxes'][6];stage=trace['stages']['roi_decoded_all']
    rows=crumbs[(crumbs.case_id=='AUTO_NMS_scope') & (crumbs.method==model) & (crumbs.stage=='roi_decoded_all')]
    best=rows[rows.role=='best'].iloc[0];suppressor=rows[rows.role=='suppressor'].iloc[0]
    a=stage['boxes'][int(best.raw_candidate_index)];b=stage['boxes'][int(suppressor.raw_candidate_index)]
    image=np.array(Image.open(DATA/(sid+'.jpg')).convert('RGB'))
    crop=focused_crop(gt,trace['width'],trace['height'],1.65)
    path=panel('ranking_'+model,image,crop,[(gt,'#ffad32','-'),(a,'#26e4fa','--'),(b,'#ec40c7','-.')])
    ranking.append(dict(model=model,path=path,crop=crop,gt=gt,best_box=a,best_iou=float(best.IoU),best_score=float(best.score),suppressor_box=b,suppressor_iou=float(suppressor.IoU),suppressor_score=float(suppressor.score)))
evidence['ranking']=ranking

# Real augmented-model examples: same stored input, same crop, no exposure edits.
lookup={}
for model in ['original_control','obstruction','lighting','chimp_overlap']:
    records=[r for p in sorted((REPORT/'predictions'/model).glob('*.json')) for r in read(p)['records']]
    lookup[model]={r['sample_id']:r for r in records}
examples=read(REPORT/'documentation/compact_real_case_evidence.json')['examples']
for case in examples:
    sid=case['sample_id'];g=case['target'];base=lookup['original_control'][sid]
    image=np.array(Image.open(REPORT/base['image']).convert('RGB'))
    rows=[]
    for model in ['original_control',case['model']]:
        rec=lookup[model][sid];matches=match_targets(rec,.5,.5);matched=[p for p,t in matches if t==g]
        matrix=iou_matrix(rec['pred_boxes'],rec['gt_boxes']);selected=matched[0] if matched else int(matrix[:,g].argmax())
        score=float(rec['scores'][selected]);q=float(matrix[selected,g])
        path=panel(sid+'_'+model,image,case['crop_xyxy'],[(rec['gt_boxes'][g],'#ffad32','-'),(rec['pred_boxes'][selected],'#21da60' if matched else '#d0d0d0','--')])
        rows.append(dict(model=model,path=path,score=score,IoU=q,qualifying=bool(matched)))
    evidence[sid]=dict(target=g,crop=case['crop_xyxy'],comparisons=rows)

# Crop actual code-produced previews. No generated illustrative examples.
preview_root=ROOT/'notebooks/work/mobilenet_augmentation_artifacts'
preview_specs={
    'obstruction':(preview_root/'friend_audit_v2/obstruction/augmentation_preview.png',[(67,445,418,796),(482,445,833,796)]),
    'lighting':(preview_root/'friend_audit_v2/lighting/augmentation_preview.png',[(67,2038,418,2389),(482,2038,833,2389)]),
    'overlap':(preview_root/'overlap_appearance_seed42_v2/chimp_overlap/runs/879ac472a88ceee9/augmentation_preview.png',[(174,137,319,347),(589,137,734,347)]),
}
for name,(source,crops) in preview_specs.items():
    im=Image.open(source).convert('RGB');paths=[]
    for i,crop in enumerate(crops):
        dst=OUT/(name+'_preview_'+str(i)+'.png');im.crop(crop).save(dst);paths.append(str(dst))
    evidence[name+'_preview']=dict(source=str(source),crops=crops,paths=paths)

# Previously reviewed strict-rule borderline pair, enlarged animal crops.
source=ROOT/'notebooks/work/mobilenet_training_redundancy_artifacts/inventory_v1/reports/3e457ba29fd45ba8/visuals/strict_panaf500_chimp_borderline.png'
im=Image.open(source).convert('RGB');paths=[]
for i,crop in enumerate([(95,656,741,1195),(925,656,1599,1195)]):
    dst=OUT/('redundancy_'+str(i)+'.png');im.crop(crop).save(dst);paths.append(str(dst))
evidence['redundancy']=dict(source=str(source),paths=paths,anchor_frame=80,candidate_frame=100,seconds=.8333333333333335)
(OUT/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf8')
print(json.dumps({k:len(v) if isinstance(v,list) else 'saved' for k,v in evidence.items()}))
