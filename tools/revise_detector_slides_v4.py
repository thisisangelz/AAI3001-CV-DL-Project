from pathlib import Path
from copy import deepcopy
import json,pandas as pd
ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation'
deck=json.loads((DOC/'slide_manifest_v3.json').read_text(encoding='utf8'));old=deepcopy(deck['slides'])
ap=pd.read_csv(ROOT/'notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/metrics/validation_detectors.csv').set_index('detector')
track=pd.read_csv(ROOT/'notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/metrics/validation_nine_combinations.csv').set_index(['detector','tracker'])
s=old[5];s.update(layout='selection_matrix',purpose='10-epoch pilots on 579 shared validation frames. AP evaluates boxes; HOTA evaluates the tracked sequences.',
 table=[['Detector','Recall50','IoU tracker','ByteTrack','OC-SORT']]+[[name,f'{ap.loc[key,"recall50"]*100:.2f}']+[f'{ap.loc[key,"AP50_95"]*100:.2f}']*3 for key,name in [('fasterrcnn','Faster R-CNN ResNet'),('yolo26m','YOLO26m'),('rfdetr_small','RF-DETR Small')]],
 hotaTable=[['Detector','IoU tracker','ByteTrack','OC-SORT']]+[[name]+[f'{track.loc[(key,t),"HOTA"]*100:.2f}' for t in ['iou','bytetrack','ocsort']] for key,name in [('fasterrcnn','Faster R-CNN ResNet'),('yolo26m','YOLO26m'),('rfdetr_small','RF-DETR Small')]],
 tableWidths=[420,200,180,180,180],tableRowHeights=[36]*4,
 finding='RF-DETR leads detector AP. RF-DETR + ByteTrack has the highest measured HOTA (52.49%).',
 decision='Develop RF-DETR Small and retain ByteTrack as the strongest measured tracker.',caption='')
s['notes']+='\nAP50:95 was computed before tracking, once per detector. Repeated AP columns are shared detector results, NOT nine post-tracker AP evaluations. HOTA supplies the measured pipeline comparison. Sources: metrics/validation_detectors.csv and validation_nine_combinations.csv in pilot_10ep.'
probe=json.loads((DOC/'followup_assets/panaf_probe.json').read_text(encoding='utf8'));case=probe['probes'][2]
panaf=deepcopy(old[6]);panaf.update(title='The same RF-DETR model also misses PanAf animals',layout='gt_prediction_pair',
 purpose='Cross-dataset probe: the slide-8 ChimpACT-only checkpoint on a later-v3 PanAf validation frame.',
 method='Same saved model, native 512 input and score .5. This is outside its original ChimpACT validation population.',
 panelAssets=[{**p,'label':label} for p,label in zip(case['panels'],['Ground truth: 7 annotated chimps','Predictions at confidence ≥ .50'])],
 finding='This frame: 5 matched detections, 1 unmatched prediction and 2 missed animals at IoU .5.',
 decision='Broader training did not remove every detection error. This frame illustrates cross-dataset transfer limits.',
 caption='pbMMPocj0m, frame 144. Green: GT. Cyan: matched prediction. Magenta: unmatched prediction. Selected illustration.',
 notes=json.dumps({k:v for k,v in probe.items() if k!='probes'},indent=2)+'\nFull evidence: docs/detector_presentation/followup_assets/panaf_probe.json. Three pre-existing reviewed PanAf validation frames probed with the original selected full_baseline_v1 model; this chosen example is not population AP. Native GT retained, one-to-one geometric matching at IoU .5 and score .5. No training or model modification.')
chosen=json.loads((DOC/'followup_assets/context_candidates.json').read_text())[3]
ctx=dict(title='Context crops: a local gain on a validation frame',stage='Progression',layout='three_panel',
 purpose='Same full ChimpACT validation image, evaluated by each model’s selected checkpoint. No crop at inference.',
 panelAssets=[{**p,'label':label,'readout':text} for p,label,text in zip(chosen['panels'],['Ground truth','Plain control','Context-crop training'],['4 annotated chimps','2/4 found, 0 false positives','4/4 found, 0 false positives'])],
 finding='At confidence .5 and IoU .5, the crop model recovers two additional annotated animals in this frame.',
 decision='A local gain coexists with a 0.50-point ChimpACT AP loss overall. Keep both results in the conclusion.',
 caption='',notes='Outcome-selected illustration, not a frequency estimate. '+json.dumps(chosen)+'\nSources: merged512_v3_draw75_v1/predictions/merged_512_val.json and merged512_v3_contextcrop20_v1/predictions/contextcrop_512_val.json; frozen native validation GT. Green GT, cyan matched prediction, magenta unmatched prediction. All predictions >=.5 shown. TP determined with one-to-one IoU .5 matching.')
ctx['purpose']+=' Green: GT. Cyan: matched prediction.'
merged=deepcopy(old[17]);merged.update(title='Seven-detector reassessment: accuracy and speed',finding='MobileNet is fastest, while RF-DETR retains much higher AP and recall. This supports a development trade-off.',
 decision='Develop MobileNet for efficiency. Keep RF-DETR as the stronger accuracy option, pending application requirements.')
merged['notes']+='\nCombined former slides 18 and 19. Dataset-specific AP is retained in the saved comparison.csv and earlier speaker-note sources. Main table prioritises AP50:95, AR100, fixed-score recall and common-machine latency.'
new=[];mapping={};changed=[]
for n,d in enumerate(old,2):
 if n==19:continue
 if n==18:d=merged
 d['previousSlide']=n;new.append(d);mapping[n]=len(new)+1
 if n in [7,18]:changed.append(len(new)-1)
 if n in [8,16]:
  extra=panaf if n==8 else ctx;extra['previousSlide']=None;new.append(extra);changed.append(len(new)-1)
new[0]['table']=[['Stage','Slides'],['Metrics and interpretation','3–4'],['E04 baseline and initial selection','5–7'],['RF-DETR development and reselection',f'8–{mapping[18]}'],['MobileNet diagnosis and interventions',f'{mapping[20]}–{mapping[32]}'],['Training budget and augmentation',f'{mapping[33]}–{mapping[50]}'],['Findings and future work',f'{mapping[51]}–{mapping[52]}'],['Q&A appendix',f'{mapping[53]} onward']]
deck['slides']=new;deck['followup']={'total':len(new)+1,'changedIndices':[0]+changed,'oldToNew':mapping}
(DOC/'slide_manifest_v4.json').write_text(json.dumps(deck,indent=2,ensure_ascii=False),encoding='utf8')
print(deck['followup'])
