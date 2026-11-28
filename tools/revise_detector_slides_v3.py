"""Source-backed edits from the outsider review. E04 remains the baseline."""
from pathlib import Path
from copy import deepcopy
import json

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/detector_presentation'
deck=json.loads((DOC/'slide_manifest_v2.json').read_text(encoding='utf8'))
original=deepcopy(deck['slides'])
slides={n:deepcopy(d) for n,d in enumerate(original,2)}
assets=json.loads((DOC/'review_assets/evidence.json').read_text(encoding='utf8'))

def revise(n,**values):
    slides[n].update(values)
    slides[n]['notes']+='\n\nOUTSIDER REVIEW CLARIFICATION\n'+ '\n'.join(str(v) for k,v in values.items() if k not in ['table','tableWidths','tableRowHeights','panelAssets'])

def wide(title,purpose,table,finding,decision,source,caption='',widths=None,heights=None):
    return dict(title=title,stage='Progression',layout='wide',purpose=purpose,introHeight=96,
        method='',finding=finding,decision=decision,table=table,tableWidths=widths or [464,232,232,232],
        tableRowHeights=heights or [50]*len(table),caption=caption,notes='SOURCES\n'+source)

def pair(title,panels,legend,finding,decision,notes):
    return dict(title=title,stage='Progression',layout='comparison_pair',purpose=legend,
        method='',finding=finding,decision=decision,table=None,panelAssets=panels,caption='',notes=notes)

def p(path,label,readout):
    from PIL import Image
    with Image.open(path) as im:w,h=im.size
    return dict(path=path,label=label,readout=readout,width=w,height=h)

revise(3,finding='IoU measures box overlap with ground truth (GT). A loose-box recall gain can coexist with poor localisation.',
    tableWidths=[360,800],tableRowHeights=[41,54,47,47,47])
revise(4,finding='A false positive is an unmatched prediction under the stated matching rule. It can be a duplicate or loose box on a real chimp.',
    decision='Compare the same frames and scoring rules. Different splits and recall definitions cannot form one improvement curve.')
revise(5,title='E04: initial detector baseline',purpose='Explore detector errors and their effect on per-chimp tracking.',
    table=[['Validation statistic','Result'],['Recall50 @ score .85','56.10%'],['Precision50 @ score .85','48.81%'],['GT observation coverage','100% GT / 56.10% detector'],['Custom ID switches','7 GT / 24 detector'],['Predicted tracks that never\nmatched ground truth','51 detector tracks']],
    tableRowHeights=[41,41,41,68,41,68],
    caption='Coverage counts matched GT observations across frames. The 51 unmatched predicted tracks are not 51 missed animals.',
    finding='Detection limits the tracks: many GT observations go unmatched, while extra predicted tracks never match GT.')
slides[5]['notes']+='\nCoverage denominator: ground-truth frame observations, not unique animals. Unmatched detector tracks are predicted track IDs with no matched GT observation. Early custom switches differ from TrackEval. Verified in notebooks/video_pipeline/tracking.py.'
revise(6,finding='Example: 1 matched prediction, 3 unmatched predictions and 2 missed animals at the stated matching cutoffs.',
    caption='Frame 600: 3 annotated chimps. Green: GT. Cyan: matched prediction. Magenta: unmatched prediction at score .85.')
revise(13,title='RF-DETR: plain control on the frozen merged dataset',
    decision='Use this plain v3 control for the crop ablation. The seven-detector study later uses the context-crop reference.',
    caption='Plain control: merged512_v3_draw75_v1. Recall uses confidence .5 and IoU .5.')
revise(14,decision='Carry the context-crop model into the seven-detector comparison, with its distinct training recipe stated.',
    caption='Crop reference: merged512_v3_contextcrop20_v1. Native AP 69.04%; common evaluator later reports 69.14%.')
revise(18,finding='MobileNet is fastest at 20.07 ms but reaches 46.11 AP. RF-DETR Small reaches 69.14 AP at 26.09 ms.',
    decision='Develop the faster MobileNet branch. RF-DETR remains the stronger accuracy option, pending application requirements.',
    caption='AP50:95 (%). Common-machine FP32, batch 1. *Small is the context-crop reference, with native augmentation and EMA.')
revise(19,finding='Lower latency comes with substantially lower accuracy and coverage. No hard deployment latency requirement was established.',
    caption='Equal-source means. Recall50: score .5, IoU .5. *Small is the context-crop reference, not the plain v3 control.')
revise(20,findingLabel='Training protocol')
slides[18]['notes']+='\nDo not compare training hours as if hardware were identical. This table supports an efficiency-focused development branch, not a proven optimal deployment choice.'
slides[19]['notes']+='\nThe local deployment filename has not been independently mapped to a checkpoint hash. Do not claim that the demo RF-DETR control is this exact crop checkpoint without verification.'
revise(21,finding='The external dataset also scores lower. The next slide shows the separate within-source train–validation diagnostic.',
    title='Frozen MobileNet: external transfer')
gap=wide('The train–validation gap persists across recordings',
    'Same frozen epoch-20 model. 512 sampled frames per source and split, covering the available recording groups.',
    [['Mean-recording AP50:95','Train','Validation','Gap (points)'],['ChimpACT','79.16%','38.58%','40.57'],['PanAf','71.71%','52.26%','19.45']],
    'ChimpACT covers 16 training and 3 validation recording groups. PanAf covers 121 and 26. The gap remains in both sources.',
    'Investigate generalisation. This gap alone cannot identify overfitting as the unique cause.',
    'notebooks/work/mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1/recording_gap_check/21a6694df68454a3/summary.csv',
    'AP is computed per recording group, then averaged. These are not pooled full-validation AP values.',
    widths=[464,232,232,232],heights=[68,47,47])
gap['notes']+='\nRecording groups combine clips from a common recording. Adjacent frames do not provide independent recording evidence. Source frame samples are descriptive diagnostics, not a repeated-seed estimate.'
revise(22,method='Trace possible detections (candidate boxes), coordinate refinement and scoring. NMS then removes overlapping competitors. Verify normal-output parity.',
    caption='128 representative frames per source, with recording weights. One-to-one geometric opportunity ignores score order and is not AP.')

panels=[]
for row,label in zip(assets['sampling'],['Original sampling, epoch 12','Recording-balanced, epoch 12']):
    panels.append(p(row['path'],label,f"Tight candidate: IoU {row['best_iou']:.3f}, score {row['best_score']:.3f}\nSurviving box: IoU {row['survivor_iou']:.3f}, score {row['survivor_score']:.3f}"))
slides[27]=pair('Sampling postmortem: a tighter box loses',panels,
    'Orange: GT. Cyan dashed: best tight candidate. Magenta: surviving box. Same target and image crop.',
    'The balanced model has an accurate candidate, but its looser, higher-scoring competitor survives.',
    'Investigate box selection as well as candidate quality.',
    slides[27]['notes']+'\nRebuilt from exact saved trace boxes. Only focus GT, best candidate and final surviving box are shown. Source: '+str(DOC/'review_assets/evidence.json'))
revise(28,method='Keep the native chimp/background classification and box losses. Add a small ranking penalty for eligible same-animal pairs. Train from original initialization for 25 epochs.')
revise(29,purpose='Correct order: a tight candidate scores above its poorer overlapping competitor. Include targets with a qualifying pair in both models.',
    introHeight=100,tableWidths=[300,100,380,380],
    caption='64 train + 64 validation images total: 32 per source in each split, plus 8 illustrations. Models have different candidate boxes.')
panels=[]
for row,label in zip(assets['ranking'],['Original control','Ranking-loss model']):
    panels.append(p(row['path'],label,f"Tight candidate: IoU {row['best_iou']:.3f}, score {row['best_score']:.3f}\nSuppressing box: IoU {row['suppressor_iou']:.3f}, score {row['suppressor_score']:.3f}"))
slides[30]=pair('Ranking still leaves accurate boxes below competitors',panels,
    'Orange: GT. Cyan dashed: tight candidate. Magenta: actual suppressing competitor before final selection.',
    'The ranking competitor began as a background-assigned proposal, outside the loss’s eligible pairs.',
    'An active ranking loss did not reliably fix the harmful inference ordering.',
    slides[30]['notes']+'\nExact boxes from visual_breadcrumbs.csv indices and eval_traces/roi_decoded_all. Accurate candidates exceed the native .001 score floor. The illustrated suppressing competitor need not be the best final box. This outcome-selected example is not frequency evidence.')
revise(31,title='Different difficulty mixtures across the datasets',
    method='Count shared geometry bins, then visually review real overlap and obstruction. The table describes scene mixtures rather than a controlled causal comparison.',
    finding='ChimpACT has many more rectangle-overlap frames proportionally. Rectangle intersection does not prove that one chimp physically hides another.')
revise(32,table=[['Candidate near-duplicate fraction','ChimpACT','PanAf'],['Strict rule','14.8%','30.7%'],['Balanced rule','28.0%','38.8%'],['Exploratory rule','38.8%','43.6%']],
    caption='Percentage of source training frames assigned as extra non-anchor members of descriptor groups. Not verified disposable data.',
    tableRowHeights=[68,41,41,41])
red=pair('Similar frames can retain useful pose variation',
    [p(assets['redundancy']['paths'][0],'Retained anchor, native frame 80','Same recording and scene'),p(assets['redundancy']['paths'][1],'Candidate omitted, native frame 100','0.833 seconds later')],
    'Previously reviewed PanAf pair grouped by the strict similarity rule. Enlarged crops preserve the original pixels.',
    'The background is similar, but the chimp lowers its head and changes face visibility.',
    'Test selection against reduced random sampling. Similarity alone does not prove equal training value.',
    'Source: '+assets['redundancy']['source']+'\nframe_inventory.csv indices 18534 and 18536. Visual example is a borderline case, not a frequency estimate.')
revise(33,findingLabel='Sampling policy',finding='Keep approximate original source and recording proportions, with condition/size/edge quotas. Random samples without replacement. Informed refreshes distinct visual groups and reserves random exploration.')
timing=wide('Timing evidence: a broad runtime slowdown',
    'Recorded fast and slow stretches from the informed run. Each row compares the same type of work.',
    [['Work measured','Fast stretch','Slow stretch','Ratio'],['Training seconds per epoch','272.59 s','1,307.39 s','4.80×'],['Validation per 256-frame chunk','2.01 s','9.71 s','4.82×'],['CPU metric phase','11.64 s','57.09 s','4.90×']],
    'Selection cost only 9.54 seconds over all 25 epochs. Current matched training probes are about 0.372 s/update for both reduced arms.',
    'The reduced update budget is real. The observed wall time cannot establish a clean speed-up or the slowdown’s cause.',
    'notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports/timing_diagnosis/b97e259785dd83c7/slowdown_ratios.csv\nmatched_training_probe.csv\nconclusions.json',
    'Units differ between rows. Ratios compare fast versus slow within a row. Historical trigger remains unknown.',
    widths=[488,224,224,224],heights=[47,54,54,54])

revise(36,findingLabel='Shared training protocol')
obstruction=pair('Obstruction transform: actual code preview',
    [p(assets['obstruction_preview']['paths'][0],'Original + shared flip','Original training boxes'),p(assets['obstruction_preview']['paths'][1],'Branch-style cover','5.6% target-box coverage in this preview')],
    'Code-generated preview using training data. Cyan boxes remain the original training targets.',
    'The transform adds a modest foreground cover while preserving the annotated animal extent.',
    'Evaluate real obstruction separately. This preview demonstrates the transform, not model improvement.',
    'Source: '+assets['obstruction_preview']['source']+'\nLocal shared-code audit preview, not a literal saved batch from the friend’s historical training run. Row 2. Coverage .05573230820907157. No AI illustration.')
lighting=pair('Lighting transform: actual code preview',
    [p(assets['lighting_preview']['paths'][0],'Original + shared flip','Original exposure'),p(assets['lighting_preview']['paths'][1],'Lighting transform','Uneven shading / exposure')],
    'Code-generated preview using training data. The paired images show the transform without changing box labels.',
    'Brightness changes vary across the image. The intervention does not add animals or box geometry.',
    'Check dim and ordinary conditions separately for a useful benefit without broad regression.',
    'Source: '+assets['lighting_preview']['source']+'\nLocal shared-code audit preview, not a literal saved batch from the friend’s historical training run. Row 6. Pixel crops only, no added exposure changes.')
slides[38]=pair('Overlap augmentation: enlarged actual preview',
    [p(assets['overlap_preview']['paths'][0],'Original + shared flip','Same target crop'),p(assets['overlap_preview']['paths'][1],'Paste + appearance change','Yellow box: pasted donor, 4% host-box coverage')],
    'Actual owner-run code preview. Cyan: original GT. Yellow: pasted chimp GT. Identical crop coordinates.',
    'This accepted paste produces only modest cover. One preview cannot explain the overall result.',
    'Treat paste strength and realism as future hypotheses. The experiment tests overlap plus appearance together.',
    slides[38]['notes']+'\nSource image cropped around the host and pasted donor, with no exposure enhancement. '+assets['overlap_preview']['source'])
revise(40,purpose='Hits count the reviewed affected chimps. Frame AP uses every annotated chimp in those selected frames.',introHeight=90,
    table=[['Corresponding arm','Affected targets','Control hits','Arm hits','Frame AP50:95\n(all GT)'],['Obstruction','20 in 18 frames','7/20','9/20','41.58 to 42.26'],['Lighting','16 in 11 frames','7/16','9/16','36.70 to 41.51'],['Overlap + appearance','31 in 17 frames','15/31','16/31','31.95 to 33.60']],
    tableWidths=[310,226,156,156,312],tableRowHeights=[68,54,54,54],
    finding='Small targeted gains coexist with almost unchanged overall AP. Other augmentation arms can also improve these panels.',
    caption='Confidence and IoU ≥ .5. Seven recording groups per panel. Assistant visual review. Lighting panel: PanAf only.')
revise(41,purpose='Host hits count affected original chimps. Frame AP includes all GT, including pasted donors.',introHeight=90,
    tableWidths=[420,340,400],tableRowHeights=[54,47,47,47],
    caption='The 31/35 count describes net extra detections, not a decomposition of AP. Synthetic success is not independent real-world transfer.')

case_specs=[('R007_real','obstruction','Real obstruction example: a recovered detection','The obstruction model raises the score above 0.5, recovering this partly hidden target.','This is a local gain. The full obstruction model still loses 0.49 overall AP points.'),
    ('R009_real','lighting','Real low-light example: a recovered detection','The control has a plausible low-score box. Lighting training raises its confidence.','Use this alongside the panel’s 7/16 to 9/16 target hits, not as proof of a broad improvement.'),
    ('R026_real','chimp_overlap','Real overlap example: a regression','The overlap model gives a looser box with a score below 0.5. This scene also contains a log.','Keep regressions visible. This mixed case cannot isolate overlap as the sole cause.')]
real=[]
for sid,model,title,finding,decision in case_specs:
    panels=[]
    for row,label in zip(assets[sid]['comparisons'],['Original control',{'obstruction':'Obstruction model','lighting':'Lighting model','chimp_overlap':'Overlap + appearance'}[model]]):
        panels.append(p(row['path'],label,f"Score {row['score']:.3f}, IoU {row['IoU']:.3f}\n"+('Qualifying detection' if row['qualifying'] else 'Below confidence cutoff 0.50')))
    real.append(pair(title,panels,
        'Orange: GT. Green: qualifying detection. Grey dashed: retained box below the score cutoff. Same image crop.',
        finding,decision,
        slides[42]['notes']+'\nSeparate enlarged case: '+sid+'. Outcome-selected illustration. One-to-one matching against all GT at confidence .5, IoU .5. Original pixels and contrast preserved. Source: '+str(DOC/'review_assets/evidence.json')))
slides[42]=real[0]
revise(48,method='E04: Faster R-CNN fast subset. RF-DETR crop ablation: plain v3 control. Seven-model study: RF context-crop reference. MobileNet experiments: original native-loss control. Sampling uses matched epoch 12.\nThe demo RF-DETR file has not yet been matched to the exact benchmark checkpoint.')
revise(60,title='What remains before an end-to-end performance claim?',
    purpose='The demo is deployed. Detector latency and sparse-frame tracking still do not establish end-to-end video behaviour performance.')

insertions={21:[gap],32:[red],35:[timing],37:[obstruction,lighting],42:real[1:]}
new=[];updated=[];mapping={}
for oldn in range(2,66):
    d=slides[oldn];changed=d!=original[oldn-2];d['originalSlide']=oldn;new.append(d);mapping[oldn]=len(new)+1
    if changed:updated.append(len(new)-1)
    for extra in insertions.get(oldn,[]):
        extra['originalSlide']=None;new.append(extra);updated.append(len(new)-1)
new[0]['table']=[['Stage','Slides'],['Metrics and interpretation','3–4'],['E04 baseline and initial selection','5–7'],['RF-DETR development and reselection','8–19'],['MobileNet diagnosis and interventions',f"20–{mapping[31]}"],['Training budget and augmentation',f"{mapping[32]}–{mapping[43]}"],['Findings and future work',f"{mapping[44]}–{mapping[45]}"],['Q&A appendix',f"{mapping[46]} onward"]]
new[0]['finding']='The detector progression begins with the exploratory E04 baseline. Each experiment shows its purpose, method, Findings and Decision.'
new[0]['tableWidths']=[820,340]
deck['slides']=new;deck['review']={'updatedIndices':sorted(set(updated+[0])),'insertAfterOriginal':{str(k):len(v) for k,v in insertions.items()},'oldToNew':mapping,'total':len(new)+1}
(DOC/'slide_manifest_v3.json').write_text(json.dumps(deck,indent=2,ensure_ascii=False),encoding='utf8')
(DOC/'slide_index_v3.json').write_text(json.dumps([dict(slide=i+2,title=d['title'],original=d['originalSlide']) for i,d in enumerate(new)],indent=2),encoding='utf8')
print(json.dumps(deck['review']))
