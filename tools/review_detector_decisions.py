"""Review-only wording repairs and two closing slides, preserving user media/Q&A."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,posixpath,zipfile,xml.etree.ElementTree as E

ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation'
SOURCE=DOC/'decision_review_baseline.pptx';OUTPUT=DOC/'detector_journey_reviewed.pptx'
SNAP=json.loads((DOC/'decision_review_source_snapshot.json').read_text(encoding='utf8'))
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
REL='http://schemas.openxmlformats.org/package/2006/relationships'
for k,v in NS.items():E.register_namespace(k,v)
def tag(t):a,b=t.split(':');return '{'+NS[a]+'}'+b
def xml(e):return E.tostring(e,encoding='utf-8',xml_declaration=True)
def tx(e):return ''.join(x.text or '' for x in e.findall('.//a:t',NS))
def relpath(p):return posixpath.join(posixpath.dirname(p),'_rels',posixpath.basename(p)+'.rels')
def resolve(p,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(p),t))
def settext(s,value,size=None):
 body=s.find('p:txBody',NS)
 if body is None:body=s.find('a:txBody',NS)
 proto=body.find('a:p',NS);pp=deepcopy(proto.find('a:pPr',NS));rr=deepcopy(proto.find('a:r/a:rPr',NS))
 if rr is None:rr=E.Element(tag('a:rPr'))
 if size:rr.set('sz',str(round(size*100)))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if pp is not None:p.append(deepcopy(pp))
  run=E.SubElement(p,tag('a:r'));run.append(deepcopy(rr));E.SubElement(run,tag('a:t')).text=line
def shapes(root):return {s.find('p:nvSpPr/p:cNvPr',NS).get('name'):s for s in root.findall('.//p:sp',NS)}
def position(s,x,y,w,h):
 f=s.find('p:spPr/a:xfrm',NS)
 if f is None:f=s.find('p:xfrm',NS)
 f.find('a:off',NS).attrib.update(x=str(x*9525),y=str(y*9525));f.find('a:ext',NS).attrib.update(cx=str(w*9525),cy=str(h*9525))
with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
original=dict(parts);modified=[]
def notes(part,value,replace=False):
 rr=E.fromstring(parts[relpath(part)]);p=resolve(part,next(r for r in rr if r.get('Type').endswith('/notesSlide')).get('Target'))
 root=E.fromstring(parts[p]);body=next(s for s in root.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body')
 settext(body,value if replace else tx(body)+'\n\nDecision review: '+value);parts[p]=xml(root)

changes={
8:({'decision':'The example illustrates persistent separation errors. Test higher resolution on the same validation frames.'},'An illustration motivates a test; it does not isolate why additional training failed. Full-validation matched results remain the evidence for the resolution decision.'),
11:({'Method body':'On merged ChimpACT + PanAf v3 data at 512, attempt safe context crops on 20% of draws. Preserve complete boxes and compare with the matched merged control.',
     'caveat':'New merged-data protocol: compare within this table. Equal-source means. Recall50: confidence .5 and IoU .5.'},'Make the missing dataset/protocol transition explicit. Earlier 45.11/47.09 AP results concern ChimpACT-only validation; the 68.76/69.04 source means use merged v3 data and another evaluation population. No 20-point crop effect is implied. Source: chimp_rfdetr_merged_training.ipynb section15 and merged512_v3_contextcrop20_v1/metrics/baseline_delta_percentage_points.csv. The context-crop checkpoint really was used as the later RF-DETR reference. Its 69.14 common-evaluator benchmark is separate from the 69.04 original evaluation.'),
13:({'Findings body':'Short probes favour larger batches. Freezing offers little estimated epoch-time saving; final AP was not evaluated.',
     'decision':'Carry forward the measured batch settings. Do not treat freezing or cloud smoke tests as validated accuracy results.'},'Batch throughput probes and the small freezing estimate do not demonstrate end-to-end training accuracy preservation. Retain all original measured values and table provenance.'),
14:({'decision':'Develop MobileNet as the lower-latency option. Retain RF-DETR for accuracy and verify the trade-off through the full application.',
     'caveat':'Equal-source means. Common-machine FP32 batch 1. Recall50: score .5 / IoU .5. Recipes differ; Small uses EMA + context crops.'},'The pivot is a development trade-off, not a conclusion that MobileNet is the best final deployment model. Median latency20.07 versus26.09ms is a detector-only difference of about23.1%; AP46.11 versus69.14 is a substantial accuracy trade-off. RF-DETR Small has a separate native training recipe. Source: detector_model_comparison.ipynb and compatible_analysis_v1/78fe7681766b/comparison.csv.'),
17:({'Findings body':'No output survives confidence .5. Lower-scored boxes alone do not prove accurate recovery.'},'Distinguish cutoff filtering from proof that lowering a cutoff recovers correct detections. The selected frame remains an illustration, not a prevalence estimate.'),
20:({'title':'Where candidates disappear: NMS selection',
     'decision':'The tighter box (score .523, IoU .927) loses to a higher-score box (IoU .620). Test score quality and suppression. Lowering the final cutoff cannot restore the deleted box.'},'User-replaced image depicts NMS rather than the prior confidence-cutoff example. Preserve it and correct the title, conclusion and stale notes. Exact saved trace verified: C1/chimpact__71e47eee33f539b8f7b0f4d1, centre_frame0, native parity verified. Best pre-NMS box for GT0 is index99, score.5234310627, IoU.9274268781. The displayed retained box is final index2, score.9895986319, IoU.6200650330. It is not the highest-IoU final-floor box (another near-equal .621389 has score.0037045); this image is a selected higher-score competitor example. Both boxes have the same weights/frame/GT. The tight box is absent after native NMS. Source: notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/mobilenet_stage_diagnostic_v1/00ac7ea0df42c0d8/frames/C1__chimpact__71e47eee33f539b8f7b0f4d1.json. Replaces all obsolete PanAf .50/.05 confidence-example notes.'),
25:({'decision':'Keep score/NMS, pair coverage and missing accurate boxes as separate branches. This audit does not support a train-only ranking benefit.'},'The audit did not consistently improve inference ordering even on training images. Avoid attributing the near-neutral AP solely to failure to transfer. Source: mobilenet_experiment_rankingloss.ipynb sections21–24.'),
30:({'caveat':'AP50:95 (%). About 25% fewer updates. One seed per arm; historical full control. Recorded execution speed varied by session.',
     'decision':'Informed beats matched random but fails the ChimpACT safeguard. Fewer updates did not establish a clean wall-clock saving.'},'Counts23,850 versus17,875 genuinely show fewer updates. Informed selection took9.54 seconds total. Actual recorded training plus validation was8.60h full,4.22h random,8.48h informed, with roughly4.8–4.9x execution slowdown during part of informed run. Do not call that clean wall-clock efficiency. Informed AP+1.3583 over random,−.3497 overall and−.9674 ChimpACT versus historical full; failed .5point ChimpACT safeguard. All recordings seen; only two ChimpACT frame IDs missed over25epochs. Sources: completed_budget_analysis/3cbde4459ef7a6fb/interpretation.json and timing_diagnosis/b97e259785dd83c7/conclusions.json under mobilenet_experiment_budget_artifacts.'),
36:({'Findings body':'Each intended arm adds one or two hits on its selected real-case panel. Other augmentation arms can also improve these panels.'},'Small selected panels support descriptive diagnostic gains, not reliable effect sizes for the deployment population or augmentation-specific causal attribution. Original native target counts and frame AP preserved.'),
37:({'decision':'Separate pasted-donor recovery from real-host transfer. Real overlap tight-box recall at IoU .75 remains 4/31 for both models.'},'The31of35 count is a decomposition of extra detections, not AP. Keep the large synthetic whole-frame AP gain separate from the small host gain and unchanged real tight recall. Sources: mobilenet_augmentation_comparison.ipynb sections15–18 and notebooks/work2/aug_test/aba6c64a63/requested_table.csv.'),
38:({'decision':'Use the panel counts for the selected cases and the pictures to explain mechanisms. These examples do not establish how often gains occur in deployment.'},'Even aggregate counts from outcome-reviewed diagnostic panels are not representative deployment prevalence. Avoid implying a general frequency estimate.')}

for n,(mapping,why) in changes.items():
 row=SNAP[n-1];root=E.fromstring(parts[row['part']]);sp=shapes(root)
 for name,value in mapping.items():settext(sp[name],value)
 if n==20:
  # An overlaid user picture hides old confidence text. Remove the stale hidden labels.
  tree=root.find('p:cSld/p:spTree',NS)
  for name in ['legend','panel 0','panel 1','high readout','low readout','caveat']:tree.remove(sp[name])
 parts[row['part']]=xml(root);notes(row['part'],why,replace=(n==20));modified.append(dict(n=n,title=row['texts'][0],reason=why,changes=mapping))

summary_part=SNAP[42]['part'];summary=E.fromstring(parts[summary_part]);summary_shapes=shapes(summary);table_template=deepcopy(summary.find('.//p:graphicFrame',NS))
def table(frame,values,widths,heights,body_size=17):
 tab=frame.find('.//a:tbl',NS);oldrows=tab.findall('a:tr',NS);head=deepcopy(oldrows[0].find('a:tc',NS));cell=deepcopy(oldrows[1].find('a:tc',NS))
 for tr in oldrows:tab.remove(tr)
 grid=tab.find('a:tblGrid',NS);grid.clear()
 for width in widths:E.SubElement(grid,tag('a:gridCol'),w=str(width*9525))
 for i,vals in enumerate(values):
  tr=E.SubElement(tab,tag('a:tr'),h=str(heights[i]*9525))
  for j,value in enumerate(vals):
   tc=deepcopy(head if i==0 else cell);settext(tc,value,16.5 if i==0 else body_size)
   pr=tc.find('a:tcPr',NS);pr.attrib.update(marL=str(8*9525),marR=str(6*9525),marT=str(4*9525),marB=str(4*9525))
   if i>0 and j==0:
    for rpr in tc.findall('.//a:rPr',NS):rpr.set('b','1')
   tr.append(tc)
 position(frame,60,145,1160,sum(heights));return frame

summary_values=[
 ['What we learned','Evidence','What it supports'],
 ['Accuracy versus latency','RF-DETR*: 69.14 AP, 26.09 ms\nMobileNet: 46.11 AP, 20.07 ms','Keep both options. MobileNet is\nfaster; RF-DETR is more accurate.'],
 ['Measured AP gains','RF-DETR 640: +1.97 points\nMobileNet Soft-NMS: +0.97 points','Useful gains in their own protocols.\nCost and score cutoffs still matter.'],
 ['Loss supervision','Quality CE: −0.18 points\nRanking: +0.06 points','No convincing AP improvement.\nOrdering and geometry remain issues.'],
 ['Reduced-budget selection','Informed: +1.36 versus random\nChimpACT: −0.97 versus full','Better use of fewer updates.\nAccuracy/time safeguards unmet.'],
 ['Domain augmentation','Overall AP change: −0.49 to +0.07\nSelected real panels: +1 or +2 hits','Small targeted gains.\nNo broad winner established.']]
tree=summary.find('p:cSld/p:spTree',NS);oldframe=summary.find('.//p:graphicFrame',NS);tree.remove(oldframe);tree.append(table(deepcopy(table_template),summary_values,[260,440,460],[44]+[76]*5,16.5))
settext(summary_shapes['caveat'],'*RF-DETR uses the benchmark context-crop recipe. AP50:95 in %. Deltas in points. Protocols differ; repeatability is untested.')
settext(summary_shapes['decision'],'The generalisation gap remains unresolved. Retain measured gains as options and assess the final detector through the application.')
parts[summary_part]=xml(summary)
notes(summary_part,'Closing synthesis updated to include only work shown in this progression. Removed recording-balanced sampling (not in the current main deck). The smaller budget is fewer updates, not a demonstrated clean wall-clock saving. Augmentation real panels are selected small diagnostic sets. Single-seed comparisons do not establish statistical equivalence or repeatability. RF-DETR640 is a ChimpACT-only comparison, not the merged-data seven-model comparison. Soft-NMS +.97, loss−.18/+.06 and augmentation−.49/+.07 use unrounded differences from saved reports, so rounded display subtraction may differ by.01. The seven-model latency is detector-only common-machine FP32 batch1; different training recipes remain explicit. Sources: docs/detector_journey_audit/journey_records.json E07/E11/E12/E14/E16/E19/E20/E22–E25 and their underlying notebooks/reports.')
modified.append(dict(n=43,title='What the detector experiments established',reason='Rebuilt the synthesis around shown experiments, measured gains, incomplete budget preservation and limited augmentation benefits.',changes={'table':summary_values}))

future_part=SNAP[43]['part'];future=E.fromstring(parts[future_part]);f=shapes(future);tree=future.find('p:cSld/p:spTree',NS)
for name in ['Purpose label','Purpose body','Method label','Method body','Findings label','Findings body']:tree.remove(f[name])
future_values=[
 ['Next step','Why it follows from the results'],
 ['Choose by application need','RF-DETR remains more accurate. Compare it with deployed MobileNet through the same tracker and crop policy, including end-to-end runtime.'],
 ['Test Soft-NMS with the final model','Its gain was measured on the original control. The augmentation checkpoint plus Soft-NMS remains an untested combination.'],
 ['Separate remaining failure modes','Missing good boxes call for localisation/occlusion work. Good boxes lost later call for score/NMS work. Target the diagnosed mechanism.'],
 ['Freeze, then assess reserved footage','Use recordings not already used to choose changes. Previously reviewed external clips remain development evidence.']]
frame=table(deepcopy(table_template),future_values,[330,830],[44]+[96]*4,17)
frame.find('p:nvGraphicFramePr/p:cNvPr',NS).attrib.update(id='90',name='Next detector decisions');tree.append(frame)
settext(f['caveat'],'Proposed next steps. Detector AP, tracking quality and deployed behaviour performance require separate assessments.')
settext(f['decision'],'Demo deployment shows integration. Final accuracy and robustness claims need a frozen configuration and reserved-recording evaluation.')
parts[future_part]=xml(future)
notes(future_part,'Future-work slide is a decision framework, not a claim that a final model was reselected or another test has already run. User reports current demo deployment includes GroundingDINO, YOLO26n, RF-DETRSmall control and MobileNet overlap+appearance. The seven-model RF-DETRSmall metric69.14 belongs to the context-crop recipe, not necessarily the RF-DETR control served in the demo. Do not transfer that number to another checkpoint. No measured Soft-NMS-plus-augmentation combination is present. Validate score cutoff and runtime on development recordings before freezing. The46,604 reviewed external frames have already been inspected and informed discussion; do not rebrand them as untouched final-test footage. If no untouched recordings remain, report that limitation and repeatability checks rather than claim independent final-test performance. Missing geometry, suppression and real-occlusion robustness are separate research branches. Budget method needs stable-runtime measurement before an efficiency claim. No need for longer training simply to fill the future-work plan.')
modified.append(dict(n=44,title='Remaining decisions and future work',reason='Replaced generic research list with four evidence-based next decisions and a clear validation boundary.',changes={'table':future_values}))

changedparts={SNAP[r['n']-1]['part'] for r in modified}
for row in SNAP:
 if row['part'] not in changedparts:assert parts[row['part']]==original[row['part']],row['part']
qna=next(r['n'] for r in SNAP if r['texts'][0]=='Detector Q&A appendix')
for row in SNAP[qna-1:]:
 assert parts[row['part']]==original[row['part']]
 for r in E.fromstring(parts[relpath(row['part'])]):
  if r.get('Type').endswith('/notesSlide'):
   np=resolve(row['part'],r.get('Target'));assert parts[np]==original[np]
for name in original:
 if name.startswith('ppt/media/'):assert parts[name]==original[name]
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
review=[]
by_n={r['n']:r for r in modified}
for r in SNAP[:qna-1]:
 review.append(dict(n=r['n'],title=r['texts'][0],judgment='clarified' if r['n'] in by_n else 'coherent within stated protocol and evidence limits',detail=by_n[r['n']]['reason'] if r['n'] in by_n else 'Kept unchanged after reviewing its stated method, evidence, caveats and decision. Navigation and method-preview slides are descriptive rather than performance claims.'))
report=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),output=str(OUTPUT),slide_count=len(SNAP),reviewed_non_QA_slides=qna-1,modified=modified,review=review,QA_slides_and_notes_byte_preserved=True,all_existing_media_byte_preserved=True)
(DOC/'decision_review_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(dict(output=str(OUTPUT),slides=len(SNAP),reviewed=qna-1,modified=[r['n'] for r in modified],QA_preserved=True),indent=2))
