"""Insert evidence into the latest user-edited deck; preserve its slide bodies."""
from pathlib import Path
from copy import deepcopy
import json,re,zipfile,posixpath,xml.etree.ElementTree as E
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation';DIR=DOC/'journey_image_evidence'
snapshot=json.loads((DOC/'latest_user_source_snapshot.json').read_text(encoding='utf8'))
SOURCE=ROOT/snapshot['source'];OUTPUT=DOC/'detector_journey_with_image_evidence.pptx'
evidence=json.loads((DIR/'final_evidence.json').read_text(encoding='utf8'));review=json.loads((DOC/'review_assets/evidence.json').read_text(encoding='utf8'))
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'};REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for prefix,uri in NS.items():E.register_namespace(prefix,uri)
def tag(k):p,n=k.split(':');return '{'+NS[p]+'}'+n
def xml(e,default=None):
 if default:E.register_namespace('',default)
 return E.tostring(e,encoding='utf-8',xml_declaration=True)
def text(e):return ''.join(t.text or '' for t in e.findall('.//a:t',NS))
def settext(e,value):
 body=e.find('p:txBody',NS)
 if body is None:body=e.find('a:txBody',NS)
 template=body.find('a:p',NS);ppr=deepcopy(template.find('a:pPr',NS));rpr=deepcopy(template.find('a:r/a:rPr',NS))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if ppr is not None:p.append(deepcopy(ppr))
  run=E.SubElement(p,tag('a:r'))
  if rpr is not None:run.append(deepcopy(rpr))
  E.SubElement(run,tag('a:t')).text=line
def relpath(part):return posixpath.join(posixpath.dirname(part),'_rels',posixpath.basename(part)+'.rels')
def resolve(part,target):return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part),target))
def newrel(id,type,target):return E.Element('{'+REL+'}Relationship',dict(Id=id,Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/'+type,Target=target))
def imageinfo(path,label,readout):
 with Image.open(path) as im:w,h=im.size
 return dict(path=str(path),width=w,height=h,label=label,readout=readout)
additions=[]
def pair(anchor,title,legend,panels,finding,decision,notes):
 additions.append(dict(anchor=anchor,title=title,legend=legend,panels=panels,finding=finding,decision=decision,notes=notes))
external_anchor='External evaluation and the generalisation gap'
for i,row in enumerate(evidence['external']):
 rec=row['record'];count=len(rec['gt_boxes']);gt,pred=row['panels'];sid=rec['sample_id']
 if i==0:
  title='ChimpBehave: missed animals at the fixed cutoff';readout='0/3 found; 0 unmatched predictions\nHighest output score: 0.421'
  finding='No output survives confidence .5 here. Lower-scored candidates exist; this is an operating-point miss.'
  decision='Use the full 46,604-frame evaluation for overall conclusions. Selected cases illustrate failure modes.'
 else:
  title='ChimpBehave: coverage can hide loose boxes';readout='2/2 found at IoU .5; 1/2 at IoU .75\n0 unmatched predictions'
  finding='Both chimps are detected at IoU .5, but only one box meets the tighter IoU .75 criterion.'
  decision='Separate detection coverage from box quality when investigating external transfer.'
 pair(external_anchor,title,'Green: human-verified GT. Cyan: matched prediction. Magenta: unmatched prediction. Same image pixels.',
   [{**gt,'label':row['reviewer']+': human-verified GT','readout':f'{count} annotated chimps'}, {**pred,'label':'Frozen control predictions (score ≥ .5)','readout':readout}],finding,decision,
   'Selected after reviewing saved outcomes; illustrative, not a frequency or independent-test estimate. Native GT unchanged. Every visible chimp was user-confirmed checked. Frozen original epoch-20 MobileNet control. One-to-one IoU-first geometric matching at confidence .5/IoU .5; tight check .75. The AP aggregate sweeps scores, whereas these pictures use a fixed .5 cutoff.\nSample: '+sid+'\nReviewer: '+row['reviewer']+'\nParent video frame: '+str(row['parent_frame'])+'\nImage SHA256: '+row['image_sha256']+'\nSources: notebooks/work/mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1/external_manifest.csv and predictions/external/*.json\nExact frozen record and box coordinates: docs/detector_presentation/journey_image_evidence/final_evidence.json')
r=evidence['soft']
pair('Soft-NMS: a change without retraining','Soft-NMS preserves a tighter existing box',
 'Orange: focus GT. Cyan dashed: retained box. Focus-target crops; same model weights and image.',
 [{**r['panels'][0],'label':'Hard NMS (control)','readout':f"Best retained IoU {r['hard_iou']:.3f}\nScore {r['hard_score']:.3f}"},{**r['panels'][1],'label':'Linear Soft-NMS','readout':f"Best retained IoU {r['soft_iou']:.3f}\nScore {r['soft_score']:.3f}"}],
 'Soft-NMS retains a tighter box. Its score (.057) remains below the .5 demo cutoff.',
 'Selection can improve localisation without retraining. Fixed-cutoff recall still needs a separate check.',
 'Outcome-selected mechanism illustration, not AP or frequency evidence. Only focus GT and the highest-IoU retained focus box are drawn. Both comparisons use saved AP score floor .001. Coordinates are not refined by Soft-NMS; it changes selection/scores.\nSample: '+r['sample_id']+' GT '+str(r['gt_index'])+'\nSource: notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/mobilenet_stage_diagnostic_v1/00ac7ea0df42c0d8/soft_nms_control_v1/c0a99c4ff6322727/predictions/{native_hard_nms,soft_linear}.json\nExact boxes, scores and crop: docs/detector_presentation/journey_image_evidence/final_evidence.json')
pair('Is enough training-frame redundancy present?','Similar frames can retain useful pose variation',
 'Previously reviewed PanAf pair grouped by the strict similarity rule. Original pixels, enlarged animal crops.',
 [imageinfo(review['redundancy']['paths'][0],'Retained anchor: frame 80','Same recording and scene'),imageinfo(review['redundancy']['paths'][1],'Candidate omitted: frame 100','0.833 seconds later')],
 'The scene is similar, but the chimp lowers its head and changes face visibility.',
 'Test selection against reduced random sampling. Descriptor similarity does not prove equal training value.',
 'Previously reviewed borderline example, not a population estimate.\nSource: '+review['redundancy']['source']+'\nNative frames 80/100 in PanAf mgrTSyPHke. See inventory report visual_examples.csv and frame_inventory.csv indices 18534/18536.')
for arm,title,readout,finding,decision in [
 ('obstruction','Obstruction augmentation: what the code adds','5.6% target-box coverage in this preview','A modest branch-style cover preserves the annotated animal extent.','Check real obstruction separately; this preview demonstrates the transform, not model improvement.'),
 ('lighting','Lighting augmentation: what the code changes','Uneven shading and exposure','Brightness varies across the image; box geometry and animal count remain unchanged.','Compare dim conditions with ordinary scenes to check for benefits and trade-offs.')]:
 paths=review[arm+'_preview']['paths']
 pair('Augmentation exposure and safety',title,'Shared-code demonstration on training data. Cyan: original training GT. These are transform previews.',
 [imageinfo(paths[0],'Original + shared flip','Original training image'),imageinfo(paths[1],arm.capitalize()+' transform',readout)],finding,decision,
 'Actual shared augmentation code preview on training data, not an AI illustration or a literal recorded batch from the friends’ historical runs. The transform demonstration does not establish detection improvement. No exposure adjustment was added for presentation.\nSource: '+review[arm+'_preview']['source'])
for sid,arm,title,finding,decision in [
 ('R007_real','obstruction','Real obstruction: a recovered detection','The obstruction model raises the score above .5, recovering this partly hidden target.','This local gain coexists with a 0.49-point overall AP loss for the obstruction model.'),
 ('R009_real','lighting','Real low light: a recovered detection','The control already has a plausible low-score box. Lighting training raises its confidence.','Interpret this alongside the panel’s 7/16 to 9/16 hits; one example cannot establish a broad gain.'),
 ('R026_real','chimp_overlap','Real overlap: a regression remains','The overlap model gives a looser box with a score below .5. This scene also contains a log.','Keep regressions visible. This mixed scene cannot isolate overlap as the sole cause.')]:
 rows=review[sid]['comparisons'];labels=['Original control',{'obstruction':'Obstruction model','lighting':'Lighting model','chimp_overlap':'Overlap + appearance'}[arm]]
 pair('Real examples: gains and a regression',title,'Orange: target GT. Green: qualifying detection. Grey dashed: retained box below the .5 score cutoff.',
 [imageinfo(x['path'],label,f"Score {x['score']:.3f}, IoU {x['IoU']:.3f}\n"+('Qualifying detection' if x['qualifying'] else 'Below confidence cutoff .50')) for x,label in zip(rows,labels)],finding,decision,
 'Enlarged version of one case in the existing six-panel summary. Outcome-selected illustration, not frequency evidence. Same image pixels, same crop, no brightness/contrast enhancement. Match against all frame GT at score .5 and IoU .5. R007 includes frame-edge truncation; R026 includes overlap plus log.\nSample: '+sid+'\nSources: notebooks/work2/aug_test/aba6c64a63/predictions and documentation/compact_real_case_evidence.json\nExact selected boxes and image crops: docs/detector_presentation/review_assets/evidence.json')

with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
template_part=snapshot['slides'][3]['part'];base=E.fromstring(parts[template_part]);base_shapes={x.find('p:nvSpPr/p:cNvPr',NS).attrib['name']:x for x in base.findall('.//p:sp',NS)};base_pic=base.find('.//p:pic',NS);base_rel=E.fromstring(parts[relpath(template_part)])
layout_rel=next(x for x in base_rel if x.attrib['Type'].endswith('/slideLayout'));old_notes=resolve(template_part,next(x for x in base_rel if x.attrib['Type'].endswith('/notesSlide')).attrib['Target']);note_template=E.fromstring(parts[old_notes]);note_rel_template=E.fromstring(parts[relpath(old_notes)])
max_slide=max(int(re.search(r'slide(\d+)\.xml$',n).group(1)) for n in parts if re.fullmatch(r'ppt/slides/slide\d+\.xml',n));max_note=max(int(re.search(r'notesSlide(\d+)\.xml$',n).group(1)) for n in parts if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n))
pres=E.fromstring(parts['ppt/presentation.xml']);pres_rel=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);lst=pres.find('p:sldIdLst',NS);old_ids=list(lst);next_sid=max(int(x.attrib['id']) for x in old_ids)+1;ct=E.fromstring(parts['[Content_Types].xml']);new_by_anchor={};new_parts=[]
def position(node,x,y,w,h,picture=False):
 xf=node.find('p:spPr/a:xfrm',NS);xf.find('a:off',NS).attrib.update(x=str(round(x*9525)),y=str(round(y*9525)));xf.find('a:ext',NS).attrib.update(cx=str(round(w*9525)),cy=str(round(h*9525)))
def clean_id(node,id,name,picture=False):
 cn=node.find('p:nvPicPr/p:cNvPr' if picture else 'p:nvSpPr/p:cNvPr',NS);cn.attrib.update(id=str(id),name=name)
 for child in list(cn):cn.remove(child)
def make_slide(d,k):
 slide=deepcopy(base);c=slide.find('p:cSld',NS);c.set('name',d['title']);tree=c.find('p:spTree',NS)
 for e in list(tree):
  if e.tag not in [tag('p:nvGrpSpPr'),tag('p:grpSpPr')]:tree.remove(e)
 counter=2
 def add(style,name,value,x,y,w,h):
  nonlocal counter
  node=deepcopy(base_shapes[style]);clean_id(node,counter,name);counter+=1;settext(node,value);position(node,x,y,w,h);tree.append(node)
 add('title','title',d['title'],60,34,1160,94)
 add('Purpose body','legend',d['legend'],60,125,1160,28)
 rels=E.Element('{'+REL+'}Relationships');rels.append(deepcopy(layout_rel));rels[-1].set('Id','rId1')
 note_id=max_note+k+1;slide_id=max_slide+k+1;slide_part=f'ppt/slides/slide{slide_id}.xml';note_part=f'ppt/notesSlides/notesSlide{note_id}.xml';rels.append(newrel('rId2','notesSlide',f'../notesSlides/notesSlide{note_id}.xml'))
 for j,panel in enumerate(d['panels']):
  x=60+j*600;add('panel 0',f'panel {j}',panel['label'],x,158,560,28);ratio=panel['width']/panel['height'];hh=min(318,560/ratio);ww=hh*ratio
  pic=deepcopy(base_pic);clean_id(pic,counter,'Evidence '+panel['label'],True);counter+=1;pic.find('p:nvPicPr/p:cNvPr',NS).set('descr',d['title']+' '+panel['label']);position(pic,x+(560-ww)/2,187+(318-hh)/2,ww,hh,True)
  fill=pic.find('p:blipFill',NS)
  for crop in list(fill.findall('a:srcRect',NS)):fill.remove(crop)
  media=f'journey_evidence_{k+1}_{j+1}.png';rid=f'rId{j+3}';fill.find('a:blip',NS).set(tag('r:embed'),rid);rels.append(newrel(rid,'image','../media/'+media));parts['ppt/media/'+media]=Path(panel['path']).read_bytes();tree.append(pic)
  add('Findings body',f'readout {j}',panel['readout'],x,510,560,53)
 add('Findings label','Findings label','Findings',60,565,1160,24);add('Findings body','Findings body',d['finding'],60,596,1160,26)
 add('Decision label','Decision label','Decision',60,625,1160,21);add('decision','decision',d['decision'],60,651,1160,47);add('section and slide','section and slide','Progression   00',60,704,1160,14)
 note=deepcopy(note_template)
 body=next(x for x in note.findall('.//p:sp',NS) if (x.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and x.find('p:nvSpPr/p:nvPr/p:ph',NS).attrib.get('type')=='body'))
 settext(body,d['notes'])
 nr=deepcopy(note_rel_template)
 for r in nr:
  if r.attrib['Type'].endswith('/slide'):r.set('Target',f'../slides/slide{slide_id}.xml')
 parts[slide_part]=xml(slide);parts[relpath(slide_part)]=xml(rels,REL);parts[note_part]=xml(note);parts[relpath(note_part)]=xml(nr,REL)
 ct.append(E.Element('{'+CT+'}Override',PartName='/'+slide_part,ContentType='application/vnd.openxmlformats-officedocument.presentationml.slide+xml'));ct.append(E.Element('{'+CT+'}Override',PartName='/'+note_part,ContentType='application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml'))
 rid=f'rIdJourneyEvidence{k+1}';pres_rel.append(newrel(rid,'slide',f'slides/slide{slide_id}.xml'));idnode=E.Element(tag('p:sldId'),{'id':str(next_sid+k),tag('r:id'):rid});d['part']=slide_part;new_parts.append(slide_part);return idnode
for k,d in enumerate(additions):new_by_anchor.setdefault(d['anchor'],[]).append((d,make_slide(d,k)))
for x in list(lst):lst.remove(x)
ordered=[]
for old,row in zip(old_ids,snapshot['slides']):
 lst.append(old);ordered.append(dict(old_n=row['n'],title=row['texts'][0],part=row['part']))
 for d,node in new_by_anchor.get(row['texts'][0],[]):lst.append(node);ordered.append(dict(old_n=None,title=d['title'],part=d['part']))
assert len(ordered)==len(snapshot['slides'])+9
# Improve the two existing mechanism images while retaining their edited prose.
image_replacements={
 'Sampling postmortem: a tighter box loses':('sampling_replacement','Gold: focus GT. Cyan: tight candidate. Magenta: surviving box. Left: original; right: balanced, epoch 12.'),
 'Ranking still leaves accurate boxes below competitors':('ranking_replacement','Gold: focus GT. Cyan: tight candidate. Magenta: suppressing competitor. Left: control; right: ranking.')}
modified_originals=[]
for n,row in enumerate(ordered,1):
 root=E.fromstring(parts[row['part']]);shapes=root.findall('.//p:sp',NS)
 for shape in shapes:
  if re.fullmatch(r'(Progression|Q&A|Metrics|Navigation)\s+\d+',text(shape)):
   stage=text(shape).split()[0];settext(shape,stage+'   '+str(n).zfill(2))
 if row['title'] in image_replacements:
  key,caption=image_replacements[row['title']];pic=root.find('.//p:pic',NS);rp=relpath(row['part']);rels=E.fromstring(parts[rp]);rid=pic.find('p:blipFill/a:blip',NS).attrib[tag('r:embed')];newname=key+'_journey.png';Path(evidence[key]['path']).is_file() or (_ for _ in ()).throw(ValueError(key));parts['ppt/media/'+newname]=Path(evidence[key]['path']).read_bytes();next(x for x in rels if x.attrib['Id']==rid).set('Target','../media/'+newname)
  fill=pic.find('p:blipFill',NS)
  for crop in list(fill.findall('a:srcRect',NS)):fill.remove(crop)
  x,y,w,h=55,148,790,425
  with Image.open(evidence[key]['path']) as im:ratio=im.width/im.height
  hh=min(h,w/ratio);ww=hh*ratio;position(pic,x+(w-ww)/2,y+(h-hh)/2,ww,hh,True)
  cap=next(x for x in shapes if x.find('p:nvSpPr/p:cNvPr',NS).attrib.get('name')=='caveat');settext(cap,caption);parts[rp]=xml(rels,REL);modified_originals.append(row['part'])
 parts[row['part']]=xml(root)
 # Verify user-edited slide wording, except the two updated image legends and folios.
 if row['old_n']:
  old=snapshot['slides'][row['old_n']-1]['texts'];new=[text(x) for x in root.findall('.//p:sp',NS)]
  norm=lambda t:[v for v in t if not re.fullmatch(r'(Progression|Q&A|Metrics|Navigation)\s+\d+',v)]
  if row['part'] not in modified_originals:assert norm(old)==norm(new),row['title']
  else:
   origcap=next(v for v in old if v.startswith(('Gold dashed:','Top: control.')));assert [v for v in norm(old) if v!=origcap]==[v for v in norm(new) if v!=image_replacements[row['title']][1]],row['title']
parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(pres_rel,REL);parts['[Content_Types].xml']=xml(ct,CT)
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
report=dict(source=str(SOURCE),source_sha256=snapshot['sha256'],output=str(OUTPUT),original_slides=len(snapshot['slides']),final_slides=len(ordered),added_slides=[dict(n=i+1,title=r['title']) for i,r in enumerate(ordered) if r['old_n'] is None],original_prose_preserved=True,updated_image_parts=modified_originals,order=ordered,source_evidence=str(DIR/'final_evidence.json'))
(DIR/'insertion_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8');(DIR/'new_slides_manifest.json').write_text(json.dumps(additions,indent=2,ensure_ascii=False),encoding='utf8');print(json.dumps({k:v for k,v in report.items() if k not in ['order']},ensure_ascii=True))
