"""Narrow edits to the latest user deck, with evidence from frozen predictions."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,posixpath,re,zipfile,xml.etree.ElementTree as E
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/detector_presentation'
OUT=DOC/'loss_edit_evidence';OUT.mkdir(exist_ok=True)
SOURCE=DOC/'latest_loss_edit_baseline.pptx'
DEST=DOC/'detector_journey_losses_and_confidence_evidence.pptx'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for k,v in NS.items():E.register_namespace(k,v)
def tag(k):p,n=k.split(':');return '{'+NS[p]+'}'+n
def xml(e,default=None):
 if default:E.register_namespace('',default)
 return E.tostring(e,encoding='utf-8',xml_declaration=True)
def tx(e):return ''.join(x.text or '' for x in e.findall('.//a:t',NS))
def rp(p):return posixpath.join(posixpath.dirname(p),'_rels',posixpath.basename(p)+'.rels')
def resolve(p,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(p),t))
def rel(id,kind,target):return E.Element('{'+REL+'}Relationship',Id=id,Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/'+kind,Target=target)
def settext(e,value,size=None):
 body=e.find('p:txBody',NS)
 if body is None:body=e.find('a:txBody',NS)
 p=body.find('a:p',NS);pp=deepcopy(p.find('a:pPr',NS));rr=deepcopy(p.find('a:r/a:rPr',NS))
 if rr is None:rr=E.Element(tag('a:rPr'))
 if size:rr.set('sz',str(round(size*100)))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if pp is not None:p.append(deepcopy(pp))
  r=E.SubElement(p,tag('a:r'));r.append(deepcopy(rr));E.SubElement(r,tag('a:t')).text=line
def position(e,x,y,w,h):
 f=e.find('p:spPr/a:xfrm',NS)
 if f is None:f=e.find('p:xfrm',NS)
 f.find('a:off',NS).attrib.update(x=str(round(x*9525)),y=str(round(y*9525)))
 f.find('a:ext',NS).attrib.update(cx=str(round(w*9525)),cy=str(round(h*9525)))
def shapes(root):return {s.find('p:nvSpPr/p:cNvPr',NS).get('name'):s for s in root.findall('.//p:sp',NS)}

with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
original=dict(parts)
pres=E.fromstring(parts['ppt/presentation.xml']);pr=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);byid={r.get('Id'):resolve('ppt/presentation.xml',r.get('Target')) for r in pr}
lst=pres.find('p:sldIdLst',NS);oldids=list(lst)
order=[byid[n.get(tag('r:id'))] for n in oldids]
titles={tx(E.fromstring(parts[p]).find('.//p:sp',NS)):p for p in order}
basepart=order[3];base=E.fromstring(parts[basepart]);styles=shapes(base);picbase=base.find('.//p:pic',NS)
base_rels=E.fromstring(parts[rp(basepart)])
layout=deepcopy(next(r for r in base_rels if r.get('Type').endswith('/slideLayout')))
note_source=resolve(basepart,next(r for r in base_rels if r.get('Type').endswith('/notesSlide')).get('Target'))
note_template=E.fromstring(parts[note_source]);note_rels=E.fromstring(parts[rp(note_source)])

def clear_slide(root,title):
 root.find('p:cSld',NS).set('name',title);tree=root.find('p:cSld/p:spTree',NS)
 for x in list(tree):
  if x.tag not in [tag('p:nvGrpSpPr'),tag('p:grpSpPr')]:tree.remove(x)
 return tree
def add(tree,style,name,value,x,y,w,h,size=None):
 s=deepcopy(styles[style]);cn=s.find('p:nvSpPr/p:cNvPr',NS);cn.attrib.update(id=str(len(tree)+10),name=name)
 for c in list(cn):cn.remove(c)
 settext(s,value,size);position(s,x,y,w,h);tree.append(s);return s
def append_notes(part,value):
 rr=E.fromstring(parts[rp(part)]);n=resolve(part,next(r for r in rr if r.get('Type').endswith('/notesSlide')).get('Target'))
 root=E.fromstring(parts[n]);body=next(s for s in root.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body')
 settext(body,tx(body)+'\n\n'+value);parts[n]=xml(root)

# Render only measured scientific annotations on unmodified source-image pixels.
candidate_data=json.loads((DOC/'confidence_candidates.json').read_text())
c=next(r for r in candidate_data['candidates'] if r['sample_id']=='panaf500_chimp__e6b2c8ec1e0da205a95533ac')
r=c['record'];photo=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'/f"{r['sample_id']}.jpg"
im=Image.open(photo).convert('RGB');assert im.size==(r['width'],r['height'])
assert candidate_data['identity']['checkpoint']=='17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d'
crop=(360,90,720,404);panels=[]
def dashed(draw,box,color,width=3,dash=10):
 x1,y1,x2,y2=box
 for x in range(round(x1),round(x2),dash*2):
  draw.line((x,y1,min(x+dash,x2),y1),fill=color,width=width);draw.line((x,y2,min(x+dash,x2),y2),fill=color,width=width)
 for y in range(round(y1),round(y2),dash*2):
  draw.line((x1,y,x1,min(y+dash,y2)),fill=color,width=width);draw.line((x2,y,x2,min(y+dash,y2)),fill=color,width=width)
for j,cutoff in enumerate([.5,.05]):
 panel=im.crop(crop).resize(((crop[2]-crop[0])*3,(crop[3]-crop[1])*3));d=ImageDraw.Draw(panel)
 def box(b):return [(b[0]-crop[0])*3,(b[1]-crop[1])*3,(b[2]-crop[0])*3,(b[3]-crop[1])*3]
 indices=[i for i,s in enumerate(r['scores']) if s>=cutoff]
 for i in indices:d.rectangle(box(r['pred_boxes'][i]),outline=('#00efff' if i==c['li'] else '#f238ce'),width=8)
 dashed(d,box(r['gt_boxes'][c['gt_index']]),'#ffb52e',5,23)
 path=OUT/f'confidence_{j+1}.png';panel.save(path);panels.append(path)
assert [i for i,s in enumerate(r['scores']) if s>=.5]==[0,1]
assert [i for i,s in enumerate(r['scores']) if s>=.05]==[0,1,2]
manifest={**c,'prediction_source':candidate_data['source'],'checkpoint':candidate_data['identity']['checkpoint'],'image':str(photo),'image_sha256':hashlib.sha256(photo.read_bytes()).hexdigest(),'crop':crop,'cutoffs':[.5,.05],'panels':[str(p) for p in panels]}
(OUT/'confidence_evidence.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')

# Companion image slide keeps the user's original aggregate evidence intact.
newtitle='Where candidates disappear: confidence filtering'
new=deepcopy(base);tree=clear_slide(new,newtitle)
add(tree,'title','title',newtitle,60,34,1160,94)
add(tree,'Purpose body','legend','Gold dashed: ground truth. Magenta: high-score boxes. Cyan: additional accurate box.',60,125,1160,28)
add(tree,'panel 0','panel 0','Confidence ≥ 0.50',60,164,560,28)
add(tree,'panel 0','panel 1','Confidence ≥ 0.05',660,164,560,28)
sid=max(int(re.search(r'slide(\d+)\.xml$',p).group(1)) for p in parts if re.fullmatch(r'ppt/slides/slide\d+\.xml',p))+1
nid=max(int(re.search(r'notesSlide(\d+)\.xml$',p).group(1)) for p in parts if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',p))+1
newpart=f'ppt/slides/slide{sid}.xml';notepart=f'ppt/notesSlides/notesSlide{nid}.xml'
rr=E.Element('{'+REL+'}Relationships');layout.set('Id','rId1');rr.append(layout);rr.append(rel('rId2','notesSlide',f'../notesSlides/notesSlide{nid}.xml'))
for j,path in enumerate(panels):
 pic=deepcopy(picbase);cn=pic.find('p:nvPicPr/p:cNvPr',NS);cn.attrib.update(id=str(60+j),name=f'Same frozen predictions, cutoff {j+1}',descr='Original control epoch 20. Same validation frame and native NMS outputs. Only the display cutoff changes.')
 for ch in list(cn):cn.remove(ch)
 w,h=Image.open(path).size;hh=318;ww=hh*w/h;position(pic,60+j*600+(560-ww)/2,202,ww,hh)
 fill=pic.find('p:blipFill',NS)
 for cr in list(fill.findall('a:srcRect',NS)):fill.remove(cr)
 fill.find('a:blip',NS).set(tag('r:embed'),f'rId{j+3}')
 media=f'confidence_evidence_{j+1}.png';rr.append(rel(f'rId{j+3}','image','../media/'+media));parts['ppt/media/'+media]=path.read_bytes();tree.append(pic)
add(tree,'Findings body','high readout','2 partial boxes: scores 0.909 and 0.816\nBest IoU with the chimp: 0.355',60,528,560,58)
add(tree,'Findings body','low readout','Adds score 0.062, IoU 0.879\nThe two high-score boxes remain.',660,528,560,58)
add(tree,'caveat','caveat','PanAf validation, frame 20. Original epoch-20 control. Identical crop and final NMS outputs. Selected illustration.',60,590,1160,24)
add(tree,'Decision label','Findings label','Finding and implication',60,625,1160,23)
add(tree,'decision','decision','An accurate box exists but has a low score. This supports investigating score quality. Lowering the cutoff also retains poorer boxes.',60,651,1160,47)
add(tree,'section and slide','section and slide','Progression   00',60,704,1160,14)
parts[newpart]=xml(new);parts[rp(newpart)]=xml(rr,REL)
note=deepcopy(note_template);body=next(s for s in note.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body')
settext(body,'Outcome-selected mechanism example, not an AP estimate or prevalence estimate. All final post-NMS predictions at each displayed cutoff are drawn (2 at .50; 3 at .05). No box is fabricated or recomputed. Same model weights, image, crop and NMS. The new box survives native NMS already. Thus lowering the display cutoff actually reveals it. The example supports confidence filtering only; it does not illustrate a suppressed box being restored. IoU is against the only GT chimp. Best high-cutoff IoU .355199; added low-cutoff box .878888, score .061727. Native output scores .909363 and .816024.\nVideo: '+r['video_id']+' frame '+str(r['centre_frame'])+'\nSample: '+r['sample_id']+'\nCheckpoint SHA256: '+manifest['checkpoint']+'\nPrediction cache: '+candidate_data['source']+'\nExact coordinates, crop and image hash: docs/detector_presentation/loss_edit_evidence/confidence_evidence.json')
nr=deepcopy(note_rels)
for n in nr:
 if n.get('Type').endswith('/slide'):n.set('Target',f'../slides/slide{sid}.xml')
parts[notepart]=xml(note);parts[rp(notepart)]=xml(nr,REL)
ct=E.fromstring(parts['[Content_Types].xml'])
for part,ctype in [(newpart,'slide'),(notepart,'notesSlide')]:ct.append(E.Element('{'+CT+'}Override',PartName='/'+part,ContentType='application/vnd.openxmlformats-officedocument.presentationml.'+ctype+'+xml'))
rid='rIdConfidenceEvidence';pr.append(rel(rid,'slide',f'slides/slide{sid}.xml'));node=E.Element(tag('p:sldId'),{'id':str(max(int(n.get('id')) for n in oldids)+1),tag('r:id'):rid})
anchor=titles['Where do accurate candidates disappear?'];idx=order.index(anchor)+1;lst.insert(idx,node);order.insert(idx,newpart)

# Loss slides: editable equations and a smaller result table.
edits={
 'Quality-aware classification targets':dict(
  purpose='Hypothesis: refined-box IoU targets can align chimp confidence with localisation quality.',
  before='L_cls = −[y log(p) + (1−y) log(1−p)]',
  beforedef='y = 1 for foreground, 0 for background',
  after='L_cls = −[q log(p) + (1−q) log(1−p)]',
  afterdef='q = detached IoU(refined box, assigned GT)\nfor foreground; q = 0 for background.',
  method='p is the chimp softmax probability. Average over sampled RoIs. Other native losses and training settings stay unchanged.',
  result=[['Model','AP50:95','AR100'],['Control','46.11%','54.18%'],['Quality CE','45.93%','54.08%']],
  finding='AP falls 0.18 points. Soft targets weaken the positive-class push, and assigned GT can disagree with refined-box quality.',
  decision='Preserve native CE in the next experiment, then add a separate ranking penalty.',
  notes='Verified implementation: notebooks/video_pipeline/mobilenet_boxquality.py, quality_ce_loss and assigned_quality. Binary softmax CE is equivalent to the two-class log_softmax implementation. p is the foreground softmax probability. q is IoU of the clipped, detached class-specific refined box against the ORIGINAL assigned GT for native-positive RoIs, and zero for background. The mean is over all sampled RoIs. No gradient through q or decoded geometry. Only loss_classifier changes; RPN objectness/regression and RoI regression remain native. Same original initialization/data/sampler/training recipe. Fresh sampler probes reveal a mechanism, not a reconstruction of historical training RoIs.'),
 'Promotion-only ranking supervision':dict(
  purpose='Hypothesis: promote the tighter box while preserving native classification supervision.',
  before='L = L_native',beforedef='',
  after='L = L_native + λ L_rank',
  rank='L_rank = mean[max(0, 0.2 + sg(s⁻) − s⁺)]',
  afterdef='s⁺: tight-box logit margin; s⁻: loose-box margin\nsg stops the ranking gradient through s⁻.',
  method='Eligible overlapping pairs for the same animal. λ = 0 for epochs 1–2, 0.01 at epoch 3, then 0.02. Native losses stay active.',
  result=[['Epoch 20','AP50:95','AR100'],['Control','46.11%','54.18%'],['Ranking','46.16%','54.74%']],
  finding='AR100 gains 0.56 points. AP gains only 0.06 points before rounding. Recording fit gaps persist.',
  decision='Investigate score ordering and loss coverage before further weight or epoch sweeps.',
  notes='Verified implementation: notebooks/video_pipeline/mobilenet_ranking_experiment.py, promotion_loss and loss_weight. L_native is the sum of original RPN objectness, RPN box regression, RoI hard classification CE and RoI box regression. s is chimp logit minus background logit, not probability. The tight score receives ranking gradient; the loose score is detached only for this auxiliary term and still receives native-loss gradients. Eligibility: RPN-origin sampled native foreground, refined-best GT agrees with original assigned GT, quality at least .50; tight box at least .75; quality gap at least .10; same assigned GT and mutual refined box IoU above native NMS threshold. Select tightest eligible box and highest-score eligible poorer competitor. Detached geometry/quality. Average hinge over eligible GT pairs per image, then average all images (including pair-free zero). lambda schedule epochs1/2=0,3=.01,4+=.02. Start from original generic pretrained initialization, original native sampler/augmentation/optimizer, full 25-epoch comparison with original validation and selection policy. Original per-source AP values: ChimpACT38.55/38.55, PanAf53.66/53.77. Source mean displayed46.11/46.16; unrounded difference rounds to+.06. Source mean AR10054.18/54.74. Lambda maximum .02; hinge margin .2.')}
changed=[]
for title,d in edits.items():
 part=titles[title];root=E.fromstring(parts[part]);old_table=deepcopy(root.find('.//p:graphicFrame',NS));tree=clear_slide(root,title)
 add(tree,'title','title',title,60,34,1160,94)
 add(tree,'Purpose body','hypothesis',d['purpose'],60,133,1160,50)
 add(tree,'Findings label','before label','Before',60,201,660,24)
 add(tree,'Findings body','before equation',d['before'],60,236,670,42,22)
 if d['beforedef']:add(tree,'Method body','before definition',d['beforedef'],60,281,660,30,16.5)
 add(tree,'Findings label','after label','After',60,330 if 'rank' not in d else 304,660,24)
 add(tree,'Findings body','after equation',d['after'],60,365 if 'rank' not in d else 339,670,42,22)
 if 'rank' in d:add(tree,'Findings body','ranking equation',d['rank'],60,389,680,42,20)
 add(tree,'Method body','target definition',d['afterdef'],60,414 if 'rank' not in d else 438,660,65,16.5)
 add(tree,'Method body','method',d['method'],60,501 if 'rank' not in d else 514,660,70,17)
 # Preserve the native table's formatting while reducing to source-mean metrics.
 table=old_table.find('.//a:tbl',NS);rowtemplates=table.findall('a:tr',NS)
 for tr in list(rowtemplates):table.remove(tr)
 grid=table.find('a:tblGrid',NS)
 for col,w in zip(grid,[210,115,115]):col.set('w',str(w*9525))
 for i,vals in enumerate(d['result']):
  tr=deepcopy(rowtemplates[0 if i==0 else min(i,len(rowtemplates)-1)]);tr.set('h',str(49*9525))
  for cell,value in zip(tr.findall('a:tc',NS),vals):
   settext(cell,value,16.5)
   cp=cell.find('a:tcPr',NS)
   if cp is not None:cp.attrib.update(marL='57150',marR='38100',marT='38100',marB='38100')
  table.append(tr)
 position(old_table,780,201,440,147);tree.append(old_table)
 add(tree,'Findings label','Findings label','Findings',780,382,440,24)
 add(tree,'Findings body','Findings body',d['finding'],780,416,440,135,17.5)
 add(tree,'caveat','scope','Source-mean validation metrics. Formulas show the changed term; implementation details are in the speaker notes.',60,588,1160,26)
 add(tree,'Decision label','Decision label','Decision',60,625,1160,23)
 add(tree,'decision','decision',d['decision'],60,651,1160,47)
 add(tree,'section and slide','section and slide','Progression   00',60,704,1160,14)
 parts[part]=xml(root);append_notes(part,d['notes']);changed.append(part)

# Only folio text changes on unrelated user slides.
untouched_count=0
for n,part in enumerate(order,1):
 root=E.fromstring(parts[part])
 for sp in root.findall('.//p:sp',NS):
  if re.fullmatch(r'(Progression|Q&A|Metrics|Navigation)\s+\d+',tx(sp)):settext(sp,tx(sp).split()[0]+'   '+str(n).zfill(2))
 parts[part]=xml(root)
 if part in original and part not in changed:
  oldroot=E.fromstring(original[part]);oldsp=oldroot.findall('.//p:sp',NS);newsp=root.findall('.//p:sp',NS)
  assert len(oldsp)==len(newsp)
  for a,b in zip(oldsp,newsp):
   if re.fullmatch(r'(Progression|Q&A|Metrics|Navigation)\s+\d+',tx(a)):settext(a,tx(b))
  assert E.tostring(oldroot)==E.tostring(root),part
  untouched_count+=1
parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(pr,REL);parts['[Content_Types].xml']=xml(ct,CT)
with zipfile.ZipFile(DEST,'w',zipfile.ZIP_DEFLATED) as z:
 for n,data in parts.items():z.writestr(n,data)
report=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),output=str(DEST),slide_count=len(order),edited_slides=[dict(n=order.index(p)+1,part=p,title=next(t for t,q in titles.items() if q==p)) for p in changed],new_slide=dict(n=order.index(newpart)+1,part=newpart,title=newtitle),unrelated_slides_preserved_except_folios=untouched_count)
(OUT/'edit_report.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
