"""Replace the Q&A appendix; preserve every main slide and its speaker notes."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,posixpath,re,zipfile,xml.etree.ElementTree as E
from PIL import Image
from detector_qna_content import ITEMS,GROUPS,ROOT,DOC

SOURCE=DOC/'qna_baseline.pptx';OUTPUT=DOC/'detector_journey_with_new_qna.pptx'
SNAP=json.loads((DOC/'qna_source_snapshot.json').read_text(encoding='utf8'))
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for k,v in NS.items():E.register_namespace(k,v)
def tag(t):a,b=t.split(':');return '{'+NS[a]+'}'+b
def xml(e,default=None):
 if default:E.register_namespace('',default)
 return E.tostring(e,encoding='utf-8',xml_declaration=True)
def relpath(p):return posixpath.join(posixpath.dirname(p),'_rels',posixpath.basename(p)+'.rels')
def resolve(p,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(p),t))
def tx(e):return ''.join(t.text or '' for t in e.findall('.//a:t',NS))
def relation(id,kind,target):return E.Element('{'+REL+'}Relationship',Id=id,Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/'+kind,Target=target)
def settext(s,value,size=None,bold=None):
 body=s.find('p:txBody',NS)
 if body is None:body=s.find('a:txBody',NS)
 proto=body.find('a:p',NS);pp=deepcopy(proto.find('a:pPr',NS));rp=deepcopy(proto.find('a:r/a:rPr',NS))
 if rp is None:rp=E.Element(tag('a:rPr'))
 if size is not None:rp.set('sz',str(round(size*100)))
 if bold is not None:rp.set('b','1' if bold else '0')
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if pp is not None:p.append(deepcopy(pp))
  r=E.SubElement(p,tag('a:r'));r.append(deepcopy(rp));E.SubElement(r,tag('a:t')).text=line
def position(s,x,y,w,h):
 f=s.find('p:spPr/a:xfrm',NS)
 if f is None:f=s.find('p:xfrm',NS)
 f.find('a:off',NS).attrib.update(x=str(round(x*9525)),y=str(round(y*9525)));f.find('a:ext',NS).attrib.update(cx=str(round(w*9525)),cy=str(round(h*9525)))

with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
original=dict(parts)
assert SNAP[44]['texts'][0]=='Detector Q&A appendix'
main=SNAP[:44]
basepart=main[4]['part'];base=E.fromstring(parts[basepart]);styles={s.find('p:nvSpPr/p:cNvPr',NS).get('name'):s for s in base.findall('.//p:sp',NS)};picbase=base.find('.//p:pic',NS)
base_rels=E.fromstring(parts[relpath(basepart)]);layout=deepcopy(next(r for r in base_rels if r.get('Type').endswith('/slideLayout')))
note_base=resolve(basepart,next(r for r in base_rels if r.get('Type').endswith('/notesSlide')).get('Target'));note_template=E.fromstring(parts[note_base]);nr_template=E.fromstring(parts[relpath(note_base)])
table_template=E.fromstring(parts[main[42]['part']]).find('.//p:graphicFrame',NS)
maxslide=max(int(re.search(r'slide(\d+)\.xml$',p).group(1)) for p in parts if re.fullmatch(r'ppt/slides/slide\d+\.xml',p))
maxnote=max(int(re.search(r'notesSlide(\d+)\.xml$',p).group(1)) for p in parts if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',p))
pres=E.fromstring(parts['ppt/presentation.xml']);pr=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);lst=pres.find('p:sldIdLst',NS);oldids=list(lst);nextid=max(int(r.get('id')) for r in oldids)+1
for node in list(lst)[44:]:lst.remove(node)
main_rids={n.get(tag('r:id')) for n in lst}
for r in list(pr):
 if r.get('Type').endswith('/slide') and r.get('Id') not in main_rids:pr.remove(r)
ct=E.fromstring(parts['[Content_Types].xml'])
index_part=f'ppt/slides/slide{maxslide+1}.xml'
media_by_hash={hashlib.sha256(v).hexdigest():k for k,v in parts.items() if k.startswith('ppt/media/')}
manifests=[]

def make_root(title):
 root=deepcopy(base);root.find('p:cSld',NS).set('name',title);tree=root.find('p:cSld/p:spTree',NS)
 for e in list(tree):
  if e.tag not in [tag('p:nvGrpSpPr'),tag('p:grpSpPr')]:tree.remove(e)
 return root,tree
def addtext(tree,style,name,value,x,y,w,h,size=None,bold=None):
 s=deepcopy(styles[style]);cn=s.find('p:nvSpPr/p:cNvPr',NS);cn.attrib.update(id=str(len(tree)+10),name=name)
 for ch in list(cn):cn.remove(ch)
 settext(s,value,size,bold);position(s,x,y,w,h);tree.append(s);return s
def jump(shape,rels,target):
 rid='rIdJump'+str(len(rels)+1);rels.append(relation(rid,'slide',posixpath.relpath(target,'ppt/slides')))
 for run in shape.findall('.//a:rPr',NS):
  for old in list(run.findall('a:hlinkClick',NS)):run.remove(old)
  E.SubElement(run,tag('a:hlinkClick'),{tag('r:id'):rid,'action':'ppaction://hlinksldjump'})
def addpic(tree,rels,path,name,x,y,w,h,crop=None):
 path=Path(path);payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest();media=media_by_hash.get(digest)
 if media is None:
  media='ppt/media/qna_'+digest[:16]+path.suffix.lower();parts[media]=payload;media_by_hash[digest]=media
 with Image.open(path) as im:iw,ih=im.size
 ratio=(crop[2]-crop[0])/(crop[3]-crop[1]) if crop else iw/ih
 hh=min(h,w/ratio);ww=hh*ratio;s=deepcopy(picbase);cn=s.find('p:nvPicPr/p:cNvPr',NS);cn.attrib.update(id=str(len(tree)+10),name=name,descr=name+'; actual saved project evidence')
 for ch in list(cn):cn.remove(ch)
 position(s,x+(w-ww)/2,y+(h-hh)/2,ww,hh)
 fill=s.find('p:blipFill',NS)
 for cr in list(fill.findall('a:srcRect',NS)):fill.remove(cr)
 if crop is not None:
  x1,y1,x2,y2=crop
  fill.insert(1,E.Element(tag('a:srcRect'),l=str(round(100000*x1/iw)),t=str(round(100000*y1/ih)),r=str(round(100000*(1-x2/iw))),b=str(round(100000*(1-y2/ih)))))
 rid='rIdImage'+str(len(rels)+1);fill.find('a:blip',NS).set(tag('r:embed'),rid);rels.append(relation(rid,'image',posixpath.relpath(media,'ppt/slides')));tree.append(s)
def addtable(tree,values,x=60,y=260,w=1160,side=False):
 frame=deepcopy(table_template);frame.find('p:nvGraphicFramePr/p:cNvPr',NS).attrib.update(id=str(len(tree)+10),name='Evidence table')
 tab=frame.find('.//a:tbl',NS);oldrows=tab.findall('a:tr',NS);header=deepcopy(oldrows[0].find('a:tc',NS));body=deepcopy(oldrows[1].find('a:tc',NS))
 for row in oldrows:tab.remove(row)
 columns=len(values[0]);widths=([370,790] if columns==2 else [360,400,400] if columns==3 else [365,265,265,265])
 if side:widths=[250,110,110] if columns==3 else [190,280]
 if columns==4 and values[0][1]=='Count':widths=[380,120,330,330]
 grid=tab.find('a:tblGrid',NS);grid.clear()
 for cw in widths:E.SubElement(grid,tag('a:gridCol'),w=str(round(cw*w/sum(widths)*9525)))
 rowh=54 if len(values)>5 else 62
 if side:rowh=64
 heights=[46]+[rowh]*(len(values)-1)
 for i,vals in enumerate(values):
  tr=E.SubElement(tab,tag('a:tr'),h=str(heights[i]*9525))
  for j,value in enumerate(vals):
   cell=deepcopy(header if i==0 else body);settext(cell,value,16.5 if side else 17,bold=(i==0));cp=cell.find('a:tcPr',NS);cp.attrib.update(marL=str(8*9525),marR=str(6*9525),marT=str(3*9525),marB=str(3*9525),anchor='ctr');tr.append(cell)
  assert len(vals)==columns
 position(frame,x,y,w,sum(heights));tree.append(frame)
def store_slide(root,rels,k,title,notes):
 sp=f'ppt/slides/slide{maxslide+k+1}.xml';np=f'ppt/notesSlides/notesSlide{maxnote+k+1}.xml'
 rels.append(relation('rIdNotes','notesSlide',posixpath.relpath(np,'ppt/slides')))
 note=deepcopy(note_template);body=next(s for s in note.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body');settext(body,notes)
 nr=deepcopy(nr_template)
 for r in nr:
  if r.get('Type').endswith('/slide'):r.set('Target',posixpath.relpath(sp,'ppt/notesSlides'))
 parts[sp]=xml(root);parts[relpath(sp)]=xml(rels,REL);parts[np]=xml(note);parts[relpath(np)]=xml(nr,REL)
 for p,kind in [(sp,'slide'),(np,'notesSlide')]:ct.append(E.Element('{'+CT+'}Override',PartName='/'+p,ContentType='application/vnd.openxmlformats-officedocument.presentationml.'+kind+'+xml'))
 rid='rIdRebuiltQna'+str(k);pr.append(relation(rid,'slide',posixpath.relpath(sp,'ppt')));lst.append(E.Element(tag('p:sldId'),{'id':str(nextid+k),tag('r:id'):rid}))
 return sp
def newrels():
 rr=E.Element('{'+REL+'}Relationships');l=deepcopy(layout);l.set('Id','rIdLayout');rr.append(l);return rr

# Navigation replaces the old appendix divider.
title='Detector Q&A: questions and evidence';root,tree=make_root(title);rels=newrels()
addtext(tree,'title','title',title,60,34,1160,94)
addtext(tree,'Purpose body','intro','Click a topic to jump to its first question. Detailed sources and a short answer are in each slide’s notes.',60,137,1160,48,18)
for i,g in enumerate(GROUPS):
 x=60+(i%2)*600;y=198+(i//2)*157;target=f'ppt/slides/slide{maxslide+g["lo"]+1}.xml'
 shape=addtext(tree,'panel 0','topic '+str(i),g['title'],x,y,550,35,20);jump(shape,rels,target)
 addtext(tree,'Findings body','topic detail '+str(i),g['description'],x,y+42,550,57,17.5)
 shape=addtext(tree,'decision','topic jump '+str(i),f'Q{g["lo"]:02d}–Q{g["hi"]:02d}   (slides {45+g["lo"]}–{45+g["hi"]})',x,y+105,550,27,16);jump(shape,rels,target)
addtext(tree,'caveat','source scope','Main slides 1–44 and their brief scripts are preserved. Old Q&A slides are replaced, not appended.',60,672,1160,27)
addtext(tree,'section and slide','footer','Q&A index   45',60,704,1160,14)
store_slide(root,rels,0,title,'Q&A navigation. Click a topic heading or range to jump. Questions are based on the actual44main slides and local saved notebooks/reports. Question numbers are independent of the main-deck footer numbering. No new model training or inference is claimed. Original main-slide XML, embedded media and main speaker notes are preserved byte-for-byte.')
manifests.append(dict(n=45,q=0,title=title,part=index_part))

for d in ITEMS:
 q=d['q'];actual=45+q;root,tree=make_root(d['title']);rels=newrels()
 addtext(tree,'title','title',d['title'],60,34,1160,94)
 addtext(tree,'Findings label','answer label','Answer',60,145,1160,24)
 addtext(tree,'Purpose body','answer',d['answer'],60,180,1160,65,20)
 mode=d.get('mode','table')
 if mode=='table':addtable(tree,d['rows'])
 elif mode=='pair':
  for j,im in enumerate(d['images']):
   x=60+j*600;addtext(tree,'panel 0','panel '+str(j),im['label'],x,256,560,30,18)
   addpic(tree,rels,im['path'],im['label'],x,294,560,286,im.get('crop'))
 elif mode=='wide':addpic(tree,rels,d['images'][0]['path'],d['images'][0]['label'],60,251,1160,330)
 elif mode=='side':
  addtable(tree,d['rows'],x=60,y=270,w=470,side=True)
  addpic(tree,rels,d['images'][0]['path'],d['images'][0]['label'],580,258,640,323)
 else:raise ValueError(mode)
 addtext(tree,'Findings body','interpretation',d['explain'],60,594,1160,61,17.5)
 addtext(tree,'caveat','scope and caveat',d['caveat'],60,666,1160,31,12.5)
 addtext(tree,'section and slide','footer',f'Q&A Q{q:02d}   Slide {actual}   Related main slides: '+', '.join(map(str,d['main'])),60,704,920,14)
 back=addtext(tree,'section and slide','back to index','Back to Q&A index',1060,704,160,14);jump(back,rels,index_part)
 for im in d.get('images',[]):assert Path(im['path']).is_file()
 script=d['answer']+' '+d['explain']
 notes='SHORT ANSWER\n'+script+'\n\nSCOPE / CAUTION\n'+d['caveat']+'\n\nRELATED MAIN SLIDES\n'+', '.join(map(str,d['main']))+'\n\nSOURCE EVIDENCE\n'+'\n'.join(d['sources'])
 if d.get('rows'):notes+='\n\nDISPLAYED EVIDENCE\n'+'\n'.join(' | '.join(row) for row in d['rows'])
 if d.get('images'):notes+='\n\nFIGURE PROVENANCE\n'+'\n'.join(str(im['path'])+'; pixel crop '+str(im.get('crop','full saved figure')) for im in d['images'])
 sp=store_slide(root,rels,q,d['title'],notes)
 manifests.append(dict(n=actual,q=q,title=d['title'],part=sp,mode=mode,main=d['main'],sources=d['sources']))

parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(pr,REL);parts['[Content_Types].xml']=xml(ct,CT)
# Prune unreachable old appendix parts, following all native package relationships.
keep={'[Content_Types].xml'};pending=['']
while pending:
 owner=pending.pop();rp=relpath(owner) if owner else '_rels/.rels'
 if rp not in parts:continue
 keep.add(rp)
 for r in E.fromstring(parts[rp]):
  if r.get('TargetMode')=='External':continue
  target=resolve(owner,r.get('Target'))
  if target not in keep:keep.add(target);pending.append(target)
for e in list(ct):
 if e.tag.endswith('Override') and e.get('PartName').lstrip('/') not in keep:ct.remove(e)
parts['[Content_Types].xml']=xml(ct,CT)
for row in main:
 assert parts[row['part']]==original[row['part']],row['part']
 assert row['part'] in keep
 for r in E.fromstring(parts[relpath(row['part'])]):
  if r.get('Type').endswith('/notesSlide'):
   np=resolve(row['part'],r.get('Target'));assert parts[np]==original[np];assert np in keep
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
 for name in sorted(keep):z.writestr(name,parts[name])
content=[]
for d in ITEMS:
 row={k:v for k,v in d.items() if k!='images'}
 row['images']=[{**im,'path':str(im['path'])}for im in d.get('images',[])];content.append(row)
report=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),output=str(OUTPUT),main_slides=44,old_appendix_slides=len(SNAP)-44,new_questions=len(ITEMS),new_appendix_slides=len(manifests),final_slides=len(lst),main_slides_and_notes_byte_preserved=True,generated_slides=manifests)
(DOC/'qna_build_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
(DOC/'qna_content_manifest.json').write_text(json.dumps(content,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k!='generated_slides'},indent=2))
