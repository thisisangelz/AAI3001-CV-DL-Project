"""One concise, editable augmentation design/exposure slide in the user's style."""
from pathlib import Path
from copy import deepcopy
import zipfile,json,posixpath,xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation'
SRC=DOC/'latest_user_source_copy.pptx';OUT=DOC/'augmentation_study_combined.pptx'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'};REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for k,v in NS.items():E.register_namespace(k,v)
def tag(k):p,n=k.split(':');return '{'+NS[p]+'}'+n
def xml(e,default=None):
 if default:E.register_namespace('',default)
 return E.tostring(e,encoding='utf-8',xml_declaration=True)
def txt(s):return ''.join(t.text or '' for t in s.findall('.//a:t',NS))
def settext(s,value):
 body=s.find('p:txBody',NS)
 if body is None:body=s.find('a:txBody',NS)
 p=body.find('a:p',NS);ppr=deepcopy(p.find('a:pPr',NS));rpr=deepcopy(p.find('a:r/a:rPr',NS))
 for child in list(body.findall('a:p',NS)):body.remove(child)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if ppr is not None:p.append(deepcopy(ppr))
  run=E.SubElement(p,tag('a:r'))
  if rpr is not None:run.append(deepcopy(rpr))
  E.SubElement(run,tag('a:t')).text=line
def pos(shape,x,y,w,h):
 xf=shape.find('p:spPr/a:xfrm',NS);xf.find('a:off',NS).attrib.update(x=str(x*9525),y=str(y*9525));xf.find('a:ext',NS).attrib.update(cx=str(w*9525),cy=str(h*9525))
with zipfile.ZipFile(SRC) as z:parts={n:z.read(n) for n in z.namelist()}
snapshot=json.loads((DOC/'latest_user_source_snapshot.json').read_text(encoding='utf8'));part=next(r['part'] for r in snapshot['slides'] if r['texts'][0]=='Domain-specific augmentation study');s=E.fromstring(parts[part]);shapes={x.find('p:nvSpPr/p:cNvPr',NS).attrib['name']:x for x in s.findall('.//p:sp',NS)}
settext(shapes['Purpose body'],'Test zoo-relevant obstruction, lighting and overlap augmentation using the original training budget.')
pos(shapes['Purpose label'],60,128,1160,24);pos(shapes['Purpose body'],60,159,1160,45)
values=[['Training arm','Difficulty introduced','Applied training draws'],['Obstruction','Branch / foliage-style cover','23.7%'],['Lighting','Uneven shade and exposure','30.0%'],['Overlap + appearance','TRAIN-derived chimp paste\n+ mild appearance changes','Paste: 14.8%\nAppearance: 30.0%']]
table=s.find('.//a:tbl',NS);rows=table.findall('a:tr',NS);header=deepcopy(rows[0].findall('a:tc',NS)[0]);cell=deepcopy(rows[1].findall('a:tc',NS)[0]);grid=table.find('a:tblGrid',NS);grid.clear()
for width in [300,480,380]:E.SubElement(grid,tag('a:gridCol'),w=str(width*9525))
for r in rows:table.remove(r)
heights=[44,60,60,78]
for i,row in enumerate(values):
 tr=E.SubElement(table,tag('a:tr'),h=str(heights[i]*9525))
 for value in row:
  tc=deepcopy(header if i==0 else cell);settext(tc,value);pr=tc.find('a:tcPr',NS)
  if pr is None:pr=E.SubElement(tc,tag('a:tcPr'))
  for k,v in [('marL',7),('marR',7),('marT',2),('marB',2)]:pr.set(k,str(v*9525))
  tr.append(tc)
frame=next(x for x in s.findall('.//p:graphicFrame',NS) if x.find('.//a:tbl',NS) is not None);xf=frame.find('p:xfrm',NS);xf.find('a:off',NS).attrib.update(x=str(60*9525),y=str(218*9525));xf.find('a:ext',NS).attrib.update(cx=str(1160*9525),cy=str(sum(heights)*9525))
settext(shapes['Findings label'],'Shared setup and safeguards');pos(shapes['Findings label'],60,490,1160,24)
settext(shapes['Findings body'],'Same initialization, sampler, native losses and 25 epochs; full validation each epoch. TRAIN-only assets, eight approved cutouts and coverage checks protect labels.');pos(shapes['Findings body'],60,521,1160,58)
settext(shapes['caveat'],'Rates show actual application after safety checks, rather than configured attempt probabilities.')
settext(shapes['decision'],'Compare each arm with the control on AP50:95, real difficult cases and ordinary-scene regressions.')
settext(shapes['section and slide'],'Augmentation study')
parts[part]=xml(s)
pres=E.fromstring(parts['ppt/presentation.xml']);rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);rid=next(x.attrib['Id'] for x in rels if posixpath.normpath('ppt/'+x.attrib.get('Target',''))==part)
lst=pres.find('p:sldIdLst',NS)
for e in list(lst):
 if e.attrib.get(tag('r:id'))!=rid:lst.remove(e)
for e in list(rels):
 if e.attrib.get('Type','').endswith('/slide') and e.attrib['Id']!=rid:rels.remove(e)
parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(rels,REL)
keep={'[Content_Types].xml'};pending=['']
while pending:
 owner=pending.pop();rp=posixpath.join(posixpath.dirname(owner),'_rels',posixpath.basename(owner)+'.rels') if owner else '_rels/.rels'
 if rp not in parts:continue
 keep.add(rp)
 for r in E.fromstring(parts[rp]):
  if r.attrib.get('TargetMode')=='External':continue
  t=r.attrib['Target'];t=t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(owner),t))
  if t not in keep:keep.add(t);pending.append(t)
types=E.fromstring(parts['[Content_Types].xml'])
for e in list(types):
 if e.tag.endswith('Override') and e.attrib['PartName'].lstrip('/') not in keep:types.remove(e)
parts['[Content_Types].xml']=xml(types,CT)
with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
 for n in sorted(keep):z.writestr(n,parts[n])
print(OUT)
