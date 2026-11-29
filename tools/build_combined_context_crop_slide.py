"""One native, editable slide matching the user's edited PowerPoint."""
from pathlib import Path
from copy import deepcopy
import zipfile,xml.etree.ElementTree as E,posixpath
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'docs/detector_presentation/edited_source_lossless.pptx'
OUT=ROOT/'docs/detector_presentation/context_crops_combined.pptx'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
for k,v in NS.items():E.register_namespace(k,v)
def tag(k):p,n=k.split(':');return '{'+NS[p]+'}'+n
def xml(e):return E.tostring(e,encoding='utf-8',xml_declaration=True)
def text(e):return ''.join(t.text or '' for t in e.findall('.//a:t',NS))
def settext(s,value):
 body=s.find('p:txBody',NS)
 if body is None:body=s.find('a:txBody',NS)
 template=body.find('a:p',NS);rpr=template.find('a:r/a:rPr',NS);ppr=template.find('a:pPr',NS)
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,tag('a:p'))
  if ppr is not None:p.append(deepcopy(ppr))
  run=E.SubElement(p,tag('a:r'))
  if rpr is not None:run.append(deepcopy(rpr))
  E.SubElement(run,tag('a:t')).text=line
def replace(s,old,new):settext(next(x for x in s.findall('.//p:sp',NS) if text(x)==old),new)
with zipfile.ZipFile(SRC) as z:parts={n:z.read(n) for n in z.namelist()}
s=E.fromstring(parts['ppt/slides/slide14.xml'])
replace(s,'RF-DETR targeted context crops','RF-DETR: targeted context crops')
replace(s,'Hypothesis: closer views of small animals or whole overlap groups will improve detail and reduce reliance on familiar background.','Hypothesis: closer views improve small and overlapping chimp detection while reducing reliance on familiar background.')
replace(s,'Retain the v3 512 recipe. Attempt a safe targeted crop on 20% of training draws, then resize. Reject crops that newly truncate an animal.','Attempt safe context crops on 20% of training draws, preserve complete animal boxes, then resize to 512. Keep the remaining recipe unchanged.')
replace(s,'Source-mean AP gains 0.28 points. PanAf gains 1.05 points, while ChimpACT loses 0.50. This is a source-dependent trade-off.','Overall AP +0.28 points: PanAf +1.05, ChimpACT −0.50. Coverage and tighter-box metrics improve slightly.')
shapes=s.findall('.//p:sp',NS);decision=shapes[next(i for i,x in enumerate(shapes) if text(x)=='Decision')+1]
settext(decision,'Use the context-crop checkpoint as the RF-DETR reference in model reselection; gains remain small and source-dependent.')
caption=next(x for x in s.findall('.//p:sp',NS) if text(x).startswith(('Crop reference:','Selected crop model:')))
settext(caption,'Means weight both datasets equally. Recall50 uses confidence ≥ .5 and IoU ≥ .5. Each model uses its selected checkpoint.')
tbl=s.find('.//a:tbl',NS);rows=tbl.findall('a:tr',NS);header=deepcopy(rows[0].findall('a:tc',NS)[0]);cell=deepcopy(rows[1].findall('a:tc',NS)[0])
values=[['Validation metric','Control','Context crops'],['ChimpACT AP50:95','68.03%','67.53%'],['PanAf AP50:95','69.49%','70.54%'],['Mean AP50:95','68.76%','69.04%'],['Mean Recall50','87.66%','88.04%'],['Mean AP75','75.85%','76.33%'],['Mean AR100','78.28%','78.42%']]
grid=tbl.find('a:tblGrid',NS);grid.clear()
for w in [310,180,180]:E.SubElement(grid,tag('a:gridCol'),{'w':str(w*9525)})
for r in rows:tbl.remove(r)
for i,row in enumerate(values):
 tr=E.SubElement(tbl,tag('a:tr'),{'h':str(42*9525)})
 for value in row:
  tc=deepcopy(header if i==0 else cell);settext(tc,value);pr=tc.find('a:tcPr',NS)
  if pr is None:pr=E.SubElement(tc,tag('a:tcPr'))
  for k,v in [('marL',6),('marR',6),('marT',1),('marB',1)]:pr.set(k,str(v*9525))
  tr.append(tc)
frame=next(f for f in s.findall('.//p:graphicFrame',NS) if f.find('.//a:tbl',NS) is not None);frame.find('p:xfrm/a:ext',NS).set('cy',str(294*9525))
parts['ppt/slides/slide14.xml']=xml(s)
pres=E.fromstring(parts['ppt/presentation.xml']);rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);rid=next(x.attrib['Id'] for x in rels if x.attrib.get('Target')=='slides/slide14.xml')
lst=pres.find('p:sldIdLst',NS)
for e in list(lst):
 if e.attrib.get(tag('r:id'))!=rid:lst.remove(e)
for e in list(rels):
 if e.attrib.get('Type','').endswith('/slide') and e.attrib['Id']!=rid:rels.remove(e)
parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(rels)
# Retain only package parts reachable from the remaining presentation.
keep={'[Content_Types].xml'};pending=['']
while pending:
 owner=pending.pop();relpath=posixpath.join(posixpath.dirname(owner),'_rels',posixpath.basename(owner)+'.rels') if owner else '_rels/.rels'
 if relpath not in parts:continue
 keep.add(relpath)
 for rel in E.fromstring(parts[relpath]):
  if rel.attrib.get('TargetMode')=='External':continue
  target=rel.attrib['Target'];target=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(owner),target))
  if target not in keep:keep.add(target);pending.append(target)
types=E.fromstring(parts['[Content_Types].xml'])
for e in list(types):
 if e.tag.endswith('Override') and e.attrib['PartName'].lstrip('/') not in keep:types.remove(e)
E.register_namespace('','http://schemas.openxmlformats.org/package/2006/content-types')
parts['[Content_Types].xml']=xml(types)
with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
 for n in sorted(keep):z.writestr(n,parts[n])
print(OUT)
