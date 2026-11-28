"""Preserve the user's PPTX package and edit only the requested two slides."""
from pathlib import Path
from copy import deepcopy
import zipfile,xml.etree.ElementTree as E,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
SRC=Path(r'C:/Users/tzhik/AppData/Local/Temp/codex-artifact-native-open-tCrEu8/presentation.pptx')
OUT=ROOT/'docs/detector_presentation/user_edited_detector_revised.pptx'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
for k,v in NS.items():E.register_namespace(k,v)
def tag(k):p,n=k.split(':');return '{'+NS[p]+'}'+n
def xml(e):return E.tostring(e,encoding='utf-8',xml_declaration=True)
def text(e):return ''.join(t.text or '' for t in e.findall('.//a:t',NS))
def set_text(shape,value):
 body=shape.find('p:txBody',NS)
 if body is None:body=shape.find('a:txBody',NS)
 template=deepcopy(body.find('a:p',NS));run=template.find('a:r',NS);runpr=deepcopy(run.find('a:rPr',NS)) if run is not None and run.find('a:rPr',NS) is not None else E.Element(tag('a:rPr'))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  para=E.Element(tag('a:p'));ppr=template.find('a:pPr',NS)
  if ppr is not None:para.append(deepcopy(ppr))
  rr=E.SubElement(para,tag('a:r'));rr.append(deepcopy(runpr));E.SubElement(rr,tag('a:t')).text=line;body.append(para)
def replace(root,old,new):
 shape=next(s for s in root.findall('.//p:sp',NS) if text(s)==old);set_text(shape,new)

with zipfile.ZipFile(SRC) as z:parts={n:z.read(n) for n in z.namelist()}
r=E.fromstring(parts['ppt/slides/slide17.xml'])
tbl=r.find('.//a:tbl',NS);oldrows=tbl.findall('a:tr',NS);header=deepcopy(oldrows[0].findall('a:tc',NS)[0]);cell=deepcopy(oldrows[1].findall('a:tc',NS)[0])
values=[['Screen','Measured metric','Epoch time change*'],['Training batch 2 → 4','10.90 → 12.60\nimages/second','Not measured\nTrain only: −13.5%'],['Validation batch 2 → 8','22.66 → 36.62\nimages/second','Not measured\nVal only: −38.1%'],['Freeze early encoder prefix','1.207 → 1.173\nseconds/update','−1.69% estimated'],['Cloud smoke / resume','Smoke/resume\npassed','Not measured']]
grid=tbl.find('a:tblGrid',NS);grid.clear()
for w in [245,210,215]:E.SubElement(grid,tag('a:gridCol'),{'w':str(w*9525)})
for row in oldrows:tbl.remove(row)
for i,row in enumerate(values):
 tr=E.SubElement(tbl,tag('a:tr'),{'h':str(60*9525)})
 for val in row:
  tc=deepcopy(header if i==0 else cell);set_text(tc,val)
  pr=tc.find('a:tcPr',NS)
  if pr is None:pr=E.SubElement(tc,tag('a:tcPr'))
  for attr,amount in [('marL',6),('marR',6),('marT',1),('marB',1)]:pr.set(attr,str(amount*9525))
  tr.append(tc)
frame=next(f for f in r.findall('.//p:graphicFrame',NS) if f.find('.//a:tbl',NS) is not None)
frame.find('p:xfrm/a:ext',NS).set('cy',str(300*9525))
replace(r,'Batch settings offered a useful execution improvement. Freezing saved little, and cloud checks did not establish a completed faster training run.','Batching offers useful component savings. Freezing gives a small estimated whole-epoch gain. Final AP was not tested.')
replace(r,'Short probes do not establish full-run thermal behaviour or final accuracy. Cloud/local projections used different data populations.','*Short timing probes, not full-epoch measurements. Component savings are labelled; final AP50:95 was not evaluated.')
for shape in r.findall('.//p:sp',NS):
 if text(shape)=='Findings':shape.find('p:spPr/a:xfrm/a:off',NS).set('y',str(475*9525))
 if text(shape).startswith('Batching offers useful'):shape.find('p:spPr/a:xfrm/a:off',NS).set('y',str(506*9525))
parts['ppt/slides/slide17.xml']=xml(r)
r=E.fromstring(parts['ppt/slides/slide20.xml'])
replace(r,'MobileNet control and comparison protocol','Faster R-CNN with MobileNetV3-Large FPN')
replace(r,'Establish a fixed reference for all later interventions.','Establish this detector as the control for later experiments. It uses a MobileNetV3-Large backbone and a Feature Pyramid Network (FPN). Later slides call it “MobileNet”.')
parts['ppt/slides/slide20.xml']=xml(r)
with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as z:
 for n,data in parts.items():z.writestr(n,data)
# A small two-slide copy permits rendering despite the full-deck import limit.
pres=E.fromstring(parts['ppt/presentation.xml']);rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);relsns='{http://schemas.openxmlformats.org/package/2006/relationships}'
selected={'slides/slide17.xml','slides/slide20.xml'};keepids={x.attrib['Id'] for x in rels if x.attrib.get('Target') in selected}
lst=pres.find('p:sldIdLst',NS)
for e in list(lst):
 if e.attrib.get(tag('r:id')) not in keepids:lst.remove(e)
for e in list(rels):
 if e.attrib.get('Type','').endswith('/slide') and e.attrib.get('Target') not in selected:rels.remove(e)
preview=ROOT/'docs/detector_presentation/user_changed_slides_preview.pptx'
with zipfile.ZipFile(preview,'w',zipfile.ZIP_DEFLATED) as z:
 for n,data in parts.items():
  if n.startswith('ppt/media/'):continue
  if n=='ppt/presentation.xml':data=xml(pres)
  if n=='ppt/_rels/presentation.xml.rels':data=xml(rels)
  z.writestr(n,data)
with zipfile.ZipFile(SRC) as a,zipfile.ZipFile(OUT) as b:
 changed=[n for n in a.namelist() if a.read(n)!=b.read(n)]
 assert changed==['ppt/slides/slide17.xml','ppt/slides/slide20.xml'],changed
 for n in b.namelist():
  if n.endswith('.xml') or n.endswith('.rels'):E.fromstring(b.read(n))
receipt=dict(source=str(SRC),source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),output=str(OUT),changed_parts=changed,all_other_parts_identical=True,slides=65,full_name='Faster R-CNN with MobileNetV3-Large FPN',timing_rows=values)
(OUT.parent/'user_edit_verification.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(receipt))
