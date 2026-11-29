"""Brief spoken paragraphs, with notes-only changes to the reviewed deck."""
from pathlib import Path
from copy import deepcopy
import hashlib,html,json,posixpath,re,zipfile,xml.etree.ElementTree as E

ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation'
SOURCE=DOC/'speaker_script_baseline.pptx'
SNAP=json.loads((DOC/'speaker_script_source_snapshot.json').read_text(encoding='utf8'))
LONG=json.loads((DOC/'detector_presentation_speaker_script.json').read_text(encoding='utf8'))
scripts={
1:"My detector work focused on producing useful individual-chimp crops. I progressed from the E04 baseline through RF-DETR and then a faster MobileNet detector, testing specific weaknesses along the way. I’ll explain the experiments relevant to the models and behaviour we see in the demo.",
2:"The detector journey has three stages: establish a baseline, develop and reassess RF-DETR, then investigate MobileNet’s weaknesses. The later experiments branch into scoring, training efficiency and domain augmentation. Each branch answers a different question, so I judge it against its own objective.",
3:"Our detector needs to find chimps and give useful crop boundaries. I prioritise AP50:95 because it rewards detection and localisation together, with recall alongside it for coverage. Loose-box recall can improve without better crops, so I also check tighter localisation where relevant.",
4:"E04 established how detector errors affected tracking. Keeping the tracker fixed, ground-truth boxes gave much better coverage than predicted boxes; detector recall was only 56.10%. That identified detection as a substantial bottleneck and led me to compare stronger detectors and trackers.",
5:"This E04 example shows the starting problem: one correct detection, three false boxes and two missed chimps. Those are already poor inputs for tracking. The decision was to improve detector selection alongside association.",
6:"The initial pilot asked which detector–tracker combination to develop. RF-DETR Small had the highest detector AP at 54.94%, and RF-DETR with ByteTrack reached HOTA 52.49%. I selected RF-DETR provisionally, then checked whether broader training would improve it.",
7:"I tested whether broader RF-DETR training improved the pilot. On matched validation frames, AP barely changed, from 44.82% to 45.11%, although recall improved. More training alone left substantial localisation and separation errors, so I investigated image detail next.",
8:"This full-training RF-DETR example still misses three annotated boxes in an overlapping group. It illustrates persistent separation errors without isolating their cause. I therefore tested higher input resolution on the same validation frames.",
9:"I tested whether higher RF-DETR resolution helped nearby animals. Moving from 512 to 640 gained about two AP points and 7.26 recall points, but increased false positives and detector-call time. I kept 640 as an accuracy-oriented reference with a clear cost trade-off.",
10:"The same-frame RF-DETR comparison shows that 640 changes separation and retains more boxes. Extra boxes alone do not prove correct detections, so the full-validation results establish the benefit. Later RF-DETR work also tested whether changing training context helped.",
11:"On the merged ChimpACT–PanAf protocol, I tested safe crops that gave closer views without cutting annotated animals. Mean AP improved only 0.28 points, with PanAf improving and ChimpACT regressing. I retained this checkpoint as the RF-DETR reference for the later seven-detector reassessment.",
12:"These RF-DETR crop previews show the safeguard: complete animal boxes remain intact, including overlap groups. They explain the method, while validation shows only a small, source-dependent gain. I kept the labels protected and evaluated the resulting checkpoint in the broader model comparison.",
13:"I investigated RF-DETR training time to make iteration more practical. Larger batches improved throughput, while freezing offered only a small estimated epoch-time saving and had no final accuracy check. I carried forward the measured batch settings without treating freezing as a validated improvement.",
14:"The seven-detector comparison asked whether a lighter model offered a useful trade-off. MobileNet was fastest, but RF-DETR’s context-crop reference remained much more accurate: 69.14% versus 46.11% AP. I developed MobileNet as the lower-latency option while keeping RF-DETR as the accuracy reference.",
15:"The MobileNet control is Faster R-CNN with MobileNetV3-Large FPN. Its selected epoch-20 checkpoint reached 46.11% AP. I fixed that as the reference and restarted training interventions from the original pretrained initialization, so each change could be evaluated separately.",
16:"I checked whether the frozen MobileNet control generalised. External ChimpBehave AP was 28.12%, and recording-covering diagnostics confirmed a large train–validation gap. The gap did not isolate overfitting as the sole cause, so I investigated where detections were failing before choosing interventions.",
17:"This external MobileNet frame has three annotated chimps, but no output passes confidence 0.5. Lowering the cutoff might expose more boxes, but does not guarantee correct ones. That is why I inspected box quality as well as confidence.",
18:"This external MobileNet example finds both chimps at IoU 0.5, but only one at IoU 0.75. Coverage therefore hides a loose box. I kept tighter localisation checks and investigated whether better candidates existed earlier in the pipeline.",
19:"I traced MobileNet’s proposals, refinement and suppression to locate the losses. ChimpACT tight-box opportunity fell from about 73% before final NMS to 49% afterward; other targets lacked good candidates altogether. I separated selection problems from geometry problems, motivating Soft-NMS and quality-aware scoring.",
20:"This MobileNet example shows a tight candidate with IoU 0.927 suppressed in favour of a higher-scoring box with IoU 0.620. Lowering the final cutoff cannot restore the deleted box. That directly motivates testing suppression and score ordering.",
21:"I tested whether Soft-NMS could improve MobileNet without retraining by reducing competitor scores instead of immediately deleting boxes. AP improved about 0.97 points, but high-confidence recall did not improve. I retained it as an option needing threshold and runtime checks, while separately testing learned score quality.",
22:"Soft-NMS retains a tighter existing MobileNet box here, improving IoU from 0.645 to 0.859. Its score remains below the demo cutoff, explaining why AP gains need not improve displayed recall. I kept score-threshold behaviour separate from the overall AP result.",
23:"I tested whether replacing MobileNet’s hard classification targets with detached box-IoU targets would align confidence with localisation. AP fell 0.18 points. I kept native classification for the next experiment and added a separate ranking penalty instead.",
24:"I kept MobileNet’s native losses and added a small penalty that promotes a tight box above an eligible poorer competitor. AP improved only about 0.06 points. Before trying more weights or epochs, I audited whether ordering actually improved and whether the harmful competitors qualified.",
25:"The ranking audit asked why MobileNet’s AP barely changed. Ordering did not improve consistently even on training images; some harmful pairs were excluded, and some targets lacked good boxes. I kept those bottlenecks separate rather than assume it was simply a failure to transfer to validation.",
26:"Both MobileNet models produce accurate candidates here, but those candidates still receive very low scores and lose during selection. The ranking term being active did not guarantee better inference ordering. I therefore kept score quality, competitor eligibility and geometry as separate issues.",
27:"I compared ChimpACT and PanAf conditions to understand the AP difference. Rectangle overlap appeared in about 57% of ChimpACT frames versus 5.5% of PanAf frames, although that is only a proxy for physical occlusion. I used condition-specific evaluation and ordinary controls to judge targeted interventions.",
28:"The training-efficiency inventory asked whether similar frames were redundant. This near-identical scene still contains a useful head-pose change. I therefore tested refreshed diversity-based selection with random exploration, rather than permanently discarding every similar-looking frame.",
29:"The budget experiment asked whether informed selection preserved more performance than random selection with fewer updates. Both new arms used about 75% of the control’s updates, while informed selection refreshed visually distinct groups. I compared the matched reduced arms first, then checked preservation against the full control.",
30:"Informed MobileNet selection beat reduced random training by 1.36 AP points, supporting better use of the smaller budget. But it lost 0.97 points on ChimpACT versus full training, and a separate slowdown prevented a clean time-saving claim. I treated it as partial success, not a replacement for full training.",
31:"We tested obstruction, lighting and overlap-plus-appearance augmentation within the original MobileNet training budget. Training-only assets and coverage checks protected the labels. The decision was to judge both overall AP and real difficult cases, with ordinary scenes checked for regressions.",
32:"The MobileNet obstruction transform adds branch-style cover while retaining the animal’s label extent. This preview is mild, which limits how closely it represents severe real occlusion. I therefore checked transfer on genuinely obscured animals rather than judge success from the preview.",
33:"The MobileNet lighting transform changes exposure and shade without changing box geometry. That targets appearance variation, but synthetic darkness does not guarantee real-world robustness. I checked real lighting cases alongside overall performance and ordinary-condition trade-offs.",
34:"The MobileNet overlap run pastes reviewed training-derived chimps and also changes appearance. Coverage safeguards protect existing labels, but the result tests both changes together. I checked real overlap separately and measured whether synthetic gains mainly came from recognising the pasted donors.",
35:"The MobileNet augmentations did not establish an overall winner: obstruction lost about 0.49 AP points, while lighting and overlap changed AP by only +0.03 and +0.07. I therefore checked whether those nearly neutral totals concealed useful gains on their intended real difficulties.",
36:"On selected real-case panels, obstruction and lighting each recovered two extra targets, while overlap recovered one. Those are small targeted gains, not an independent-test improvement. I compared them with synthetic results to check how well learning transferred to real difficulties.",
37:"In MobileNet’s synthetic overlap test, familiar pasted donors accounted for thirty-one of thirty-five extra detections. Real overlap tight-box recall stayed at four out of thirty-one. I separated donor recovery from real-host transfer and kept the broader robustness claim limited.",
38:"These real MobileNet examples show two recovered detections and an overlap-model regression. Augmentation can change individual outcomes in both directions. I used the pictures to explain the changes, with panel counts and overall AP determining their wider significance.",
39:"The MobileNet obstruction model recovers this partly hidden target by raising its score above the cutoff and tightening the box. It is a local gain alongside an overall AP regression. I therefore kept both targeted benefits and ordinary-scene safeguards in the conclusion.",
40:"The MobileNet lighting model raises a plausible low-score box above the cutoff in this real PanAf example. That supports a local lighting benefit alongside approximately unchanged overall AP. I kept the claim limited to the reviewed evidence.",
41:"The MobileNet overlap model makes this real mixed-condition case worse: the box becomes looser and drops below the confidence cutoff. That shows the augmentation did not consistently solve its intended difficulty. I retained the regression alongside the small aggregate gains.",
42:"On this relatively ordinary frame, the MobileNet obstruction model drops from four detected chimps to three and loses a tight match. Targeted benefits can therefore coexist with regressions elsewhere. I kept ordinary scenes and tighter localisation as safeguards.",
43:"RF-DETR resolution and MobileNet Soft-NMS produced measured gains. The loss experiments were near-neutral or worse, informed sampling was a partial success, and augmentation gave small targeted benefits. The generalisation gap remains unresolved, so the outcome is useful options and clearer bottlenecks for the final application decision.",
44:"The next step is to compare actual deployment candidates through the same tracker and crop policy. Soft-NMS with the final augmentation checkpoint is still untested, and geometry and selection remain separate problems. Choose the configuration, freeze it, then assess recordings not used to choose the changes."
}
assert sorted(scripts)==list(range(1,45))
entries=[dict(n=n,title=SNAP[n-1]['texts'][0],script=scripts[n],next_slides=LONG['entries'][n-1]['next_slides'],words=len(re.findall(r"\b[\w’'-]+\b",scripts[n]))) for n in scripts]
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
for k,v in NS.items():E.register_namespace(k,v)
def relpath(p):return posixpath.join(posixpath.dirname(p),'_rels',posixpath.basename(p)+'.rels')
def resolve(p,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(p),t))
def text(s):return '\n'.join(''.join(t.text or '' for t in p.findall('.//a:t',NS)) for p in s.findall('p:txBody/a:p',NS))
with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
original=dict(parts);note_parts=[];archive=[]
for e in entries:
 part=SNAP[e['n']-1]['part'];rels=E.fromstring(parts[relpath(part)]);np=resolve(part,next(r for r in rels if r.get('Type').endswith('/notesSlide')).get('Target'));note=E.fromstring(parts[np])
 shape=next(s for s in note.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body')
 archive.append(dict(n=e['n'],note_part=np,original_notes=text(shape)))
 body=shape.find('p:txBody',NS);proto=body.find('a:p',NS);pp=deepcopy(proto.find('a:pPr',NS));rr=deepcopy(proto.find('a:r/a:rPr',NS))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 # Only the short spoken script occupies the notes; source evidence remains in the reviewed deck and archive.
 for line in [f"BRIEF SCRIPT — SLIDE {e['n']}",e['script']]:
  p=E.SubElement(body,'{'+NS['a']+'}p')
  if pp is not None:p.append(deepcopy(pp))
  r=E.SubElement(p,'{'+NS['a']+'}r')
  if rr is not None:r.append(deepcopy(rr))
  E.SubElement(r,'{'+NS['a']+'}t').text=line
 parts[np]=E.tostring(note,encoding='utf-8',xml_declaration=True);note_parts.append(np)
for name,data in original.items():
 if name not in note_parts:assert parts[name]==data,name
output=DOC/'detector_journey_with_brief_script.pptx'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)

esc=html.escape
groups=[('Opening and baseline',1,6),('RF-DETR and model reassessment',7,14),('MobileNet diagnosis and losses',15,27),('Training budget',28,30),('Domain augmentation',31,42),('Closing',43,44)]
nav=''.join('<h3>'+esc(label)+'</h3>'+''.join(f'<a href="#slide-{e["n"]}">{e["n"]}. {esc(e["title"])}</a>' for e in entries if lo<=e['n']<=hi) for label,lo,hi in groups)
sections=[]
for e in entries:
 related=' · '.join(f'<a href="#slide-{n}">{n}. {esc(SNAP[n-1]["texts"][0])}</a>' for n in e['next_slides'])
 sections.append(f'<section id="slide-{e["n"]}" data-search="{esc((e["title"]+" "+e["script"]).lower(),quote=True)}"><h2><span class="number">Slide {e["n"]}</span>{esc(e["title"])}</h2><p>{esc(e["script"])}</p>{"<details><summary>Related slides</summary>"+related+"</details>" if related else ""}</section>')
oldhtml=(DOC/'detector_presentation_speaker_script.html').read_text(encoding='utf8')
style=oldhtml.split('<style>',1)[1].split('</style>',1)[0]+'\nsection{padding:29px 0 23px}section h2{margin-bottom:13px}details{font-size:14px;color:#52696f}summary{cursor:pointer}details a{line-height:1.9}.guide{margin-bottom:25px}'
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Detector presentation brief script</title><style>'''+style+'''</style></head><body><aside><h2>Jump to a slide</h2><input id="search" type="search" placeholder="Filter by title or topic" aria-label="Filter script"><nav>'''+nav+'''</nav></aside><main id="top"><h1>Detector presentation brief script</h1><div class="guide"><p>One short spoken paragraph per non Q&amp;A slide: purpose, main finding, then decision. Method details appear only where they explain the experiment’s distinctive idea.</p><p class="meta">Use actual deck slide numbers. Most entries take about 15–25 seconds. Each can be picked up independently; use the final sentence to connect to the journey.</p><button onclick="window.print()">Print script</button></div>'''+''.join(sections)+'''</main><script>
document.getElementById('search').addEventListener('input',function(){const q=this.value.toLowerCase().trim();const visible=new Set();document.querySelectorAll('section[data-search]').forEach(s=>{const match=!q||s.dataset.search.includes(q)||s.id==='slide-'+q;s.hidden=!match;if(match)visible.add('#'+s.id)});document.querySelectorAll('nav a').forEach(a=>a.hidden=!visible.has(a.getAttribute('href')))});
</script></body></html>'''
htmlpath=DOC/'detector_presentation_brief_script.html';htmlpath.write_text(page,encoding='utf8')
(DOC/'detector_presentation_brief_script.json').write_text(json.dumps(dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),entries=entries,original_evidence_notes=archive),indent=2,ensure_ascii=False),encoding='utf8')
total=sum(e['words'] for e in entries)
report=dict(slides=44,total_words=total,min_words=min(e['words'] for e in entries),max_words=max(e['words'] for e in entries),previous_spoken_words=4797,reduction_percent=round((1-total/4797)*100,1),only_non_QA_notes_changed=True,source=str(SOURCE),output=str(output),html=str(htmlpath))
(DOC/'brief_script_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
