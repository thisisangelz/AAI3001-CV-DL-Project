"""Check dataset documentation/assets; retain the initial edit guard as history."""
from pathlib import Path
import hashlib
import json
import re
from urllib.parse import unquote
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/dataset_review'
QA=ROOT/'artifacts_build/dataset_review'
raw=(ROOT/'README.md').read_bytes()
start=raw.index(b'## Data and evaluation integrity')
end=raw.index(b'## Detector development',start)
guard=json.loads((OUT/'readme_edit_guard.json').read_text())
initial_guard_matches=(hashlib.sha256(raw[:start]).hexdigest()==guard['prefix_sha256']
    and hashlib.sha256(raw[end:]).hexdigest()==guard['suffix_sha256'])
section=raw[start:end].decode('utf-8')
documents=[(ROOT/'README.md',section),(OUT/'source_audit.md',(OUT/'source_audit.md').read_text(encoding='utf-8'))]
broken=[]
for path,text in documents:
    for url in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
        if url.startswith(('https://','http://','#')):continue
        target=(path.parent/unquote(url.split('#')[0])).resolve()
        if not target.exists():broken.append(dict(document=str(path.relative_to(ROOT)),target=url))
assert not broken,broken
examples=json.loads((OUT/'example_manifest.json').read_text())['examples']
for ex in examples:
    assert hashlib.sha256((ROOT/ex['annotation']).read_bytes()).hexdigest()==ex['annotation_sha256']
    assert hashlib.sha256((ROOT/ex['figure']).read_bytes()).hexdigest()==ex['figure_sha256']
    assert ex['split'] in {'train','validation'}
    for path,digest in ex.get('review_inputs',{}).items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
stats=json.loads((OUT/'native_statistics.json').read_text())
assert not stats['annotation_or_header_changes_from_frozen_build']
for src in stats['sources'].values():
    for key in ['video_frames','explicit_annotation_frames','box_observations']:
        assert f"{src[key]:,}" in section,(key,src[key])
md=MarkdownIt('commonmark',{'html':True}).enable('table')
html=md.render(section)
assert html.count('<img ')==3
css='''body{margin:0;background:#f1f4f5;color:#223742;font:16px/1.55 "Segoe UI",Arial,sans-serif}main{max-width:1120px;margin:0 auto;padding:32px 44px 80px;background:white}h2{font-size:26px}h3{font-size:21px;margin-top:34px}a{color:#15627a;overflow-wrap:anywhere}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45}td,th{padding:10px;border:1px solid #dce5e8;text-align:left;vertical-align:top}th{background:#e9f1f4}tr:nth-child(even){background:#f7f9fa}.scroll{overflow-x:auto;margin:20px 0}code{background:#eef3f5;font-size:.88em;overflow-wrap:anywhere}li{margin:6px 0}summary{cursor:pointer;font-weight:600}@media(max-width:700px){main{padding:20px 16px}}'''
html=html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
html=html.replace('<details>','<details open>')
(QA/'data_preview.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="../../"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dataset section review</title><style>'+css+'</style></head><body><main>'+html+'</main></body></html>',encoding='utf-8')
report=dict(date='2026-11-29',scope='Current data documentation and assets; initial edit guard is historical after authorised README consolidation',
    initial_data_edit_guard_still_matches=initial_guard_matches,broken_local_links=broken,
    native_inputs_match_frozen_manifest=True,figures=3,figure_source_and_output_hashes_match=True,
    data_section_words=len(section.split()),model_training_or_inference=False,
    media_check='MP4 sample-table headers; selected annotation figures decoded and visually inspected; not all video pixels decoded')
(OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
