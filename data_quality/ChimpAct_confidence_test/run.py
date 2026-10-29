"""Build a new blinded 20-case review from a READ-ONLY saved primary issue pool.

This entrypoint is self-contained apart from the existing source experiments and
their tested native-media utilities. No model, features, OOF or Cleanlab is rerun.
--check-review only reads this new experiment's manual-review CSV.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, random, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
sys.dont_write_bytecode=True
csv.field_size_limit(16*1024*1024)  # Native per-frame provenance can exceed the default CSV field limit.
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
DATASET={'ChimpAct_confidence_test':'ChimpACT','Panaf_confidence_test':'PanAf500'}[ROOT.name]
SOURCE=PROJECT/'data_quality'/('chimpact_cleanlab_redo' if DATASET=='ChimpACT' else 'PanAf500_cleanlabs')
SEED=20261029
REFRESH_MODE=False
DISCARD_CURRENT_DECISIONS=False
DECISIONS=['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE']


def need(ok,message):
    if not ok:raise RuntimeError(message)


def log(message):print(f'{DATASET}: {message}',flush=True)


def out(name):
    p=(ROOT/name).resolve();need(p.is_relative_to(ROOT) and p!=ROOT,'Output escapes new experiment')
    p.parent.mkdir(parents=True,exist_ok=True);return p


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(name,rows,fields=None):
    with out(name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def source_hashes():
    return {p.relative_to(PROJECT).as_posix():sha(p)
        for folder in ['chimpact_cleanlab_redo','PanAf500_cleanlabs']
        for p in (PROJECT/'data_quality'/folder).rglob('*') if p.is_file()}


def select_distinct(candidates,budget=20):
    """Strongest saved flag per distinct source video/content; prior review is irrelevant."""
    ranked=sorted(candidates,key=lambda r:(r['quality_score'],r['sample_id'],r['native_class_index']))
    selected=[];skipped=[];seen=set();seen_videos=set();seen_hashes=set()
    for eligible_rank,r in enumerate(ranked,1):
        record=dict(r,eligible_rank=eligible_rank)
        reason=None
        if r['sample_id'] in seen:reason='duplicate_target_sample_already_selected'
        elif r['source_video'] in seen_videos:reason='same_source_video_already_selected'
        elif r['source_video_sha256'] in seen_hashes:reason='identical_original_video_content_already_selected'
        if reason:
            skipped.append(dict(record,skip_reason=reason));continue
        selected.append(dict(record,selected_rank=len(selected)+1));seen.add(r['sample_id'])
        seen_videos.add(r['source_video']);seen_hashes.add(r['source_video_sha256'])
        if len(selected)==budget:break
    return selected,skipped


def load_candidates():
    chimp=DATASET=='ChimpACT'
    meta_path=SOURCE/('artifacts/cleanlab_outputs/run_metadata.json' if chimp else 'artifacts/run_metadata.json')
    meta=json.loads(meta_path.read_text(encoding='utf-8-sig'))
    mapping=meta['native_class_names'] if chimp else [meta['dataset']['model_index_mapping'][str(i)] for i in range(9)]
    relative_oof='artifacts/required_oof_outputs/fresh_oof.npz' if chimp else 'artifacts/oof.npz'
    relative_issues='artifacts/cleanlab_outputs/issue_arrays.npz' if chimp else 'artifacts/issue_arrays.npz'
    relative_samples='artifacts/required_oof_outputs/samples.csv' if chimp else 'artifacts/samples.csv'
    relative_pool='results/all_flagged_pairs.csv' if chimp else 'results/all_flagged_samples.csv'
    inputs=[relative_oof,relative_issues,relative_samples,relative_pool]
    for name in inputs:
        need(name in meta['artifact_sha256'] and sha(SOURCE/name)==meta['artifact_sha256'][name],'Unverified original input: '+name)
    rows=read_csv(SOURCE/relative_samples)
    with np.load(SOURCE/relative_oof,allow_pickle=False) as z:
        ids=z['sample_ids'];labels=z['targets'] if chimp else z['labels'];prob=z['probabilities']
        supported=z['supported'] if chimp else np.ones(9,bool)
        if not chimp:need(z['native_class_names'].tolist()==mapping,'PanAf OOF native columns differ')
    need(ids.tolist()==[r['sample_id'] for r in rows] and len(set(ids.tolist()))==len(rows),'Original sample/OOF alignment differs')
    need(prob.shape==(len(rows),len(mapping)) and np.isfinite(prob).all(),'Original probability matrix invalid')
    with np.load(SOURCE/relative_issues,allow_pickle=False) as z:
        where=np.flatnonzero(z['frac_noise']==1.);need(len(where)==1,'Primary frac_noise=1 mask missing/duplicated')
        mask=z['masks'][where[0]];scores=z['per_class_quality_scores'] if chimp else z['self_confidence']
        if chimp:need(np.array_equal(z['supported'],supported),'Original class support differs')
        else:need(z['sample_ids'].tolist()==ids.tolist(),'PanAf issue/sample order differs')
    need(mask.dtype==bool,'Original issue mask is not boolean')
    if chimp:
        need(len(mapping)==23 and mapping[0]=='moving' and labels.shape==mask.shape==scores.shape==prob.shape,'ChimpACT native multi-label contract invalid')
        need(not mask[:,~supported].any(),'Unsupported class included in original mask')
        text=(PROJECT/'data/ChimpACT_release_v1/action_list.txt').read_text()
        blocks=re.findall(r'item\s*\{(.*?)\}',text,re.S)
        action_list={int(re.search(r'\bid\s*:\s*(\d+)',b)[1]):re.search(r'name:\s*"([^"]+)"',b)[1] for b in blocks}
        need([action_list[i+1] for i in range(23)]==mapping,'Raw=class index; action-list ID=raw+1 safeguard failed')
        for row in rows:
            for key in ['frame_index','raw_annotation_position']:row[key]=int(row[key])
            row['source_fps']=float(row['source_fps'])
    else:
        need(mapping==['walking','standing','sitting','climbing_up','hanging','climbing_down','running','camera_interaction','sitting_on_back'],'PanAf native mapping differs')
        need(labels.shape==mask.shape==scores.shape==(len(rows),) and np.allclose(prob.sum(1),1,atol=1e-6),'PanAf multiclass contract invalid')
        need(np.array_equal(scores,prob[np.arange(len(rows)),labels]),'Saved self-confidence score differs from original-label probability')
        for row in rows:
            for key in ['track_id','start_frame_index','end_frame_index','frame_index','source_frame_id','source_detection_index','annotated_instances','fold']:row[key]=int(row[key])
            row['source_fps']=float(row['source_fps']);row['timestamp_seconds']=float(row['timestamp_seconds'])
    original=read_csv(SOURCE/relative_pool);need(len(original)==int(mask.sum()),'Original CSV count differs from primary issue mask')
    by_sample={str(sample):i for i,sample in enumerate(ids)};pool={};all_candidates=[]
    for flag in original:
        i=int(flag['row_index']) if chimp else by_sample[flag['sample_id']]
        j=int(flag['native_class_index']) if chimp else int(labels[i]);key=(flag['sample_id'],j) if chimp else flag['sample_id']
        score=float(scores[i,j] if chimp else scores[i]);p=float(prob[i,j])
        need(key not in pool and flag['sample_id']==str(ids[i]) and bool(mask[i,j] if chimp else mask[i]),'Original CSV contains unflagged/duplicate/mismatched candidate')
        need(supported[j] and math.isfinite(score) and score==float(flag['quality_score']),'Unsupported/nonfinite/different saved quality score')
        direction=flag['direction'] if chimp else 'QUESTION_ORIGINAL_LABEL'
        if chimp:
            need(flag['action']==mapping[j] and p==float(flag['model_probability']),'Original native class/probability differs')
            need(direction==('MISSING_POSITIVE' if labels[i,j]==0 else 'QUESTION_EXISTING_POSITIVE'),'Original flag direction differs')
        else:need(flag['original_class']==mapping[j] and flag['suggested_alternative']==mapping[int(prob[i].argmax())],'Original class/alternative differs')
        candidate=dict(row_index=i,sample_id=flag['sample_id'],native_class_index=j,action=mapping[j],direction=direction,
            quality_score=score,model_probability=p,original_global_rank=int(flag['original_candidate_rank'] if chimp else flag['primary_global_rank']),
            within_class_flag_rank=int(flag['within_class_flag_rank'] if chimp else flag['within_primary_class_rank']),
            suggested_alternative='' if chimp else flag['suggested_alternative'],
            model_probabilities=json.dumps(prob[i].tolist()))
        pool[key]=candidate;all_candidates.append(candidate)
    excluded=set();review_records=[];previous_samples=set();review_inputs=[]
    for path in sorted(SOURCE.rglob('review_template.csv')):
        hidden_path=path.with_name('hidden_metadata.csv');need(hidden_path.is_file(),'Review lacks stable coordinator mapping: '+str(path))
        hidden=read_csv(hidden_path);by_case={r['case_id']:r for r in hidden};decisions=read_csv(path)
        need(len(by_case)==len(hidden) and len({r['case_id'] for r in decisions})==len(decisions),'Duplicate existing review case IDs')
        review_inputs.extend([str(path.relative_to(SOURCE)),str(hidden_path.relative_to(SOURCE))])
        for r in decisions:
            if not r.get('decision','').strip():continue
            need(r['case_id'] in by_case,'Populated review row cannot be mapped reliably')
            h=by_case[r['case_id']];key=(h['sample_id'],int(h['native_class_index'])) if chimp else h['sample_id']
            need(key in pool,'Existing reviewed flag not found in original primary population')
            excluded.add(key);previous_samples.add(h['sample_id'])
            review_records.append(dict(source_review=str(path.relative_to(SOURCE)),case_id=r['case_id'],sample_id=h['sample_id'],
                                       native_class_index=int(h['native_class_index']) if chimp else pool[key]['native_class_index']))
    # Latest owner instruction: previously reviewed cases ARE eligible. Verdicts never affect ranking.
    eligible=all_candidates
    video_paths={rows[r['row_index']]['video']:Path(rows[r['row_index']]['source_video_path']) for r in eligible}
    log(f'Checking source-content identity for {len(video_paths)} original videos; no frames/features inferred')
    video_hashes={video:sha(path) for video,path in video_paths.items()}
    for r in eligible:
        r['source_video']=rows[r['row_index']]['video'];r['source_video_sha256']=video_hashes[r['source_video']]
    selected,skipped=select_distinct(eligible)
    need(len(selected)==20 and len({r['source_video'] for r in selected})==20 and len({r['source_video_sha256'] for r in selected})==20,
         'Fewer than 20 distinct original source videos with genuine flags; stop')
    provenance=dict(dataset=DATASET,primary_frac_noise=1.,original_flags=len(original),original_unique_samples=int(mask.any(1).sum()) if chimp else int(mask.sum()),
        reviewed_flags_excluded=0,previously_reviewed_flags=len(excluded),populated_review_records=len(review_records),reviewed_records=review_records,
        eligible_flags=len(eligible),eligible_unique_samples=len({r['sample_id'] for r in eligible}),mapping=mapping,
        skipped_uniqueness_flags=skipped,selection_policy='ascending saved score; one flag per distinct original video and content hash; previous review is irrelevant',
        selected_samples_seen_in_previous_reviews=[r['sample_id'] for r in selected if r['sample_id'] in previous_samples],
        previously_reviewed_selected_flags=[r['sample_id'] for r in selected if ((r['sample_id'],r['native_class_index']) if chimp else r['sample_id']) in excluded],
        input_hashes={str((SOURCE/name).relative_to(PROJECT)):sha(SOURCE/name) for name in inputs+review_inputs+[str(meta_path.relative_to(SOURCE)),'run.py']})
    return rows,selected,provenance,meta


def require_blank_review():
    records=read_csv(ROOT/'review/review_template.csv')
    expected={f'case_{i:03d}' for i in range(1,21)}
    need(len(records)==20 and {r['case_id'] for r in records}==expected,'Existing review case IDs invalid')
    if DISCARD_CURRENT_DECISIONS:
        need(REFRESH_MODE and DATASET=='ChimpACT','Discard permission applies only to explicitly refreshed ChimpACT confidence review')
        return
    need(all(not r.get(k,'').strip() for r in records for k in ['reviewer_name','decision','short_reason','optional_notes']),
         'Human review entries exist; refusing to replace case identities or decisions')


def render_safe(case,row,native,meta,panaf,chimp,media):
    """Verify replacement files in a temporary in-workspace directory, then replace."""
    def render(directory):
        if DATASET=='ChimpACT':return chimp.media_one(dict(case_id=case),row,media_directory=directory)
        previous_out=panaf.out
        def media_out(name):
            relative=Path(name)
            need(relative.parts[:2]==('review','media') and relative.name in [case+'.mp4',case+'.jpg'],'Unexpected renderer output')
            return directory/relative.name
        panaf.out=media_out
        try:return panaf.render_review(case,row,native,meta)
        finally:panaf.out=previous_out
    if not REFRESH_MODE:return render(media)
    require_blank_review()
    with tempfile.TemporaryDirectory(prefix='.refresh-',dir=media) as temporary:
        directory=Path(temporary).resolve()
        need(directory.parent==media.resolve() and directory.is_relative_to(ROOT),'Temporary output outside intended media directory')
        proof=render(directory)
        for extension in ['mp4','jpg']:
            target=(media/(case+'.'+extension)).resolve()
            need(target.parent==media.resolve() and target.is_relative_to(ROOT),'Replacement path outside review media')
            (directory/target.name).replace(target)
    return proof


def validate_and_render(rows,selected,meta,panaf,chimp):
    presented=[dict(r) for r in selected];random.Random(SEED).shuffle(presented)
    public=[];hidden=[];cache={}
    media=out('review/media/case_001.mp4').parent
    for k,record in enumerate(presented,1):
        case=f'case_{k:03d}';row=rows[record['row_index']]
        need(REFRESH_MODE or (not (media/f'{case}.mp4').exists() and not (media/f'{case}.jpg').exists()),'Existing review evidence will not be overwritten without explicit refresh')
        log(f'Native review media {k}/20: {case}, {row["video"]}')
        if DATASET=='ChimpACT':
            if row['video'] not in cache:cache[row['video']]=chimp.raw_video(row['video'])
            matches=[(pos,a,image) for pos,a,image in cache[row['video']].get(row['frame_index'],[]) if str(a['bbox_id_ori'])==row['chimp_id']]
            need(len(matches)==1 and matches[0][0]==row['raw_annotation_position'],'Chimp native anchor/UUID cannot be matched')
            pos,a,image=matches[0];raw=a['behaviors']
            need(sorted(raw)==sorted(json.loads(row['raw_behavior_ids'])),'Original native raw labels differ, including raw 0')
            need((record['native_class_index'] in raw)==(record['direction']=='QUESTION_EXISTING_POSITIVE'),'Native direction/target mismatch')
            need(a['bbox']==json.loads(row['raw_bbox_xywh']),'Original native XYWH box differs')
            proof=render_safe(case,row,cache[row['video']],meta,panaf,chimp,media)
            first=proof['clip_first_frame'];last=proof['clip_last_frame'];fps=proof['fps'];start=end=anchor=row['frame_index']
            need(proof['decoded_frames']==last-first+1 and first<=anchor<=last,'Incomplete native frame-context video')
            need(any(e['role']=='TARGET' and e['source_frame']==anchor for e in proof['drawn_box_provenance']),'Anchor not boxed with native target')
            original='; '.join(json.loads(row['given_labels'])) or '(empty native annotation)';target=row['chimp_id']
            description=chimp.DEFINITIONS[record['native_class_index']]
            warning=proof['evidence_warning']+' The question concerns the exact annotated anchor frame only; surrounding frames do not imply label persistence.'
            coverage=proof['native_bbox_coverage'];native_provenance=dict(source_annotation=row['source_annotation'],
                raw_annotation_position=pos,raw_annotation_id=a['id'],raw_image_id=a['image_id'],raw_image_filename=image['file_name'],
                native_behaviors=raw,native_bbox_xywh=a['bbox'],frame_rule='numeric native image filename stem * 10 = source video frame index')
        else:
            if row['video'] not in cache:cache[row['video']]=panaf.native_review_frames(row,meta)
            panaf.validate_native_clip(row,cache[row['video']]);proof=render_safe(case,row,cache[row['video']],meta,panaf,chimp,media)
            first=proof['first_frame'];last=proof['last_frame'];fps=proof['fps'];start=row['start_frame_index'];end=row['end_frame_index'];anchor=row['frame_index']
            need(first<=start<=anchor<=end<=last and proof['interval_target_frames']==row['annotated_instances'],'Questioned native clip not completely covered')
            original=row['original_action'];target=row['track_id'];description=panaf.WORKING_DESCRIPTIONS[original]
            warning=proof['evidence_warning'];coverage=proof['target_box_coverage']
            native_provenance={key:row[key] for key in ['source_annotation','filtered_annotation','run_id','start_frame_index','end_frame_index','source_frame_id','source_detection_index','annotated_instances','anchor_bbox_xyxy']}
        public.append(dict(case_id=case,source_video=row['video'],native_target_id=target,original_labels=original,
            questioned_class=record['action'],flag_direction=record['direction'],clip_start_frame=start,clip_end_frame=end,
            anchor_frame=anchor,clip_start_timestamp=start/fps,clip_end_timestamp=end/fps,anchor_timestamp=anchor/fps,
            class_definition=description,video_path=f'media/{case}.mp4',anchor_image_path=f'media/{case}.jpg',
            evidence_warning=warning,interval_start_in_excerpt=(start-first)/fps,interval_end_in_excerpt=(end-first)/fps,
            interval_end_exclusive_in_excerpt=(end-first+1)/fps,anchor_in_excerpt=(anchor-first)/fps,
            excerpt_first_frame=first,excerpt_last_frame=last,excerpt_duration=(last-first+1)/fps,native_target_box_coverage=coverage,
            media_revision=proof['video_sha256'][:16]))
        hidden.append(dict(case_id=case,**record,native_target_id=target,
            native_annotation_provenance=json.dumps(native_provenance,separators=(',',':')),
            native_bbox_and_media_provenance=json.dumps(proof,separators=(',',':')),
            temporal_relationships='',experiment_provenance=''))
    return public,hidden


def temporal_links(public,hidden):
    by_case={r['case_id']:r for r in public};same_video=same_target=interval_overlap=context_overlap=0
    for index,h in enumerate(hidden):
        a=by_case[h['case_id']];links=[]
        for j,other in enumerate(hidden):
            if index==j:continue
            b=by_case[other['case_id']]
            if a['source_video']!=b['source_video']:continue
            same=a['native_target_id']==b['native_target_id']
            overlap=max(a['clip_start_frame'],b['clip_start_frame'])<=min(a['clip_end_frame'],b['clip_end_frame'])
            context=max(a['excerpt_first_frame'],b['excerpt_first_frame'])<=min(a['excerpt_last_frame'],b['excerpt_last_frame'])
            links.append(dict(other_case_id=other['case_id'],other_sample_id=other['sample_id'],same_target=same,
                questioned_interval_overlap=overlap,review_context_overlap=context))
            if j>index:
                same_video+=1;same_target+=int(same);interval_overlap+=int(same and overlap);context_overlap+=int(same and context)
        h['temporal_relationships']=json.dumps(links,separators=(',',':'))
    return dict(same_video_pairs=same_video,same_video_and_native_target_pairs=same_target,
        same_target_questioned_interval_overlap_pairs=interval_overlap,same_target_review_context_overlap_pairs=context_overlap,
        distinct_videos=len({r['source_video'] for r in public}),distinct_target_samples=20,
        interpretation='Pair counts, not independently adjudicated behavioural episodes. Temporal neighbors are retained; no video/session/diversity quota.')


def make_html(public):
    payload=json.dumps(public,ensure_ascii=False).replace('</','<\\/')
    instructions=('MISSING_POSITIVE: FLAG_CORRECT means the questioned class is genuinely present but missing; '
        'QUESTION_EXISTING_POSITIVE: FLAG_CORRECT means that existing positive label is wrong. '
        'FLAG_INCORRECT means the native annotation for the questioned class is supported. '
        'Correctness of a different given label does not settle whether the questioned class is missing. '
        'Judge the exact annotated anchor frame using context; do not infer extra overlapping labels automatically.' if DATASET=='ChimpACT' else
        'FLAG_CORRECT means the original assigned label is wrong. FLAG_INCORRECT means it is supported. '
        'Judge the complete marked clip interval, not unrelated actions in surrounding context. '
        'A correct flag does not establish a replacement label. For sitting_on_back, judge the native passenger target, not the carrier.')
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__DATASET__ annotation review</title><style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 18px;background:#f3f4f6;color:#182534}header,main{background:white;padding:22px;border-radius:12px;margin-bottom:18px}video,img{width:100%;background:#111}button,select{font:inherit;padding:9px;margin:4px}dt{font-weight:650;margin-top:10px}dd{margin:3px 0;overflow-wrap:anywhere}aside{padding:12px;background:#fff1cb;line-height:1.5}.track{height:14px;background:#dce1e8;position:relative;margin:15px 0}.interval{height:100%;background:#d89a00;position:absolute;min-width:3px}summary{padding:12px;cursor:pointer}p{line-height:1.5}</style>
<header><h1>__DATASET__: review one native annotation</h1><p>Record decisions in <a href="review_template.csv" download>review_template.csv</a> using Excel or a CSV editor. <b>The webpage does not save decisions.</b> Save the CSV regularly and preserve all case IDs.</p><p>__INSTRUCTIONS__</p><p><b>AMBIGUOUS:</b> visible target, unresolved behaviour/policy. <b>INSUFFICIENT_VISUAL_EVIDENCE:</b> target identity, visibility or motion evidence is inadequate. Use exact decision values and provide reviewer name and a short reason.</p><button id="prev">Previous</button><select id="choose"></select><button id="next">Next</button></header><main id="case"></main>
<script>const cases=__CASES__;let position=0;const choose=document.getElementById('choose');function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}cases.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.case_id;choose.append(o);});function seek(t){document.getElementById('video').currentTime=Math.max(0,t);}function show(i){position=Math.max(0,Math.min(cases.length-1,i));choose.value=position;const r=cases[position];document.getElementById('case').innerHTML=`<h2>${esc(r.case_id)} (${position+1}/${cases.length})</h2><dl><dt>Source video / native target</dt><dd>${esc(r.source_video)} / ${esc(r.native_target_id)}</dd><dt>Original native label(s)</dt><dd>${esc(r.original_labels)}</dd><dt>Questioned class / flag direction</dt><dd>${esc(r.questioned_class)} / ${esc(r.flag_direction)}</dd><dt>Questioned interval — inclusive source frame indices</dt><dd>${r.clip_start_frame}–${r.clip_end_frame}, ${r.clip_start_timestamp.toFixed(3)}–${r.clip_end_timestamp.toFixed(3)} seconds</dd><dt>Anchor</dt><dd>Frame ${r.anchor_frame}, ${r.anchor_timestamp.toFixed(3)} seconds</dd><dt>Definition / working description</dt><dd>${esc(r.class_definition)}</dd></dl><aside>${esc(r.evidence_warning)}</aside><div class="track"><span class="interval" style="left:${100*r.interval_start_in_excerpt/r.excerpt_duration}%;width:${100*(r.interval_end_exclusive_in_excerpt-r.interval_start_in_excerpt)/r.excerpt_duration}%"></span></div><p>Gold marks the questioned interval. A single annotated frame is an instant, not an inferred action duration.</p><button id="jumpstart">Interval start</button><button id="jumpanchor">Anchor</button><button id="jumpend">Interval end</button><video id="video" controls preload="metadata" src="${esc(r.video_path)}?revision=${esc(r.media_revision)}"></video><p>Anchor within excerpt: ${r.anchor_in_excerpt.toFixed(3)} seconds. Native target boxes on ${(100*r.native_target_box_coverage).toFixed(1)}% of excerpt frames.</p><details open><summary>Anchor image — confirm the native target</summary><img src="${esc(r.anchor_image_path)}?revision=${esc(r.media_revision)}" alt="Native target at annotated anchor"></details>`;document.getElementById('jumpstart').onclick=()=>seek(r.interval_start_in_excerpt);document.getElementById('jumpanchor').onclick=()=>seek(r.anchor_in_excerpt);document.getElementById('jumpend').onclick=()=>seek(r.interval_end_in_excerpt);}choose.onchange=()=>show(Number(choose.value));document.getElementById('prev').onclick=()=>show(position-1);document.getElementById('next').onclick=()=>show(position+1);if(cases.length)show(0);</script></html>'''
    return template.replace('__DATASET__',DATASET).replace('__INSTRUCTIONS__',instructions).replace('__CASES__',payload)


def verify_page(public):
    node=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
    need(node.is_file(),'Node runtime needed for page verification')
    script=r'''
const fs=require('fs'),vm=require('vm'),path=require('path');const root=process.argv[2];
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');const source=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes={};function element(){return {children:[],innerHTML:'',value:'',currentTime:0,append(o){this.children.push(o);}};}
const document={getElementById(id){return nodes[id] ||= element();},createElement(){return element();}};
const ctx=vm.createContext({document});vm.runInContext(source,ctx);const cases=vm.runInContext('cases',ctx);
if(cases.length!==20||nodes.choose.children.length!==20)throw Error('Wrong case count');
for(let i=0;i<20;i++){vm.runInContext(`show(${i})`,ctx);const r=cases[i];if(!nodes.case.innerHTML.includes(r.video_path)||!nodes.case.innerHTML.includes(r.anchor_image_path))throw Error('Case-media mismatch');
 for(const key of ['video_path','anchor_image_path'])if(!fs.statSync(path.join(root,r[key])).size)throw Error('Missing media');
 for(const [b,f]of [['jumpstart','interval_start_in_excerpt'],['jumpanchor','anchor_in_excerpt'],['jumpend','interval_end_in_excerpt']]){nodes[b].onclick();if(nodes.video.currentTime!==r[f])throw Error('Incorrect temporal seek');}}
nodes.next.onclick();if(vm.runInContext('position',ctx)!==19)throw Error('Next boundary');nodes.prev.onclick();if(vm.runInContext('position',ctx)!==18)throw Error('Previous');nodes.choose.value='0';nodes.choose.onchange();nodes.prev.onclick();if(vm.runInContext('position',ctx)!==0)throw Error('Selector/previous boundary');
if(html.includes('fetch(')||html.includes('localStorage')||html.includes('<script src='))throw Error('Unexpected network or persistence dependency');
console.log('PASS: 20 HTML views, navigation, seeking and 40 local media links. Interactive browser playback not automated.');
'''
    result=subprocess.run([str(node),'-',str(ROOT/'review')],input=script,text=True,capture_output=True)
    need(result.returncode==0,'HTML verification failed: '+result.stderr);log(result.stdout.strip())
    text=(ROOT/'review/index.html').read_text(encoding='utf-8')
    for private in ['quality_score','model_probability','model_probabilities','original_global_rank','selected_rank','eligible_rank','suggested_alternative','frac_noise']:
        need(private not in text and all(private not in r for r in public),'Private selection metadata exposed: '+private)


def check_records(records):
    expected={f'case_{i:03d}' for i in range(1,21)};ids=[r.get('case_id','') for r in records]
    valid=len(ids)==20 and len(set(ids))==20 and set(ids)==expected
    complete=0;invalid=[];blank=[]
    for r in records:
        filled=any(r.get(k,'').strip() for k in ['reviewer_name','decision','short_reason','optional_notes'])
        if r.get('decision','').strip() in DECISIONS and r.get('reviewer_name','').strip() and r.get('short_reason','').strip():complete+=1
        elif filled:invalid.append(r.get('case_id','(missing)'))
        else:blank.append(r.get('case_id','(missing)'))
    return dict(valid_case_ids=valid,complete=complete,invalid_rows=invalid,blank_rows=blank)


def check_review():
    path=ROOT/'review/review_template.csv';before=sha(path);result=check_records(read_csv(path));need(before==sha(path),'Read-only checker altered CSV')
    print(DATASET,'REVIEW',json.dumps(result));done=result['valid_case_ids'] and result['complete']==20 and not result['invalid_rows']
    print('COMPLETE' if done else 'INCOMPLETE: exact decision, reviewer name and short reason required for all 20 cases.')
    return 0 if done else 1


def self_test():
    records=[dict(sample_id='a',native_class_index=1,quality_score=.2,source_video='v1',source_video_sha256='h1'),
             dict(sample_id='a',native_class_index=2,quality_score=.1,source_video='v1',source_video_sha256='h1'),
             dict(sample_id='b',native_class_index=1,quality_score=.3,source_video='v2',source_video_sha256='h2')]
    selected,skipped=select_distinct(records,2)
    need([r['native_class_index'] for r in selected]==[2,1] and len(skipped)==1 and skipped[0]['eligible_rank']==2,'Duplicate-skipping/ranking test failed')
    more=[dict(records[1]),dict(records[1],sample_id='another-frame',quality_score=.12),
          dict(records[1],sample_id='duplicate-file',source_video='different-name',quality_score=.13),dict(records[2])]
    unique,skip=select_distinct(more,2)
    need([r['source_video'] for r in unique]==['v1','v2'] and [r['skip_reason'] for r in skip]==
         ['same_source_video_already_selected','identical_original_video_content_already_selected'],'Unique-video/content ranking safeguard failed')
    blank=[dict(case_id=f'case_{i:03d}',reviewer_name='',decision='',short_reason='',optional_notes='') for i in range(1,21)]
    need(check_records(blank)['valid_case_ids'] and check_records(blank)['complete']==0,'Blank review checker failed')
    for row in blank:row.update(reviewer_name='r',decision='FLAG_INCORRECT',short_reason='valid')
    need(check_records(blank)['complete']==20,'Complete review checker failed')
    blank[0]['decision']='incorrect';need(check_records(blank)['invalid_rows']==['case_001'],'Exact decision safeguard failed')
    try:out('../forbidden.tmp')
    except RuntimeError:pass
    else:raise RuntimeError('Output-boundary test failed')
    log('PASS: ranking, distinct-sample skip logging, exact decisions, blank/complete checker and output-boundary self-tests')


def generate(refresh=False,discard=False):
    global REFRESH_MODE,DISCARD_CURRENT_DECISIONS
    REFRESH_MODE=refresh
    DISCARD_CURRENT_DECISIONS=discard
    need(not discard or (refresh and DATASET=='ChimpACT'),'Discard requires explicit ChimpACT confidence refresh')
    discarded_count=0
    if refresh:
        need((ROOT/'review').is_dir() and (ROOT/'results').is_dir(),'No existing confidence review package to refresh')
        require_blank_review()
        if discard:discarded_count=sum(bool(r.get('decision','').strip()) for r in read_csv(ROOT/'review/review_template.csv'))
    else:need(not (ROOT/'review').exists() and not (ROOT/'results').exists(),'Existing results/review require --refresh-unique-videos; human entries are protected')
    self_test();rows,selected,provenance,meta=load_candidates()
    provenance['discarded_current_confidence_decisions_at_owner_request']=discarded_count
    # Private module instances; in-memory path rebinding NEVER edits source scripts.
    panaf=module(PROJECT/'data_quality/PanAf500_cleanlabs/run.py','saved_panaf_media_utilities')
    chimp=module(PROJECT/'data_quality/chimpact_cleanlab_redo/run.py','saved_chimpact_media_utilities') if DATASET=='ChimpACT' else None
    panaf.ROOT=ROOT;panaf.out=out
    before=source_hashes();outside_before=panaf.guard()
    public,hidden=validate_and_render(rows,selected,meta,panaf,chimp)
    temporal=temporal_links(public,hidden)
    audit=[dict(r,selection_status='SELECTED') for r in selected]
    audit += [dict(r,model_probabilities='',selection_status=r['skip_reason']) for r in provenance['skipped_uniqueness_flags']]
    audit.sort(key=lambda r:r['eligible_rank'])
    write_csv('results/ranked_flags.csv',audit,fields=list(selected[0])+['selection_status']+(['skip_reason'] if provenance['skipped_uniqueness_flags'] else []))
    provenance['skipped_uniqueness_flags']=[{k:r[k] for k in ['sample_id','native_class_index','quality_score','original_global_rank','eligible_rank','source_video','skip_reason']} for r in provenance['skipped_uniqueness_flags']]
    write_csv('review/review_cases.csv',public)
    if refresh:require_blank_review()
    write_csv('review/review_template.csv',[dict(case_id=r['case_id'],reviewer_name='',decision='',short_reason='',optional_notes='') for r in public])
    out('review/index.html').write_text(make_html(public),encoding='utf-8');verify_page(public)
    expected={f'case_{i:03d}' for i in range(1,21)}
    need({r['case_id'] for r in public}=={r['case_id'] for r in hidden}==expected,'Public/private case IDs differ')
    need({r['sample_id'] for r in hidden}=={r['sample_id'] for r in selected} and len(hidden)==20,'Selected flag coverage differs')
    need(len({r['source_video'] for r in hidden})==20 and len({r['source_video_sha256'] for r in hidden})==20,
         'Repeated original source video/content remains')
    check=check_records(read_csv(ROOT/'review/review_template.csv'))
    need(check['valid_case_ids'] and check['complete']==0 and len(check['blank_rows'])==20,'Reviewer decisions prefilled or misaligned')
    need(len(list((ROOT/'review/media').glob('*.mp4')))==len(list((ROOT/'review/media').glob('*.jpg')))==20,'Wrong media count')
    need(before==source_hashes(),'An existing experiment/result/review was modified')
    need(outside_before==panaf.guard(),'Original source datasets or other workspace files changed')
    quality=[r['quality_score'] for r in selected];classes=dict(Counter(r['action'] for r in selected));directions=dict(Counter(r['direction'] for r in selected))
    provenance.update(seed=SEED,selected_cases=20,temporal=temporal,classes=classes,directions=directions,
        quality=dict(lowest=min(quality),median=float(np.median(quality)),highest=max(quality)),
        source_experiment_sha256=before,all_sources_preserved=True,no_models_loaded=True,no_training=True,no_cleanlab_calls=True,
        html_check='20-page DOM JavaScript/navigation/seek/local-link harness; actual browser playback not automated',
        utility_sources={str(p.relative_to(PROJECT)):sha(p) for p in [PROJECT/'data_quality/PanAf500_cleanlabs/run.py']+([PROJECT/'data_quality/chimpact_cleanlab_redo/run.py'] if chimp else [])})
    hidden[0]['experiment_provenance']=json.dumps(provenance,separators=(',',':'))
    write_csv('review/hidden_metadata.csv',hidden)
    lines=[f'# {DATASET} confidence-ranking review','', 'Status: **PASS — READY FOR MANUAL REVIEW**. Manual-review outcomes: **PENDING**.', '',
        'These 20 cases were selected by ascending saved label-quality score from the original Cleanlab-flagged population, keeping one strongest flag per unique original source video/content. Previous review status does not exclude or prioritise a candidate. The scores are not calibrated probabilities of annotation errors.', '',
        f"Read-only source: {SOURCE.relative_to(PROJECT).as_posix()}. Original pool: frac_noise=1.0; {provenance['original_flags']} flagged {'sample-class pairs' if DATASET=='ChimpACT' else 'clips'}, {provenance['original_unique_samples']} unique samples. Previously reviewed flags excluded: {provenance['reviewed_flags_excluded']}; eligible remaining flags: {provenance['eligible_flags']} ({provenance['eligible_unique_samples']} distinct source samples).",
        'Updated owner instruction supersedes the earlier unreviewed-only selection. Previously reviewed flags ARE eligible; none are excluded because of review status. Original decisions/reasons remain untouched and never influence score ranking. Any previous occurrence is recorded only for provenance. Source review mappings are validated against the primary issue mask.',
        'Method: reuse saved per-class self_confidence for native 23-class multi-label ChimpACT, or saved original-label softmax self_confidence for nine-class single-label PanAf500. No score recomputation, threshold search, feature extraction, model loading or training. All source issue/sample/score mappings and artifact hashes verified. Numeric native namespaces stay dataset-specific.',
        f"Original native model mapping: {json.dumps(provenance['mapping'])}. ChimpACT raw/model IDs are 0..22 and action_list IDs are raw+1. PanAf source stores behaviour strings; model indices 0..8 follow its saved mapping. No cross-dataset harmonisation.",
        f"Ranking: ascending saved score, stable sample-ID/native-index ties; greedily retain the strongest candidate from each original source video and SHA256 content identity, until 20 are selected. No class/direction balancing or threshold tuning. Stronger flags skipped solely for sample/video/content duplication: {len(provenance['skipped_uniqueness_flags'])}; every original/global/eligible rank and reason is recorded in ranked_flags.csv and coordinator provenance. Previously reviewed selected exact flags: {provenance['previously_reviewed_selected_flags']}.",
        f"Lowest / median / highest quality score: {min(quality):.12g} / {np.median(quality):.12g} / {max(quality):.12g}. Class scales need not be comparable. Original class distribution: {classes}. Flag directions: {directions}.",
        f"Temporal relationships: {temporal}. There are 20 different source recordings and content hashes, not 20 clips of repeated recordings. Different ChimpACT clip files may share a parent recording/session; no claim of 20 independent sessions is made. The one-video uniqueness rule is intentional: these are the strongest flags under that constraint, rather than the unrestricted top 20 pairs. This is not a randomized comparison proving improved confirmation rate.",
        '', '## Selected native flags', '', '| Selected rank | Stable sample ID | Native class | Direction | Quality score | Original global rank |','|---:|---|---|---|---:|---:|']
    lines += [f"| {r['selected_rank']} | {r['sample_id']} | {r['action']} | {r['direction']} | {r['quality_score']:.12g} | {r['original_global_rank']} |" for r in selected]
    lines += ['', '## Review and integrity', '',
        'Presentation is shuffled with seed 20261029; case numbers do not reveal score order. All scores, probabilities, original/selected ranks, model alternatives, source hashes, native-box provenance and temporal links are coordinator-only in hidden_metadata.csv / results/ranked_flags.csv / this SUMMARY. Avoid these until initial judgement. No hidden scores/probabilities/ranks enter the viewer or public case CSV.',
        'Native-media utilities are imported read-only from the existing experiments, with output paths bound in memory to this new folder. There are no copied model/feature/OOF arrays. Both new entrypoints can run independently against the existing source experiments. Every derived video was fully decoded and every anchor opened. Original native target boxes only; no detector/tracker/interpolation or neighbouring-target substitution. All labelled PanAf clip frames are covered with context; ChimpACT flags concern one exact annotated frame, with chronological context and a highlighted anchor, not an inferred action-duration segment. Native sparse-box/identity warnings are preserved.',
        'Open review/index.html locally in Chrome/Edge. Judge the original label (PanAf) or the questioned class/direction (ChimpACT). ChimpACT definitions reuse the original official-ethogram paraphrases; PanAf descriptions reuse the explicitly labelled Stage 1 working glosses, not invented formal exclusion rules. The page requires no server/account/network. JavaScript navigation, all case links and temporal seek buttons passed a DOM harness; actual interactive browser playback was not automated.',
        'The page DOES NOT AUTOSAVE. Save reviewer_name, exact decision, short_reason and optional_notes in review/review_template.csv. Decisions: FLAG_CORRECT (suspected issue real), FLAG_INCORRECT (annotation for the question supported), AMBIGUOUS, INSUFFICIENT_VISUAL_EVIDENCE. All 20 rows start blank; no outcome or confirmation rate is invented. '+
        (f'{discarded_count} partial decisions in the superseded confidence package were discarded at the owner\'s explicit request; all older completed source experiments/reviews remain unchanged. ' if discard else 'No completed decisions were cleared. ')+
        'Reload the existing HTML page to load the refreshed cases/media.',
        f'Completion check from project root: `.venv/Scripts/python.exe -B {ROOT.relative_to(PROJECT).as_posix()}/run.py --check-review`.',
        'Original experiments, prior human reviews, source datasets, official splits, harmonisation, other workspace files and Git configuration were checked unchanged. No staging, commits or pushes. Required provenance is embedded in the first hidden-metadata row; no extra cache or report directory.',
        '', '**STOP: Awaiting manual adjudication.**', '']
    out('SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
    log(f"PASS | source excluded={provenance['reviewed_flags_excluded']} | eligible={provenance['eligible_flags']} | selected=20 | directions={directions}")
    log(f'Lowest / median / highest score: {min(quality):.12g} / {np.median(quality):.12g} / {max(quality):.12g}')
    log(f'Videos 20/20; anchors 20/20; original results preserved; interface: {ROOT/"review/index.html"}')
    REFRESH_MODE=False
    DISCARD_CURRENT_DECISIONS=False


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);m=parser.add_mutually_exclusive_group()
    m.add_argument('--check-review',action='store_true');m.add_argument('--self-test',action='store_true')
    m.add_argument('--refresh-unique-videos',action='store_true',help='Replace only a fully blank confidence package: strongest flag per 20 unique original videos; prior reviews remain eligible')
    parser.add_argument('--discard-current-decisions',action='store_true',help='Explicitly discard partial ChimpACT confidence decisions during an authorized refresh; original source reviews remain immutable')
    args=parser.parse_args()
    if args.check_review:sys.exit(check_review())
    if args.self_test:self_test()
    else:generate(refresh=args.refresh_unique_videos,discard=args.discard_current_decisions)
