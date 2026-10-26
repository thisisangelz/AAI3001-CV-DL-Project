"""New, bounded native-annotation-only review experiment. No model or Cleanlab calls.

prepare -> Artifact Tool author_tables.mjs -> media -> verify. Originals never written.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import textwrap
import time
import cv2
import imageio_ffmpeg
import numpy as np

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PROJECT=BASE.parents[1]
OOF=BASE/'full_oof_v1'
OLD=BASE/'cleanlab_v1'
SENS=BASE/'cleanlab_threshold_diagnostic_v1'
RAW=PROJECT/'data/ChimpACT_release_v1'
CANON=PROJECT/'dataset_harmonisation/chimpact_chimp_annotations.csv'
SEED=20261026
DECISIONS=['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE']

def need(ok,message):
    if not ok:raise AssertionError(message)

def out(name):
    p=(ROOT/name).resolve()
    need(p.is_relative_to(ROOT) and p!=ROOT,'Output escaped new directory')
    p.parent.mkdir(parents=True,exist_ok=True)
    return p

def save(name,value):
    with out(name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprint(p):
    st=p.stat();return dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
def xyxy(a):
    x,y,w,h=map(float,a['bbox']);return [x,y,x+w,y+h]

class Native:
    def __init__(self,video):
        self.path=RAW/'labels'/(video+'.json')
        self.data=read(self.path)
        self.images={int(i['id']):i for i in self.data['images']}
        self.by_frame=defaultdict(list)
        for pos,a in enumerate(self.data['annotations']):
            im=self.images[int(a['image_id'])]
            frame=int(Path(im['file_name']).stem)*10
            self.by_frame[frame].append((pos,a))
    def target(self,frame,uuid):
        matches=[(p,a) for p,a in self.by_frame.get(frame,[]) if a['bbox_id_ori']==uuid]
        need(len(matches)==1,'Missing/ambiguous native frame/UUID')
        return matches[0]

def protect():
    paths={p for p in BASE.rglob('*') if p.is_file() and not p.is_relative_to(ROOT)}
    paths|={p for p in (RAW/'labels').rglob('*') if p.is_file()}
    paths|={p for p in RAW.glob('*') if p.is_file()}
    paths|={CANON,PROJECT/'dataset_harmonisation/chimpact_action_id_mapping.csv',PROJECT/'notebooks/video_pipeline/chimpact.py'}
    # Hashing prior review bytes preserves them, but their human fields are NEVER parsed.
    result={}
    for i,p in enumerate(sorted(paths),1):
        result[str(p.resolve())]=fingerprint(p)
        if i%400==0:print('Protect previous artifacts (hash only):',i,'/',len(paths),flush=True)
    metadata={str(p.resolve()):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in RAW.rglob('*') if p.is_file()}
    save('metadata/source_integrity_before.json',dict(hashes=result,dataset_metadata=metadata))
    print('Protected',len(paths),'SHA-256 inputs;',len(metadata),'dataset file metadata entries. No previous decisions parsed.',flush=True)

def prepare():
    need(not out('metadata/selection.json').exists(),'Cohort already frozen; refuse re-selection')
    protect()
    target=rows(OOF/'corrected_targets_full_v1.csv')
    population=rows(OOF/'official_training_population.csv')
    folds=rows(OOF/'oof_fold_assignment.csv')
    names=read(OOF/'class_order_v1.json')['class_names']
    action_list=(RAW/'action_list.txt').read_text(encoding='utf-8')
    official={int(i)-1:n for n,i in re.findall(r'name:\s*"([^"]+)"\s*id:\s*(\d+)',action_list)}
    need(len(names)==23 and names==[official[j] for j in range(23)] and names[0]=='moving','Native class/index contract')
    ids=[r['sample_id'] for r in target]
    need(len(ids)==len(set(ids))==44668,'Official-training size/identity')
    need(all([r['sample_id'] for r in source]==ids for source in [population,folds]),'OOF sample order')
    probs=np.load(OOF/'oof_pred_probs_full_v1.npy',allow_pickle=False)
    scores=np.load(OLD/'per_class_quality_scores.npy',allow_pickle=False)
    support=np.load(OOF/'oof_class_supported_mask.npy',allow_pickle=False)
    truth=np.zeros((len(ids),23),dtype=np.uint8)
    native={};video_info={};integrity_errors=[]
    canonical=rows(CANON)
    canon={(r['video_id'],int(r['frame_index']),r['bbox_id_ori']):r for r in canonical if r['split']=='train'}
    need(len(canon)==44668,'Canonical official-training key count')
    for i,r in enumerate(target):
        video=r['video'];frame=int(r['frame_index']);uuid=r['chimp_id']
        if video not in native:
            native[video]=Native(video)
            cap=cv2.VideoCapture(r['source_video_path']);need(cap.isOpened(),'Missing source video')
            video_info[video]=dict(fps=float(cap.get(cv2.CAP_PROP_FPS)),frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        try:
            pos,a=native[video].target(frame,uuid)
            c=canon[video,frame,uuid]
            labels=json.loads(r['corrected_model_indices'])
            need(set(labels)==set(a['behaviors'])==set(json.loads(c['model_class_index'])),'Raw/corrected/canonical actions')
            need(all(type(j)==int and 0<=j<23 for j in labels),'Raw labels outside native range')
            need(pos==int(r['raw_annotation_position'])==int(c['source_annotation_index']) and str(a['id'])==r['raw_annotation_id'],'Raw annotation pointer')
            need(np.allclose(xyxy(a),json.loads(r['bbox_xyxy']),rtol=0,atol=1e-8),'Corrected/native anchor bbox')
            need(np.allclose(xyxy(a),[float(c[k]) for k in ['bbox_x1','bbox_y1','bbox_x2','bbox_y2']],rtol=0,atol=1e-8),'Canonical/native anchor bbox')
            im=native[video].images[int(a['image_id'])];b=xyxy(a);info=video_info[video]
            need(im['width']==info['width'] and im['height']==info['height'],'Native image/video dimensions')
            need(0<=frame<info['frames'] and info['fps']>0 and b[2]>b[0] and b[3]>b[1] and min(b)>=0 and b[2]<=info['width']+1 and b[3]<=info['height']+1,'Anchor bounds')
            truth[i,labels]=1
        except (AssertionError,KeyError) as e:integrity_errors.append(dict(sample_id=r['sample_id'],reason=str(e)))
    valid={i for i,r in enumerate(target) if r['sample_id'] not in {e['sample_id'] for e in integrity_errors}}
    need(not integrity_errors,'Population native integrity failures; stop rather than silently filter')
    need(probs.shape==scores.shape==support.shape==truth.shape and support.dtype==bool,'Matrix shape/types')
    need(np.isfinite(probs).all() and np.isfinite(scores).all() and np.all((probs>=0)&(probs<=1)),'Probability/quality validity')
    # Existing multilabel per-class self_confidence, not example-aggregated score.
    need(np.allclose(scores,np.where(truth==1,probs,1-probs),rtol=0,atol=1e-12),'Saved per-class scoring identity')
    masks={tag:np.load(SENS/f'variant_masks/prune_by_noise_rate_frac_{tag}.npy',allow_pickle=False) for tag in ['0p25','0p5','1p0']}
    need(all(m.shape==truth.shape and m.dtype==bool for m in masks.values()),'Saved fraction mask dimensions')
    need(np.array_equal(masks['1p0'],np.load(OLD/'raw_issue_mask.npy',allow_pickle=False)),'Original mask equivalence')
    need(not (masks['0p25']&~masks['0p5']).any() and not (masks['0p5']&~masks['1p0']).any(),'Saved masks must be nested at pair level')
    bands={'A':masks['0p25']&support,'B':masks['0p5']&~masks['0p25']&support,'C':masks['1p0']&~masks['0p5']&support}
    need(not any((bands[a]&bands[b]).any() for a,b in [('A','B'),('A','C'),('B','C')]),'Tier overlap')
    pools={};ranks={}
    for tier,mask in bands.items():
        pairs=[(int(i),int(j)) for i,j in zip(*np.nonzero(mask)) if i in valid]
        pairs.sort(key=lambda ij:(float(scores[ij]),ids[ij[0]],ij[1]))
        pools[tier]=pairs;ranks[tier]={ij:k+1 for k,ij in enumerate(pairs)}
        print('Saved-mask tier',tier,'eligible pairs',len(pairs),'classes',len({j for i,j in pairs}),flush=True)
    selected=[];used_samples=set();video_counts=Counter();session_counts=Counter();class_counts=Counter();tier_classes=Counter();directions=Counter();uuid_keys=set()
    # 10 rounds across A/B/C. Diversity constraints fixed before looking at cases.
    # Best per-class-score candidate within underrepresented direction/classes.
    for round_number in range(10):
        for tier in ['A','B','C']:
            eligible=[]
            for i,j in pools[tier]:
                r=target[i];key=(r['video'],r['chimp_id'],j)
                if i in used_samples or key in uuid_keys or video_counts[r['video']]>=1 or session_counts[r['session_id']]>=3 or class_counts[j]>=4 or tier_classes[tier,j]>=2:continue
                eligible.append((i,j))
            if not eligible:continue
            i,j=min(eligible,key=lambda ij:(
                min(directions[tier,int(truth[ij])],4),
                tier_classes[tier,ij[1]],class_counts[ij[1]],session_counts[target[ij[0]]['session_id']],
                ranks[tier][ij]))
            r=target[i];selected.append(dict(row_index=i,class_index=j,tier=tier,tier_rank=ranks[tier][i,j],selection_round=round_number+1))
            used_samples.add(i);video_counts[r['video']]+=1;session_counts[r['session_id']]+=1;class_counts[j]+=1;tier_classes[tier,j]+=1;directions[tier,int(truth[i,j])]+=1;uuid_keys.add((r['video'],r['chimp_id'],j))
    need(len(selected)==30,'Fixed diversity constraints could not provide 30 cases; report shortfall before relaxing')
    random.Random(SEED).shuffle(selected)
    rules={r['action_name']:r for r in rows(BASE/'cleanlab_ethogram_v1/ETHOGRAM_RULE_TABLE.csv')}
    ranking={(r['sample_id'],int(r['class_index'])):r for r in rows(OLD/'cleanlab_class_issue_ranking.csv')}
    public=[];private=[];audits=[];selection=[]
    for order,sel in enumerate(selected,1):
        i,j=sel['row_index'],sel['class_index'];r=target[i];v=video_info[r['video']];frame=int(r['frame_index']);pos,a=native[r['video']].target(frame,r['chimp_id'])
        case=f'case_{order:03d}';direction='QUESTION_EXISTING_POSITIVE' if truth[i,j] else 'MISSING_POSITIVE';name=names[j]
        question=(f'Is {name} a valid label for the TARGET chimp at the annotated event/time?' if truth[i,j] else f'Does the TARGET chimp exhibit {name} at the annotated event/time?')
        rule=rules[name]
        pub=dict(case_id=case,sample_id=ids[i],video=r['video'],anchor_frame=frame,anchor_time_seconds=frame/v['fps'],fps=v['fps'],target_chimp_uuid=r['chimp_id'],native_bbox_xyxy=json.dumps(xyxy(a)),given_labels=json.dumps([names[k] for k in json.loads(r['corrected_model_indices'])]),candidate_class=name,candidate_class_index=j,direction=direction,review_question=question,official_definition=rule['official_definition'],ethogram_inclusion=rule['explicit_inclusion_rules'],ethogram_exclusion=rule['explicit_exclusion_rules'],ethogram_source=rule['source_url'],review_video=f'../media/{case}/context.mp4',anchor_image=f'../media/{case}/anchor.jpg')
        pub['decision_interpretation']=('FLAG_CORRECT = this candidate appears genuinely missing. FLAG_INCORRECT = original absence appears correct.' if direction=='MISSING_POSITIVE' else 'FLAG_CORRECT = existing positive appears incorrect. FLAG_INCORRECT = original positive appears valid.')
        public.append(pub)
        original=ranking[ids[i],j]
        need(float(original['cleanlab_issue_score'])==float(scores[i,j]) and int(original['given_target'])==int(truth[i,j]),'Saved ranking/class score alignment')
        hidden=dict(case_id=case,sample_id=ids[i],candidate_class=name,candidate_class_index=j,direction=direction,frac_noise_0p25=bool(masks['0p25'][i,j]),frac_noise_0p50=bool(masks['0p5'][i,j]),frac_noise_1p00=bool(masks['1p0'][i,j]),tier=sel['tier'],per_class_label_quality_score=float(scores[i,j]),oof_probability=float(probs[i,j]),oof_fold=int(folds[i]['held_out_fold']),rank_within_eligible_tier=sel['tier_rank'],original_pair_rank=int(original['rank']),support_status='SUPPORTED',selection_provenance='Existing saved pair masks; support gate; fixed direction/class/session/video diversity; ascending per-class score within strata; no prior decision read',selection_round=sel['selection_round'])
        private.append(hidden)
        audits.append(dict(**hidden,video=r['video'],session_id=r['session_id'],target_chimp_uuid=r['chimp_id'],native_annotation_file=str(native[r['video']].path),raw_annotation_position=pos,raw_annotation_id=a['id'],raw_image_id=a['image_id'],source_frame=frame,raw_image_filename=native[r['video']].images[int(a['image_id'])]['file_name'],native_anchor_box_matches=True,canonical_uuid_matches=True,raw_id_equals_model_index=True,mutually_exclusive_band_verified=True,model_or_interpolated_box_used=False))
        selection.append(dict(**sel,**pub,source_video_path=r['source_video_path'],session_id=r['session_id'],source_annotation=str(native[r['video']].path),raw_annotation_position=pos,raw_annotation_id=a['id']))
    blanks=[dict(case_id=p['case_id'],sample_id=p['sample_id'],candidate_class=p['candidate_class'],decision='',reviewer_name='',short_reason='',optional_notes='',reviewed_at='') for p in public]
    tables=[dict(path=str(out('review/REVIEW_CASES.csv')),columns=list(public[0]),rows=public),dict(path=str(out('metadata/REVIEW_CASES_HIDDEN.csv')),columns=list(private[0]),rows=private),dict(path=str(out('results/review.csv')),columns=list(blanks[0]),rows=blanks),dict(path=str(out('metadata/SELECTION_AUDIT.csv')),columns=list(audits[0]),rows=audits)]
    save('metadata/tables.json',tables)
    save('metadata/selection.json',selection)
    save('metadata/selection_policy.json',dict(seed=SEED,unit='sample x native class',population=len(ids),bands={k:int(b.sum()) for k,b in bands.items()},mutually_exclusive=True,saved_masks_nested=True,classes=names,moving_positive_count=int(truth[:,0].sum()),native_population_integrity_failures=integrity_errors,
        selection='Fixed greedy 10 rounds A/B/C; lexicographically least-represented polarity until four, candidate class within tier, global class, session, then lowest eligible tier rank. No human outcomes read. Nonrandom purposive cohort; presentation only is random.',caps=dict(video=1,parent_session=3,candidate_class_global=4,candidate_class_per_tier=2,video_uuid_class=1,sample=1),
        selected_by_tier=dict(Counter(s['tier'] for s in selected)),selected_directions=dict(Counter(p['direction'] for p in public)),class_counts={names[j]:n for j,n in class_counts.items()},session_counts=dict(session_counts),
        source_api=read(OLD/'installed_api_evidence.json'),method=read(OLD/'ranking_policy.json'),cleanlab_calls_this_run=0,
        original_training_rows='corrected_targets_full_v1.csv order',canonical_annotation= str(CANON),previous_human_decisions_read=False,ethogram_screen_used_for_selection=False))
    selected_source_hashes={s['source_video_path']:fingerprint(Path(s['source_video_path'])) for s in selection}
    save('metadata/selected_video_hashes_before.json',selected_source_hashes)
    digest=hashlib.sha256(json.dumps(public,sort_keys=True).encode()).hexdigest()
    with out('review/cases.js').open('x',encoding='utf-8') as f:f.write('window.REVIEW_PACKAGE = '+json.dumps(dict(package_id='chimpact_native_pair_review_v1',fingerprint=digest,cases=public),ensure_ascii=False)+';\n')
    print('Cohort frozen: 30 pairs, 30 distinct videos; directions',dict(Counter(p['direction'] for p in public)),flush=True)

def caption(image,lines):
    height=24*len(lines)+16
    canvas=np.zeros((image.shape[0]+height+(image.shape[0]+height)%2,image.shape[1]+image.shape[1]%2,3),dtype=np.uint8)
    canvas[:image.shape[0],:image.shape[1]]=image
    for k,line in enumerate(lines):cv2.putText(canvas,line,(10,image.shape[0]+24+k*24),cv2.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv2.LINE_AA)
    return canvas

def annotated(image,frame,s,native):
    result=image.copy();records=[];found=False
    # ONLY this source frame's raw annotation rows are consulted. No temporal fill.
    for pos,a in sorted(native.by_frame.get(frame,[]),key=lambda item:item[1]['bbox_id_ori']==s['target_chimp_uuid']):
        target=a['bbox_id_ori']==s['target_chimp_uuid'];found|=target;b=xyxy(a)
        color=(0,255,255) if target else (160,160,160)
        x1,y1,x2,y2=[int(round(n)) for n in b]
        cv2.rectangle(result,(x1,y1),(x2,y2),color,3 if target else 1)
        cv2.putText(result,('TARGET ' if target else 'OTHER ')+str(a['bbox_id_ori'])[:8],(max(0,x1),max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55 if target else .38,color,2 if target else 1,cv2.LINE_AA)
        records.append(dict(source_frame=frame,annotation_position=pos,annotation_id=a['id'],raw_image_id=a['image_id'],uuid=a['bbox_id_ori'],bbox_xyxy=b,role='TARGET' if target else 'OTHER',box_source='NATIVE_RAW_JSON_EXACT_FRAME'))
    lines=[f"{s['case_id']}  SOURCE FRAME {frame}  TIME {frame/s['fps']:.3f}s  ANCHOR {s['anchor_frame']} / {s['anchor_time_seconds']:.3f}s",
           'ANCHOR FRAME - judge this event/time' if frame==s['anchor_frame'] else ('TARGET box verified on this exact frame' if found else 'NO NATIVE TARGET BOX ON THIS FRAME - do not infer target position'),
           'Given at anchor: '+', '.join(json.loads(s['given_labels'])), 'Questioned class: '+s['candidate_class']]
    # Long label strings wrap in a separate banner, never cover the source pixels.
    lines=[part for line in lines for part in textwrap.wrap(line,width=104)]
    return caption(result,lines),records

def media():
    selection=read(out('metadata/selection.json'));ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();summary=[]
    for s in selection:
        start_time=time.perf_counter();relative=f"media/{s['case_id']}";completed=out(relative+'/frame_provenance.json')
        if completed.exists():print('Skip completed media',s['case_id'],flush=True);continue
        native=Native(s['video']);cap=cv2.VideoCapture(s['source_video_path']);need(cap.isOpened(),'Video failed to open')
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));need(fps==s['fps'],'FPS changed')
        start=max(0,s['anchor_frame']-round(4*fps));end=min(total-1,s['anchor_frame']+round(4*fps))
        video_path=out(relative+'/context.mp4');need(not video_path.exists(),'Refuse overwrite incomplete media; inspect it first')
        # Sequential decode from frame zero guarantees absolute frame accounting.
        pos=0
        while pos<start:need(cap.grab(),'Decode seek failed');pos+=1
        writer=None;log=[];frames_written=0;anchor_written=False
        try:
            for frame in range(start,end+1):
                ok,image=cap.read();need(ok,'Source decoding failed')
                view,boxes=annotated(image,frame,s,native)
                if writer is None:
                    h,w=view.shape[:2]
                    writer=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-n','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(video_path)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
                need(view.shape[:2]==(h,w),'Banner dimensions changed within clip')
                repeats=1
                if frame==s['anchor_frame']:
                    need(any(b['role']=='TARGET' for b in boxes),'No native anchor target box')
                    need(cv2.imwrite(str(out(relative+'/anchor.jpg')),view),'Anchor image write failed')
                    anchor_written=True;repeats+=round(.75*fps)
                for _ in range(repeats):writer.stdin.write(view.tobytes())
                frames_written+=repeats
                log.append(dict(source_frame=frame,presentation_repeats=repeats,boxes=boxes))
            need(anchor_written,'Anchor absent from clip')
            writer.stdin.close();error=writer.stderr.read().decode(errors='replace');need(writer.wait()==0,'Encoding error: '+error)
        finally:
            cap.release()
            if writer is not None and writer.poll() is None:writer.kill();writer.wait()
        save(relative+'/frame_provenance.json',dict(case_id=s['case_id'],source_video=s['source_video_path'],fps=fps,source_start_frame=start,source_end_frame=end,presentation_frames=frames_written,annotation_source=s['source_annotation'],annotation_sha256=sha(Path(s['source_annotation'])),source_frame_mapping='Native image filename stem times ten; NOT raw image_id',anchor_hold_seconds=round(.75*fps)/fps,frames=log))
        print('Media',s['case_id'],'native frames only;',frames_written,'presentation frames;',round(time.perf_counter()-start_time,2),'s',flush=True)
    print('All media created. H264 original full-view frames; no model/interpolated/propagated boxes.',flush=True)

def verify():
    checks={}
    def check(name,condition):need(condition,name);checks[name]='PASS';print('PASS:',name,flush=True)
    selection=read(out('metadata/selection.json'));policy=read(out('metadata/selection_policy.json'))
    for table in read(out('metadata/tables.json')):
        expected=[{k:str(r.get(k,'')) for k in table['columns']} for r in table['rows']]
        check('CSV round trip '+Path(table['path']).name,rows(table['path'])==expected)
    hidden=rows(out('metadata/REVIEW_CASES_HIDDEN.csv'));public=rows(out('review/REVIEW_CASES.csv'))
    check('Exactly ten unique pairs per band',Counter(r['tier'] for r in hidden)=={'A':10,'B':10,'C':10} and len({(r['sample_id'],r['candidate_class']) for r in hidden})==30)
    check('One case per source video',len({r['video'] for r in public})==30)
    check('Moving class zero retained',policy['classes'][0]=='moving' and policy['moving_positive_count']==2640 and all(policy['classes'][int(r['candidate_class_index'])]==r['candidate_class'] for r in public))
    check('Pair-level membership is mutually exclusive',all((r['tier']=='A' and r['frac_noise_0p25']=='True') or (r['tier']=='B' and r['frac_noise_0p25']=='False' and r['frac_noise_0p50']=='True') or (r['tier']=='C' and r['frac_noise_0p50']=='False' and r['frac_noise_1p00']=='True') for r in hidden))
    check('Both directions represented in every tier',all(len({r['direction'] for r in hidden if r['tier']==tier})==2 for tier in 'ABC'))
    check('No previous human outcomes used',policy['previous_human_decisions_read'] is False)
    boxes_count=0;decoded=0;coverage={};failures=[]
    for s in selection:
        native=Native(s['video']);pos,anchor=native.target(s['anchor_frame'],s['target_chimp_uuid'])
        check_id=s['case_id'];log=read(out(f'media/{check_id}/frame_provenance.json'))
        need(pos==s['raw_annotation_position'] and np.allclose(xyxy(anchor),json.loads(s['native_bbox_xyxy']),atol=1e-8,rtol=0),'Native anchor identity/bbox mismatch')
        target_frames=0
        for frame in log['frames']:
            expected=native.by_frame.get(frame['source_frame'],[])
            need(len(expected)==len(frame['boxes']),'Missing/extra native overlays')
            for b in frame['boxes']:
                a=native.data['annotations'][b['annotation_position']]
                im=native.images[int(a['image_id'])]
                need(int(Path(im['file_name']).stem)*10==frame['source_frame'],'Box attached to wrong source frame')
                need(a['bbox_id_ori']==b['uuid'] and a['id']==b['annotation_id'] and b['box_source']=='NATIVE_RAW_JSON_EXACT_FRAME' and xyxy(a)==b['bbox_xyxy'],'Box not exact native annotation')
                need((b['role']=='TARGET')==(b['uuid']==s['target_chimp_uuid']),'TARGET role wrong animal')
                boxes_count+=1
            target_frames+=any(b['role']=='TARGET' for b in frame['boxes'])
        cap=cv2.VideoCapture(str(out(f'media/{check_id}/context.mp4')));need(cap.isOpened(),'Output video does not open')
        count=0
        while True:
            ok,img=cap.read()
            if not ok:break
            count+=1
        cap.release();need(count==log['presentation_frames'],'Output video truncated')
        need(cv2.imread(str(out(f'media/{check_id}/anchor.jpg'))) is not None,'Anchor image unreadable')
        coverage[check_id]=dict(target_box_source_frames=target_frames,total_source_frames=len(log['frames']),decoded_presentation_frames=count)
        decoded+=count
    check('Exact same-frame native target and OTHER boxes only',not failures)
    check('All 30 H264 videos fully decode',len(coverage)==30)
    visible_paths=[out('review/REVIEW_CASES.csv'),out('review/cases.js'),out('review/index.html'),out('review/app.js'),out('results/review.csv')]
    banned=['frac_noise','oof_probability','quality_score','tier_rank','original_pair_rank','previous_dashboard','Tier A','Tier B','Tier C']
    check('No confidence/tier fields in reviewer-visible files',all(not any(token in p.read_text(encoding='utf-8-sig') for token in banned) for p in visible_paths))
    check('Review files remain genuinely blank',all(not r[k] for r in rows(out('results/review.csv')) for k in ['decision','reviewer_name','short_reason','optional_notes','reviewed_at']))
    before=read(out('metadata/source_integrity_before.json'))
    for i,(name,value) in enumerate(before['hashes'].items(),1):
        need(fingerprint(Path(name))==value,'Original artifact changed: '+name)
        if i%400==0:print('Verify unchanged prior bytes:',i,'/',len(before['hashes']),flush=True)
    for name,value in before['dataset_metadata'].items():
        p=Path(name);need(dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)==value,'Dataset file metadata changed')
    for name,value in read(out('metadata/selected_video_hashes_before.json')).items():need(fingerprint(Path(name))==value,'Selected source video changed')
    check('Original source annotations/videos and all previous audit/review artifacts unchanged',True)
    check('No Cleanlab/model/feature/OOF runs',policy['cleanlab_calls_this_run']==0)
    save('metadata/verification.json',dict(checks=checks,native_bbox_integrity_failures=0,model_or_interpolated_boxes_used=0,boxes_checked=boxes_count,presentation_frames_fully_decoded=decoded,coverage=coverage,protected_hash_count=len(before['hashes']),source_dataset_metadata_count=len(before['dataset_metadata']),selected_original_videos_sha256_checked=30,created_utc=datetime.now(timezone.utc).isoformat()))
    print('\nPASS\nTier A cases: 10\nTier B cases: 10\nTier C cases: 10\nTotal review cases: 30',flush=True)
    for key,value in policy['selected_directions'].items():print(('missing-positive cases: ' if key=='MISSING_POSITIVE' else 'question-existing-positive cases: ')+str(value),flush=True)
    print('native bbox integrity failures: 0\nmodel/interpolated boxes used: 0\nreview directory:\n'+str(ROOT/'review')+'\nreview instructions:\n'+str(ROOT/'README.md'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','media','verify']);a=p.parse_args()
    {'prepare':prepare,'media':media,'verify':verify}[a.stage]()
