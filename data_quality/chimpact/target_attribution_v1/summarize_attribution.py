"""Summarize bounded frozen interventions and create score-blinded review media.

No model is loaded/executed here. Original review decisions are never consumed.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys
import textwrap

sys.dont_write_bytecode=True
import cv2
import numpy as np
import imageio_ffmpeg
from tqdm import tqdm
import diagnose_attribution as d

ROOT=d.ROOT
SOCIAL={"grooming","being groomed","embracing","carrying","being carried","nursing","being nursed","playing","touching"}


def classify(c, cov, g, delta_tight, delta_blur):
    # Diagnostic nomination only, relative to measured replay noise. The three
    # user-requested probability bands are NOT gates and remain separate counts.
    numerical_floor=max(1e-5,10*g["fresh_baseline_max_probability_abs_error"])
    tight_sensitive=abs(delta_tight)>numerical_floor
    blur_sensitive=abs(delta_blur)>numerical_floor
    directional=(delta_tight>numerical_floor and delta_blur>numerical_floor)
    limited=cov["native_annotation_slots"]<16 or cov["target_verified_slots"]<16
    if c["identity_alignment_status"]!="PASS":
        return "IDENTITY_ALIGNMENT_FAILURE",False,False,numerical_floor
    if g["baseline_reproduction_status"]!="PASS":
        return "INCONCLUSIVE",False,False,numerical_floor
    if c["candidate_class"] not in SOCIAL and directional and cov["changed_slots"]>0:
        return "NON_TARGET_CONTEXT_LEAKAGE_CANDIDATE",True,True,numerical_floor
    if c["candidate_class"] in SOCIAL and delta_tight>numerical_floor and not blur_sensitive:
        return "TARGET_CROP_LOSES_REQUIRED_CONTEXT",True,False,numerical_floor
    if tight_sensitive or blur_sensitive:
        return "CONTEXT_SENSITIVE",True,False,numerical_floor
    if limited or cov["changed_slots"]==0:
        return "INSUFFICIENT_BBOX_COVERAGE",False,False,numerical_floor
    return "STABLE_TARGET_EVIDENCE",False,False,numerical_floor


def stats(records, intervention, scope, group, role):
    a=np.array([r[intervention] for r in records],dtype=float)
    result=dict(scope=scope,group=group,role=role,intervention=intervention,n_pairs=len(records),
        unique_samples=len({r['sample_id'] for r in records}),parent_sessions=len({r['session_id'] for r in records}),
        mean_delta=float(a.mean()),std_delta_population=float(a.std()),minimum_delta=float(a.min()),
        q10_delta=float(np.quantile(a,.1)),q25_delta=float(np.quantile(a,.25)),median_delta=float(np.median(a)),
        q75_delta=float(np.quantile(a,.75)),q90_delta=float(np.quantile(a,.9)),maximum_delta=float(a.max()),
        samples_with_actual_blur=len({r['sample_id'] for r in records if r['changed_slots']>0}))
    for b in d.BANDS:
        key=str(b).replace('.','p')
        result['n_probability_drop_ge_'+key]=int((a>=b).sum())
        result['n_probability_rise_ge_'+key]=int((a<=-b).sum())
    return result


def compute():
    s=d.read_json(ROOT/'selection.json');cases=s['cases'];names=s['class_names']
    gate=d.read_json(ROOT/'baseline_reproduction.json');cov=d.read_json(ROOT/'bbox_coverage.json')
    probs=np.load(ROOT/'experimental_probabilities.npy')
    saved=np.load(d.OOF/'oof_pred_probs_full_v1.npy')
    support=np.load(d.OOF/'oof_class_supported_mask.npy')
    require=d.require
    require(probs.shape==(40,3,23) and np.isfinite(probs).all(),'Wrong experimental probability dimensions/nonfinite')
    result=[];case_results=[]
    for i,c in enumerate(cases):
        j=int(c['class_id']);dt=float(probs[i,0,j]-probs[i,1,j]);db=float(probs[i,0,j]-probs[i,2,j])
        category,sensitive,leak,floor=classify(c,cov[i],gate[i],dt,db)
        native=d.Native(Path(c['video_filename']).stem)
        anchor_matches=native.target(int(c['anchor_frame']),c['chimp_track_id'])
        original_ids=anchor_matches[0][1].get('behaviors',[])
        givens=set(original_ids)
        verified_fractions_tight=[];verified_fractions_base=[]
        for slot in cov[i]['frame_details']:
            bb=slot['target_bbox']
            if bb:
                area=(bb[2]-bb[0])*(bb[3]-bb[1])
                verified_fractions_tight.append(d.overlap(bb,cov[i]['fixed_crop_1p0'])/area)
                verified_fractions_base.append(d.overlap(bb,cov[i]['fixed_crop_1p4'])/area)
        shared=dict(review_id=c['review_id'],sample_id=c['sample_id'],video=c['video_filename'],
            session_id=c['session_id'],frame=int(c['anchor_frame']),chimp_uuid=c['chimp_track_id'],
            given_labels=c['given_labels'],candidate_class=c['candidate_class'],producing_fold=int(c['held_out_fold']),
            identity_alignment_status=c['identity_alignment_status'],baseline_reproduction_status=gate[i]['baseline_reproduction_status'],
            baseline_reproduction_max_abs_error=gate[i]['fresh_baseline_max_probability_abs_error'],
            numerical_sensitivity_reference=floor,native_annotation_slots=cov[i]['native_annotation_slots'],
            target_verified_slots=cov[i]['target_verified_slots'],other_verified_slots=cov[i]['other_verified_slots'],
            changed_slots=cov[i]['changed_slots'],sampled_slots=16,unique_sampled_source_frames=len(set(cov[i]['sampled_frame_indices'])),
            changed_input_pixel_fraction=cov[i]['changed_input_pixel_fraction'],
            target_pixels_unchanged=cov[i]['target_pixels_unchanged'],outside_other_bbox_pixels_unchanged=cov[i]['outside_other_bbox_pixels_unchanged'],
            other_chimp_uuids=json.dumps(cov[i]['unique_other_chimp_uuids']),
            minimum_verified_target_fraction_in_baseline=min(verified_fractions_base) if verified_fractions_base else None,
            minimum_verified_target_fraction_in_tight=min(verified_fractions_tight) if verified_fractions_tight else None,
            interpretation=category,candidate_context_sensitive=sensitive,non_target_leakage_candidate=leak,
            coverage_warning='SPARSE_NATIVE_BOXES; NO FULL_WINDOW_REMOVAL CLAIM' if cov[i]['native_annotation_slots']<16 else 'ALL_SAMPLED_FRAMES_NATIVELY_ANNOTATED')
        case_results.append(dict(shared,baseline_candidate_probability=float(probs[i,0,j]),
            tight_candidate_probability=float(probs[i,1,j]),blur_candidate_probability=float(probs[i,2,j]),
            delta_tight=dt,delta_other_blur=db,eligible_priority=c['priority']))
        for cls,name in enumerate(names):
            result.append(dict(shared,class_id=cls,action_name=name,is_assessed_candidate=cls==j,is_given_positive=cls in givens,
                class_support_eligible=bool(support[int(c['matrix_row']),cls]),
                saved_oof_probability=float(saved[int(c['matrix_row']),cls]),baseline_probability=float(probs[i,0,cls]),
                tight_probability=float(probs[i,1,cls]),other_chimps_blurred_probability=float(probs[i,2,cls]),
                delta_tight=float(probs[i,0,cls]-probs[i,1,cls]),delta_other_blur=float(probs[i,0,cls]-probs[i,2,cls])))
    summaries=[]
    candidate=[r for r in result if r['is_assessed_candidate']]
    positive=[r for r in result if r['is_given_positive']]
    groups=[('candidate','ALL','candidate',candidate),('given_positive','ALL','given_positive',positive)]
    groups += [('candidate_class',n,'candidate',[r for r in candidate if r['action_name']==n]) for n in d.QUOTAS]
    groups += [('given_class',n,'given_positive',[r for r in positive if r['action_name']==n]) for n in names if any(r['action_name']==n for r in positive)]
    groups += [('candidate_family','social_role','candidate',[r for r in candidate if r['candidate_class'] in SOCIAL]),
               ('candidate_family','non_social','candidate',[r for r in candidate if r['candidate_class'] not in SOCIAL]),
               ('moving_target_polarity','given_absent','candidate',[r for r in candidate if r['candidate_class']=='moving' and not r['is_given_positive']]),
               ('moving_target_polarity','given_positive','candidate',[r for r in candidate if r['candidate_class']=='moving' and r['is_given_positive']])]
    for scope,group,role,rs in groups:
        if rs:
            for intervention in ['delta_tight','delta_other_blur']:
                summaries.append(stats(rs,intervention,scope,group,role))
    tables=[d.table('PERTURBATION_RESULTS.csv',result),d.table('ATTRIBUTION_SUMMARY.csv',summaries)]
    d.write_json('computed_results.json',dict(cases=case_results,summaries=summaries,
        counts=dict(Counter(c['interpretation'] for c in case_results)),
        context_sensitive_cases=sum(c['candidate_context_sensitive'] for c in case_results),
        non_target_leakage_candidates=sum(c['non_target_leakage_candidate'] for c in case_results),
        inconclusive_cases=sum(c['interpretation'] in {'INCONCLUSIVE','INSUFFICIENT_BBOX_COVERAGE'} for c in case_results)))
    d.write_json('tables_results.json',tables)
    print('DIAGNOSTIC CATEGORIES:',Counter(c['interpretation'] for c in case_results),flush=True)
    for c in case_results:
        print(c['review_id'],c['candidate_class'],'baseline/tight/blur=',*[round(c[k],6) for k in ['baseline_candidate_probability','tight_candidate_probability','blur_candidate_probability']],
            'delta=',round(c['delta_tight'],6),round(c['delta_other_blur'],6),'native/changed slots=',c['native_annotation_slots'],c['changed_slots'],c['interpretation'],flush=True)


def draw_lines(canvas, lines, x, y, width, colour=(240,240,240),scale=.48,line=20):
    max_chars=max(20,int(width/(10.5*scale)))
    for text in lines:
        for part in textwrap.wrap(str(text),max_chars) or ['']:
            cv2.putText(canvas,part,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,colour,1,cv2.LINE_AA)
            y+=line
    return y


def panel(clip,meta,slot,variant,side=384):
    # The image is exactly the unnormalized 224-square model RGB input, upscaled.
    im=cv2.resize(cv2.resize(clip,(224,224),interpolation=cv2.INTER_AREA),(side,side),interpolation=cv2.INTER_NEAREST)
    im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
    bb=meta['frame_details'][slot]['target_bbox']
    box_crop=meta['fixed_crop_1p0'] if variant==1 else meta['fixed_crop_1p4']
    if bb and d.overlap(bb,box_crop)>0:
        x1,y1,x2,y2=box_crop
        xy=[int(np.clip((bb[0]-x1)/(x2-x1)*side,0,side-1)),int(np.clip((bb[1]-y1)/(y2-y1)*side,0,side-1)),
            int(np.clip((bb[2]-x1)/(x2-x1)*side,0,side-1)),int(np.clip((bb[3]-y1)/(y2-y1)*side,0,side-1))]
        cv2.rectangle(im,tuple(xy[:2]),tuple(xy[2:]),(40,255,40),2)
        cv2.putText(im,'TARGET - NATIVE BOX',(max(0,xy[0]),max(15,xy[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.42,(40,255,40),1,cv2.LINE_AA)
    return im


def anchor(c,p):
    cap=cv2.VideoCapture(c['source_video_path']);cap.set(cv2.CAP_PROP_POS_FRAMES,int(c['anchor_frame']));ok,im=cap.read();cap.release()
    d.require(ok,'Anchor decode failed')
    x1,y1,x2,y2=[int(round(v)) for v in c['bbox_xyxy']]
    cv2.rectangle(im,(x1,y1),(x2,y2),(0,255,255),3)
    cv2.putText(im,'TARGET',(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2,cv2.LINE_AA)
    banner=np.zeros((112,im.shape[1],3),np.uint8)
    draw_lines(banner,[c['review_id']+' | ANCHOR f'+c['anchor_frame'],
        'TARGET UUID '+c['chimp_track_id'],'Given: '+', '.join(json.loads(c['given_labels'])),'Assess: '+c['candidate_class']],8,20,im.shape[1]-16)
    full=np.concatenate([banner,im])
    d.require(cv2.imwrite(str(p),full),'Anchor write failed')
    return full


def make_video(c,clips,meta,variants,p):
    side=384;width=side*len(variants);height=side+196
    output_fps=16*meta['source_fps']/64
    writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
        '-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r',str(output_fps),'-i','pipe:0',
        '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
        '-n',str(p)],stdin=subprocess.PIPE,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL)
    try:
        for k in range(16):
            canvas=np.zeros((height,width,3),np.uint8)
            frame=meta['sampled_frame_indices'][k]
            verified=meta['frame_details'][k]['target_verified']
            lines=[c['review_id']+' | Assess: '+c['candidate_class'],
                'Given at anchor: '+', '.join(json.loads(c['given_labels'])),
                'TARGET UUID '+c['chimp_track_id'],
                f'MODEL WINDOW slot {k+1}/16 | source frame {frame} | source time {frame/meta["source_fps"]:.3f}s',
                'NATIVE TARGET BOX THIS FRAME' if verified else 'NO VERIFIED TARGET BOX THIS FRAME - use anchor locator',
                'Sparse native boxes only. No tracker, interpolation or inferred identity.']
            draw_lines(canvas,lines,8,19,width-16,scale=.44,line=20)
            for col,v in enumerate(variants):
                cv2.putText(canvas,d.VARIANTS[v],(col*side+8,182),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
                canvas[196:,col*side:(col+1)*side]=panel(clips[v][k],meta,k,v,side)
            writer.stdin.write(canvas.tobytes())
    finally:
        writer.stdin.close()
        errors=writer.stderr.read().decode('utf-8',errors='replace')
        status=writer.wait()
        d.require(status==0,'FFmpeg comparison encoding failed: '+errors)
    cap=cv2.VideoCapture(str(p));decoded=0
    while True:
        ok,_=cap.read()
        if not ok:break
        decoded+=1
    cap.release();d.require(decoded==16,'Comparison clip did not decode all 16 slots')
    return dict(path=str(p.relative_to(ROOT)).replace('\\','/'),decoded_frames=decoded,fps=output_fps,
                scores_in_media=False,overlay='native same-frame target bbox only; annotations added after model inference')


def make_contact(c,clips,meta,p):
    # Known example: two rows at each verified slot, plus a centre anchor locator.
    slots=[m['slot'] for m in meta['frame_details'] if m['target_verified']]
    if not slots:slots=[0,15]
    slots=slots[:4]
    canvas=np.zeros((len(slots)*306,3*256,3),np.uint8)
    for row,k in enumerate(slots):
        for v in range(3):
            x,y=v*256,row*306
            tile=panel(clips[v][k],meta,k,v,256)
            canvas[y+50:y+306,x:x+256]=tile
            draw_lines(canvas,[d.VARIANTS[v],f'Native source f{meta["sampled_frame_indices"][k]}'],x+5,y+17,246,scale=.35,line=17)
    d.require(cv2.imwrite(str(p),canvas),'Contact image write failed')


def media():
    s=d.read_json(ROOT/'selection.json');results=d.read_json(ROOT/'computed_results.json')['cases']
    lookup={c['sample_id']:c for c in s['cases']}
    top=sorted(results,key=lambda r:(-r['delta_other_blur'],r['sample_id']))[:10]
    random.Random(d.SEED).shuffle(top)
    records=[];manifest=[]
    for i,r in enumerate(tqdm(top,desc='Score-blinded comparison media',unit='case'),1):
        c=lookup[r['sample_id']];clips,meta=d.make_variants(c)
        rid=f'attribution_{i:03d}';folder='review_examples/'+rid
        p=d.out(folder+'/baseline_vs_blurred.mp4');manifest.append(make_video(c,clips,meta,[0,2],p))
        anchor(c,d.out(folder+'/anchor_TARGET.jpg'))
        records.append(dict(review_id=rid,sample_id=c['sample_id'],given_labels=c['given_labels'],candidate_class=c['candidate_class'],
            target_behaviour_candidate_present='',another_chimp_performs_candidate='',reviewer_notes='',
            comparison_video=folder+'/baseline_vs_blurred.mp4',anchor_image=folder+'/anchor_TARGET.jpg'))
    known=lookup[d.KNOWN_ID];clips,meta=d.make_variants(known)
    for v in range(3):manifest.append(make_video(known,clips,meta,[v],d.out('review_examples/known_case/'+d.VARIANTS[v]+'.mp4')))
    anchor(known,d.out('review_examples/known_case/anchor_TARGET.jpg'))
    make_contact(known,clips,meta,d.out('review_examples/known_case/comparison_verified_frames.jpg'))
    d.write_json('media_verification.json',manifest)
    tables=d.read_json(ROOT/'tables_results.json')
    tables.append(d.table('VISUAL_REVIEW_SUBSET.csv',records))
    d.write_json('tables_results.json',tables)
    d.write_json('visual_subset_private_mapping.json',[dict(review_id=r['review_id'],original_review_id=lookup[r['sample_id']]['review_id']) for r in records])
    d.out('review_examples/REVIEW_README.md').write_text(
        '# Target-attribution visual review\n\nOpen each relative comparison_video and anchor_image in ../VISUAL_REVIEW_SUBSET.csv. '
        'Each comparison has exactly the 16 chronological model input slots, not a continuous 8-second source excerpt. '
        'The same frame can repeat at source boundaries. Native source frame/time are printed. The exact source anchor is a separate still and is generally NOT one of the 16 sampled slots. '
        'The model sees direct 224-square resized crops; display upscales these for inspection. Green target boxes appear only where the same UUID has a verified native box at that frame. '
        'No target box is carried forward on unannotated frames. Some fixed crops can clip the moving target. Use the full anchor still to identify the individual. '
        'Other-chimp blur is limited to verified native frames and excludes the native target rectangle. '
        'Unverified frames and any target-overlapping area are unchanged. No detector/tracker or guessed boxes were used. '
        'Thus incomplete non-target removal is expected and a stable probability does NOT disprove leakage. '
        'These cases were selected for large blur-related changes, not as a random error-rate sample; order was shuffled. '
        'Videos and this CSV contain no model probabilities. Leave the three adjudication fields blank until actual human inspection. '
        'Report whether the TARGET performs the assessed action and whether ANOTHER chimp does. Do not assume an action from a source annotation alone. '
        'If uncertain, write uncertainty in reviewer_notes. Do not edit original package decisions. '
        'No existing dashboard is modified or new website created.\n',encoding='utf-8')
    print('Review media verified:',len(manifest),'clips; final human-decision fields blank',flush=True)


def report(recommended):
    s=d.read_json(ROOT/'selection.json');r=d.read_json(ROOT/'computed_results.json');runtime=d.read_json(ROOT/'runtime.json')
    gate=d.read_json(ROOT/'baseline_reproduction.json');coverage=d.read_json(ROOT/'bbox_coverage.json')
    cases=r['cases'];known=next(c for c in cases if c['sample_id']==d.KNOWN_ID)
    k=next(i for i,c in enumerate(cases) if c['sample_id']==d.KNOWN_ID);cov=coverage[k]
    summaries=r['summaries']
    def find(scope,group,intervention):return next(a for a in summaries if a['scope']==scope and a['group']==group and a['intervention']==intervention)
    def md_table(headers,values):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in values])
    class_table=[]
    for name in d.QUOTAS:
        a=find('candidate_class',name,'delta_tight');b=find('candidate_class',name,'delta_other_blur')
        class_table.append([name,a['n_pairs'],a['parent_sessions'],f'{a["median_delta"]:.5f}',f'{b["median_delta"]:.5f}',
            f'{a["n_probability_drop_ge_0p1"]} / {a["n_probability_drop_ge_0p25"]} / {a["n_probability_drop_ge_0p5"]}',
            f'{b["n_probability_drop_ge_0p1"]} / {b["n_probability_drop_ge_0p25"]} / {b["n_probability_drop_ge_0p5"]}'])
    bands=[]
    for intervention in ['delta_tight','delta_other_blur']:
        a=find('candidate','ALL',intervention)
        bands.append([intervention,f'{a["mean_delta"]:.6f}',f'{a["median_delta"]:.6f}',f'{a["q10_delta"]:.6f}',f'{a["q90_delta"]:.6f}',
                      f'{a["minimum_delta"]:.6f}',f'{a["maximum_delta"]:.6f}',a['n_probability_drop_ge_0p1'],a['n_probability_drop_ge_0p25'],a['n_probability_drop_ge_0p5']])
    session_count=len(s['session_counts']);video_count=len(s['video_counts']);target_count=len({(c['video'],c['chimp_uuid']) for c in cases})
    moving=[c for c in cases if c['candidate_class']=='moving'];other=[c for c in cases if c['candidate_class']!='moving']
    def counts(cs):return ' / '.join(str(sum(c['delta_other_blur']>=b for c in cs)) for b in d.BANDS)
    social=[c for c in cases if c['candidate_class'] in SOCIAL]
    other_infos=[]
    native=d.Native(d.KNOWN_VIDEO)
    for _,a in native.by_frame[int(known['frame'])]:
        if str(a['bbox_id_ori'])!=known['chimp_uuid']:
            other_infos.append([a['bbox_id_ori'],json.dumps(a['behaviors']),', '.join(s['class_names'][j] for j in a['behaviors']),f'{d.overlap(d.bbox(a),cov["fixed_crop_1p4"]):.1f}'])
    txt=f'''# ChimpACT target-attribution / context-leakage diagnostic

## Result and decision

Pipeline checks **PASS**. This is a 40-case targeted perturbation diagnostic, not annotation adjudication or proof of a noise rate. Identity mismatches: {s['identity_mismatches']}; baseline reproduction failures: {runtime['baseline_reproduction_failures']}. Recommended next action: **{recommended}**.

{r['context_sensitive_cases']}/40 candidate predictions changed beyond their measured numerical reference in at least one intervention. {r['non_target_leakage_candidates']} are directional non-target-leakage **hypotheses**, not confirmed errors. {r['inconclusive_cases']} have an INCONCLUSIVE/INSUFFICIENT_BBOX_COVERAGE primary interpretation. Every case has sparse native boxes, so no experiment establishes complete removal of all non-target chimps across the temporal window.

## 1. Identity and producing-head audit

All 40 selected cases (including case_0013, the known example) passed raw chimp UUID → raw actions/bbox → canonical instance/sample ID → original feature source/index/matrix row → OOF row/fold → review/dashboard target UUID. Checks include the source feature vector itself, not only matching sample-ID strings. Producing head membership excludes each held-out sample AND its entire parent session from supervised fitting. No global or in-sample head was substituted. All per-case checks are in IDENTITY_ALIGNMENT_AUDIT.csv.

Namespaces were checked against action_list.txt: raw ID r = model column r (0..22); action-list ID = r+1. Moving remains raw/model zero. Raw image filename k is an annotation ordinal; source frame = k×10. Raw JSON image_id is a different global image identifier. Multi-label list permutations are compared semantically as sets, while native column order is checked exactly. These distinctions prevented false mismatch reports from treating ordinal frames or label display ordering as identity changes. No pipeline labels or geometry were repaired.

The corrected official-training population/target/index/fold/prediction CSV orders and tensor sample IDs agree over all 44,668 rows. Detailed raw/canonical/source-vector checks were limited to these 40 selected cases, not claimed as a new whole-population visual audit.

## 2. Baseline reproduction

Each of the four existing saved OOF heads is LayerNorm(1024) → Linear(1024,23), loaded frozen/eval. Running its cached feature reproduced the saved OOF row with max absolute error {max(g['cached_head_replay_max_abs'] for g in gate):.9g}. Freshly decoded baseline features reproduced all 23 OOF columns per case with max absolute probability difference {max(g['fresh_baseline_max_probability_abs_error'] for g in gate):.9g}; minimum feature cosine {min(g['feature_cosine'] for g in gate):.9f}. No material failures occurred under the predeclared max-probability tolerance {d.BASELINE_ATOL} and cosine ≥ {d.BASELINE_COSINE_MIN}. These numerical tolerances are NOT behaviour or Cleanlab thresholds.

Feature-source precision was matched per row: historical/effective FP32 rows were recomputed in FP32; recorded FP16 rows used explicit wrapper FP16 autocast with FP32 feature storage. This is necessary because the full matrix intentionally combines historical FP32 and newer FP16 vectors. Encoder checkpoint/preprocessing/vendor fingerprints were checked against extraction provenance. The historical wrapper's eight-frame positional-encoding construction is retained with actual 16-frame inputs, exactly as before. All state hashes before/after agree; no weights changed. Details: baseline_reproduction.json, runtime.json.

## 3. Cohort and interventions

Exactly 40 unique training samples/classes from the EXISTING eligible HIGH/MEDIUM 75-case package: {session_count} parent sessions, {video_count} videos, {target_count} video/target-UUID pairs. Quotas: {json.dumps(d.QUOTAS)}. Known case_0013 forced in before inference. No LOW/unsupported sample was added. Each video contributes at most two cases; same-target nearby frames are excluded. Parent sessions/UUIDs are diversity units, not proof of biological independence. The cohort is deliberately enriched for suspected attribution problems and is not a random dataset error-rate sample. No human review outcomes were read to choose it.

Being-groomed candidate cases were not forced in because that class lacked the required reliable HIGH/MEDIUM candidates in the existing package. Given-positive being-groomed probabilities, where present, are still included. Carrying/moving, climbing/moving, carrier/passenger and grooming/embracing cases are represented through the candidate/given class combinations; inspect their exact rows instead of assuming mutually exclusive labels.

All variants use the same 16 source-frame indices across a 64-source-frame centred/clamped window, fixed anchor target bbox, RGB/INTER_AREA direct resize to 224×224, ImageNet normalisation, frozen PriVi/V-JEPA ViT-L block-23 token mean, and producing FP32 sigmoid head. A = 1.4× crop; B = 1.0× crop; C = baseline 1.4× crop with only same-frame verified OTHER native chimp rectangles strongly Gaussian blurred. No detector, tracker, interpolation or guessed non-target box is used. Baseline is recomputed first for all cases; B/C inference starts only after the complete identity/baseline gates pass.

Before blurring a verified non-target ROI, its mask subtracts the SAME-FRAME verified target rectangle. If the target box is unavailable, that frame is left unchanged rather than risking blurring the target. All target-rectangle pixels and all pixels outside the allowed non-target mask were checked bitwise unchanged. This protects the target but can leave overlapping partners unremoved. Background within a non-target rectangle cannot be separated from the animal using bbox-only annotations; it may blur too. Thus this is a rectangle perturbation, not perfect chimp segmentation/removal. Blur can still cause distribution-shift/edge effects.

Temporal coverage: native annotation slots range {min(c['native_annotation_slots'] for c in cases)}–{max(c['native_annotation_slots'] for c in cases)} out of 16 (median {np.median([c['native_annotation_slots'] for c in cases]):.1f}); actual changed slots range {min(c['changed_slots'] for c in cases)}–{max(c['changed_slots'] for c in cases)}. {sum(c['changed_slots']>0 for c in cases)}/40 inputs received actual non-target blur; {sum(c['changed_slots']==0 for c in cases)} were unchanged controls/failed-exposure opportunities, NOT evidence that all other chimps were removed. Slot totals include boundary repeats; unique source-frame counts are separate. Mean/minimum target-box inclusion under each fixed crop is recorded where a target bbox is verified. Tight-crop effects can reflect loss of moving target body/limbs, partner/environment context or resize/scale changes, not just non-target removal.

## 4. Continuous changes and descriptive sensitivity bands

Signed delta = p_baseline − p_variant. Positive means a drop; negative means an increase. Bands 0.10/0.25/0.50 are descriptive absolute probability-point drops, not relative percentages, learned cutoffs, proof of leakage or proposed cleaning thresholds. All-class per-case values are in PERTURBATION_RESULTS.csv (40×23 = 920 rows), with candidate/given-positive/support flags. Unsupported other-class probabilities are retained but not treated as reliable evidence.

{md_table(['Intervention','Mean Δ','Median Δ','Q10','Q90','Min','Max','Drop ≥.10','≥.25','≥.50'],bands)}

Candidate breakdown:

{md_table(['Candidate','N','Sessions','Median Δtight','Median Δblur','Tight drops .10/.25/.50','Blur drops .10/.25/.50'],class_table)}

ATTRIBUTION_SUMMARY.csv also separates given-positive classes, social/non-social families and moving given-absence/presence. These have different units: a multi-label sample can contribute more than one given-positive pair. Do not sum them as independent samples. Full quantiles, increases and exposure denominators are supplied.

## 5. Are moving candidates disproportionately sensitive?

Within this selected cohort, moving blur drops ≥.10/.25/.50 are **{counts(moving)} / {len(moving)} cases**, versus **{counts(other)} / {len(other)}** for other candidate classes. Moving mean/median signed blur delta = {np.mean([c['delta_other_blur'] for c in moving]):.6f}/{np.median([c['delta_other_blur'] for c in moving]):.6f}; other-class mean/median = {np.mean([c['delta_other_blur'] for c in other]):.6f}/{np.median([c['delta_other_blur'] for c in other]):.6f}. These descriptive, exposure-dependent counts do not establish population-level disproportion or statistical independence. Sparse removal, class mix, selection enrichment, unequal actual blur area and correlated sessions confound that inference. No inference about ground-truth annotation correctness follows from a probability change.

## 6. Social roles and crop context

There are {len(social)} social-role candidate cases. Tight crop changes can legitimately remove a partner or carrier/passenger relationship. {sum(c['interpretation']=='TARGET_CROP_LOSES_REQUIRED_CONTEXT' for c in cases)} receive the narrow diagnostic category TARGET_CROP_LOSES_REQUIRED_CONTEXT: social-role score drops under tight cropping beyond numerical replay noise, without a specific measurable other-blur change. Other social blur sensitivity remains CONTEXT_SENSITIVE, not automatically leakage. Native role labels and >2-step temporal criteria still require actual human context review. A universally tight crop is not justified by this experiment alone.

## 7. Known-example case study

Source: `{d.KNOWN_VIDEO}.mp4`; exact existing dashboard **case_0013**, native source frame {known['frame']} / {int(known['frame'])/cov['source_fps']:.3f} seconds; target UUID `{known['chimp_uuid']}`. Stable sample ID: `{known['sample_id']}`. Given labels: {known['given_labels']}. Candidate: moving. Producing OOF fold: {known['producing_fold']}. Identity audit: PASS.

| Measure | Probability / delta |
|---|---:|
| Saved moving OOF | {float(np.load(d.OOF/'oof_pred_probs_full_v1.npy')[s['cases'][k]['matrix_row'],0]):.9f} |
| Fresh baseline 1.4× | {known['baseline_candidate_probability']:.9f} |
| Tight target 1.0× | {known['tight_candidate_probability']:.9f} |
| Other-chimps-blurred 1.4× | {known['blur_candidate_probability']:.9f} |
| Δtight | {known['delta_tight']:.9f} |
| Δother blur | {known['delta_other_blur']:.9f} |

At the exact anchor, other native chimp annotations are:

{md_table(['Other UUID','Raw actions','Native action names (NOT new adjudication)','1.4× crop intersection pixels'],other_infos)}

Actual model source-frame slots: {cov['sampled_frame_indices']}. Verified native slots: {cov['native_annotation_slots']}/16; native target slots: {cov['target_verified_slots']}/16; slots with other verified chimps in crop: {cov['other_verified_slots']}/16; actually changed slots: {cov['changed_slots']}/16. Altered source-crop pixel fraction: {cov['changed_input_pixel_fraction']:.6%}. Other UUIDs seen in the sampled window: {json.dumps(cov['unique_other_chimp_uuids'])}. Interpretation: **{known['interpretation']}**. This must be interpreted together with sparse exposure and overlap protection; do not call the target's given object-play label correct or the non-target's action verified merely from model output or the source label.

Three exact-window comparison videos plus an anchor locator and native-frame contact image are under `review_examples/known_case/`. TARGET boxes are displayed only on actually verified frames. No source video is changed. Inspect these before accepting/rejecting the proposed attribution mechanism.

## 8. Can current Cleanlab outputs be used for annotation cleaning?

Identity and producing-head integrity pass for this cohort, but probability agreement with a model is not ground truth. Keep existing Cleanlab artifacts immutable as hypothesis/ranking evidence only. Do NOT apply automatic additions/removals, lower thresholds to reduce the flagged rate, or treat these 40 interventions as validated corrections. Large-scale correction should wait for the blank targeted visual-review fields to be adjudicated and for a target-preserving, adequately covered attribution test where necessary. Existing completed reviews remain untouched.

The 10 cases with largest signed Δother-blur were selected reproducibly for score-blinded comparison media, then presentation order shuffled. VISUAL_REVIEW_SUBSET.csv keeps target_behaviour_candidate_present, another_chimp_performs_candidate and reviewer_notes **blank**. Videos show no probabilities. Coordinator tables/report do contain probabilities and must not be given to blinded initial reviewers.

## 9. Interpretation policy and next action

Primary categories: {json.dumps(r['counts'])}. Context-sensitive means change greater than max(1e-5, 10× that case's measured maximum baseline replay deviation); this is a numerical-reference nomination, NOT an optimal semantic decision threshold. NON_TARGET_CONTEXT_LEAKAGE_CANDIDATE further requires a non-social assessed class, actual safe non-target blur, and downward change under BOTH tight and blur variants beyond that numerical reference. This directional consistency nominates visual review only, including small effects; magnitude must be read from all three separate fixed bands. No category establishes causal leakage or an annotation error. Stable changes with incomplete/no blur coverage are marked INSUFFICIENT_BBOX_COVERAGE rather than falsely exonerating context. INCONCLUSIVE also covers a failed baseline gate (none here).

Recommended next action: **{recommended}**. The recommendation is about attribution validity and human follow-up, not Cleanlab threshold selection. See the concluding evidence assessment added after media inspection. No new site/dashboard or classifier is created.

## Runtime, reproducibility and preservation

GPU {runtime['gpu']}; PyTorch {runtime['torch_version']}, bundled CUDA runtime {runtime['cuda_runtime']}; batch {runtime['batch_size']}. Model loading {runtime['model_loading_seconds']:.2f} seconds separately; decoding/preprocessing/inference {runtime['inference_and_preprocessing_wall_seconds']:.2f} seconds for {runtime['encoder_forwards']} selected variant forwards. Peak allocated/reserved VRAM {runtime['peak_allocated_bytes']/2**30:.3f}/{runtime['peak_reserved_bytes']/2**30:.3f} GiB. No OOM/error, training, Cleanlab run or full feature regeneration occurred. Frozen encoder state was hashed before/after inference. All experimental features/probabilities/media live only in this new directory.

Reproduction stages: `python -B diagnose_attribution.py prepare`; Artifact Tool `author_tables.mjs tables_prepare.json`; `python -B diagnose_attribution.py infer`; `python -B summarize_attribution.py compute`; `python -B summarize_attribution.py media`; Artifact Tool `author_tables.mjs tables_results.json`; `python -B summarize_attribution.py report --recommended <decision>`. Existing commits are not overwritten on infer/CSV rerun. Run using the project venv; CSV authoring uses the documented bundled Node/Artifact Tool dependency. Do not rerun expensive stages merely to read the report. Native context clips and CSV decisions are separate from existing review assets.

Final integrity checks, output hashes, script/environment/selection provenance and validation results are in provenance.json. Protected raw annotations/videos, canonical tables, old feature caches/matrix, OOF heads/probabilities/masks, Cleanlab artifacts, completed human-review files and existing dashboard must remain unchanged. No label correction is generated.
'''
    d.out('TARGET_ATTRIBUTION_REPORT.md').write_text(txt,encoding='utf-8')
    print('Report written; evidence assessment and final integrity validation still required.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['compute','media','report']);p.add_argument('--recommended',default='INCONCLUSIVE',choices=['CONTINUE_CURRENT_CLEANLAB_REVIEW','REDESIGN_TARGET_INPUT','FIX_IDENTITY_PIPELINE_FIRST','CLASS_SPECIFIC_CONTEXT_STRATEGY','INCONCLUSIVE']);a=p.parse_args()
    if a.stage=='compute':compute()
    elif a.stage=='media':media()
    else:report(a.recommended)


if __name__=='__main__':main()
