"""Targeted PanAf500 follow-up; never runs the original audit or any model.

Stages: snapshot, pairs, overlays, analyse, finalize. All output is confined to
data_audit/panaf500_post_audit. Previous audit, native data and chimp derivative
are immutable. Displayed source clocks never become verified grouping metadata.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import textwrap
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/PanAf500'
DERIV=ROOT/'data/PanAf500_chimp'
OLD=ROOT/'data_audit/panaf500_individual'
CANONICAL=ROOT/'dataset_harmonisation/panaf500_chimp_annotations.csv'
MIXED=ROOT/'dataset_harmonisation/panaf500_mixed_species_frames.csv'
OUT=ROOT/'data_audit/panaf500_post_audit'
PAIRS={'PAIR028':('PS15iS5Qt8','wHoVAwnlbt'),'PAIR032':('eq6EfKJejN','FcgS9JRzOl')}
SEED=42
POLICIES={'exact_bbox':0.,'context_10pct_each_side':.10,'context_25pct_each_side':.25}


def safe_output(path):
    p=Path(path).resolve()
    if p!=OUT.resolve() and OUT.resolve() not in p.parents:
        raise ValueError('Output must stay inside the new PanAf500 post-audit directory')
    return p


def write_json(name,value):
    safe_output(OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def write_text(name,value):
    safe_output(OUT/name).write_text(value,encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(name,rows,fields=None):
    if fields is None:
        if not rows: raise ValueError('Empty findings require explicit headers')
        fields=list(rows[0])
    with safe_output(OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def protected_paths():
    files=[]
    for root in (RAW,DERIV,OLD):
        for directory,dirs,names in os.walk(root,followlinks=False):
            for name in names:
                p=(Path(directory)/name).resolve()
                if root.resolve() not in p.parents: raise ValueError('Protected source points outside its allowed root')
                files.append(p)
    files.extend(p for p in (CANONICAL,MIXED) if p.exists())
    return sorted(set(files))


def fingerprint():
    files=protected_paths()
    def one(p):
        st=p.stat()
        return p.relative_to(ROOT).as_posix(),{'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':sha(p)}
    result={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(p,value) in enumerate(pool.map(one,files),1):
            result[p]=value
            if i%1000==0 or i==len(files): print(f'Protected-source / first-audit fingerprint: {i}/{len(files)}',flush=True)
    return result


def snapshot():
    if OUT.exists() and any(OUT.iterdir()): raise ValueError('Refusing to overwrite an existing post-audit')
    previous=json.loads((OLD/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    gate=json.loads((OLD/'lineage_gate_summary.json').read_text(encoding='utf-8'))
    if previous['status']!='PASS' or gate['status']!='PASS': raise ValueError('Immutable first-audit integrity/lineage prerequisite failed')
    before=fingerprint()
    differences=[p for p,r in previous['after'].items() if before.get(p)!=r]
    if differences: raise ValueError(f'Sources changed since validated first audit: {differences}')
    safe_output(OUT).mkdir(parents=True,exist_ok=True)
    for name in ('full_video_pair_review','overlay_visual_review','bbox_visual_review','pair_frames'):
        safe_output(OUT/name).mkdir()
    write_json('SOURCE_INTEGRITY.json',{'status':'IN_PROGRESS','created_utc':datetime.now(timezone.utc).isoformat(),'before':before,
               'scope':'native PanAf500, existing chimp derivative, two native canonical species products, entire first audit',
               'lineage_prerequisite':'existing PASS result reused; filtering/lineage audit NOT rerun',
               'source_vs_first_audit_differences':differences})
    print('Snapshot complete; first-audit lineage remains the immutable prerequisite.',flush=True)


def require_snapshot():
    if not (OUT/'SOURCE_INTEGRITY.json').exists(): raise ValueError('Take preservation snapshot first')


def metadata():
    return {r['video']:r for r in read_csv(OLD/'video_metadata.csv')}


def rgb_hash(rgb):
    return hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()


def phash(gray):
    if gray.ndim==3: gray=cv2.cvtColor(gray,cv2.COLOR_RGB2GRAY)
    low=cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].reshape(-1)
    bits=low>np.median(low[1:]); bits[0]=False
    return sum(int(bit)<<i for i,bit in enumerate(bits))


def font(size=15):
    p=Path('C:/Windows/Fonts/arial.ttf')
    return ImageFont.truetype(str(p),size) if p.exists() else ImageFont.load_default(size=size)


def decode_pair_video(video):
    path=RAW/'videos'/(video+'.mp4')
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=float(cap.get(cv2.CAP_PROP_FPS))
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wanted={0,min(24,n-1),n//2,max(0,n-25),n-1}
    records=[]; gray=[]; color=[]; changes=[]; last=None
    while True:
        ok,bgr=cap.read()
        if not ok: break
        i=len(records); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        small=cv2.resize(rgb,(96,54),interpolation=cv2.INTER_AREA)
        sg=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
        changes.append(float(np.abs(sg.astype(float)-last).mean()) if last is not None else 0.)
        last=sg.astype(float)
        records.append({'video':video,'frame_index':i,'local_seconds':i/fps,'rgb_sha256':rgb_hash(rgb),'phash':phash(rgb)})
        color.append(small); gray.append(sg)
        if i in wanted: Image.fromarray(rgb).save(safe_output(OUT/f'pair_frames/{video}__f{i:06d}.png'),compress_level=3)
    cap.release()
    if len(records)!=n or not n: raise ValueError(f'Targeted full decode failed: {video}, {len(records)}/{n}')
    info={'video':video,'decoded_frames':n,'fps':fps,'duration_seconds':n/fps,'width':w,'height':h}
    np.savez_compressed(safe_output(OUT/f'pair_frames/{video}_descriptors.npz'),rgb96=np.stack(color),gray96=np.stack(gray),change=np.array(changes))
    write_csv(f'pair_frames/{video}_frame_hashes.csv',records)
    return info,records,np.stack(color)


def sequence_align(hashes_a,hashes_b,small_a,small_b,seed_offset=0):
    """Coarse hash-offset voting; refine selected diagonals, not all pixel pairs.

    Offset means frame_B - frame_A. Short edge coincidences are retained but
    never treated as long overlapping recordings. Low pHash alone is insufficient.
    """
    na,nb=len(hashes_a),len(hashes_b)
    votes=Counter()
    stride=4
    for i in range(0,na,stride):
        ranked=sorted(((int(hashes_a[i])^int(hashes_b[j])).bit_count(),j) for j in range(nb))[:3]
        for distance,j in ranked:
            if distance<=12: votes[j-i]+=1
    seeds=[offset for offset,_ in votes.most_common(12)]+[0,seed_offset]
    offsets={s+d for s in seeds for d in range(-3,4) if -na<s+d<nb}
    rows=[]; matches=[]
    for offset in sorted(offsets):
        indices=[(i,i+offset) for i in range(na) if 0<=i+offset<nb]
        ds=[(int(hashes_a[i])^int(hashes_b[j])).bit_count() for i,j in indices]
        errors=[float(np.abs(small_a[i].astype(np.float32)-small_b[j].astype(np.float32)).mean()) for i,j in indices]
        good=[d<=6 and e<=3 for d,e in zip(ds,errors)]
        longest=run=0
        for value in good:
            run=run+1 if value else 0; longest=max(longest,run)
        rows.append({'offset_b_minus_a':offset,'aligned_frames':len(indices),'median_phash':float(np.median(ds)),
                     'mean_rgb96_mae':float(np.mean(errors)),'minimum_rgb96_mae':min(errors),
                     'near_match_frames_phash_le6_mae_le3':sum(good),'longest_near_match_run_frames':longest,
                     'coarse_offset_votes':votes[offset]})
        for (i,j),d,e in zip(indices,ds,errors):
            matches.append({'frame_a':i,'frame_b':j,'offset_b_minus_a':offset,'phash_distance':d,'rgb96_mae_0_255':e})
    # This is an operational *descriptor* alignment, not a source-event verdict.
    eligible=[r for r in rows if r['aligned_frames']>=min(24,na,nb)]
    best=min(eligible,key=lambda r:(r['mean_rgb96_mae'],r['median_phash'])) if eligible else None
    return rows,matches,best


def matching_sequences():
    require_snapshot()
    if (OUT/'pair_sequence_results.json').exists(): raise ValueError('Targeted pair decode already exists; do not silently redo')
    meta=metadata(); decoded={}
    for vid in sorted({v for pair in PAIRS.values() for v in pair}):
        decoded[vid]=decode_pair_video(vid)
        print('Full targeted decode: '+vid,flush=True)
    save_pair_results(decoded)


def realign_cached_pairs():
    """Refine only the four saved descriptors; no source video re-decode."""
    require_snapshot()
    prior=json.loads((OUT/'pair_sequence_results.json').read_text(encoding='utf-8'))
    info={r[key]['video']:r[key] for r in prior.values() for key in ('video_a','video_b')}
    decoded={}
    for vid,m in info.items():
        rows=read_csv(OUT/f'pair_frames/{vid}_frame_hashes.csv')
        for r in rows:
            r['frame_index']=int(r['frame_index']); r['phash']=int(r['phash'])
        with np.load(OUT/f'pair_frames/{vid}_descriptors.npz') as cache: small=cache['rgb96']
        decoded[vid]=(m,rows,small)
    save_pair_results(decoded)


def save_pair_results(decoded):
    meta=metadata()
    results={}
    for pair,(va,vb) in PAIRS.items():
        ia,aa,sa=decoded[va]; ib,bb,sb=decoded[vb]
        offsets,matches,best=sequence_align([r['phash'] for r in aa],[r['phash'] for r in bb],sa,sb,359 if pair=='PAIR028' else -160)
        bh=defaultdict(list)
        for r in bb: bh[r['rgb_sha256']].append(r['frame_index'])
        exact=[(r['frame_index'],j) for r in aa for j in bh.get(r['rgb_sha256'],[])]
        write_csv(f'{pair}_alignment_offsets.csv',offsets)
        write_csv(f'{pair}_refined_descriptor_matches.csv',matches)
        # Full per-A frame nearest descriptor among refined offsets; also keep
        # every low-MAE match and original reviewed frames for transparency.
        candidates={}
        for r in matches:
            i=r['frame_a']
            if i not in candidates or (r['rgb96_mae_0_255'],r['phash_distance'])<(candidates[i]['rgb96_mae_0_255'],candidates[i]['phash_distance']): candidates[i]=r
        selected={(r['frame_a'],r['frame_b']):r for r in candidates.values()}
        for r in matches:
            if r['rgb96_mae_0_255']<=3 and r['phash_distance']<=6: selected[(r['frame_a'],r['frame_b'])]=r
        original=(0,359) if pair=='PAIR028' else (279,119)
        if original not in selected:
            i,j=original
            selected[original]={'frame_a':i,'frame_b':j,'offset_b_minus_a':j-i,'phash_distance':(aa[i]['phash']^bb[j]['phash']).bit_count(),
                                'rgb96_mae_0_255':float(np.abs(sa[i].astype(float)-sb[j].astype(float)).mean())}
        out=[]
        for (i,j),r in sorted(selected.items()):
            out.append({'video_a':va,'split_a':meta[va]['split'],**r,'local_timestamp_a_seconds':i/ia['fps'],'displayed_source_clock_a':'',
                        'video_b':vb,'split_b':meta[vb]['split'],'local_timestamp_b_seconds':j/ib['fps'],'displayed_source_clock_b':'',
                        'exact_rgb_equality':aa[i]['rgb_sha256']==bb[j]['rgb_sha256'],
                        'visual_relationship':'descriptor candidate, not verified camera/event/duplicate identity'})
        write_csv(f'{pair}_frame_matches.csv',out)
        ranked=sorted(out,key=lambda r:(r['rgb96_mae_0_255'],r['phash_distance']))
        representatives=[next(r for r in out if (r['frame_a'],r['frame_b'])==original)]
        for row in ranked:
            if all(abs(row['frame_a']-p['frame_a'])>=12 and abs(row['frame_b']-p['frame_b'])>=12 for p in representatives): representatives.append(row)
            if len(representatives)==6: break
        results[pair]={'video_a':ia,'video_b':ib,'refined_offsets':len(offsets),'refined_frame_pairs':len(matches),'best_sustained_descriptor_alignment':best,
                       'exact_rgb_pairs_all_frames':exact,'strongest_descriptor_match':ranked[0],
                       'representatives':representatives,'verified_camera_identity':False,'relationship':'pending targeted visual/clock review'}
    write_json('pair_sequence_results.json',results)


def overlay_signal(rgb,template):
    """Transparent appearance heuristics, not OCR or calibrated probabilities."""
    h,w=rgb.shape[:2]
    image=cv2.resize(rgb,(720,round(h*720/w)),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    region=gray[max(0,gray.shape[0]-64):,:180]
    high=cv2.morphologyEx(region,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
    best=-1.
    for scale in (.65,.8,1.,1.2,1.5):
        t=cv2.resize(template,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        if t.shape[0]>high.shape[0] or t.shape[1]>high.shape[1]: continue
        score=float(cv2.matchTemplate(high,t,cv2.TM_CCOEFF_NORMED).max())
        best=max(best,score)
    # Regular bright small components in the expected date band; foliage can
    # trigger this, so it never becomes a confirmed date label without review.
    date=gray[max(0,gray.shape[0]-48):,250:]
    top=cv2.morphologyEx(date,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
    binary=((date>=165)&(top>=35)).astype(np.uint8)*255
    n,labels,stats,centres=cv2.connectedComponentsWithStats(binary)
    chars=[(x,y,cw,ch,area) for x,y,cw,ch,area in stats[1:] if 1<=cw<=18 and 4<=ch<=24 and 4<=area<=180]
    row_counts=Counter(round((y+ch/2)/4) for x,y,cw,ch,area in chars)
    return {'bushnell_template_score':best,'date_regular_component_score':max(row_counts.values(),default=0),
            'date_candidate_components':len(chars)}


def overlay_samples():
    require_snapshot()
    if (OUT/'overlay_sample_heuristics.csv').exists(): raise ValueError('Overlay sampling already exists; do not silently redo')
    meta=metadata()
    chimp=sorted(v for v,m in meta.items() if int(m['chimp_instances'])>0)
    if len(chimp)!=359: raise ValueError('Chimp-video prerequisite no longer matches the immutable audit')
    byvideo=defaultdict(list)
    for row in read_csv(OLD/'sampled_frame_context.csv'): byvideo[row['video']].append(row)
    reference=np.asarray(Image.open(OLD/'sampled_frames/PS15iS5Qt8__f000319.png').convert('RGB'))
    reference=cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY)
    logo=cv2.morphologyEx(reference[368:390,12:84],cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
    Image.fromarray(logo).save(safe_output(OUT/'overlay_visual_review/logo_template_diagnostic.png'))
    rows=[]; review=[]
    for vid in chimp:
        samples=sorted(byvideo[vid],key=lambda r:int(r['frame_index']))
        if len(samples)!=10: raise ValueError('Expected existing ten-frame audit samples for '+vid)
        wanted=[samples[i] for i in (0,2,5,7,9)]
        for r in wanted:
            with Image.open(OLD/r['image']) as im: rgb=np.asarray(im.convert('RGB'))
            rows.append({'video':vid,'split':meta[vid]['split'],'frame_index':int(r['frame_index']),
                         'local_seconds':float(r['timestamp_seconds']),'prior_audit_image':r['image'],
                         **overlay_signal(rgb,logo)})
        current=rows[-5:]
        mid=current[2]
        best=max(current,key=lambda r:(r['bushnell_template_score'],r['date_regular_component_score']))
        if best['frame_index']==mid['frame_index']: best=current[0]
        review.append({'review_index':len(review)+1,'video':vid,'split':meta[vid]['split'],'chimp_instances':int(meta[vid]['chimp_instances']),
                       'frames_sampled':5,'review_frame_1':mid['frame_index'],'review_frame_2':best['frame_index'],
                       'review_image_1':mid['prior_audit_image'],'review_image_2':best['prior_audit_image'],
                       'max_template_score':max(r['bushnell_template_score'] for r in current),
                       'max_date_components':max(r['date_regular_component_score'] for r in current),
                       'template_score_min':min(r['bushnell_template_score'] for r in current),
                       'manual_bushnell':'','manual_datetime':'','manual_other_overlay':'','manual_uncertain':''})
    write_csv('overlay_sample_heuristics.csv',rows)
    write_csv('overlay_review_index.csv',review)
    for start in range(0,len(review),24):
        page=review[start:start+24]
        canvas=Image.new('RGB',(1600,120*math.ceil(len(page)/2)),'#e6e6e6'); draw=ImageDraw.Draw(canvas)
        for pos,r in enumerate(page):
            x=(pos%2)*800; y=(pos//2)*120
            caption=f"AUDIT {r['review_index']:03d} {r['video']} {r['split']} / five samples; logo score {r['max_template_score']:.2f}"
            draw.text((x+5,y+1),caption,font=font(14),fill='black')
            for k in (1,2):
                with Image.open(OLD/r[f'review_image_{k}']) as im:
                    im=im.convert('RGB'); im=im.resize((720,round(im.height*720/im.width)),Image.Resampling.LANCZOS)
                    strip=im.crop((0,im.height-46,720,im.height))
                yy=y+20+(k-1)*50
                canvas.paste(strip,(x+80,yy))
                draw.text((x+3,yy+8),f"f{r[f'review_frame_{k}']}",font=font(13),fill='black')
        canvas.save(safe_output(OUT/f'overlay_visual_review/overlay_sheet_{start//24+1:02d}.jpg'),quality=97)
    # Clock progress: whole-frame source PNGs already exist from the four-video
    # decode; show their unaltered bottom strips with captions outside pixels.
    clock=[]
    for vid in sorted({v for pair in PAIRS.values() for v in pair}):
        for image in sorted((OUT/'pair_frames').glob(vid+'__f*.png')):
            frame=int(image.stem.split('__f')[-1]); clock.append({'video':vid,'frame_index':frame,'image':image.relative_to(OUT).as_posix()})
    canvas=Image.new('RGB',(1000,80*len(clock)),'#e6e6e6'); draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(clock):
        draw.text((4,i*80+1),f"AUDIT {r['video']} frame {r['frame_index']}; source-pixel clock strip, NOT verified capture time",font=font(15),fill='black')
        with Image.open(OUT/r['image']) as im:
            im=im.convert('RGB'); canvas.paste(im.crop((0,im.height-48,im.width,im.height)),(10,i*80+25))
    canvas.save(safe_output(OUT/'full_video_pair_review/displayed_clock_progression.png'),compress_level=3)
    write_csv('displayed_clock_review_index.csv',clock)
    print(f'Five existing samples per chimp video: {len(chimp)} videos / {len(rows)} frames; 15 review sheets.',flush=True)


def compile_overlay_exposure():
    manual=json.loads((OUT/'overlay_manual_review.json').read_text(encoding='utf-8'))
    review=read_csv(OUT/'overlay_review_index.csv'); meta=metadata()
    covered={i for lo,hi in manual['reviewed_index_ranges'] for i in range(lo,hi+1)}
    if covered!={int(r['review_index']) for r in review}: raise ValueError('Complete the recorded overlay visual review first')
    sets=[set(manual[k]) for k in ('confirmed_both_indices','logo_present_date_uncertain_indices','date_present_logo_uncertain_indices','uncertain_indices','other_overlay_indices')]
    if sum(map(len,sets))!=len(set.union(*sets)): raise ValueError('Conflicting overlay review categories')
    both,logo,date,uncertain,other=sets
    rows=[]; regions=[]
    for r in review:
        i=int(r['review_index']); vid=r['video']; w,h=int(meta[vid]['width']),int(meta[vid]['height'])
        b='True' if i in both|logo else 'UNCERTAIN' if i in date|uncertain else 'False'
        d='True' if i in both|date else 'UNCERTAIN' if i in logo|uncertain else 'False'
        categories=[]
        if b=='True': categories.append('BUSHNELL_TEXT_PRESENT')
        if d=='True': categories.append('DATE_TIME_PRESENT')
        if i in other: categories.append('OTHER_DIGITAL_OVERLAY')
        if 'UNCERTAIN' in (b,d): categories.append('UNCERTAIN')
        if not categories: categories=['NO_OBVIOUS_OVERLAY']
        rr=[]
        for kind,yes,box in (('BUSHNELL_TEXT_PRESENT',b,[0.,.88,.20,1.]),('DATE_TIME_PRESENT',d,[.40,.88,1.,1.])):
            if yes!='True': continue
            absolute=[box[0]*w,box[1]*h,box[2]*w,box[3]*h]
            region={'video':vid,'split':r['split'],'overlay_type':kind,'x1':absolute[0],'y1':absolute[1],'x2':absolute[2],'y2':absolute[3],
                    'normalized_xyxy':json.dumps(box),'region_kind':'conservative spatial band, NOT exact glyph mask',
                    'evidence':'visually present in selected source-pixel bottom strips','temporal_persistence':'assumed for geometric scenario only; not verified every frame'}
            regions.append(region); rr.append({kind:absolute})
        rows.append({'video':vid,'split':r['split'],'chimp_instances':int(r['chimp_instances']),'frames_sampled':5,
                     'bushnell_detected':b,'date_time_detected':d,'other_digital_overlay_detected':i in other,
                     'categories':';'.join(categories),'estimated_overlay_regions_xyxy':json.dumps(rr),
                     'evidence_confidence':'VISUAL_POSITIVE_TYPE_UNCERTAINTY' if 'UNCERTAIN' in categories and rr else 'UNCERTAIN' if 'UNCERTAIN' in categories else 'VISUAL_PRESENT' if rr else 'SAMPLE_LIMITED_NO_OBVIOUS',
                     'review_index':i,'review_sheet':f'overlay_visual_review/overlay_sheet_{(i-1)//24+1:02d}.jpg',
                     'max_logo_template_score':float(r['max_template_score']),'max_date_component_score':int(r['max_date_components']),
                     'notes':'Five previous-audit positions [0,2,5,7,9] measured; two strips per video visually reviewed. No-obvious means sampled bottom regions only, not absence. Heuristic scores are not OCR/probabilities; regions conservatively include nearby real pixels.'})
    write_csv('overlay_exposure_by_video.csv',rows)
    write_csv('overlay_regions.csv',regions,['video','split','overlay_type','x1','y1','x2','y2','normalized_xyxy','region_kind','evidence','temporal_persistence'])
    splitrows=[]
    for split in ('train','validation','test','ALL'):
        selected=[r for r in rows if split=='ALL' or r['split']==split]; n=len(selected)
        counts={'bushnell_videos':sum(r['bushnell_detected']=='True' for r in selected),
                'date_time_videos':sum(r['date_time_detected']=='True' for r in selected),
                'no_obvious_overlay_videos':sum(r['categories']=='NO_OBVIOUS_OVERLAY' for r in selected),
                'uncertain_status_videos':sum('UNCERTAIN' in r['categories'] for r in selected),
                'any_identified_overlay_videos':sum(r['bushnell_detected']=='True' or r['date_time_detected']=='True' for r in selected),
                'other_overlay_videos':sum(r['other_digital_overlay_detected'] for r in selected),
                'bushnell_type_uncertain':sum(r['bushnell_detected']=='UNCERTAIN' for r in selected),
                'date_time_type_uncertain':sum(r['date_time_detected']=='UNCERTAIN' for r in selected)}
        counts['uncertain_without_identified_type_videos']=sum(r['categories']=='UNCERTAIN' for r in selected)
        counts['positive_with_partial_type_uncertainty_videos']=sum('UNCERTAIN' in r['categories'] and r['estimated_overlay_regions_xyxy']!='[]' for r in selected)
        splitrows.append({'split':split,'chimp_containing_videos':n,**counts,**{k+'_fraction':v/n for k,v in counts.items()},
                          'denominator':'chimp-containing source videos; positives/uncertainty may overlap; NO_OBVIOUS is sample-limited'})
    write_csv('overlay_exposure_by_split.csv',splitrows)
    validation=[]
    for kind,column,heuristic,threshold in (('brand','bushnell_detected','max_logo_template_score',.6),('date','date_time_detected','max_date_component_score',12)):
        known=[r for r in rows if r[column]!='UNCERTAIN']
        tp=sum(r[column]=='True' and r[heuristic]>=threshold for r in known)
        fp=sum(r[column]=='False' and r[heuristic]>=threshold for r in known)
        fn=sum(r[column]=='True' and r[heuristic]<threshold for r in known)
        tn=sum(r[column]=='False' and r[heuristic]<threshold for r in known)
        validation.append({'heuristic':kind,'threshold':threshold,'true_positive':tp,'false_positive':fp,'false_negative':fn,'true_negative':tn,
                           'excluded_uncertain_videos':len(rows)-len(known),'note':'descriptive agreement with this visual screen, not independent held-out detector validation; final prevalence uses visual judgements'})
    write_csv('overlay_heuristic_agreement.csv',validation)
    return rows,regions,splitrows


def crop_exposure(video_rows,regions):
    byvid=defaultdict(list)
    for r in regions: byvid[r['video']].append(r)
    vm={r['video']:r for r in video_rows}; meta=metadata()
    aggregate=defaultdict(Counter); unique=set(); rows_written=0
    fields=['sample_id','video','split','frame_index','source_frame_id','source_instance_index','track_id','raw_bbox_xyxy','native_action','crop_policy',
            'padding_fraction_per_side','overlay_type','overlay_region_xyxy','intersects_overlay','intersection_area_pixels2','fraction_crop_overlapping_overlay','crop_area_pixels2',
            'region_confidence','geometry_note']
    with CANONICAL.open(encoding='utf-8-sig',newline='') as f, safe_output(OUT/'overlay_crop_intersection.csv').open('w',encoding='utf-8-sig',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=fields); writer.writeheader()
        for r in csv.DictReader(f):
            vid=r['video_id']; split=r['split']; action=r['original_action']
            if r['species']!='chimpanzee' or vid not in vm: raise ValueError('Native canonical chimp prerequisite violated')
            sample=f"PanAf500:{split}:{vid}:{r['source_frame_id']}:{r['source_instance_index']}"
            if sample in unique: raise ValueError('Duplicate canonical stable sample key')
            unique.add(sample)
            box=[float(r[k]) for k in ('bbox_x1','bbox_y1','bbox_x2','bbox_y2')]
            w,h=int(meta[vid]['width']),int(meta[vid]['height'])
            identified=byvid.get(vid,[]); uncertain='UNCERTAIN' in vm[vid]['categories']
            for policy,padding in POLICIES.items():
                crop=crop_box(box,w,h,padding); area=(crop[2]-crop[0])*(crop[3]-crop[1])
                positive=False; area_sum=0.
                for region in identified:
                    roi=[float(region[k]) for k in ('x1','y1','x2','y2')]
                    inter=intersection(crop,roi); positive|=inter>0; area_sum+=inter
                    writer.writerow({'sample_id':sample,'video':vid,'split':split,'frame_index':r['frame_index'],'source_frame_id':r['source_frame_id'],
                                     'source_instance_index':r['source_instance_index'],'track_id':r['track_id'],'raw_bbox_xyxy':json.dumps(box),'native_action':action,
                                     'crop_policy':policy,'padding_fraction_per_side':padding,'overlay_type':region['overlay_type'],'overlay_region_xyxy':json.dumps(roi),
                                     'intersects_overlay':inter>0,'intersection_area_pixels2':inter,'fraction_crop_overlapping_overlay':inter/area,'crop_area_pixels2':area,
                                     'region_confidence':vm[vid]['evidence_confidence'],'geometry_note':'hypothetical crop clipped in memory; conservative bands, not actual text pixels; source bbox unchanged; unsampled frame persistence assumed'})
                    rows_written+=1
                # The two declared bands are disjoint, so summing their area
                # is an exact UNION of bands. Count each chimp instance once.
                for key in ((split,action,policy),(split,'ALL',policy),('ALL',action,policy),('ALL','ALL',policy)):
                    c=aggregate[key]; c['chimp_instances_screened']+=1
                    c['instances_with_identified_regions']+=bool(identified)
                    c['instances_with_type_uncertainty']+=uncertain
                    c['instances_with_no_obvious_sampled_overlay']+=vm[vid]['categories']=='NO_OBVIOUS_OVERLAY'
                    c['instances_intersecting_identified_band']+=positive
                    c['sum_fraction_crop_intersecting_bands']+=area_sum/area
    if len(unique)!=140629: raise ValueError('Canonical coverage differs from the validated prerequisite')
    rows=[]
    for (split,action,policy),counts in sorted(aggregate.items()):
        n=counts['chimp_instances_screened']; identified=counts['instances_with_identified_regions']
        rows.append({'split':split,'native_action':action,'crop_policy':policy,**dict(counts),
                     'identified_band_intersection_fraction_all_screened':counts['instances_intersecting_identified_band']/n,
                     'intersection_fraction_conditional_identified_regions':counts['instances_intersecting_identified_band']/identified if identified else '',
                     'mean_fraction_crop_intersecting_bands_all_screened':counts['sum_fraction_crop_intersecting_bands']/n,
                     'note':'NOT actual glyph exposure or model reliance: fixed estimated bands and temporal persistence scenario; unresolved/unsampled overlays can be missed; band area can overestimate text area'})
    write_csv('overlay_crop_exposure_summary.csv',rows)
    write_json('crop_coverage.json',{'canonical_chimp_instances_screened':len(unique),'intersection_rows':rows_written,
                                   'padding_semantics':'10% or 25% of raw bbox width/height added on EACH side; total size 1.20x/1.50x before clipping',
                                   'source_changes':False,'region_assumption':'conservative disjoint bands for visually identified types; extend across all annotated frames as hypothetical persistence scenario',
                                   'model_crop_policy':'not defined/validated in this PanAf500-only follow-up; no unrelated legacy preprocessing assumed'})
    return rows


def clip_box(box,width,height):
    x1,y1,x2,y2=map(float,box)
    return [max(0.,min(width,x1)),max(0.,min(height,y1)),max(0.,min(width,x2)),max(0.,min(height,y2))]


def crop_box(box,width,height,padding):
    x1,y1,x2,y2=map(float,box)
    if x2<=x1 or y2<=y1: raise ValueError('Cannot construct a positive-area crop from inverted/empty box')
    dx=(x2-x1)*padding; dy=(y2-y1)*padding
    result=clip_box([x1-dx,y1-dy,x2+dx,y2+dy],width,height)
    if result[2]<=result[0] or result[3]<=result[1]: raise ValueError('Hypothetical crop has no visible area')
    return result


def intersection(a,b):
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))


def oob_bucket(overshoot,outside):
    # Severe takes precedence if conditions overlap.
    return 'SEVERE' if outside>=.05 else 'MILD' if overshoot<=2 else 'MODERATE'


def feasibility(train,val,test,videos,smallest_split_videos,largest_share,runs):
    if val==0: return 'NO_POSITIVE_VALIDATION_SUPPORT'
    if test==0: return 'NO_POSITIVE_TEST_SUPPORT'
    if videos<10 or smallest_split_videos<2 or min(val,test)<50 or largest_share>=.4 or runs<10: return 'VERY_LIMITED'
    if videos<30 or smallest_split_videos<5 or min(val,test)<200 or largest_share>=.2 or runs<30: return 'LIMITED'
    return 'ADEQUATE'


def grab_frames(video,frames):
    cap=cv2.VideoCapture(str(RAW/'videos'/(video+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    result={}
    for i in sorted(set(frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,bgr=cap.read()
        if not ok: raise ValueError(f'Cannot decode targeted example {video}:{i}')
        result[i]=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release()
    return result


def pair_visuals():
    results=json.loads((OUT/'pair_sequence_results.json').read_text(encoding='utf-8'))
    notes=json.loads((OUT/'pair_visual_review.json').read_text(encoding='utf-8'))
    clocks=notes['clock_progression']; meta=metadata(); index=[]
    for pair,result in results.items():
        va,vb=PAIRS[pair]; representatives=result['representatives']
        framesa=grab_frames(va,[r['frame_a'] for r in representatives])
        framesb=grab_frames(vb,[r['frame_b'] for r in representatives])
        for n,row in enumerate(representatives,1):
            a,b=framesa[row['frame_a']],framesb[row['frame_b']]
            width=max(a.width,b.width,800); header=170
            canvas=Image.new('RGB',(width*2+20,max(a.height,b.height)+header+20),'#e6e6e6'); draw=ImageDraw.Draw(canvas)
            for side,vid,im,frame in ((0,va,a,row['frame_a']),(1,vb,b,row['frame_b'])):
                displayed=clocks[vid].get(str(frame),'not manually transcribed')
                caption=f"AUDIT {pair} example {n}. {meta[vid]['split']} / {vid}. Frame index {frame}; local time {frame/float(meta[vid]['fps']):.6f}s. Displayed source-pixel clock: {displayed}. NOT verified capture time. pHash distance {row['phash_distance']}; exact full RGB {row['exact_rgb_equality']}; 96x54 RGB MAE {row['rgb96_mae_0_255']:.4f}/255. Unscaled lossless source panel; AUDIT caption is outside source pixels. No verified camera/event identity."
                x=side*(width+20)
                draw.multiline_text((x+8,6),'\n'.join(textwrap.wrap(caption,95)),font=font(),fill='black',spacing=3)
                canvas.paste(im,(x+(width-im.width)//2,header))
            rel=f'full_video_pair_review/{pair}_match_{n:02d}.png'
            canvas.save(safe_output(OUT/rel),compress_level=3)
            index.append({'pair':pair,'review_image':rel,**row,'displayed_source_clock_a':clocks[va].get(str(row['frame_a']),''),
                          'displayed_source_clock_b':clocks[vb].get(str(row['frame_b']),''),'human_decision':'','human_notes':''})
        rows=read_csv(OUT/f'{pair}_frame_matches.csv')
        for r in rows:
            r['displayed_source_clock_a']=clocks[va].get(r['frame_a'],'')
            r['displayed_source_clock_b']=clocks[vb].get(r['frame_b'],'')
            r['visual_relationship']=notes[pair]['relationship']+'; individual descriptor match is not a verified temporal alignment'
        write_csv(f'{pair}_frame_matches.csv',rows)
    write_csv('full_video_pair_review_index.csv',index)
    return results,notes


def bbox_review():
    records=read_csv(OLD/'out_of_bounds_boxes.csv'); meta=metadata(); rows=[]
    if len(records)!=226: raise ValueError('Existing OOB prerequisite count changed')
    for r in records:
        outside=float(r['outside_fraction']); overshoot=float(r['maximum_overshoot'])
        rows.append({'video':r['video'],'split':r['split'],'frame_index':int(r['frame_index']),'raw_frame_id':int(r['raw_frame_id']),
                     'source_instance_index':int(r['instance_index']),'species':r['species'],'native_action':r['action'],'track_id':r['track_id'],
                     'raw_bbox_xyxy':json.dumps([float(r[k]) for k in ('x1','y1','x2','y2')]),'image_width':int(r['image_width']),'image_height':int(r['image_height']),
                     **{k:float(r[k]) for k in ('outside_left','outside_top','outside_right','outside_bottom')},
                     'maximum_overshoot_pixels':overshoot,'outside_area_fraction':outside,'severity_bucket':oob_bucket(overshoot,outside),
                     'fully_outside':r['oob_type']=='fully_outside','reviewer_decision':'','reviewer_notes':'',
                     'evidence_source':'panaf500_individual/out_of_bounds_boxes.csv; original source not re-audited or corrected'})
    write_csv('BBOX_OOB_REVIEW.csv',rows)
    chosen=[]; used=set(); tokens=set()
    for key in ('maximum_overshoot_pixels','outside_area_fraction'):
        r=max(rows,key=lambda r:r[key]); identity=(r['video'],r['frame_index'],r['source_instance_index'])
        if identity not in used: chosen.append(r); used.add(identity)
    for r in chosen: tokens.update((('split',r['split']),('action',r['native_action']),('species',r['species']),('bucket',r['severity_bucket']),('video',r['video'])))
    while len(chosen)<25:
        eligible=[r for r in rows if (r['video'],r['frame_index'],r['source_instance_index']) not in used]
        def score(r):
            new={('split',r['split']),('action',r['native_action']),('species',r['species']),('bucket',r['severity_bucket']),('video',r['video'])}-tokens
            prior=[p for p in chosen if p['video']==r['video']]
            gap=min((abs(r['frame_index']-p['frame_index']) for p in prior),default=10000)
            return (len(new),-len(prior),min(gap,48),r['outside_area_fraction'],r['maximum_overshoot_pixels'],-r['frame_index'])
        r=max(eligible,key=score); chosen.append(r); used.add((r['video'],r['frame_index'],r['source_instance_index']))
        tokens.update((('split',r['split']),('action',r['native_action']),('species',r['species']),('bucket',r['severity_bucket']),('video',r['video'])))
    byvideo=defaultdict(list)
    for r in chosen: byvideo[r['video']].append(r['frame_index'])
    decoded={v:grab_frames(v,frames) for v,frames in byvideo.items()}
    visual=[]
    for n,r in enumerate(chosen,1):
        im=decoded[r['video']][r['frame_index']]; margin=45; header=100
        canvas=Image.new('RGB',(im.width+2*margin,im.height+2*margin+header),'#e6e6e6')
        canvas.paste(im,(margin,header+margin)); draw=ImageDraw.Draw(canvas)
        caption=f"AUDIT OOB {n:02d}: {r['video']} / {r['split']} / frame index {r['frame_index']} (raw ID {r['raw_frame_id']}) / {r['species']} / {r['native_action']}. Raw XYXY {r['raw_bbox_xyxy']}; {r['severity_bucket']}; maximum overshoot {r['maximum_overshoot_pixels']:.1f}px; outside area {r['outside_area_fraction']:.2%}. RED=raw box (not clipped); CYAN=frame boundary. Added grey margin/captions are AUDIT. No corrected box saved."
        draw.multiline_text((8,4),'\n'.join(textwrap.wrap(caption,105)),font=font(14),fill='black',spacing=2)
        draw.rectangle((margin,header+margin,margin+im.width,header+margin+im.height),outline='#00ffff',width=2)
        x1,y1,x2,y2=json.loads(r['raw_bbox_xyxy'])
        draw.rectangle((margin+x1,header+margin+y1,margin+x2,header+margin+y2),outline='#ff2020',width=2)
        rel=f'bbox_visual_review/oob_{n:02d}.png'; canvas.save(safe_output(OUT/rel),compress_level=3)
        visual.append({'example':n,'image':rel,**r})
    write_csv('bbox_visual_review_index.csv',visual)
    summary={'total_oob':len(rows),'chimp_oob':sum(r['species']=='chimpanzee' for r in rows),'buckets':dict(Counter(r['severity_bucket'] for r in rows)),
             'chimp_buckets':dict(Counter(r['severity_bucket'] for r in rows if r['species']=='chimpanzee')),
             'fully_outside':sum(r['fully_outside'] for r in rows),'maximum_overshoot_pixels':max(r['maximum_overshoot_pixels'] for r in rows),
             'maximum_outside_fraction':max(r['outside_area_fraction'] for r in rows),'splits':dict(Counter(r['split'] for r in rows)),
             'actions':dict(Counter(r['native_action'] for r in rows)),'visual_examples':len(visual),'rule':'SEVERE outside>=5%; else MILD max overshoot<=2px; else MODERATE. Dataset-specific descriptive thresholds.'}
    write_json('bbox_review_summary.json',summary)
    return rows,summary


def class_support():
    concentrations=read_csv(OLD/'rare_class_concentration.csv')
    support={(r['native_action'],r['split']):int(r['videos']) for r in read_csv(OLD/'class_distribution_by_split.csv')}
    runs=Counter((r['native_action'],r['split']) for r in read_csv(OLD/'track_action_runs.csv') if r['species']=='chimpanzee')
    rows=[]
    for r in concentrations:
        label=r['native_action']; n=int(r['chimp_instances']); videos=int(r['supporting_videos']); share=float(r['largest_video_share'])
        train,val,test=(int(r[k]) for k in ('training_positives','validation_positives','test_positives'))
        totalruns=sum(runs[(label,s)] for s in ('train','validation','test'))
        category=feasibility(train,val,test,videos,min(support[(label,'validation')],support[(label,'test')]),share,totalruns)
        rows.append({'native_action':label,'chimp_instances':n,'supporting_videos':videos,'training_positives':train,'validation_positives':val,'test_positives':test,
                     'training_videos':support[(label,'train')],'validation_videos':support[(label,'validation')],'test_videos':support[(label,'test')],
                     'largest_video':r['largest_video'],'largest_video_share':share,'consecutive_action_runs':totalruns,
                     'training_runs':runs[(label,'train')],'validation_runs':runs[(label,'validation')],'test_runs':runs[(label,'test')],
                     'evaluation_feasibility':category,'camera_site_support':'UNASSESSABLE',
                     'note':'No positive-class test metric/recall/AP can be estimated from zero test positives; false positives on negative examples can still be assessed' if test==0 else 'Descriptive support only; correlated instances/runs do not establish independent events or statistical power'})
    if len(rows)!=9 or sum(r['chimp_instances'] for r in rows)!=140629: raise ValueError('Native class-support prerequisite changed')
    write_csv('class_feasibility.csv',rows)
    return rows


def table(rows,fields):
    def cell(v): return str(v).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(fields)+' |\n|'+'|'.join('---' for _ in fields)+'|\n'+'\n'.join('| '+' | '.join(cell(r.get(k,'')) for k in fields)+' |' for r in rows)


def analyse():
    require_snapshot()
    video_rows,regions,splits=compile_overlay_exposure()
    if (OUT/'crop_coverage.json').exists():
        crops=read_csv(OUT/'overlay_crop_exposure_summary.csv')
    else: crops=crop_exposure(video_rows,regions)
    pairs,notes=pair_visuals()
    boxes,bs=bbox_review(); classes=class_support()
    write_json('post_audit_summary.json',{'overlay_total':next(r for r in splits if r['split']=='ALL'),'bbox':bs,
               'chimp_instances_screened':140629,'native_classes':9,'class_feasibility':dict(Counter(r['evaluation_feasibility'] for r in classes)),
               'lineage_prerequisite':'original individual audit PASS reused, NOT rerun','camera_site_grouping':'UNASSESSABLE','grouped_split_created':False})
    reports()


def qa_sheets():
    for kind,indexfile,imagekey,perpage,columns,tile_size in (
        ('bbox_visual_review','bbox_visual_review_index.csv','image',16,4,(400,310)),
        ('full_video_pair_review','full_video_pair_review_index.csv','review_image',6,2,(800,340))):
        rows=read_csv(OUT/indexfile)
        for start in range(0,len(rows),perpage):
            current=rows[start:start+perpage]; tw,th=tile_size
            canvas=Image.new('RGB',(tw*columns,th*math.ceil(len(current)/columns)),'#e6e6e6'); draw=ImageDraw.Draw(canvas)
            for i,r in enumerate(current):
                x=(i%columns)*tw; y=(i//columns)*th
                with Image.open(OUT/r[imagekey]) as im:
                    thumb=ImageOps.contain(im.convert('RGB'),(tw,th-22))
                canvas.paste(thumb,(x+(tw-thumb.width)//2,y+22))
                draw.text((x+4,y+3),'AUDIT QA '+Path(r[imagekey]).stem,font=font(14),fill='black')
            canvas.save(safe_output(OUT/f'{kind}/overview_{start//perpage+1:02d}.jpg'),quality=95)
    pairs=read_csv(OUT/'full_video_pair_review_index.csv')
    canvas=Image.new('RGB',(1620,90*len(pairs)),'#e6e6e6'); draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(pairs):
        draw.text((5,i*90+1),f"AUDIT {r['pair']} {Path(r['review_image']).stem} / A frame {r['frame_a']} / B frame {r['frame_b']} / raw source-pixel strips",font=font(),fill='black')
        with Image.open(OUT/r['review_image']) as src:
            width=(src.width-20)//2
            for k,side in enumerate(('a','b')):
                m=metadata()[r['video_'+side]]; w,h=int(m['width']),int(m['height'])
                x=k*(width+20)+(width-w)//2
                crop=src.crop((x,170+h-48,x+w,170+h))
                canvas.paste(crop,(k*820+10,i*90+30))
    canvas.save(safe_output(OUT/'full_video_pair_review/representative_clock_strips.png'),compress_level=3)


def finalize():
    require_snapshot()
    required=('PANAF500_POST_AUDIT_REPORT.md PAIR028_FULL_VIDEO_ANALYSIS.md PAIR028_frame_matches.csv PAIR032_FULL_VIDEO_ANALYSIS.md PAIR032_frame_matches.csv overlay_exposure_by_video.csv overlay_exposure_by_split.csv overlay_crop_intersection.csv overlay_crop_exposure_summary.csv OVERLAY_POLICY_OPTIONS.md BBOX_OOB_REVIEW.csv BBOX_POLICY_OPTIONS.md CLASS_FEASIBILITY_REPORT.md MISSING_PROVENANCE_REQUIREMENTS.md NEXT_STEP_CLEANLAB.md visual_qa.json test_results.xml').split()
    for name in required:
        if not (OUT/name).is_file() or not (OUT/name).stat().st_size: raise ValueError('Required output missing/empty: '+name)
    for path in OUT.glob('*.csv'):
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not reader.fieldnames: raise ValueError('Missing CSV headers '+path.name)
            for row in reader:
                if None in row or any(v is None for v in row.values()): raise ValueError('Malformed CSV '+path.name)
    for folder in ('full_video_pair_review','bbox_visual_review','overlay_visual_review'):
        for path in (OUT/folder).glob('*'):
            if path.suffix.lower() in ('.png','.jpg'):
                with Image.open(path) as im: im.verify()
    hashes={vid:{int(r['frame_index']):r['rgb_sha256'] for r in read_csv(OUT/f'pair_frames/{vid}_frame_hashes.csv')}
            for vid in {v for pair in PAIRS.values() for v in pair}}
    for row in read_csv(OUT/'full_video_pair_review_index.csv'):
        if row['human_decision'] or row['human_notes']: raise ValueError('Human pair decisions must stay blank')
        with Image.open(OUT/row['review_image']) as canvas:
            width=(canvas.width-20)//2
            for i,side in enumerate(('a','b')):
                vid=row['video_'+side]; m=metadata()[vid]; w,h=int(m['width']),int(m['height'])
                x=i*(width+20)+(width-w)//2
                panel=np.asarray(canvas.crop((x,170,x+w,170+h)).convert('RGB'))
                if rgb_hash(panel)!=hashes[vid][int(row['frame_'+side])]: raise ValueError('Pair panel not identical to full-decode source pixels')
    if any(r['reviewer_decision'] or r['reviewer_notes'] for r in read_csv(OUT/'BBOX_OOB_REVIEW.csv')): raise ValueError('OOB human review fields must stay blank')
    tests=ET.parse(OUT/'test_results.xml').getroot()
    suites=tests.findall('testsuite') if tests.tag=='testsuites' else [tests]
    testing={key:sum(int(s.get(key,0)) for s in suites) for key in ('tests','errors','failures','skipped')}
    if not testing['tests'] or testing['errors'] or testing['failures']: raise ValueError('Targeted regression tests must pass')
    state=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    after=fingerprint()
    changed=[p for p in sorted(set(after)|set(state['before'])) if after.get(p)!=state['before'].get(p)]
    state.update(status='FAIL' if changed else 'PASS',after=after,changed_files=changed,verified_utc=datetime.now(timezone.utc).isoformat())
    write_json('SOURCE_INTEGRITY.json',state)
    if changed: raise ValueError('Protected data / original audit changed: '+str(changed))
    runtime={'tests':testing,'python':sys.version,'opencv':cv2.__version__,'numpy':np.__version__,'pillow':Image.__version__,
             'script_sha256':sha(Path(__file__)),'test_script_sha256':sha(ROOT/'tests/test_post_audit_panaf500.py'),
             'protected_files':len(after),'pair_panels_verified_against_original_rgb_hashes':2*len(read_csv(OUT/'full_video_pair_review_index.csv')),'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json('post_audit_runtime.json',runtime)
    reports()
    results=json.loads((OUT/'pair_sequence_results.json').read_text(encoding='utf-8'))
    notes=json.loads((OUT/'pair_visual_review.json').read_text(encoding='utf-8'))
    summary=json.loads((OUT/'post_audit_summary.json').read_text(encoding='utf-8'))
    print('PanAf500 post-audit complete.\n')
    for pair,r in results.items():
        print(pair+':\nrelationship: '+notes[pair]['relationship'])
        print(f"Strongest refined RGB96 match: A={r['strongest_descriptor_match']['frame_a']}, B={r['strongest_descriptor_match']['frame_b']}; MAE={r['strongest_descriptor_match']['rgb96_mae_0_255']:.4f}; pHash={r['strongest_descriptor_match']['phash_distance']}")
        print(f"Exact RGB frame pairs (all full frames): {len(r['exact_rgb_pairs_all_frames'])}\nVerified camera identity: NO\n")
    total=summary['overlay_total']
    print(f"Chimp videos screened for overlays: 359\nBushnell visually detected: {total['bushnell_videos']}\nDate/time visually detected: {total['date_time_videos']}\nSome type uncertainty: {total['uncertain_status_videos']} (overlaps partial positive types)\nChimp instances screened for hypothetical crop exposure: 140629")
    for r in read_csv(OUT/'overlay_crop_exposure_summary.csv'):
        if r['split']=='ALL' and r['native_action']=='ALL':
            print(f"{r['crop_policy']}: estimated band intersection {float(r['identified_band_intersection_fraction_all_screened']):.2%} of all screened instances / {float(r['intersection_fraction_conditional_identified_regions']):.2%} conditional on identified regions (NOT actual glyph exposure)")
    b=summary['bbox']
    print(f"\nOOB boxes reviewed: {b['total_oob']} ({b['chimp_oob']} chimp)\nMild: {b['buckets']['MILD']}\nModerate: {b['buckets']['MODERATE']}\nSevere: {b['buckets']['SEVERE']}\nFully outside: {b['fully_outside']}\nClasses with no positive chimp test support: sitting_on_back\nCamera/site grouping: UNASSESSABLE — provenance unavailable")
    for label in ('Full individual audit rerun','Grouped split created','Source files modified','Chimp derivative modified','Canonical annotations modified','First audit modified','Native split modified','Cleanlab run','Model trained','Other datasets used'): print(label+': NO')
    print(f"Protected files verified unchanged: {len(after)}\nTargeted tests: {testing}\nMain report:\n{OUT/'PANAF500_POST_AUDIT_REPORT.md'}")


def reports():
    summary=json.loads((OUT/'post_audit_summary.json').read_text(encoding='utf-8'))
    pairs=json.loads((OUT/'pair_sequence_results.json').read_text(encoding='utf-8'))
    notes=json.loads((OUT/'pair_visual_review.json').read_text(encoding='utf-8'))
    splits=read_csv(OUT/'overlay_exposure_by_split.csv'); crops=read_csv(OUT/'overlay_crop_exposure_summary.csv')
    classes=read_csv(OUT/'class_feasibility.csv'); integrity=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    runtime=json.loads((OUT/'post_audit_runtime.json').read_text(encoding='utf-8')) if (OUT/'post_audit_runtime.json').exists() else {}
    total=summary['overlay_total']; bs=summary['bbox']; views=read_csv(OUT/'full_video_pair_review_index.csv')
    crop_overall=[r for r in crops if r['split']=='ALL' and r['native_action']=='ALL']
    eligible_crop_instances=int(crop_overall[0]['instances_with_identified_regions'])
    crop_table=[{'policy':r['crop_policy'],'instances':r['chimp_instances_screened'],'with_identified_regions':r['instances_with_identified_regions'],
                 'intersecting_instances':r['instances_intersecting_identified_band'],
                 'fraction_all_screened':f"{float(r['identified_band_intersection_fraction_all_screened']):.2%}",
                 'fraction_conditional_identified':f"{float(r['intersection_fraction_conditional_identified_regions']):.2%}"} for r in crop_overall]
    for pair,result in pairs.items():
        va,vb=PAIRS[pair]; progress=[]
        for vid in (va,vb):
            for frame,clock in sorted(notes['clock_progression'][vid].items(),key=lambda p:int(p[0])):
                progress.append({'video':vid,'frame_index':int(frame),'local_seconds':int(frame)/result['video_a']['fps'],'displayed_source_pixel_clock':clock,
                                 'evidence':'new full-decode source PNG / displayed_clock_progression.png' if int(frame) in (0,24,180,335,359) else 'new lossless pair source panels / representative_clock_strips.png'})
        write_csv(f'{pair}_displayed_clock_observations.csv',progress)
        offsets=read_csv(OUT/f'{pair}_alignment_offsets.csv')
        refined=read_csv(OUT/f'{pair}_refined_descriptor_matches.csv')
        maximum_run=max(int(r['longest_near_match_run_frames']) for r in offsets)
        strongest=result['strongest_descriptor_match']
        selected=[r for r in views if r['pair']==pair]
        result['relationship']=notes[pair]['relationship']
        write_text(f'{pair}_FULL_VIDEO_ANALYSIS.md',f"""# {pair}: targeted complete-video review

**{notes[pair]['severity']} / {notes[pair]['status']} — {notes[pair]['relationship']}.**

{notes[pair]['finding']}

## Source clips and scope

{table([{'split':metadata()[vid]['split'],**result[key]} for vid,key in ((va,'video_a'),(vb,'video_b'))],['video','split','decoded_frames','fps','duration_seconds','width','height'])}

Only the four explicitly requested videos were fully decoded. The previous PanAf500 audit, filtering and lineage checks were not rerun. Source data, split roles and prior evidence remain unchanged.

## Three distinct notions of time

Video-local time is frame_index / FPS. The following values are **manually read displayed source-pixel clocks**, not verified capture timestamps. Clock accuracy, timezone, synchronization, resets and camera identity are unknown. Do not use these values to form groups or a new split. Blank clock fields in frame_matches mean **not transcribed**, not necessarily unreadable. Only explicitly reviewed observations were filled, without interpolating clocks for all frames.

{table(progress,['video','frame_index','local_seconds','displayed_source_pixel_clock','evidence'])}

## Efficient full-sequence comparison

Every decoded frame was RGB-hashed at its original size (including shape) and assigned a 63-effective-bit DCT pHash. Full-frame hash joins cover all cross-video frame equalities without retaining full clips in RAM. **Exact RGB frame pairs: {len(result['exact_rgb_pairs_all_frames'])}.** All-pairs coarse pHash voting uses stride 4: each A sample contributes its three nearest sampled B hashes only when Hamming <=12. The top 12 offset votes, zero offset, and the original reviewed offset are refined at +/-3 frames. Offset means frame_B - frame_A. This evaluates **{result['refined_offsets']} offsets / {result['refined_frame_pairs']} frame pairs**, not an unrestricted full-resolution all-pixel search.

Each refined pair has exact pHash distance and 96x54 RGB mean absolute error (MAE, 0..255 units). This small RGB error is content-sensitive but still dominated by static backgrounds; it is not a learned embedding, source-identity classifier or calibrated duplicate score. Closest descriptor match by RGB MAE: **A={strongest['frame_a']}, B={strongest['frame_b']}**, MAE **{strongest['rgb96_mae_0_255']:.4f}**, pHash **{strongest['phash_distance']}**. Minimum pHash anywhere in the evaluated offsets: **{min(int(r['phash_distance']) for r in refined)}**. The original reviewed pair had pHash 2; lowest Hamming and lowest RGB MAE need not select the same pair. Coarse matching samples **A every four frames against ALL B hashes**, so non-multiple-of-four shifts are not discarded by sampling both sides on the same phase.

An operational near-frame threshold is pHash <=6 **and** RGB96 MAE <=3. Longest consecutive qualifying run among tested offsets: **{maximum_run} frames**. The best sustained descriptor alignment (eligible overlap >=24 frames) is **{result['best_sustained_descriptor_alignment']}**. This is only a descriptive comparison; short boundary coincidence is not a long overlapping sequence, and similar scenery is not verified camera/session identity. The restricted offset search can miss unusual/nonlinear edits; it does not prove complete absence of re-used content.

`{pair}_alignment_offsets.csv` retains every evaluated offset. `{pair}_refined_descriptor_matches.csv` retains every evaluated frame pair. `{pair}_frame_matches.csv` retains the closest refined B candidate per A frame plus low-error and original reviewed matches, with raw RGB equality and separately labelled local/displayed times.

## Visual evidence and conclusion

{notes[pair]['source_scene_observation']}

{table(selected,['review_image','frame_a','frame_b','local_timestamp_a_seconds','local_timestamp_b_seconds','displayed_source_clock_a','displayed_source_clock_b','phash_distance','rgb96_mae_0_255','exact_rgb_equality'])}

Individual lossless PNGs contain unscaled source panels, with separate grey AUDIT captions outside source pixels. `{pair}_displayed_clock_observations.csv` records the manual clock provenance. **No verified camera identity, capture timestamp or recording-event identity was established.** No clip was moved, deleted, renamed or assigned a synthetic group. A boundary/time-range observation is not a publisher provenance record. Review complete playback and request original recording/segment relationships before a stronger conclusion.
""")
    write_json('pair_sequence_results.json',pairs)
    policy="""# Overlay policy options — PROPOSAL ONLY

No source pixels or training inputs were modified. The observed layouts are bottom-left Bushnell text and bottom-right date/time strings; branding is not a camera ID. Sampling cannot establish presence/layout at every frame. Geometric estimates use intentionally broad bands, not exact text masks.

| Option | Advantages | Risks / requirements |
|---|---|---|
| A. Keep original pixels | Preserves native input and enables an original-pixel baseline | Brand/date/time/background shortcuts remain possible; a native input is not an independence guarantee |
| B. Mask fixed regions in separately generated inputs | Removes a visibly identified digital cue where layout is correct | Removes real chimp/background pixels too; needs stable, reviewed coordinates per resolution/layout; creates artificial edges; unknown/central overlays can remain |
| C. Use chimp crops naturally excluding text | Can reduce exposure without masking retained pixels | Exact boxes can still intersect text; context padding increases possible exposure; truncation/large chimps and image boundaries matter |
| D. Original-vs-masked crop ablation later | Directly tests whether the cue changes the future model's predictions/performance | Needs approved crop/overlay definitions, matched training/evaluation protocol and seed controls; masking alone does not remove scene/event dependence |

**Preferred scientific next experiment, after approval:** train/evaluate matched original-crop and masked-overlay-crop conditions. Keep native splits unchanged, expose the same sample unit, record training/validation-only selection, and report per-class outcomes and uncertainty. Consider a controlled 2x2 train-original/masked versus evaluate-original/masked comparison to separate training reliance from test-time corruption. Do not tune masking by repeatedly optimizing test scores. Obtain recording provenance separately. No ablation, model inference, training or dataset masking was run here.

Coordinates proposed for geometric *screening*: Bushnell [0,0.88H,0.20W,H]; date/time [0.40W,0.88H,W,H]. These disjoint conservative bands include nearby non-text pixels. They are not an approved final mask. A positive geometric intersection is not proof of legible glyphs or learned reliance; unknown types and temporal changes can also cause missed exposure. A later masked derivative must preserve original pixels/annotations separately and version its own policy.
"""
    write_text('OVERLAY_POLICY_OPTIONS.md',policy)
    write_text('BBOX_POLICY_OPTIONS.md',f"""# Bounding-box crop policy options — PROPOSAL ONLY

The original audit's **226** OOB rows were reused, not re-detected: **225 chimp + 1 gorilla**. Severity **{bs['buckets']}**; fully outside **{bs['fully_outside']}**; maximum edge overshoot **{bs['maximum_overshoot_pixels']}px**; maximum outside fraction **{bs['maximum_outside_fraction']:.2%}**. Existing OOB records occur in **{bs['splits']}**; no test example was invented. `BBOX_OOB_REVIEW.csv` keeps raw coordinates and blank reviewer fields. Twenty-five visuals show the raw box and source-frame boundary with added audit margin; no clipped annotation was saved.

Dataset-specific descriptive precedence: **SEVERE** if outside area >=5%; otherwise **MILD** if maximum overshoot <=2px; otherwise **MODERATE**. These are review priorities, not universal usefulness criteria. A case can be visually useful despite a small OOB extent.

| Option | Consequences |
|---|---|
| A. Keep supplied coordinates and rely on implementation | Preserves coordinates but crop behavior can silently vary: some tools pad, some clip, and naive array slicing with negative indices is not a safe explicit policy |
| B. Clip only while creating derivative crops | Explicitly bound x1=max(0,x1), y1=max(0,y1), x2=min(W,x2), y2=min(H,y2); validate finite positive dimensions, reject or report empty results; retain raw annotation/sample ID separately |
| C. Drop severe cases | Can remove difficult yet valuable examples and change class/video support; not justified automatically by this audit |

**Option B is the most defensible future default proposal** given these small, partially visible excursions, subject to review. Apply context expansion relative to the original raw bbox first, then clip once to the image bounds. Document float-to-pixel rounding (e.g. floor left/top, ceil right/bottom, exclusive upper indices), minimum crop size and invalid-box handling. Such rounding is only a prospective implementation choice; no image crop was generated as training data and no source geometry was corrected. Do not discard the severe bucket automatically. The post-audit intersection simulation clipped only in memory to compute hypothetical visible rectangles.
""")
    write_text('CLASS_FEASIBILITY_REPORT.md',f"""# PanAf500 chimp-only native class feasibility

The immutable first-audit class/run outputs are reused. All nine native strings remain unchanged and the behaviour target is **single-label per chimp instance**. No regrouping, class removal or harmonisation occurred.

{table(classes,['native_action','chimp_instances','supporting_videos','training_positives','validation_positives','test_positives','training_videos','validation_videos','test_videos','largest_video_share','consecutive_action_runs','training_runs','validation_runs','test_runs','evaluation_feasibility'])}

## Transparent descriptive thresholds

Apply in order: zero validation positives -> NO_POSITIVE_VALIDATION_SUPPORT; else zero test positives -> NO_POSITIVE_TEST_SUPPORT. Otherwise VERY_LIMITED if total video support <10, either validation/test supports <2 videos, either has <50 positives, largest source video supplies >=40% of positives, or total consecutive action runs <10. Otherwise LIMITED if total videos <30, either validation/test has <5 videos or <200 positives, largest-video share >=20%, or total runs <30. Remaining classes are ADEQUATE **relative to these rules only**. ADEQUATE does not mean proven power, independent animals/events or camera-disjoint evaluation. Source-video counts are not camera/site counts.

`sitting_on_back` has **1,729 training / 319 validation / 0 test** chimp positives. It can be learned from training examples, but recall/AP and other positive-class test claims cannot be meaningfully estimated with zero positive test examples. False positives on test negatives can still be inspected; software returning a number does not establish positive-class support. Keep the native class, report its missing support, and disclose how any macro metric handles unsupported classes rather than silently treating the metric as complete.

camera_interaction has only five supporting videos (3 train, 1 validation, 1 test), 48 test positives, and a large single-video share. climbing_down and running also have single-video validation support. climbing_up and hanging have only two validation videos each. These facts constrain generalisation even when many labelled frames exist.

**Instance count != independent behavioural-event count.** The {sum(int(r['consecutive_action_runs']) for r in classes)} chimp consecutive same-track/action runs are descriptive annotation spans from the first audit, not independent verified events. Do not invent an effective sample size. Per-class video counts and missing camera/event provenance must accompany later scores and any uncertainty analysis.
""")
    write_text('MISSING_PROVENANCE_REQUIREMENTS.md',"""# Missing recording provenance — HIGH / UNASSESSABLE

No verified camera/site/deployment/event mapping or capture start/end timestamps were established by the native metadata or this targeted investigation. Source-video IDs are the only verified recording-file keys. Track IDs remain video-local, not biological identities. The following information must be requested from the dataset owners; this table is a requirement, not a claim it is present locally.

| Needed field | Question it would help answer |
|---|---|
| Stable camera ID, including replacements/reset history | Whether training and evaluation share a physical camera; unseen-camera generalisation |
| Site/location and station mapping | Whether backgrounds/locations cross split roles; unseen-location generalisation |
| Deployment ID and start/end intervals | Whether the same camera deployment/context crosses splits |
| Original recording/event ID and segment-parent ID | Whether clips are overlapping cuts of one source recording or the same animal event |
| Verified capture start/end timestamps, timezone, precision and clock calibration | Overlapping/adjacent recordings, temporal distance, and source-clock reliability |
| Sequence relationships and clip start/end offsets in the parent recording | Whether neighboring clips are repeated/adjacent views of one sequence |
| Native split assignment rationale/version | What independence the original train/validation/test protocol was intended to provide |

Bushnell branding is not unique camera identity. Burned-in clocks may be inaccurate, reset, unsynchronized or shared by different devices; timezone and date correctness are unknown. pHash and matching scenery support manual investigation only. Do not build camera-, site-, event-, clock- or pHash-derived groups/splits from them. Continue using the unchanged native train/validation/test roles with camera/site/event independence explicitly UNKNOWN. Source-video-grouped cross-validation, if separately approved later, is a weaker OOF fallback and not proof of unseen-camera evaluation. No new split or grouping table was created.
""")
    write_text('NEXT_STEP_CLEANLAB.md',"""# Future Cleanlab readiness — deferred, NOT RUN

PanAf500 native behaviour is **single-label per chimp instance, nine classes**. Several annotated animals in one frame do not create multi-label individual targets.

Before any future workflow: preserve stable unique IDs (dataset/split/video/raw frame ID/original detection index), approve crop-boundary/rounding/context and overlay policies, define the sample unit, review the suspected recording relationships, and fix an explicit native class order. One proposed order is camera_interaction, climbing_down, climbing_up, hanging, running, sitting, sitting_on_back, standing, walking, assigned model indices 0..8 if adopted. This order is a proposal, not publisher numerical IDs; the source annotations supply strings. Keep label/probability-column mappings versioned and aligned.

Require an aligned **N x 9** probability matrix from genuinely out-of-sample examples. Prefer camera/site/event-aware OOF only after obtaining verified provenance. Otherwise source-video-grouped OOF is a weaker fallback, not proof that a camera/event is unseen. Respect native held-out test roles; do not mix test data into fitting, calibration, class-order selection or preprocessing decisions. A fold with no positive training support for a class must be flagged, not silently assigned fabricated probabilities. Do not substitute in-sample predictions for missing OOF rows. No model probabilities were generated in this task.

Cleanlab can later flag suspicious single-label assignments and difficult/outlier instances; embedding-assisted duplicate-like review would require separately approved embeddings. It cannot establish camera/site independence, prove watermark absence, repair bbox geometry, verify species, or replace full-video provenance investigation. Record zero-positive class limitations, particularly sitting_on_back in the chimp test subset. No model, embeddings, Cleanlab or harmonisation was run here.
""")
    split_display=[]
    for r in splits:
        split_display.append({'split':r['split'],'chimp_videos':r['chimp_containing_videos'],
                              'Bushnell':f"{r['bushnell_videos']} ({float(r['bushnell_videos_fraction']):.1%})",
                              'date_time':f"{r['date_time_videos']} ({float(r['date_time_videos_fraction']):.1%})",
                              'no_obvious':r['no_obvious_overlay_videos'],'uncertain_any_type':r['uncertain_status_videos'],
                              'uncertain_no_identified_type':r['uncertain_without_identified_type_videos']})
    association=[]
    for field in ('bushnell_videos_fraction','date_time_videos_fraction','uncertain_status_videos_fraction'):
        values=[float(r[field]) for r in splits if r['split']!='ALL']
        spread=max(values)-min(values)
        association.append({'measure':field,'largest_split_rate_difference_percentage_points':round(spread*100,3),
                            'descriptive_flag':'CANDIDATE large split-rate difference' if spread>=.20 else 'no >=20-percentage-point difference among observed rates',
                            'limitation':'20pp is a descriptive screening threshold, not a significance/independence test; sample-limited labels and uncertainty differ'})
    write_csv('overlay_split_association.csv',association)
    exec_rows=[{'finding':'Chimp derivative lineage','severity':'INFORMATIONAL','status':'CONFIRMED','evidence':'First audit PASS reused; current sources match its final integrity snapshot; no re-filtering'},
               {'finding':'PAIR028','severity':'HIGH','status':'CANDIDATE','evidence':notes['PAIR028']['relationship']},
               {'finding':'PAIR032','severity':'HIGH','status':'CANDIDATE','evidence':notes['PAIR032']['relationship']},
               {'finding':'Burned-in overlays','severity':'MEDIUM','status':'CONFIRMED','evidence':f"359 videos screened; Bushnell visible {total['bushnell_videos']}; date/time {total['date_time_videos']}; {total['uncertain_status_videos']} with some type uncertainty"},
               {'finding':'Crop exposure','severity':'MEDIUM','status':'CANDIDATE','evidence':'Conservative estimated-band intersections rise with context; no model reliance tested'},
               {'finding':'OOB geometry','severity':'MEDIUM','status':'CONFIRMED','evidence':f"226 reused rows, 225 chimp; buckets {bs['buckets']}; no fully outside cases"},
               {'finding':'Clip only derivative crops','severity':'LOW','status':'PROPOSAL ONLY','evidence':'Explicit boundary handling proposed; no source annotations/crops changed'},
               {'finding':'sitting_on_back test support','severity':'HIGH','status':'CONFIRMED','evidence':'Zero chimp test positives; positive-class test metric unsupported'},
               {'finding':'Camera/site/event independence','severity':'HIGH','status':'UNASSESSABLE','evidence':'Verified provenance unavailable; no synthetic grouping/split created'}]
    write_text('PANAF500_POST_AUDIT_REPORT.md',f"""# PanAf500 targeted post-audit report

Generated {datetime.now(timezone.utc).isoformat()}. PanAf500 only. Uses existing immutable `data_audit/panaf500_individual/` results; **full audit NOT rerun**. No other dataset was inspected or used. No native source, derivative, split, annotation or prior-audit file was changed. Preservation status: **{integrity['status']}**.

## 1. Executive Summary

{table(exec_rows,['finding','severity','status','evidence'])}

## 2. Full-Video Recording-Pair Review

### PAIR028: train PS15iS5Qt8 versus test wHoVAwnlbt

{notes['PAIR028']['finding']}

### PAIR032: validation eq6EfKJejN versus train FcgS9JRzOl

{notes['PAIR032']['finding']}

Each of the four clips decoded to 360 frames at 24 FPS, 15.0 seconds, 720x404. Every frame was hashed; **zero exact RGB cross-video frame matches in either pair**. Coarse stride-4 pHash voting followed by selected offset refinement checks sequence consistency without unrestricted full-resolution all-pairs pixels. Source clocks were manually transcribed at five full-clip positions per video, plus the original reviewed interior frames where applicable, not read by new OCR. These are displayed pixel strings, not verified capture metadata. Short boundary matches, matched static scenery and synchronized-looking clocks do not establish verified camera/session/event identities. Both pair reports retain strongest descriptor matches, offset counts, errors, operational thresholds, and limitations. Untranscribed clock fields stay blank; no clocks are fabricated or promoted to grouping truth. See `PAIR028_FULL_VIDEO_ANALYSIS.md`, `PAIR032_FULL_VIDEO_ANALYSIS.md` and lossless `full_video_pair_review/` PNGs.

## 3. Burned-In Overlay Exposure

**359 chimp-containing videos / 1,795 previously saved lossless source samples**. Deterministic selection takes indices [0,2,5,7,9] from each video's original ten uniform samples (approximately beginning, 22%, 56%, 78%, end). The exact frame/local-time references are in `overlay_sample_heuristics.csv`. No full-set video decode or frame-hash audit was repeated. Existing canonical rows provide only native species, bbox, action and sample provenance for geometry.

Fifteen contact sheets show two source bottom-strip views per video: middle selected sample and the strongest brand-heuristic sample (or first if identical). **All 359 videos' displayed strip views were visually screened**, exceeding a representative-only check; the remaining three samples per video were measured heuristically, not claimed as individually read. No OCR executable/package was available and no OCR dependency/model was installed. A Bushnell high-pass template and regular bright small-component date heuristic are recorded for reproducibility, but final counts use visual judgements: `overlay_heuristic_agreement.csv` exposes false positives/negatives. These diagnostic agreements are not independent detector validation. Unknown/washed-out regions are not turned into confident negatives.

{table(split_display,['split','chimp_videos','Bushnell','date_time','no_obvious','uncertain_any_type','uncertain_no_identified_type'])}

At least one identified type occurs in **{total['any_identified_overlay_videos']} reviewed videos**. Counts for logo/date and uncertainty overlap: **{total['positive_with_partial_type_uncertainty_videos']} positive videos have uncertainty about the other type**. The disjoint video-level categories are identified type={total['any_identified_overlay_videos']}, no obvious sampled bottom overlay={total['no_obvious_overlay_videos']}, and uncertain with neither type identified={total['uncertain_without_identified_type_videos']}. These are sample-limited findings, not an exhaustive prevalence census of every frame or every digital-overlay location. No obvious OTHER_DIGITAL_OVERLAY was identified in the reviewed bottom strips; central/top overlays were not exhaustively screened. Bushnell branding is not a unique camera identifier. A false negative remains possible among no-obvious samples or unsampled times.

{table(association,['measure','largest_split_rate_difference_percentage_points','descriptive_flag','limitation'])}

Confirmed presence rates are similar across split roles under this descriptive comparison; uncertainty and no-obvious rates differ. This does **not** prove no split association or no leakage: visible style/layout/background or rare classes can still correlate. Identified logo/date layouts use bottom-left/bottom-right regions across the reviewed positive cases; exact per-frame glyph coordinates were not measured. No camera IDs were inferred.

### Does a chimp crop include the overlay region?

Screened **all 140,629 canonical chimp instances**. Of these, **{eligible_crop_instances:,} are in videos with at least one identified overlay region**; other cases retain no-obvious or uncertain labels, not proved absence. Each applicable annotation is evaluated with exact raw bbox, +10% and +25% context. Padding adds the stated fraction of the **raw width/height on each side**, making total width/height 1.20x or 1.50x before clipping. Hypothetical visible crops are clipped in memory to source dimensions; no source annotation or training crop was altered.

The estimated bands are Bushnell [0,0.88H,0.20W,H] and date/time [0.40W,0.88H,W,H]. These intentionally broad, disjoint bands include real pixels around glyphs; exposure is a geometric **scenario**, not a precise text segmentation. Identified sampled layouts are projected across annotated frames as a temporal-persistence assumption. Unknown types, transient occlusion, different layouts and unsampled text can be missed; broad bands can overestimate glyph contact. Thus overall percentages are neither guaranteed dataset-wide upper nor lower bounds. A positive intersection need not contain legible text.

{table(crop_table,['policy','instances','with_identified_regions','intersecting_instances','fraction_all_screened','fraction_conditional_identified'])}

`overlay_crop_intersection.csv`: one row per chimp-instance/policy/identified overlay type, with stable sample ID, original box, action, intersection area (pixels²) and crop fraction. Cases lacking an identified region do not get invented zero-area text masks. `overlay_crop_exposure_summary.csv` includes all-screened and conditional denominators, per split/action/policy, and counts of uncertain/no-obvious video membership. It counts each instance once for either band, avoiding double-counting logo+date. No PanAf500 model-facing crop policy has been validated in this dataset-only follow-up; these three policies are simulations, not a claim about an unrelated legacy loader. Resizing, centre cropping, random crops, legibility and actual model attention were not simulated.

## 4. Overlay Policy Options

`OVERLAY_POLICY_OPTIONS.md` compares original pixels, fixed-region masking in separately generated inputs, chimp-only crops, and matched original-versus-masked ablation. **A later approved ablation is the preferred way to test whether the cue matters.** Fixed masks need reviewed layout and occlusion handling and can remove chimp pixels or create artificial edges. Crops reduce but do not guarantee zero exposure. No masking, training or inference was performed.

## 5. Bounding-Box Review

Existing OOB records reused: **{bs['total_oob']} total / {bs['chimp_oob']} chimp / 1 gorilla**. Buckets **{bs['buckets']}**; chimp buckets **{bs['chimp_buckets']}**. Fully outside **{bs['fully_outside']}**. Maximum overshoot **{bs['maximum_overshoot_pixels']}px**; maximum outside fraction **{bs['maximum_outside_fraction']:.2%}**. Splits **{bs['splits']}**; no test OOB case was present to sample. Native actions **{bs['actions']}**. No all-annotation integrity scan was rerun.

Transparent precedence: outside area >=5% -> SEVERE; otherwise maximum overshoot <=2px -> MILD; otherwise MODERATE. These dataset-specific descriptive labels are not automatic removal decisions. Twenty-five lossless visuals cover maximum overshoot, maximum outside fraction, every represented split/species/action/severity and distinct video cases where available. Red denotes the **unclipped raw box**; cyan denotes the image boundary, with grey added margin. `BBOX_OOB_REVIEW.csv` keeps reviewer_decision/reviewer_notes blank. **Future crop-time clipping while preserving raw coordinates (Option B) is the preferred proposal**, not an implemented cleaning step. No corrected box was saved. See `BBOX_POLICY_OPTIONS.md` for rounding/invalid-box/context requirements.

## 6. Class Feasibility

{table(classes,['native_action','chimp_instances','supporting_videos','training_positives','validation_positives','test_positives','largest_video_share','consecutive_action_runs','evaluation_feasibility'])}

`CLASS_FEASIBILITY_REPORT.md` documents descriptive category boundaries and split-level video/run support. Zero validation/test positives override numerical support categories. **sitting_on_back has zero chimp test positives**; it may be learned from training data, but positive-class test metrics cannot be meaningfully estimated. Do not drop or remap it, invent positives or silently present a fully supported nine-class macro metric. camera_interaction, climbing_down and running have only one validation video each; climbing_up/hanging only two. Even ADEQUATE is not proof of camera independence or statistical power.

**Annotated-instance count != independent behavioural-event count.** The first audit's consecutive same-track/action runs are reused, not relabelled as independent events; no effective sample size was invented.

## 7. Missing Provenance

**HIGH / UNASSESSABLE.** Camera, site/location, deployment, event/parent-recording, capture-time calibration and sequence/segment relations remain unavailable. `MISSING_PROVENANCE_REQUIREMENTS.md` explains the questions each field would resolve. Opaque video stems, displayed clocks, matching scenery and pHash do not suffice for a defensible grouped protocol. **Only native train/validation/test roles remain in use**, with unknown camera/site/event independence. No group IDs or grouped split were created. Local seconds, displayed source clocks and verified capture time remain separate.

## 8. Recommendations Before Training

1. Request original recording/segment and camera/deployment/event provenance. Inspect complete PAIR028/032 playback alongside the documented boundary/range evidence before declaring overlap or adjacency confirmed. Keep native split roles unchanged pending a separately authorised protocol decision.
2. Review uncertain overlay cases and approve a versioned model-facing crop/overlay policy. Treat broad-band intersection percentages as screening estimates. Plan an original-vs-masked ablation later, with no test-driven policy tuning.
3. Approve explicit derivative-only bbox expansion/clipping/rounding/invalid-box handling, preserving raw coordinates and stable lineage. Do not drop severe cases automatically.
4. Report native per-class support and temporal dependence; disclose unsupported sitting_on_back positive-class test metrics and limited single-video validation support.
5. Only after separate approval consider single-label modelling and genuinely OOS N x 9 probabilities. `NEXT_STEP_CLEANLAB.md` preserves this prerequisite, fixed class order and weaker video-grouped OOF caveat. Cleanlab remains deferred.

### Reproducibility and preservation

New standalone code `scripts/post_audit_panaf500.py` and targeted tests `tests/test_post_audit_panaf500.py`. Seed {SEED}; no heavyweight dependency/model download. New scientific CSVs keep raw units, identifiers, missing/uncertain values and source references explicit. The first audit and all source/derivative/canonical files were snapshotted before work and compared at completion using SHA-256, size, mtime and membership. **Integrity: {integrity['status']}**, details `SOURCE_INTEGRITY.json`. This checks preservation, not a rerun of filtering or the full audit. Original and first-audit files remain unchanged; new visuals/tables/reports are only in this new post-audit directory. No training data cleaning, grouped split, model training/inference, Cleanlab or other dataset was used.

Targeted regression results: **{runtime.get('tests','pending finalisation')}**. `test_results.xml` contains the detailed run; `post_audit_runtime.json` records dependency versions and SHA-256 of the new script/tests. Comparison source panels were checked against the original full-decode frame RGB hashes: **{runtime.get('pair_panels_verified_against_original_rgb_hashes','pending')} panels**. All OOB and pair human decision fields remain blank. `visual_qa.json` records the actual visual checks; contact/overview sheets are resized presentation aids, while the individual pair PNG source panels are unscaled/lossless. No large videos were copied into the new folder.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=('snapshot','pairs','pair-align','overlays','analyse','finalize'))
    args=parser.parse_args()
    globals()[{'snapshot':'snapshot','pairs':'matching_sequences','pair-align':'realign_cached_pairs','overlays':'overlay_samples','analyse':'analyse','finalize':'finalize'}[args.phase]]()


if __name__=='__main__': main()
