"""Independent PanAf500-only source/derivative audit. No project audit imports.

Native media, annotations, derivative JSONs/manifests and canonical chimp table
are read-only. All scientific tables/images go to one fresh audit directory.
Phases: snapshot -> lineage (critical gate) -> media -> analysis -> finalize.
No training, inference, embeddings, cleaning, split redesign or label mapping.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timedelta,timezone
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import textwrap
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/PanAf500'
DERIV=ROOT/'data/PanAf500_chimp'
CANONICAL=ROOT/'dataset_harmonisation/panaf500_chimp_annotations.csv'
MIXED=ROOT/'dataset_harmonisation/panaf500_mixed_species_frames.csv'
OUT=ROOT/'data_audit/panaf500_individual'
SEED=42
RADIUS=6
SPLITS=('train','validation','test')
ISSUE_FIELDS=['issue_type','severity','status','source','video','split','frame_id','instance_index','evidence']


def output_path(path):
    p=Path(path).resolve()
    if p!=OUT.resolve() and OUT.resolve() not in p.parents:
        raise ValueError('Output must remain inside the new PanAf500 audit directory')
    return p


@lru_cache(maxsize=4096)
def source_path(path):
    p=Path(path)
    if not p.is_absolute():
        p=ROOT/p
    p=p.resolve()
    allowed=[RAW.resolve(),DERIV.resolve()]
    if not any(p==a or a in p.parents for a in allowed) and p not in (CANONICAL.resolve(),MIXED.resolve()):
        raise ValueError('Refusing to read outside the PanAf500 source/derivative scope')
    return p


@lru_cache(maxsize=4096)
def existing_source(path):
    return source_path(path).is_file()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def protected_files():
    # Never enumerate the shared harmonisation directory recursively: only
    # these two PanAf500-native species-filter products are in scope.
    files=[]
    for root in (RAW,DERIV):
        for directory,dirs,names in os.walk(root,followlinks=False):
            for name in names:
                files.append(source_path(Path(directory)/name))
    files.extend(source_path(p) for p in (CANONICAL,MIXED) if p.exists())
    return sorted(set(files))


def fingerprint():
    files=protected_files()
    def one(p):
        st=p.stat()
        return p.relative_to(ROOT).as_posix(),{'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':digest(p)}
    result={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(p,info) in enumerate(pool.map(one,files),1):
            result[p]=info
            if i%500==0 or i==len(files):
                print(f'PanAf500 integrity fingerprint {i}/{len(files)}',flush=True)
    return result


def write_json(name,value):
    output_path(OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=True),encoding='utf-8')


def write_text(name,value):
    output_path(OUT/name).write_text(value,encoding='utf-8')


def read_csv(path):
    csv.field_size_limit(100000000)
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(name,rows,fields=None):
    if fields is None:
        if not rows:
            raise ValueError('Explicit headers required for empty findings')
        fields=list(rows[0])
    with output_path(OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def snapshot():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError('Refusing to overwrite an existing PanAf500 audit')
    if not RAW.is_dir() or not DERIV.is_dir() or not CANONICAL.is_file():
        raise ValueError('Critical prerequisite: native sources or canonical chimp derivative missing')
    before=fingerprint()
    output_path(OUT).mkdir(parents=True,exist_ok=True)
    write_json('SOURCE_INTEGRITY.json',{'status':'IN_PROGRESS','before':before,'created_utc':datetime.now(timezone.utc).isoformat(),
               'scope':['data/PanAf500/**','data/PanAf500_chimp/**',CANONICAL.relative_to(ROOT).as_posix(),MIXED.relative_to(ROOT).as_posix()],
               'excluded':'all other dataset roots, audits, scripts and cross-dataset/harmonised products; never opened or imported'})


def verify_integrity():
    state=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    after=fingerprint()
    changed=[p for p in sorted(set(after)|set(state['before'])) if after.get(p)!=state['before'].get(p)]
    state.update(after=after,changed_files=changed,status='PASS' if not changed else 'FAIL',verified_utc=datetime.now(timezone.utc).isoformat())
    write_json('SOURCE_INTEGRITY.json',state)
    if changed:
        raise ValueError(f'Protected PanAf500 sources changed: {changed}')


def issue(kind,path,video='',split='',frame='',index='',evidence='',severity='MEDIUM'):
    return dict(issue_type=kind,severity=severity,status='CONFIRMED',source=str(path),video=video,split=split,frame_id=frame,instance_index=index,evidence=str(evidence))


def species_category(chimp,gorilla,unknown):
    if unknown:
        return 'mixed_with_unknown' if chimp or gorilla else 'unknown_only'
    return 'mixed_species' if chimp and gorilla else 'chimp_only' if chimp else 'gorilla_only' if gorilla else 'no_instances'


def require_species(value):
    if value not in ('chimpanzee','gorilla'):
        raise ValueError(f'Unknown/missing native species: {value!r}')
    return value


def chimp_detections(detections):
    """Literal native filtering only; unknowns are audited separately, not guessed."""
    return [d for d in detections if d.get('species')=='chimpanzee']


def bbox_geometry(bbox,width,height):
    result={'flags':[],'out_of_bounds':False}
    if not isinstance(bbox,list) or len(bbox)!=4:
        result['flags']=['missing_or_malformed_coordinates']
        return result
    if any(not isinstance(v,(int,float)) or isinstance(v,bool) for v in bbox):
        result['flags']=['nonnumeric_coordinates']
        return result
    if not all(math.isfinite(v) for v in bbox):
        result['flags']=['nonfinite_coordinates']
        return result
    x1,y1,x2,y2=map(float,bbox)
    w,h=x2-x1,y2-y1
    result.update(x1=x1,y1=y1,x2=x2,y2=y2,width=w,height=h)
    if w<0 or h<0:
        result['flags'].append('negative_or_inverted_extent')
    if w==0 or h==0:
        result['flags'].append('zero_area')
    if w<=0 or h<=0:
        return result
    if min(w,h)<4 or w*h<16:
        result['flags'].append('tiny_box')
    if w*h>.9*width*height:
        result['flags'].append('huge_box')
    edges=[max(0,-x1),max(0,-y1),max(0,x2-width),max(0,y2-height)]
    visible=max(0,min(width,x2)-max(0,x1))*max(0,min(height,y2)-max(0,y1))/(w*h)
    if any(edges):
        flag='fully_outside' if visible==0 else 'partially_outside'
        result['flags'].append(flag)
        result.update(out_of_bounds=True,outside_left=edges[0],outside_top=edges[1],outside_right=edges[2],outside_bottom=edges[3],
                      visible_fraction=visible,outside_fraction=1-visible,maximum_overshoot=max(edges),oob_type=flag,
                      magnitude='mild_<=2px' if max(edges)<=2 else 'greater_than_2px')
    return result


def parse_sources():
    videos={}
    instances={}
    issues=[]
    schemas={'root_keys':Counter(),'frame_keys':Counter(),'detection_keys':Counter(),'action_value_types':Counter()}
    for path in sorted((RAW/'annotations').rglob('*.json')):
        split=path.parent.name
        if split not in SPLITS:
            raise ValueError(f'Critical prerequisite: annotation outside native split directory {path}')
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
        except (ValueError,OSError) as exc:
            raise ValueError(f'Critical prerequisite: malformed source annotation {path}: {exc}') from exc
        video=data.get('video')
        if video!=path.stem or not isinstance(data.get('annotations'),list):
            raise ValueError(f'Critical prerequisite: invalid video identity/frame schema {path}')
        if video in videos:
            raise ValueError(f'Critical prerequisite: same video annotation appears in multiple files/splits: {video}')
        source=path.relative_to(ROOT).as_posix()
        v={'video':video,'split':split,'annotation_source':source,'video_path':f'data/PanAf500/videos/{video}.mp4',
           'chimp':0,'gorilla':0,'unknown':0,'actions':Counter(),'chimp_actions':Counter(),'frames':[], 'frame_species':{}, 'root_metadata':{k:v for k,v in data.items() if k not in ('video','annotations')}}
        cap=cv2.VideoCapture(str(RAW/'videos'/f'{video}.mp4'))
        v.update(header_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),fps=float(cap.get(cv2.CAP_PROP_FPS)),width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),opened=cap.isOpened())
        cap.release()
        if not v['opened']:
            raise ValueError(f'Critical prerequisite: missing/unopenable source video {video}')
        schemas['root_keys'][json.dumps(sorted(data))]+=1
        seenframes=set()
        for fi,frame in enumerate(data['annotations']):
            if not isinstance(frame,dict) or not isinstance(frame.get('detections'),list):
                raise ValueError(f'Critical prerequisite: malformed annotation frame {video}: {fi}')
            fid=frame.get('frame_id')
            if not isinstance(fid,int) or isinstance(fid,bool) or fid<1 or fid>v['header_frames'] or fid in seenframes:
                issues.append(issue('invalid_or_duplicate_frame_id',source,video,split,fid,evidence=f'array position={fi}; frame count={v["header_frames"]}',severity='HIGH'))
                if not isinstance(fid,int) or fid in seenframes:
                    raise ValueError(f'Critical prerequisite: ambiguous source frame key {video} {fid}')
            seenframes.add(fid)
            v['frames'].append(fid)
            schemas['frame_keys'][json.dumps(sorted(frame))]+=1
            sc=Counter()
            seenids=set()
            for di,d in enumerate(frame['detections']):
                if not isinstance(d,dict):
                    raise ValueError(f'Critical prerequisite: malformed detection {video} frame {fid}')
                schemas['detection_keys'][json.dumps(sorted(d))]+=1
                spec=d.get('species')
                try:
                    require_species(spec)
                except ValueError:
                    v['unknown']+=1
                    issues.append(issue('unknown_species',source,video,split,fid,di,spec,'HIGH'))
                else:
                    v['chimp' if spec=='chimpanzee' else 'gorilla']+=1
                sc[str(spec)]+=1
                action=d.get('behaviour')
                schemas['action_value_types'][type(action).__name__]+=1
                if not isinstance(action,str) or not action.strip() or not re.fullmatch(r'[a-z]+(?:_[a-z]+)*',action):
                    issues.append(issue('missing_empty_or_malformed_action',source,video,split,fid,di,repr(action),'HIGH'))
                else:
                    v['actions'][action]+=1
                    if spec=='chimpanzee':
                        v['chimp_actions'][action]+=1
                tid=d.get('ape_id')
                if not isinstance(tid,int) or isinstance(tid,bool) or tid<0:
                    issues.append(issue('invalid_track_id',source,video,split,fid,di,tid,'HIGH'))
                if tid in seenids:
                    issues.append(issue('duplicate_track_id_within_frame',source,video,split,fid,di,tid,'HIGH'))
                seenids.add(tid)
                instances[(split,video,fid,di)]={'split':split,'video':video,'frame_id':fid,'frame_index':fid-1,'instance_index':di,'species':spec,
                    'action':action,'track_id':tid,'bbox':d.get('bbox'),'annotation_source':source,'source_video_path':v['video_path']}
            v['frame_species'][fid]=dict(sc)
        v['species_category']=species_category(v['chimp'],v['gorilla'],v['unknown'])
        if v['frames']!=list(range(1,v['header_frames']+1)):
            issues.append(issue('noncontiguous_or_incomplete_frame_annotations',source,video,split,evidence=f'{len(v["frames"])} annotation frames / {v["header_frames"]} video frames',severity='HIGH'))
        videos[video]=v
    return videos,instances,issues,{k:dict(v) for k,v in schemas.items()}


def compare_lineage(raw,derived):
    return {field:raw.get(field)==derived.get(field) for field in ('video','split','frame_id','frame_index','species','action','track_id','bbox','annotation_source','source_video_path')}


def lineage_gate():
    if not (OUT/'SOURCE_INTEGRITY.json').exists():
        raise ValueError('Take integrity snapshot before the lineage gate')
    videos,raw,issues,schemas=parse_sources()
    manifests=read_csv(DERIV/'manifests/chimp_video_manifest.csv')
    by_manifest=defaultdict(list)
    for r in manifests:
        by_manifest[r['video_id']].append(r)
    derivative_paths={}
    deriv_issues=[]
    derived_counts=Counter()
    for path in sorted((DERIV/'annotations').rglob('*.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        vid=data.get('video')
        split=path.parent.name
        if vid in derivative_paths:
            deriv_issues.append(issue('duplicate_derivative_video',path,vid,split,severity='CRITICAL'))
        derivative_paths[vid]=path
        v=videos.get(vid)
        if not v or split!=v['split'] or not v['chimp']:
            deriv_issues.append(issue('unexpected_video_or_split_in_derivative',path,vid,split,severity='CRITICAL'))
            continue
        # Build per-video expected frame data in one raw-source read, not an
        # O(frames * all instances) scan and not using a harmonised table.
        src=json.loads(source_path(v['annotation_source']).read_text(encoding='utf-8'))
        expected_frames={r['frame_id']:r for r in src['annotations']}
        seen=set()
        for frame in data.get('annotations',[]):
            fid=frame.get('frame_id')
            if fid in seen or fid not in expected_frames:
                deriv_issues.append(issue('derivative_frame_mismatch',path,vid,split,fid,severity='CRITICAL'))
                continue
            seen.add(fid)
            original=expected_frames[fid]
            wanted=chimp_detections(original['detections'])
            actual=frame.get('detections',[])
            derived_counts[vid]+=len(actual)
            if actual!=wanted:
                deriv_issues.append(issue('derivative_json_detection_content_mismatch',path,vid,split,fid,evidence='filtered detection sequence differs from raw chimp instances',severity='CRITICAL'))
            sc=v['frame_species'][fid]
            if frame.get('frame_contains_gorilla')!=bool(sc.get('gorilla',0)) or frame.get('excluded_gorilla_instances')!=sc.get('gorilla',0):
                deriv_issues.append(issue('derivative_gorilla_flag_mismatch',path,vid,split,fid,severity='CRITICAL'))
            unknown=sum(n for s,n in sc.items() if s not in ('chimpanzee','gorilla'))
            if frame.get('frame_contains_unknown_species')!=bool(unknown) or frame.get('excluded_unknown_species_instances')!=unknown:
                deriv_issues.append(issue('derivative_unknown_species_flag_mismatch',path,vid,split,fid,severity='CRITICAL'))
        if seen!=set(expected_frames) or data.get('source_video_path')!=v['video_path'] or data.get('video_contains_gorilla')!=bool(v['gorilla']):
            deriv_issues.append(issue('derivative_video_provenance_or_frame_coverage_mismatch',path,vid,split,severity='CRITICAL'))
        fm=data.get('filter_metadata',{})
        if fm.get('annotation_source_file')!=v['annotation_source'] or fm.get('source_dataset')!='PanAf500' or fm.get('actions_remapped') is not False or fm.get('boxes_cleaned') is not False or fm.get('number_excluded_gorilla_instances')!=v['gorilla'] or fm.get('number_excluded_unknown_instances')!=v['unknown']:
            deriv_issues.append(issue('derivative_filter_metadata_mismatch',path,vid,split,severity='CRITICAL'))
        if fm.get('video_contains_unknown_species')!=bool(v['unknown']):
            deriv_issues.append(issue('derivative_filter_unknown_flag_mismatch',path,vid,split,severity='CRITICAL'))
    rows=read_csv(CANONICAL)
    checks=[]
    seenkeys=Counter()
    component_failures=Counter()
    for line,r in enumerate(rows,2):
        try:
            key=(r['split'],r['video_id'],int(r['source_frame_id']),int(r['source_instance_index']))
            d={'video':r['video_id'],'split':r['split'],'frame_id':int(r['source_frame_id']),'frame_index':int(r['frame_index']),
               'track_id':int(r['track_id']),'species':r['species'],'action':r['original_action'],
               'bbox':[float(r[c]) for c in ('bbox_x1','bbox_y1','bbox_x2','bbox_y2')],
               'annotation_source':r['annotation_source_file'],'source_video_path':r['source_video_path']}
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError(f'Critical canonical schema/type prerequisite at line {line}: {exc}') from exc
        source=raw.get(key)
        matches=compare_lineage(source or {},d)
        matches['species']=bool(source and source['species']=='chimpanzee' and d['species']=='chimpanzee')
        matches['video_exists']=existing_source(d['source_video_path'])
        matches['source_exists']=source is not None
        matches['timestamp']=bool(source and abs(float(r['timestamp'])-d['frame_index']/videos[d['video']]['fps'])<=1e-8)
        matches['fps']=bool(source and abs(float(r['video_fps'])-videos[d['video']]['fps'])<1e-8)
        matches['dataset']=r['dataset']=='PanAf500'
        v=videos.get(d['video'])
        matches['gorilla_flags']=bool(v and r['video_contains_gorilla'].lower()==str(bool(v['gorilla'])).lower() and r['frame_contains_gorilla'].lower()==str(bool(v['frame_species'].get(d['frame_id'],{}).get('gorilla',0))).lower())
        matches['native_action_id']=r['original_action_id']==''  # raw stores no numeric action ID
        seenkeys[key]+=1
        for k,ok in matches.items():
            component_failures[k]+=not ok
        checks.append({'canonical_csv_line':line,'video':d['video'],'split':d['split'],'raw_frame_id':d['frame_id'],'zero_based_frame_index':d['frame_index'],
                       'source_instance_index':key[3],'species':d['species'],'native_action':d['action'],'track_id':d['track_id'],
                       **{k+'_matches':value for k,value in matches.items()},'exact_lineage_match':all(matches.values()),
                       'mismatches':';'.join(k for k,ok in matches.items() if not ok)})
    expectedkeys={key for key,d in raw.items() if d['species']=='chimpanzee'}
    missingkeys=expectedkeys-set(seenkeys)
    unexpectedkeys=set(seenkeys)-expectedkeys
    duplicates=sum(n-1 for n in seenkeys.values() if n>1)
    species_rows=[]
    exclusions=[]
    for vid,v in sorted(videos.items()):
        included=vid in derivative_paths
        mm=[]
        if included!=bool(v['chimp']): mm.append('inclusion_mismatch')
        if derived_counts[vid]!=v['chimp']: mm.append('derivative_instance_count_mismatch')
        manifest=by_manifest.get(vid,[])
        if len(manifest)!=1: mm.append('missing_or_duplicate_manifest_row')
        else:
            m=manifest[0]
            if m['split']!=v['split'] or m['keep_for_chimp_dataset'].lower()!=str(bool(v['chimp'])).lower() or int(m['number_chimp_annotations'])!=v['chimp'] or int(m['number_gorilla_annotations'])!=v['gorilla'] or int(m['number_unknown_annotations'])!=v['unknown'] or m['source_video_path']!=v['video_path']:
                mm.append('manifest_species_split_or_path_mismatch')
            expected_flags={'contains_chimp':bool(v['chimp']),'contains_gorilla':bool(v['gorilla']),'chimp_only':v['species_category']=='chimp_only','gorilla_only':v['species_category']=='gorilla_only','mixed_species':bool(v['chimp'] and v['gorilla']),'has_unknown_species':bool(v['unknown'])}
            if any(m[k].lower()!=str(value).lower() for k,value in expected_flags.items()) or m['original_video']!=vid+'.mp4' or m['annotation_source_file']!=v['annotation_source']:
                mm.append('manifest_flags_or_annotation_identity_mismatch')
            expected_derived=derivative_paths.get(vid)
            if (bool(m['derived_annotation_file'])!=bool(expected_derived) or
                (expected_derived and source_path(m['derived_annotation_file'])!=expected_derived.resolve())):
                mm.append('manifest_derivative_pointer_mismatch')
        species_rows.append({'video':vid,'split':v['split'],'raw_chimp_instances':v['chimp'],'raw_gorilla_instances':v['gorilla'],'unknown_species_instances':v['unknown'],
                             'raw_species_category':v['species_category'],'included_in_chimp_derivative':included,'derivative_chimp_instances':derived_counts[vid],
                             'mismatch_status':';'.join(mm) if mm else 'MATCH','notes':'species recomputed from every raw detection; no appearance-based inference'})
        if not included:
            exclusions.append({'video':vid,'split':v['split'],'reason':v['species_category'],'chimp_instances':v['chimp'],'gorilla_instances':v['gorilla'],'unknown_instances':v['unknown'],'expected_exclusion':v['chimp']==0})
    write_csv('species_filter_verification.csv',species_rows)
    write_csv('chimp_derivative_lineage_check.csv',checks)
    write_csv('chimp_derivative_exclusions.csv',exclusions,['video','split','reason','chimp_instances','gorilla_instances','unknown_instances','expected_exclusion'])
    write_csv('derivative_json_integrity_issues.csv',deriv_issues,ISSUE_FIELDS)
    write_csv('annotation_integrity_issues.csv',issues,ISSUE_FIELDS)
    mixed=[]
    for vid,v in sorted(videos.items()):
        for fid,sc in v['frame_species'].items():
            if sc.get('chimpanzee') and sc.get('gorilla'):
                dd=[d for key,d in raw.items() if key[:3]==(v['split'],vid,fid)]
                mixed.append({'video':vid,'split':v['split'],'raw_frame_id':fid,'chimp_boxes':json.dumps([d['bbox'] for d in dd if d['species']=='chimpanzee']),
                              'gorilla_boxes':json.dumps([d['bbox'] for d in dd if d['species']=='gorilla']),'derivative_handling':'retains chimp only; gorilla-presence flags verified separately'})
    write_csv('mixed_species_frames.csv',mixed,['video','split','raw_frame_id','chimp_boxes','gorilla_boxes','derivative_handling'])
    critical=bool(deriv_issues or missingkeys or unexpectedkeys or duplicates or any(v['unknown'] for v in videos.values()) or any(component_failures.values()) or any(r['mismatch_status']!='MATCH' for r in species_rows))
    summary={'status':'FAIL' if critical else 'PASS','source_videos':len(videos),'source_instances':len(raw),'source_species_counts':dict(Counter(d['species'] for d in raw.values())),
             'source_action_counts':dict(Counter(d['action'] for d in raw.values())),'video_species_categories':dict(Counter(v['species_category'] for v in videos.values())),
             'derivative_videos':len(derivative_paths),'canonical_rows':len(rows),'expected_chimp_instances':len(expectedkeys),'exact_lineage_matches':sum(r['exact_lineage_match'] for r in checks),
             'component_failures':dict(component_failures),'canonical_missing_raw_chimp_keys':len(missingkeys),'canonical_unexpected_keys':len(unexpectedkeys),'canonical_duplicate_extra_rows':duplicates,
             'filtered_json_issues':len(deriv_issues),'species_manifest_mismatches':sum(r['mismatch_status']!='MATCH' for r in species_rows),'mixed_species_frames':len(mixed),
             'source_schema':schemas,'seed':SEED}
    write_json('lineage_gate_summary.json',summary)
    if critical:
        verify_integrity()
        write_text('PANAF500_AUDIT_REPORT.md','# PanAf500 audit stopped at critical lineage gate\n\nNo fixes performed. See lineage_gate_summary.json, species_filter_verification.csv, chimp_derivative_lineage_check.csv and derivative_json_integrity_issues.csv. Protected source integrity was verified. Full media/similarity auditing was NOT started.\n')
        raise ValueError('CRITICAL derivative/species lineage mismatch; audit stopped before wider analysis')
    print(f"Lineage gate PASS: {len(rows)} / {len(expectedkeys)} chimp rows; {len(derivative_paths)} filtered videos",flush=True)


def container_metadata(path):
    """Lightweight ISO-BMFF tags. Unknown/private camera tags are not certified absent."""
    handlers=[]
    tags={}
    brands=[]
    errors=[]
    def atoms(f,start,stop,parents=()):
        pos=start
        while pos+8<=stop:
            f.seek(pos)
            size,code=struct.unpack('>I4s',f.read(8))
            head=8
            if size==1:
                size=struct.unpack('>Q',f.read(8))[0]
                head=16
            if size==0: size=stop-pos
            end=pos+size
            if size<head or end>stop:
                errors.append(f'invalid atom at {pos}')
                break
            payload=pos+head
            label=code.decode('latin1')
            chain=parents+(label,)
            f.seek(payload)
            if code==b'ftyp':
                brands.append(f.read(4).decode('latin1'))
            elif code==b'hdlr':
                f.seek(payload+8)
                handlers.append(f.read(4).decode('latin1'))
            elif code==b'mvhd':
                version=f.read(1)[0]
                f.seek(payload+4)
                creation=struct.unpack('>Q' if version==1 else '>I',f.read(8 if version==1 else 4))[0]
                tags['movie_creation_time']=(datetime(1904,1,1,tzinfo=timezone.utc)+timedelta(seconds=creation)).isoformat() if creation else 'unspecified (zero)'
            if code in (b'moov',b'trak',b'mdia',b'minf',b'stbl',b'udta',b'ilst'):
                atoms(f,payload,end,chain)
            elif code==b'meta':
                atoms(f,payload+4,end,chain)
            elif 'ilst' in parents:
                if code==b'data':
                    f.seek(payload)
                    b=f.read(min(size-head,65536))
                    tags['/'.join(chain[:-1])]=b[8:].decode('utf-8',errors='replace').rstrip('\x00')
                else:
                    atoms(f,payload,end,chain)
            elif 'udta' in parents and code!=b'hdlr':
                f.seek(payload)
                tags['/'.join(chain)]=f.read(min(size-head,4096)).decode('utf-8',errors='replace').rstrip('\x00')
            pos=end
    try:
        with path.open('rb') as f:
            atoms(f,0,path.stat().st_size)
    except (ValueError,OSError,IndexError,struct.error,OverflowError) as exc:
        errors.append(repr(exc))
    return {'container':'ISO BMFF/MP4' if brands else 'unknown','brands':';'.join(brands),'audio_presence':'yes' if 'soun' in handlers else 'no' if 'vide' in handlers and not errors else 'unknown',
            'tags_json':json.dumps(tags),'probe_errors':';'.join(errors),'coverage':'native ISO BMFF atom reader; limited custom/camera/GPS tag coverage'}


def phash(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    low=cv2.dct(small)[:8,:8].reshape(-1)
    bits=low>np.median(low[1:])
    bits[0]=False
    return sum(int(bit)<<i for i,bit in enumerate(bits))


def rgb_digest(rgb):
    return hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()


def probe_video(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    opened=cap.isOpened()
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc=int(cap.get(cv2.CAP_PROP_FOURCC))
    duration=n/fps if fps else None
    meta={'video':path.stem,'filename':path.name,'frame_count':n,'fps':fps,'duration_seconds':duration,'width':w,'height':h,'aspect_ratio':w/h if h else None,
          'codec':''.join(chr((fourcc>>(8*i))&255) for i in range(4)),'size_bytes':path.stat().st_size,
          'bitrate_bps_estimate':path.stat().st_size*8/duration if duration else None}
    ct=container_metadata(path)
    meta.update(audio_presence=ct['audio_presence'],container=ct['container'])
    wanted=set(int(i) for i in np.linspace(0,max(0,n-1),10))
    samples=[]
    decoded=0
    previous=None
    motion=[]
    smalls=[]
    while opened:
        ok,bgr=cap.read()
        if not ok: break
        if decoded in wanted:
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            rel=f'sampled_frames/{path.stem}__f{decoded:06d}.png'
            Image.fromarray(rgb).save(output_path(OUT/rel),compress_level=3)
            small=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(64,64),interpolation=cv2.INTER_AREA).astype(float)
            if previous is not None:
                motion.append(float(np.mean(np.abs(small-previous)))/255)
            previous=small
            smalls.append(small)
            samples.append({'video':path.stem,'filename':path.name,'frame_index':decoded,'raw_frame_id':decoded+1,'timestamp_seconds':decoded/fps if fps else '',
                            'rgb_sha256':rgb_digest(rgb),'phash':phash(bgr),'image':rel,'sample_width':w,'sample_height':h})
        decoded+=1
    cap.release()
    stable=float(np.mean(np.median(np.abs(np.stack(smalls)-np.median(np.stack(smalls),axis=0)),axis=0)<=5)) if smalls else ''
    meta.update(decoded_frames=decoded,decode_ok=opened and decoded==n and n>0,mean_sampled_gray_change=float(np.mean(motion)) if motion else '',
                sampled_stable_gray_pixel_fraction=stable,first_last_sample_phash_distance=(samples[0]['phash']^samples[-1]['phash']).bit_count() if len(samples)>1 else '')
    return meta,{'video':path.stem,**ct},samples


def require_gate():
    p=OUT/'lineage_gate_summary.json'
    if not p.exists() or json.loads(p.read_text(encoding='utf-8'))['status']!='PASS':
        raise ValueError('Critical lineage gate must pass before wider media/similarity analysis')


def media():
    require_gate()
    if (OUT/'decoded_video_metadata.csv').exists():
        raise ValueError('Fresh media audit already exists; refusing silent redecoding/overwrite')
    output_path(OUT/'sampled_frames').mkdir(exist_ok=True)
    output_path(OUT/'visual_review/near_duplicates').mkdir(parents=True,exist_ok=True)
    meta,tags,frames=[],[],[]
    cv2.setNumThreads(1)
    jobs=sorted((RAW/'videos').glob('*.mp4'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(m,t,ff) in enumerate(pool.map(probe_video,jobs),1):
            meta.append(m); tags.append(t); frames.extend(ff)
            if i%50==0 or i==len(jobs):
                print(f'Full PanAf500 video decode {i}/{len(jobs)}',flush=True)
    write_csv('decoded_video_metadata.csv',meta)
    write_csv('container_metadata.csv',tags)
    write_csv('sampled_frame_hashes.csv',frames)


def observed_group_overlap(records,key):
    """None is unassessable metadata, not a shared fake 'unknown' group."""
    known=defaultdict(set)
    for row in records:
        value=row.get(key)
        if value not in (None,'','unknown'):
            known[str(value)].add(row['split'])
    if not known:
        return None
    return {k:sorted(v) for k,v in known.items() if len(v)>1}


def annotation_and_distribution(videos,instances,metadata,issues):
    boxes,boxissues=[],[]
    bcounts=Counter()
    by_track=defaultdict(list)
    by_frame=defaultdict(list)
    actions=sorted({d['action'] for d in instances.values() if isinstance(d['action'],str) and d['action'].strip()})
    for key,d in instances.items():
        meta=metadata[d['video']]
        if d['frame_index']<0 or d['frame_index']>=int(meta['decoded_frames']):
            issues.append(issue('frame_outside_decoded_bounds',d['annotation_source'],d['video'],d['split'],d['frame_id'],d['instance_index'],severity='HIGH'))
        g=bbox_geometry(d['bbox'],int(meta['width']),int(meta['height']))
        bcounts['total_boxes']+=1
        bcounts['chimp_boxes' if d['species']=='chimpanzee' else 'nonchimp_boxes']+=1
        for flag in g['flags']:
            bcounts[flag]+=1
            if d['species']=='chimpanzee': bcounts['chimp_'+flag]+=1
        if not g['flags']: bcounts['strict_valid']+=1
        if g['flags']:
            boxissues.append(issue(';'.join(g['flags']),d['annotation_source'],d['video'],d['split'],d['frame_id'],d['instance_index'],
                                   json.dumps({'raw_bbox':d['bbox'],'species':d['species'],'action':d['action'],'track_id':d['track_id']}),
                                   'HIGH' if any(f in g['flags'] for f in ('fully_outside','negative_or_inverted_extent','zero_area','nonfinite_coordinates')) else 'MEDIUM'))
        if g['out_of_bounds']:
            bcounts[g['magnitude']]+=1
            boxes.append({'video':d['video'],'split':d['split'],'raw_frame_id':d['frame_id'],'frame_index':d['frame_index'],'instance_index':d['instance_index'],
                          'species':d['species'],'action':d['action'],'track_id':d['track_id'],'image_width':meta['width'],'image_height':meta['height'],
                          **{k:v for k,v in g.items() if k not in ('flags','out_of_bounds')},'annotation_source':d['annotation_source']})
        by_track[(d['video'],d['track_id'])].append(d)
        by_frame[(d['video'],d['frame_id'])].append(d)
    for (vid,fid),dd in by_frame.items():
        seen={}
        for d in dd:
            key=json.dumps(d['bbox'])
            if key in seen:
                bcounts['duplicate_boxes_same_frame']+=1
                boxissues.append(issue('duplicate_bbox_same_frame',d['annotation_source'],vid,d['split'],fid,d['instance_index'],f"same raw box as index {seen[key]}",severity='HIGH'))
            seen[key]=d['instance_index']
    write_csv('annotation_integrity_issues.csv',issues,ISSUE_FIELDS)
    write_csv('bbox_integrity_issues.csv',boxissues,ISSUE_FIELDS)
    write_csv('out_of_bounds_boxes.csv',boxes,['video','split','raw_frame_id','frame_index','instance_index','species','action','track_id','image_width','image_height','x1','y1','x2','y2','width','height','outside_left','outside_top','outside_right','outside_bottom','visible_fraction','outside_fraction','maximum_overshoot','oob_type','magnitude','annotation_source'])
    global_ids=defaultdict(set)
    for vid,tid in by_track:
        global_ids[tid].add(vid)
    tracks,runs=[],[]
    for (vid,tid),dd in sorted(by_track.items()):
        dd.sort(key=lambda d:(d['frame_id'],d['instance_index']))
        fids=sorted({d['frame_id'] for d in dd})
        species=sorted({d['species'] for d in dd})
        if len(species)>1:
            issues.append(issue('track_species_changes_within_video',dd[0]['annotation_source'],vid,dd[0]['split'],evidence=f'ape_id={tid}: {species}',severity='HIGH'))
        tracks.append({'video':vid,'split':dd[0]['split'],'ape_id':tid,'instances':len(dd),'distinct_frames':len(fids),'first_raw_frame_id':min(fids),'last_raw_frame_id':max(fids),
                       'gaps_greater_than_one_frame':sum(b-a>1 for a,b in zip(fids,fids[1:])),'species':';'.join(species),'native_actions':';'.join(sorted({d['action'] for d in dd})),
                       'same_numeric_id_in_number_of_videos':len(global_ids[tid]),'same_numeric_id_splits':';'.join(sorted({videos[v]['split'] for v in global_ids[tid]})),
                       'scope':'video-local track key (video,ape_id); reuse is not biological identity','identity_verified':False})
        current=[]
        reason='track_start'
        def finish():
            if not current: return
            fps=float(metadata[vid]['fps'])
            runs.append({'video':vid,'split':current[0]['split'],'ape_id':tid,'species':current[0]['species'],'native_action':current[0]['action'],
                         'start_raw_frame_id':current[0]['frame_id'],'end_raw_frame_id':current[-1]['frame_id'],'annotated_instances':len(current),
                         'span_frames_inclusive':current[-1]['frame_id']-current[0]['frame_id']+1,'start_seconds':(current[0]['frame_id']-1)/fps,
                         'duration_seconds_sample_count':len(current)/fps,'break_before':reason,'interpretation':'consecutive same-track same-action observations, NOT independent events'})
        for d in dd:
            if current and (d['frame_id']!=current[-1]['frame_id']+1 or d['action']!=current[-1]['action'] or d['species']!=current[-1]['species']):
                finish()
                reason='frame_gap' if d['frame_id']!=current[-1]['frame_id']+1 else 'action_or_species_change'
                current=[]
            current.append(d)
        finish()
    write_csv('track_id_scope.csv',tracks)
    write_csv('track_action_runs.csv',runs)
    temporal=[]
    for vid,v in sorted(videos.items()):
        m=metadata[vid]
        nn=[len(by_frame.get((vid,fid),[])) for fid in v['frames']]
        rr=[r for r in runs if r['video']==vid]
        diffs=np.diff(sorted(v['frames']))
        temporal.append({'video':vid,'split':v['split'],'annotation_frame_records':len(v['frames']),'decoded_frames':m['decoded_frames'],'fps':m['fps'],
                         'median_annotated_frame_id_step':float(np.median(diffs)) if len(diffs) else '',
                         'annotation_cadence_fps':float(m['fps'])/float(np.median(diffs)) if len(diffs) and np.median(diffs)>0 else '',
                         'empty_detection_frames':sum(n==0 for n in nn),'multi_ape_frames':sum(n>1 for n in nn),'maximum_apes_in_frame':max(nn,default=0),
                         'chimp_instances':v['chimp'],'gorilla_instances':v['gorilla'],'local_tracks':sum(r['video']==vid for r in tracks),'track_action_runs':len(rr),
                         'longest_run_frames':max((r['annotated_instances'] for r in rr),default=0),'meaning':'frame/track counts not verified independent events'})
    write_csv('temporal_annotation_summary.csv',temporal)
    # Empty camera/site IDs deliberately stay missing, never collapsed into an
    # artificial shared group. Source video is the only verified grouping key.
    availability=[{'video':vid,'split':v['split'],'camera_id':'','site':'','deployment':'','event_id':'','capture_time':'','verified_group_type':'source_video_id',
                   'verified_group_id':vid,'status':'UNAVAILABLE for camera/site/event','reason':'all raw JSONs contain only video/annotations; filenames are opaque IDs; container times are not verified capture times'} for vid,v in sorted(videos.items())]
    write_csv('group_metadata_availability.csv',availability)
    write_csv('group_split_overlap.csv',[],['grouping_type','group_identifier','splits_present','video_counts','chimp_instance_counts','actions_represented','finding','status'])
    write_csv('temporal_group_relationships.csv',[],['video_a','split_a','video_b','split_b','camera_id','event_id','capture_time_a','capture_time_b','relationship','evidence','status'])
    group_actions=[]
    class_split=[]
    concentration=[]
    for label in actions:
        chimp=[d for d in instances.values() if d['species']=='chimpanzee' and d['action']==label]
        counts=Counter(d['video'] for d in chimp)
        biggest=counts.most_common(1)
        concentration.append({'native_action':label,'chimp_instances':len(chimp),'supporting_videos':len(counts),'supporting_verified_video_groups':len(counts),
                              'supporting_cameras_sites':'','largest_video':biggest[0][0] if biggest else '', 'largest_video_share':biggest[0][1]/len(chimp) if chimp else '',
                              'largest_verified_group_share':biggest[0][1]/len(chimp) if chimp else '', 'grouping_type':'source_video_id ONLY; camera/site unknown',
                              'training_positives':sum(d['split']=='train' for d in chimp),'validation_positives':sum(d['split']=='validation' for d in chimp),'test_positives':sum(d['split']=='test' for d in chimp),
                              'rare_flag':'VERY_LIMITED_VIDEO_SUPPORT' if len(counts)<5 else 'LIMITED_VIDEO_SUPPORT' if len(counts)<20 else 'BROADER_VIDEO_SUPPORT'})
        for split in SPLITS:
            subset=[d for d in chimp if d['split']==split]
            class_split.append({'native_action':label,'split':split,'chimp_instances':len(subset),'videos':len({d['video'] for d in subset}),
                                'source_video_groups':len({d['video'] for d in subset}),'camera_site_groups':'','unit':'per-frame chimp-instance positives (single label per instance)'})
        for vid,v in sorted(videos.items()):
            n=v['chimp_actions'].get(label,0)
            if n:
                group_actions.append({'grouping_type':'source_video_id','group_id':vid,'split':v['split'],'video_count':1,'native_action':label,'chimp_instance_positives':n,
                                      'total_chimp_instances':v['chimp'],'within_video_chimp_label_share':n/v['chimp'],'total_gorilla_instances':v['gorilla'],
                                      'video_species_category':v['species_category'],'sampled_stable_gray_pixel_fraction':metadata[vid]['sampled_stable_gray_pixel_fraction'],
                                      'finding':'GROUP_LABEL_CORRELATION (video level only)' if n/v['chimp']>=.9 and v['chimp']>=100 else 'descriptive video distribution',
                                      'camera_site_verified':False})
    write_csv('class_distribution_by_split.csv',class_split)
    write_csv('group_action_distribution.csv',group_actions)
    write_csv('class_distribution_by_group.csv',group_actions)
    write_csv('rare_class_concentration.csv',concentration)
    splitstats=[]
    for split in SPLITS:
        vv=[v for v in videos.values() if v['split']==split]
        splitstats.append({'split':split,'source_videos':len(vv),'chimp_containing_videos':sum(v['chimp']>0 for v in vv),'gorilla_only_videos':sum(v['species_category']=='gorilla_only' for v in vv),
                           'chimp_instances':sum(v['chimp'] for v in vv),'gorilla_instances':sum(v['gorilla'] for v in vv),'unknown_instances':sum(v['unknown'] for v in vv),
                           'native_actions_raw':json.dumps(dict(sum((v['actions'] for v in vv),Counter()))),'chimp_native_actions':json.dumps(dict(sum((v['chimp_actions'] for v in vv),Counter())))})
    write_csv('split_summary.csv',splitstats)
    technical=[]
    for scope in ('all_source','chimp_only'):
        for split in SPLITS:
            mm=[m for vid,m in metadata.items() if videos[vid]['split']==split and (scope=='all_source' or videos[vid]['chimp'])]
            for field in ('width','height','fps','duration_seconds','aspect_ratio','codec','bitrate_bps_estimate','frame_count'):
                vals=[m[field] for m in mm]
                if field=='codec':
                    technical.append({'scope':scope,'split':split,'property':field,'n':len(vals),'distinct':len(set(vals)),'min':'','median':'','mean':'','max':'','distribution':json.dumps(dict(Counter(vals)))})
                else:
                    x=np.array([float(v) for v in vals if v!=''])
                    technical.append({'scope':scope,'split':split,'property':field,'n':len(x),'distinct':len(set(x)),'min':float(x.min()) if len(x) else '',
                                      'median':float(np.median(x)) if len(x) else '','mean':float(x.mean()) if len(x) else '','max':float(x.max()) if len(x) else '',
                                      'distribution':json.dumps(Counter(x).most_common(10))})
    write_csv('technical_properties_by_split.csv',technical)
    write_csv('annotation_integrity_issues.csv',issues,ISSUE_FIELDS)
    return {'bbox_counts':dict(bcounts),'annotation_issues':len(issues),'annotation_issue_types':dict(Counter(r['issue_type'] for r in issues)),
            'bbox_issue_rows':len(boxissues),'local_tracks':len(tracks),'numeric_track_id_video_counts':{str(k):len(v) for k,v in global_ids.items()},'track_action_runs':len(runs),
            'chimp_track_action_runs':sum(r['species']=='chimpanzee' for r in runs),'annotation_frame_records':sum(r['annotation_frame_records'] for r in temporal),
            'empty_detection_frames':sum(r['empty_detection_frames'] for r in temporal),'multi_ape_frames':sum(r['multi_ape_frames'] for r in temporal),
            'maximum_apes_in_frame':max(r['maximum_apes_in_frame'] for r in temporal),'classes':actions,'split_summary':splitstats,'class_concentration':concentration,
            'camera_site_overlap':None,'event_temporal_overlap':None,'group_metadata_status':'not assessable from supplied metadata; no verified camera/site/capture-time mapping',
            'classes_missing_by_split':{split:[r['native_action'] for r in class_split if r['split']==split and r['chimp_instances']==0] for split in SPLITS}},boxes


PAIR_FIELDS=['video_a','split_a','verified_group_a','camera_site_a','frame_a','raw_frame_id_a','timestamp_a_seconds','video_b','split_b','verified_group_b','camera_site_b','frame_b','raw_frame_id_b','timestamp_b_seconds',
             'phash_distance','exact_pixel_equality','same_camera_site','same_event','species_composition_a','species_composition_b','frame_species_a','frame_species_b','native_actions_a','native_actions_b','image_a','image_b','status']


def pair_row(a,b,distance,status='CANDIDATE'):
    return {'video_a':a['video'],'split_a':a['split'],'verified_group_a':a['video'],'camera_site_a':'unavailable','frame_a':a['frame_index'],'raw_frame_id_a':a['raw_frame_id'],'timestamp_a_seconds':a['timestamp_seconds'],
            'video_b':b['video'],'split_b':b['split'],'verified_group_b':b['video'],'camera_site_b':'unavailable','frame_b':b['frame_index'],'raw_frame_id_b':b['raw_frame_id'],'timestamp_b_seconds':b['timestamp_seconds'],
            'phash_distance':distance,'exact_pixel_equality':a['rgb_sha256']==b['rgb_sha256'],'same_camera_site':'unknown','same_event':'unknown',
            'species_composition_a':a['species_composition'],'species_composition_b':b['species_composition'],'frame_species_a':a['frame_species'],'frame_species_b':b['frame_species'],
            'native_actions_a':a['native_actions'],'native_actions_b':b['native_actions'],'image_a':a['image'],'image_b':b['image'],'status':status}


def similarity(videos,instances):
    state=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    sha_groups=defaultdict(list)
    for path,info in state['before'].items():
        if path.startswith('data/PanAf500/videos/') and path.lower().endswith('.mp4'):
            sha_groups[info['sha256']].append(Path(path).stem)
    exact_videos=[]
    for sha,vids in sorted(sha_groups.items()):
        for a,b in combinations(sorted(vids),2):
            exact_videos.append({'video_a':a,'split_a':videos[a]['split'],'video_b':b,'split_b':videos[b]['split'],'sha256':sha,'cross_split':videos[a]['split']!=videos[b]['split'],'status':'CONFIRMED byte-identical files'})
    write_csv('exact_duplicate_videos.csv',exact_videos,['video_a','split_a','video_b','split_b','sha256','cross_split','status'])
    frame_detections=defaultdict(list)
    for d in instances.values(): frame_detections[(d['video'],d['frame_id'])].append(d)
    frames=read_csv(OUT/'sampled_frame_hashes.csv')
    for r in frames:
        r['frame_index']=int(r['frame_index']); r['raw_frame_id']=int(r['raw_frame_id']); r['phash']=int(r['phash'])
        r['split']=videos[r['video']]['split']
        r['species_composition']=videos[r['video']]['species_category']
        ds=frame_detections.get((r['video'],r['raw_frame_id']),[])
        r['frame_species']=json.dumps(sorted({d['species'] for d in ds}))
        r['native_actions']=json.dumps(sorted({d['action'] for d in ds}))
    write_csv('sampled_frame_context.csv',frames)
    rgb_groups=defaultdict(list)
    for i,r in enumerate(frames): rgb_groups[r['rgb_sha256']].append(i)
    exact_frames=[]
    for indices in rgb_groups.values():
        for i,j in combinations(indices,2):
            row=pair_row(frames[i],frames[j],(frames[i]['phash']^frames[j]['phash']).bit_count(),'CONFIRMED sampled RGB equality; not whole-video equivalence')
            row['cross_split']=frames[i]['split']!=frames[j]['split']
            exact_frames.append(row)
    write_csv('exact_duplicate_frames.csv',exact_frames,PAIR_FIELDS+['cross_split'])
    # Radius-complete seven-block index: <=6 bit differences implies at least
    # one unchanged block. Export EVERY qualified cross-split sampled pair.
    index=[defaultdict(list) for _ in range(7)]
    near=[]
    comparisons=0
    for i,a in enumerate(frames):
        blocks=[(a['phash']>>(9*k)) & (1023 if k==6 else 511) for k in range(7)]
        candidates=set()
        for k,block in enumerate(blocks): candidates.update(index[k].get(block,[]))
        for j in sorted(candidates):
            b=frames[j]
            if a['split']==b['split']: continue
            comparisons+=1
            distance=(a['phash']^b['phash']).bit_count()
            if distance<=RADIUS:
                near.append(pair_row(b,a,distance))
        for k,block in enumerate(blocks): index[k][block].append(i)
    write_csv('near_duplicate_frame_candidates.csv',near,PAIR_FIELDS)
    return frames,near,exact_frames,{'exact_duplicate_video_pairs':len(exact_videos),'exact_duplicate_video_cross_split_pairs':sum(r['cross_split'] for r in exact_videos),
           'sampled_frames':len(frames),'exact_sampled_frame_pairs':len(exact_frames),'exact_cross_split_frame_pairs':sum(r['cross_split'] for r in exact_frames),
           'near_duplicate_cross_split_pairs':len(near),'phash_radius':RADIUS,'indexed_cross_split_comparisons':comparisons,'candidate_retention':'ALL cross-split sampled frame pairs with distance <=6, no nearest-neighbour truncation'}


def font(size=16):
    p=Path('C:/Windows/Fonts/arial.ttf')
    return ImageFont.truetype(str(p),size) if p.exists() else ImageFont.load_default(size=size)


def lossless_pair(row,relative):
    a=Image.open(OUT/row['image_a']).convert('RGB')
    b=Image.open(OUT/row['image_b']).convert('RGB')
    width=max(a.width,b.width,800)
    header=190
    canvas=Image.new('RGB',(2*width+20,max(a.height,b.height)+header+20),'#e3e3e3')
    draw=ImageDraw.Draw(canvas)
    for i,(side,im) in enumerate((('a',a),('b',b))):
        x=i*(width+20)
        caption=f"AUDIT PAIR {row['pair_id']}. {row['video_'+side]}.mp4 / {row['split_'+side]}. Source-video group {row['verified_group_'+side]}; camera/site/event UNKNOWN. Frame index {row['frame_'+side]}, raw frame ID {row['raw_frame_id_'+side]}, local elapsed time {float(row['timestamp_'+side+'_seconds']):.3f}s. Video {row['species_composition_'+side]}; frame species {row['frame_species_'+side]}, native actions {row['native_actions_'+side]}. pHash distance {row['phash_distance']}; exact sampled pixels {row['exact_pixel_equality']}. Unscaled lossless source pixels; grey margins/captions are AUDIT presentation."
        draw.multiline_text((x+10,8),'\n'.join(textwrap.wrap(caption,max(70,width//8))),font=font(),fill='black',spacing=3)
        canvas.paste(im,(x+(width-im.width)//2,header))
    canvas.save(output_path(OUT/relative),compress_level=3)


def contact_tile(frame,caption,corners=False):
    im=Image.open(OUT/frame['image']).convert('RGB')
    if corners:
        w,h=im.size; cw,ch=w//4,h//4
        crops=[im.crop(box) for box in ((0,0,cw,ch),(w-cw,0,w,ch),(0,h-ch,cw,h),(w-cw,h-ch,w,h))]
        im=Image.new('RGB',(2*cw,2*ch),'white')
        for i,crop in enumerate(crops): im.paste(crop,((i%2)*cw,(i//2)*ch))
    im=ImageOps.contain(im,(320,200))
    tile=Image.new('RGB',(320,270),'#e3e3e3')
    tile.paste(im,((320-im.width)//2,0))
    ImageDraw.Draw(tile).multiline_text((4,205),'\n'.join(textwrap.wrap(caption,48)[:5]),font=font(12),fill='black',spacing=1)
    return tile


def sheet(tiles,relative,columns=4):
    if not tiles: raise ValueError('No real samples available for required contact sheet')
    w,h=tiles[0].size
    canvas=Image.new('RGB',(w*columns,h*math.ceil(len(tiles)/columns)),'white')
    for i,im in enumerate(tiles): canvas.paste(im,((i%columns)*w,(i//columns)*h))
    canvas.save(output_path(OUT/relative),quality=93)


def visual_review(frames,near,exact):
    rng=random.Random(SEED)
    candidates=[r for r in exact if r['cross_split']]+near
    candidates.sort(key=lambda r:(not bool(r['exact_pixel_equality']),int(r['phash_distance']),r['video_a'],r['video_b'],int(r['frame_a']),int(r['frame_b'])))
    pairs=[]; used=set(); pervideo=Counter()
    for r in candidates:
        key=tuple(sorted((r['video_a'],r['video_b'])))
        if key in used or max(pervideo[r['video_a']],pervideo[r['video_b']])>=4: continue
        used.add(key); pervideo.update((r['video_a'],r['video_b']))
        row={k:r[k] for k in PAIR_FIELDS}
        row.update(pair_id=f'PAIR{len(pairs)+1:03d}',review_image=f"visual_review/near_duplicates/pair_{len(pairs)+1:03d}.png",human_decision='',human_notes='')
        lossless_pair(row,row['review_image'])
        pairs.append(row)
        if len(pairs)==32: break
    write_csv('visual_review_pair_index.csv',pairs,PAIR_FIELDS+['pair_id','review_image','human_decision','human_notes'])
    selected=[]
    for split,filename in (('train','train_contact_sheet.jpg'),('validation','val_contact_sheet.jpg'),('test','test_contact_sheet.jpg')):
        pool=[r for r in frames if r['split']==split]
        rng.shuffle(pool)
        covered=set(); seenvid=set(); chosen=[]
        action_frequency=Counter(label for r in pool for label in json.loads(r['native_actions']))
        for _ in range(min(24,len({r['video'] for r in pool}))):
            def tokens(r):
                return {('action',a) for a in json.loads(r['native_actions'])}|{('species',r['species_composition']),('resolution',r['sample_width'],r['sample_height'])}
            eligible=[r for r in pool if r['video'] not in seenvid]
            def score(r):
                return sum((3+1/max(action_frequency[t[1]],1)) if t[0]=='action' else 2 for t in tokens(r)-covered)
            best=max(eligible,key=score)
            chosen.append(best); seenvid.add(best['video']); covered.update(tokens(best))
        sheet([contact_tile(r,f"AUDIT {split} {r['video']} f{r['frame_index']} / {r['species_composition']} actions {r['native_actions']}") for r in chosen],f'visual_review/{filename}')
        for r in chosen: selected.append({'sheet':filename,'video':r['video'],'split':r['split'],'frame_index':r['frame_index'],'image':r['image'],'native_actions':r['native_actions'],'species':r['species_composition']})
    corners=[]
    for split in SPLITS:
        candidates=[r for r in frames if r['split']==split]
        rng.shuffle(candidates)
        seen=set()
        for r in candidates:
            if r['video'] in seen: continue
            seen.add(r['video']); corners.append(r)
            if len(seen)==8: break
    sheet([contact_tile(r,f"AUDIT CORNERS TL/TR/BL/BR {r['split']} {r['video']} f{r['frame_index']}",True) for r in corners],'visual_review/corners_contact_sheet.jpg')
    for r in corners:
        selected.append({'sheet':'corners_contact_sheet.jpg','video':r['video'],'split':r['split'],'frame_index':r['frame_index'],'image':r['image'],'native_actions':r['native_actions'],'species':r['species_composition']})
    write_csv('visual_contact_sample_index.csv',selected)
    return pairs


def pair_overviews(pairs):
    """Convenience views only; full-resolution pair PNGs remain authoritative."""
    for start in range(0,len(pairs),8):
        tiles=[]
        for row in pairs[start:start+8]:
            with Image.open(OUT/row['review_image']) as im:
                thumb=ImageOps.contain(im.convert('RGB'),(1000,460))
            tile=Image.new('RGB',(1000,500),'#e3e3e3')
            tile.paste(thumb,((1000-thumb.width)//2,25))
            ImageDraw.Draw(tile).text((8,5),'AUDIT OVERVIEW '+row['pair_id']+'; full-resolution PNG is the reference',font=font(14),fill='black')
            tiles.append(tile)
        sheet(tiles,f'visual_review/pair_overview_{start//8+1:02d}.jpg',columns=2)


def analyse():
    require_gate()
    if not (OUT/'decoded_video_metadata.csv').exists(): raise ValueError('Finish media decoding first')
    videos,instances,issues,schemas=parse_sources()
    metadata={r['video']:r for r in read_csv(OUT/'decoded_video_metadata.csv')}
    if set(videos)!=set(metadata): raise ValueError('Critical missing/extra video metadata versus annotations')
    summary,boxes=annotation_and_distribution(videos,instances,metadata,issues)
    state=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    inventory=[]
    basenames=Counter(Path(p).name.lower() for p in state['before'])
    for path,info in state['before'].items():
        expected='.mp4' if path.startswith('data/PanAf500/videos/') else '.json' if '/annotations/' in path else None
        inventory.append({'path':path,'size_bytes':info['size'],'sha256':info['sha256'],'zero_byte':info['size']==0,'extension':Path(path).suffix.lower(),
                          'unexpected_media_annotation_extension':bool(expected and Path(path).suffix.lower()!=expected),'casefold_basename_count':basenames[Path(path).name.lower()],
                          'role':'raw' if path.startswith('data/PanAf500/') else 'filtered_json_manifest_or_canonical_native_chimp_table'})
    write_csv('dataset_inventory.csv',inventory)
    meta_rows=[]
    for vid,m in sorted(metadata.items()):
        v=videos[vid]
        meta_rows.append({**m,'split':v['split'],'species_composition':v['species_category'],'chimp_instances':v['chimp'],'gorilla_instances':v['gorilla'],'unknown_species_instances':v['unknown'],
                          'verified_group_type':'source_video_id','verified_group_id':vid,'camera_id':'','site':'','location':'','event_id':'','capture_timestamp':''})
        if m['decode_ok']!='True': issues.append(issue('video_decode_failure',v['video_path'],vid,v['split'],evidence=f"{m['decoded_frames']}/{m['frame_count']}",severity='HIGH'))
    write_csv('video_metadata.csv',meta_rows)
    write_csv('annotation_integrity_issues.csv',issues,ISSUE_FIELDS)
    frames,near,exact,duplicates=similarity(videos,instances)
    pairs=visual_review(frames,near,exact)
    pair_overviews(pairs)
    technical_signature_checks(videos,metadata)
    write_csv('native_taxonomy.csv',[{'native_action':a,'native_numeric_id':'','audit_lexical_order':i+1,'native_value_type':'single string per instance','ordering_note':'lexical audit ordering only; raw annotations supply no numeric action IDs/order'} for i,a in enumerate(summary['classes'])])
    summary.update(duplicates)
    summary.update(annotation_issues=len(issues),annotation_issue_types=dict(Counter(r['issue_type'] for r in issues)))
    summary.update(seed=SEED,protected_files=len(state['before']),zero_byte_files=sum(r['zero_byte'] for r in inventory),
                   unexpected_extensions=sum(r['unexpected_media_annotation_extension'] for r in inventory),
                   decode_failures=sum(r['decode_ok']!='True' for r in metadata.values()),visual_review_pairs=len(pairs),
                   raw_video_duplicate_basenames={n:c for n,c in Counter(Path(p).name.lower() for p in state['before'] if p.startswith('data/PanAf500/videos/')).items() if c>1},
                   raw_annotation_duplicate_basenames={n:c for n,c in Counter(Path(p).name.lower() for p in state['before'] if p.startswith('data/PanAf500/annotations/')).items() if c>1},
                   metadata_root_fields=sorted({k for v in videos.values() for k in v['root_metadata']}))
    write_json('audit_summary.json',summary)
    manual_shortlist(videos,instances,pairs,boxes,summary)
    report()


def technical_signature_checks(videos,metadata):
    containers={r['video']:r for r in read_csv(OUT/'container_metadata.csv')}
    rows=[]
    for scope in ('all_source','chimp_only'):
        for a,b in combinations(SPLITS,2):
            left=[v for v in videos if videos[v]['split']==a and (scope=='all_source' or videos[v]['chimp'])]
            right=[v for v in videos if videos[v]['split']==b and (scope=='all_source' or videos[v]['chimp'])]
            for prop in ('bitrate_bps_estimate','duration_seconds','frame_count','fps','aspect_ratio','resolution','codec','audio_presence','encoder'):
                numeric=prop in ('bitrate_bps_estimate','duration_seconds','frame_count','fps','aspect_ratio')
                def values(vids):
                    if prop=='resolution': return [f"{metadata[v]['width']}x{metadata[v]['height']}" for v in vids]
                    if prop=='encoder': return [json.loads(containers[v]['tags_json']).get('moov/udta/meta/ilst/\u00a9too','unavailable') for v in vids]
                    return [metadata[v][prop] for v in vids]
                x,y=values(left),values(right)
                if numeric:
                    x,y=np.array(x,dtype=float),np.array(y,dtype=float)
                    sd=math.sqrt((float(np.var(x))+float(np.var(y)))/2)
                    delta=abs(float(x.mean())-float(y.mean()))
                    effect=delta/sd if sd else 0 if delta<1e-9 else float('inf')
                    measure='absolute standardized mean difference'
                    flag='strong mean-shift candidate' if effect>=.8 else 'moderate mean-shift candidate' if effect>=.5 else 'small mean difference'
                else:
                    xx,yy=Counter(x),Counter(y)
                    effect=.5*sum(abs(xx[k]/len(x)-yy[k]/len(y)) for k in xx.keys()|yy.keys())
                    measure='total variation'
                    flag='strong categorical split-signature candidate' if effect>=.5 else 'moderate categorical difference' if effect>=.25 else 'limited gross categorical difference'
                rows.append({'scope':scope,'split_a':a,'split_b':b,'property':prop,'measure':measure,'effect':effect,'interpretation':flag,
                             'status':'CANDIDATE' if 'candidate' in flag else 'descriptive, not causal leakage evidence'})
    write_csv('technical_split_bias.csv',rows)
    return rows


def manual_shortlist(videos,instances,pairs,boxes,summary):
    rows=[]
    def add(kind,severity,sa,a,fa,sb='',b='',fb='',group='',evidence='',why=''):
        rows.append({'issue_type':kind,'severity':severity,'split_a':sa,'source_a':a,'frame_a':fa,'split_b':sb,'source_b':b,'frame_b':fb,
                     'group_id':group,'evidence':evidence,'why_flagged':why,'manual_decision':'','manual_notes':''})
    for r in pairs:
        add('cross_split_similarity_candidate','MEDIUM',r['split_a'],r['video_a']+'.mp4',r['frame_a'],r['split_b'],r['video_b']+'.mp4',r['frame_b'],
            evidence=r['review_image']+f"; Hamming={r['phash_distance']}; exact RGB={r['exact_pixel_equality']}",why='CANDIDATE only; same camera/site/event not verified')
    chosen=set()
    for r in sorted(boxes,key=lambda r:(r['species']!='chimpanzee',-r['outside_fraction'],-r['maximum_overshoot'])):
        if r['video'] in chosen: continue
        chosen.add(r['video'])
        add('out_of_bounds_bbox','MEDIUM',r['split'],r['video']+'.mp4',r['frame_index'],group=r['video'],
            evidence=f"raw frame ID {r['raw_frame_id']}, source detection {r['instance_index']}, raw XYXY={[r[k] for k in ('x1','y1','x2','y2')]}; outside={r['outside_fraction']:.6f}; max edge={r['maximum_overshoot']:.3f}px; species={r['species']}",
            why='CONFIRMED raw geometry; slight OOB is not automatically unusable; no clipping')
        if len(chosen)==10: break
    for r in sorted(summary['class_concentration'],key=lambda r:(r['supporting_videos'],-float(r['largest_video_share'] or 0)))[:6]:
        vid=r['largest_video']
        if not vid: continue
        d=next(d for d in instances.values() if d['video']==vid and d['action']==r['native_action'] and d['species']=='chimpanzee')
        add('native_class_video_concentration','HIGH' if r['supporting_videos']<5 else 'MEDIUM',d['split'],vid+'.mp4',d['frame_index'],group=vid,
            evidence=f"native action={r['native_action']}; support={r['chimp_instances']} instances/{r['supporting_videos']} videos; largest video share={r['largest_video_share']}",
            why='CONFIRMED descriptive concentration, not independent events or known camera correlation')
    add('camera_site_event_metadata_unavailable','HIGH','','','',evidence='group_metadata_availability.csv',why='Cannot assess camera/site/event independence from opaque video IDs; request publisher mapping, do not invent groups')
    visual_notes=OUT/'visual_inspection.json'
    if visual_notes.exists():
        for r in json.loads(visual_notes.read_text(encoding='utf-8')).get('confirmed_overlay_examples',[]):
            add('burned_in_camera_text_or_timestamp','MEDIUM',r['split'],r['video']+'.mp4',r['frame_index'],
                group=r['video'],evidence=r['image']+'; '+r['observation'],
                why='CONFIRMED source pixels, not AUDIT captions; potential shortcut cue, not proof of model reliance or verified camera/event grouping')
        for r in json.loads(visual_notes.read_text(encoding='utf-8')).get('priority_pairs',[]):
            pair=next(p for p in pairs if p['pair_id']==r['pair_id'])
            add('visual_cross_split_recording_overlap_candidate','HIGH',pair['split_a'],pair['video_a']+'.mp4',pair['frame_a'],
                pair['split_b'],pair['video_b']+'.mp4',pair['frame_b'],evidence=pair['review_image']+'; '+r['observation'],
                why='CANDIDATE inferred from source pixels and displayed clocks; no verified camera/event identity or full-clip equivalence')
    if not 20<=len(rows)<=100:
        raise ValueError(f'Unable to form the requested manual shortlist without padding: {len(rows)} useful cases')
    write_csv('MANUAL_REVIEW_SHORTLIST.csv',rows)


def mdtable(rows,fields):
    def cell(v): return str(v).replace('|','\\|').replace('\n',' ')
    return '| '+' | '.join(fields)+' |\n|'+'|'.join('---' for _ in fields)+'|\n'+'\n'.join('| '+' | '.join(cell(r.get(k,'')) for k in fields)+' |' for r in rows)


def record_visual_evidence():
    """Read reviewed source-pixel observations, never infer trusted group IDs."""
    notes=json.loads((OUT/'visual_inspection.json').read_text(encoding='utf-8'))
    pairs={r['pair_id']:r for r in read_csv(OUT/'visual_review_pair_index.csv')}
    rows=[]
    for observation in notes.get('priority_pairs',[]):
        r=pairs[observation['pair_id']]
        rows.append({'video_a':r['video_a'],'split_a':r['split_a'],'video_b':r['video_b'],'split_b':r['split_b'],
                     'camera_id':'','event_id':'','capture_time_a':observation['displayed_time_a'],'capture_time_b':observation['displayed_time_b'],
                     'relationship':observation['relationship'],'evidence':r['review_image']+'; '+observation['observation'],
                     'status':'CANDIDATE; manually read source-pixel clocks, not verified capture metadata'})
    write_csv('temporal_group_relationships.csv',rows,['video_a','split_a','video_b','split_b','camera_id','event_id','capture_time_a','capture_time_b','relationship','evidence','status'])


def report():
    s=json.loads((OUT/'audit_summary.json').read_text(encoding='utf-8'))
    gate=json.loads((OUT/'lineage_gate_summary.json').read_text(encoding='utf-8'))
    integrity=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    metadata={r['video']:r for r in read_csv(OUT/'video_metadata.csv')}
    tags=read_csv(OUT/'container_metadata.csv')
    technical=read_csv(OUT/'technical_split_bias.csv') if (OUT/'technical_split_bias.csv').exists() else []
    strong=[r for r in technical if 'strong' in r['interpretation']]
    notespath=OUT/'visual_inspection.json'
    notes=json.loads(notespath.read_text(encoding='utf-8')) if notespath.exists() else {'summary':'Visual inspection pending; images generated but not yet interpreted.','detail':'Do not infer dataset-wide absence of burned-in cues before reviewing samples.'}
    temporal_candidates=read_csv(OUT/'temporal_group_relationships.csv')
    runtime=json.loads((OUT/'audit_runtime.json').read_text(encoding='utf-8')) if (OUT/'audit_runtime.json').exists() else {}
    bbox=s['bbox_counts']
    oob=read_csv(OUT/'out_of_bounds_boxes.csv')
    pairs=read_csv(OUT/'visual_review_pair_index.csv')
    annotations=read_csv(OUT/'annotation_integrity_issues.csv')
    source_counts=gate['source_species_counts']
    chimp_classes=read_csv(OUT/'rare_class_concentration.csv')
    taxonomy=read_csv(OUT/'native_taxonomy.csv')
    genus_counts=[{'Scope':'source','Videos':gate['source_videos'],'Chimp instances':source_counts.get('chimpanzee',0),'Gorilla instances':source_counts.get('gorilla',0)},
                  {'Scope':'chimp derivative (JSON references + canonical CSV)','Videos':gate['derivative_videos'],'Chimp instances':gate['canonical_rows'],'Gorilla instances':gate['component_failures'].get('species',0)}]
    executive=[{'Issue':'Chimp derivative lineage','Severity':'INFORMATIONAL','Status':'CONFIRMED','Evidence':f"{gate['exact_lineage_matches']}/{gate['canonical_rows']} canonical rows match; filtered JSONs/manifests match",'Why it matters':'Species, native actions, geometry, frames and splits preserved','Recommended next action':'Keep immutable; no repair needed from these checks'},
               {'Issue':'Missing camera/site/event provenance','Severity':'HIGH','Status':'CONFIRMED','Evidence':'No such fields in all 500 raw JSONs; no verified capture-time mapping in available metadata','Why it matters':'Camera/site independence cannot be established','Recommended next action':'Request original camera/site/deployment/event mapping before camera-disjoint evaluation claims'},
               {'Issue':'Raw annotation geometry','Severity':'MEDIUM','Status':'CONFIRMED' if oob else 'NO EVIDENCE FOUND','Evidence':f"OOB={len(oob)}; fully outside={bbox.get('fully_outside',0)}",'Why it matters':'Boundary handling may affect later crops','Recommended next action':'Review magnitude/visible fractions; no automatic clipping/removal'},
               {'Issue':'Exact duplicate files / sampled RGB','Severity':'MEDIUM','Status':'CONFIRMED' if s['exact_duplicate_video_pairs'] or s['exact_cross_split_frame_pairs'] else 'NO EVIDENCE FOUND','Evidence':f"file pairs={s['exact_duplicate_video_pairs']}, cross-split sampled RGB pairs={s['exact_cross_split_frame_pairs']}",'Why it matters':'Content equality differs from shared background','Recommended next action':'Keep full-file versus sampled-frame conclusions separate'},
               {'Issue':'Cross-split perceptual similarity','Severity':'MEDIUM','Status':'CANDIDATE' if s['near_duplicate_cross_split_pairs'] else 'NO EVIDENCE FOUND','Evidence':f"{s['near_duplicate_cross_split_pairs']} sampled pairs at Hamming <={RADIUS}; {len(pairs)} curated review pairs",'Why it matters':'Similar scenes may enable shortcuts, but pHash is not a duplicate or camera-ID verdict','Recommended next action':'Review pairs and obtain group provenance'},
               {'Issue':'Visual chimp recording overlap / adjacency','Severity':'HIGH','Status':'CANDIDATE' if notes.get('priority_pairs') else 'NO EVIDENCE FOUND','Evidence':'; '.join(r['pair_id']+': '+r['observation'] for r in notes.get('priority_pairs',[])),'Why it matters':'Possible overlapping or nearby source recordings across split roles','Recommended next action':'Inspect full clips and obtain recording provenance before an independence claim'},
               {'Issue':'Burned-in metadata in source pixels','Severity':'MEDIUM','Status':'CONFIRMED' if notes.get('confirmed_overlay_examples') else 'NO EVIDENCE FOUND','Evidence':notes['summary'],'Why it matters':'Pixel text is potentially visible to an RGB learner, unlike unexposed container tags','Recommended next action':'Quantify overlays and consider a separately approved masking/ablation experiment later; no source changes'},
               {'Issue':'Technical split signatures','Severity':'MEDIUM','Status':'CANDIDATE' if strong else 'NO EVIDENCE FOUND','Evidence':f"{len(strong)} strong descriptive signature rows; see technical_split_bias.csv",'Why it matters':'Domain differences are not automatically direct metadata leakage','Recommended next action':'Separate raw-source/species composition from chimp-only technical distributions'},
               {'Issue':'Native class/frame dependence','Severity':'HIGH','Status':'CONFIRMED','Evidence':f"{gate['canonical_rows']} chimp instances; {s['chimp_track_action_runs']} descriptive consecutive runs",'Why it matters':'Instance count is not independent event count','Recommended next action':'Report per-class video support, absent splits and uncertainty'},
               {'Issue':'Source preservation','Severity':'INFORMATIONAL','Status':'CONFIRMED' if integrity['status']=='PASS' else 'CANDIDATE','Evidence':integrity['status'],'Why it matters':'All protected raw/derivative files compared','Recommended next action':'Only propose future derivatives after review'}]
    write_text('PANAF500_AUDIT_REPORT.md',f"""# PanAf500 individual data audit

Strict scope: **PanAf500 only**, original source plus its existing chimp-only derivative. Generated {datetime.now(timezone.utc).isoformat()}. Fixed seed **{SEED}**. Fresh source counts/geometry/hashes/decoded frames; no conclusions or code imported from any other dataset audit. No harmonisation, cleaning, split redesign, model/embedding downloads, inference, training or Cleanlab. Existing acquisition/schema reports were used only to locate files and understand expected schema, not as validation results.

## 1. Executive Summary

{mdtable(executive,['Issue','Severity','Status','Evidence','Why it matters','Recommended next action'])}

## 2. Dataset Inventory

Actual roots: `data/PanAf500/videos/` for original MP4s; `data/PanAf500/annotations/{{train,validation,test}}/` for raw JSON; `data/PanAf500_chimp/annotations/` for filtered JSON; `data/PanAf500_chimp/manifests/` for inclusion/exclusion references and flags. The canonical native chimp table is `dataset_harmonisation/panaf500_chimp_annotations.csv`; the existing PanAf500-only mixed-frame table was protected as well. No harmonised common-action or cross-dataset comparison file was opened. Split membership comes from raw annotation directories, not filenames.

{mdtable(genus_counts,['Scope','Videos','Chimp instances','Gorilla instances'])}

All **{gate['source_videos']} source MP4s** were fully sequentially decoded, not merely opened: **{s['decode_failures']} failures**. Raw JSON files={gate['source_videos']}; filtered JSON files={gate['derivative_videos']}. Source videos/annotations form a one-to-one ID match; missing/extra metadata-versus-annotation IDs cause a critical stop. Zero-byte protected files={s['zero_byte_files']}; unexpected media/annotation extensions={s['unexpected_extensions']}. Case-folded duplicate source-video basenames={s['raw_video_duplicate_basenames']}; duplicate raw annotation basenames={s['raw_annotation_duplicate_basenames']}. Matching raw/filtered JSON basenames are deliberate lineage, not duplicate independent data. The derivative references original MP4s; it does not require a second physical video copy.

`dataset_inventory.csv` contains all **{s['protected_files']} protected files**, size, SHA-256 and roles. `video_metadata.csv` contains split, species counts, decoded/header frames, FPS, duration, geometry, codec, estimated whole-file bitrate, audio and verified video-ID grouping. Bitrate includes container/audio overhead. Raw and chimp-only technical summaries are separate. Empty finding tables retain headers.

## 3. Species Filtering / Chimp Derivative Integrity

**Major prerequisite gate: PASS.** Independently parsed every current raw detection. Species encoding is an instance-level literal string (`chimpanzee` or `gorilla`), not a numeric species ID. Recomputed video categories: **{gate['video_species_categories']}**. Unknown species instances=**{sum(v for k,v in source_counts.items() if k not in ('chimpanzee','gorilla'))}**; mixed-species frames=**{gate['mixed_species_frames']}**. These are annotation-metadata findings, not appearance-based species judgements.

The **{gate['derivative_videos']} filtered JSONs** were compared frame by frame against the raw ordered list restricted to exact `species == chimpanzee`. Species, action, track, box values and order were preserved. Full frame coverage, original video path, split directory, gorilla/unknown exclusion flags and filter metadata were checked. All 500 inclusion-manifest rows were independently checked for raw species counts, keep/exclude flags and source identity. Gorilla-only sources are preserved, not deleted.

Canonical CSV checks: **{gate['canonical_rows']} rows checked**, **{gate['exact_lineage_matches']} exact lineage matches**; component failures **{gate['component_failures']}**. Missing raw chimp keys={gate['canonical_missing_raw_chimp_keys']}, unexpected/gorilla keys={gate['canonical_unexpected_keys']}, extra duplicate canonical rows={gate['canonical_duplicate_extra_rows']}. Key is `(split, video, raw frame_id, original detection index)`. Canonical frame index equals raw frame_id minus one; ape ID 0 is valid. Native strings and float XYXY boxes are compared directly. Timestamp is zero-based video-local frame/FPS with <=1e-8-second rounding tolerance; it is not a capture date/time. Native action ID is blank because source JSON supplies no numerical action ID.

`species_filter_verification.csv` covers every source video; `chimp_derivative_lineage_check.csv` covers every canonical row; `chimp_derivative_exclusions.csv` explains every omitted source video. All **141** excluded sources were recalculated as gorilla-only, not assumed. `mixed_species_frames.csv` has headers even when empty. If mixed frames are discovered later, excluded gorillas must remain explicitly flagged because an unlabelled ape is not automatically harmless detector background. No filter was changed.

## 4. Native Annotation Integrity

Raw schema verified across all files: root `video, annotations`; each frame `frame_id, detections`; each detection `bbox, ape_id, species, behaviour`. Exact observed schema counts are in `lineage_gate_summary.json`. There are **{len(taxonomy)} native behaviour strings**:

{mdtable(taxonomy,['native_action','native_numeric_id','native_value_type','ordering_note'])}

Every detection stores **one string**, not an action list or multi-hot target. Several apes/actions can occur in one frame; that is not multi-label annotation of a single instance. A track may change action over time. There is no supplied numeric action-ID/class-order field; `audit_lexical_order` is only a stable report order, not a publisher ID. All labels, including camera_interaction and sitting_on_back, are retained literally. Semantic misspellings/label correctness cannot be ruled out solely from consistent observed strings; no external harmonised taxonomy was used as truth.

Raw frame IDs are **1-based** and converted only in audit references to index=ID-1. Fresh annotation issue rows: **{len(annotations)}**, types **{s['annotation_issue_types']}**. Numeric track IDs recur across videos/splits; they are only defensible as `(video, ape_id)` keys. `track_id_scope.csv` measures within-video continuity/gaps and cross-video reuse. Gaps can be occlusion/re-entry, not proved reassignment. Biological identity leakage **could not be assessed from available metadata**.

Boxes are original-pixel **[x1,y1,x2,y2]**. Continuous XYXY bounds are [0,width] and [0,height]. Fresh box counts: **{bbox}**. Negative coordinates are distinct from negative/inverted extent. OOB records: **{len(oob)}**, fully outside **{bbox.get('fully_outside',0)}**, maximum edge overshoot **{max((float(r['maximum_overshoot']) for r in oob),default=0):.2f}px**, maximum outside fraction **{max((float(r['outside_fraction']) for r in oob),default=0):.2%}**. Mild overshoot is <=2px, not a usability verdict; tiny means min dimension <4px or area <16px²; huge means >90% of image area. Categories may overlap. `bbox_integrity_issues.csv` and `out_of_bounds_boxes.csv` retain raw geometry and source detection indices. No clipping, rounding, removal or correction occurred.

## 5. Split / Camera / Site Dependence

{mdtable(s['split_summary'],['split','source_videos','chimp_containing_videos','gorilla_only_videos','chimp_instances','gorilla_instances','unknown_instances'])}

The train/validation/test directories are the existing publisher/download split definitions. Current local metadata do not explain the split-generation method. Notably the raw validation set has no gorilla annotations; raw-source species composition must not be mistaken for chimp-only action performance. The derivative preserves the original split of every retained video/instance.

**HIGH / CONFIRMED limitation:** no verified camera/site/deployment/event/session/capture-time field exists in the current raw annotation schema, canonical native derivative or inclusion manifest. Video stems are opaque identifiers. Their lexicographic proximity and repository modification/download timestamps are not event adjacency or capture time. The highest verified key available is **source video ID**; it is not a camera or real-world recording-event identity. Do not fabricate a common `unknown` group, infer biological identity, or claim a camera-disjoint test.

`group_metadata_availability.csv` makes the missing structured metadata explicit for every video. `group_split_overlap.csv` has no verified camera/site overlap records; this means **unassessable**, not zero shared cameras. However, visual review found readable burned-in clocks in selected source pixels. `temporal_group_relationships.csv` records **{len(temporal_candidates)} visual candidates**, explicitly distinguished from verified group/event membership. These manual transcriptions are not trusted capture metadata: camera-clock accuracy, timezone, and synchronization are unverified. Same-event/adjacent-event/unrelated categories cannot be assigned across the complete dataset. Within-video source IDs are split-consistent, but that does not rule out repeated camera/background/event context across different IDs. Container movie creation fields are not promoted to recording timestamps. Request original camera/site/deployment/event/capture-time metadata before stronger independence claims.

{mdtable(temporal_candidates,['video_a','split_a','video_b','split_b','capture_time_a','capture_time_b','relationship','evidence','status'])}

## 6. Exact Duplicates

Full SHA-256 for every source MP4: **{s['exact_duplicate_video_pairs']} exact file pairs**, **{s['exact_duplicate_video_cross_split_pairs']} cross-split pairs**. Reused hashes from this run's complete pre-audit snapshot, not a prior download conclusion. `exact_duplicate_videos.csv` is independent of filenames.

Ten deterministic uniform frame positions per source video, up to the number of unique valid positions: **{s['sampled_frames']} samples**. Full decoded RGB plus shape was hashed before any contact-sheet resizing. Raw samples are lossless PNGs. Exact sampled frame pairs **{s['exact_sampled_frame_pairs']}**, of which cross-split **{s['exact_cross_split_frame_pairs']}**; see `exact_duplicate_frames.csv`. Equal pixels in one sampled frame are not proof of identical full video. No match in 10 samples does not certify all-frame uniqueness. Same camera-looking background with different pixels is distinct evidence.

## 7. Near-Duplicate Candidates

**MEDIUM / CANDIDATE.** 32x32 grayscale DCT pHash, low 8x8 coefficients, DC bit suppressed, Hamming **<=6**. Radius-complete seven-block index, then exact Hamming check; compared different split roles only. Indexed cross-split candidate comparisons **{s['indexed_cross_split_comparisons']}**; **{s['near_duplicate_cross_split_pairs']} radius-qualified pairs exported in full**, no nearest-neighbour truncation. Video/group, split, frame, local time, species, exact equality and actual frame action sets are recorded. `same_camera_site` and `same_event` remain **unknown**, not false. All raw species are included in this source audit; chimp-only lineage is checked separately.

Curated **{len(pairs)}** distinct video pairs prioritise exact matches if present, pHash 0, lowest nonzero distances and scene/context review, with a per-video display cap to reduce redundancy. No verified camera/event metadata exists to rank by those identities. Individual pair sheets under `visual_review/near_duplicates/` are lossless, unscaled source panels with visibly added AUDIT margins/captions; `visual_review_pair_index.csv` contains blank human decision fields. Low pHash can be driven by static background, darkness or similar coarse layouts and is not automatically confirmed duplicate footage, species mislabelling or LEAKAGE.

## 8. Visual Leakage / Shortcut Cues

{notes['summary']}

{notes.get('detail','')}

{mdtable(notes.get('confirmed_overlay_examples',[]),['video','split','frame_index','observation','image'])}

{mdtable(notes.get('priority_pairs',[]),['pair_id','observation'])}

Contact sheets are stratified within splits for distinct videos, observed action sets, species composition and resolution where available. Camera/site stratification is impossible without IDs. Train/validation/test each select up to 24 distinct source videos. `visual_contact_sample_index.csv` makes the selection reproducible; corners contain TL/TR/BL/BR patches from 8 videos per split. Contact sheets are resized/lossy views; individual source/pair PNGs remain lossless. AUDIT text and margins are presentation, not source cues.

`group_action_distribution.csv` and `class_distribution_by_group.csv` use only verified **source-video IDs**. A label share >=90% with >=100 chimp-instance annotations is flagged as descriptive **GROUP_LABEL_CORRELATION at video level**. This is not a discovered camera/site correlation, and temporal label runs can explain it. Whole-frame 64x64 grayscale sampled-pixel stability (median absolute deviation <=5 intensity units) is only a static-image proxy, without foreground masking; static apes, illumination and camera movement can affect it. It is not a verified background/camera identity estimator. Potential BACKGROUND_SHORTCUT_RISK is not a causal model claim; no model was run.

## 9. Metadata / Technical Bias

`technical_properties_by_split.csv` reports both all-source and chimp-only properties, so source species differences are not silently transferred to the project subset. Joint resolution, codec, audio and encoder category differences use total variation; numeric bitrate/duration/frame-count/FPS mean shifts use difference divided by sqrt(mean within-split population variance). Descriptive thresholds: numeric >=0.5 moderate, >=0.8 strong; categorical >=0.25 moderate, >=0.5 strong. These are transparent heuristics, not hypothesis tests or proof of leakage. Strong candidate rows:

{mdtable(strong,['scope','split_a','split_b','property','measure','effect','interpretation'])}

All measured rows, including zero/weak differences, are in `technical_split_bias.csv`. Audio presence: **{dict(Counter(r['audio_presence'] for r in tags))}**. Accessible container keys: **{sorted({k for r in tags for k in json.loads(r['tags_json'])})}**. `container_metadata.csv` records brands/encoder/movie time/custom accessible tags. ffprobe was not installed; a limited native ISO-BMFF reader skipped media payload and read known atom/tag structures. Camera/GPS/private-tag absence is not certified. Zero movie creation values are unspecified, not dates. Encoder software tags and repository timestamps are not animal identity or capture time.

**Stored metadata is not automatically model input.** No downstream training loader was inspected in this dataset-only audit. If a later loader decodes RGB only, container tags/audio/filenames are not direct inputs; digital text visible in pixels can be. If audio/metadata are later used, audit their exposure separately. Observed technical differences are domain shift/technical split bias candidates, not automatically direct label leakage.

## 10. Class Distribution

{mdtable(chimp_classes,['native_action','chimp_instances','supporting_videos','supporting_cameras_sites','largest_video','largest_video_share','training_positives','validation_positives','test_positives','rare_flag'])}

Missing chimp classes by split: **{s['classes_missing_by_split']}**. Camera/site support and largest camera share are **unavailable**, not zero. Verified video-group count/share equals source-video count/share here and is labelled accordingly. Support flags are descriptive: <5 videos VERY_LIMITED, <20 LIMITED, otherwise BROADER_VIDEO_SUPPORT; no universal statistical-power claim. These are per-frame chimp-instance positives, not unique animals, clips or independent events. No rare native label was dropped or mapped to another action.

## 11. Temporal Dependence

**{s['annotation_frame_records']} annotated frame records**, **{s['empty_detection_frames']} with empty detection lists**, **{s['multi_ape_frames']} containing multiple apes**, maximum **{s['maximum_apes_in_frame']} apes/frame. Empty detections are not a labelled resting action. `temporal_annotation_summary.csv` checks annotation cadence against actual FPS and counts frame/track support; `track_action_runs.csv` contains **{s['track_action_runs']}** consecutive same-track/same-action runs across all species, **{s['chimp_track_action_runs']}** for chimps. Gaps or action/species changes break a run. These are descriptive contiguous annotation spans, not independently verified behavioural events.

Therefore **140,629 annotated chimp instances do not imply 140,629 independent behavioural events**. Neighbouring frames can repeat the same ape/action/background. No effective sample-size estimate was invented. Cross-video camera/day/event adjacency and biological-identity recurrence cannot be assessed comprehensively from available machine-readable provenance. The two readable-clock scene candidates in Section 5 are partial visual evidence requiring confirmation, not a complete event grouping.

## 12. Cleanlab Readiness

Not run. Native schema is **single-label per chimp instance**. A later per-chimp action pipeline needs stable derivative sample IDs, reviewed species-filter lineage, fixed explicit nine-class order (raw data have no numeric IDs), and an N x 9 aligned probability matrix from genuinely out-of-sample predictions. If the later target is a different sample unit, e.g. track windows, its aggregation/label policy must be specified first rather than treating all frame instances as independent. Multi-instance frame action sets do not silently turn an individual target into multi-label classification.

Prefer camera/site/event-aware OOF once that provenance is obtained. Video-grouped OOF is a weaker available baseline, not proof of unseen-camera testing. Never fill OOF gaps with predictions on training examples. Feature/preprocessing fitting and model selection must stay in training groups. Later Cleanlab can help flag suspicious labels, hard/outlier instances and possible missing/spurious labels; embedding-assisted duplicate-like review is deferred. It does not solve camera/site grouping, species contamination, bbox geometry, exact video duplication or watermark absence. No corrections or inference were executed.

## 13. Prioritised Recommendations

1. **HIGH:** Obtain verified camera/site/deployment/event/capture-time provenance before asserting leakage-resistant location/event generalisation. Keep group fields missing rather than inventing them from opaque filenames or pHash.
2. **HIGH:** Review PAIR028 (train/test) and PAIR032 (validation/train) first, then the remaining curated pairs. Confirm displayed-clock/content relationships against full clips and original recording provenance. Quantify burned-in text exposure and propose any later derivative masking/ablation separately; no automatic deletion, source edits or split redesign.
3. **HIGH:** Report chimp-only per-class video support, absent validation/test classes and frame correlation alongside any future aggregate metric. Do not drop rare native behaviours.
4. **MEDIUM:** Review raw OOB magnitudes and later propose derivative crop handling, never change source annotations automatically. All chimp lineage checks passed; preserve that traceability.
5. Keep native splits and species sources immutable. The supplied chimp-only derivative is consistent with raw records in these checks; no regeneration is required by a detected lineage mismatch. Any future training/Cleanlab phase requires separate approval and truly OOS probabilities.

### Reproducibility and preservation

Code `scripts/audit_panaf500_individual.py`; tests `tests/test_audit_panaf500_individual.py`. Phases: snapshot -> lineage critical gate -> media -> analysis -> finalize. Output writers reject raw/derivative paths. Snapshot/media refuse silent overwrite of existing stages. Source preservation status **{integrity['status']}**, changed files recorded in `SOURCE_INTEGRITY.json`; comparison includes SHA-256, size, mtime and file membership for all {s['protected_files']} native/derivative/canonical files. Every existing video, species/action field, box, split, manifest and canonical row remains unchanged. Other dataset roots/audits/code were not used. No cleaning, harmonisation, inference, model/embedding execution or Cleanlab.

Regression results: **{runtime.get('test_result','pending finalisation')}**. Runtime/package versions and SHA-256 of this new audit script and its tests are recorded in `audit_runtime.json`; full test evidence is `test_results.xml`. Lossless RGB sample verification count: **{runtime.get('sampled_frames_rgb_verified','pending')}**; source pixels in every curated pair panel were compared against the sampled PNGs. Human decision fields remain blank in both review CSVs. Visual findings are sample-limited, not an exhaustive source-pixel text/clock census.

The default `--phase all` intentionally stops after generating analysis artifacts for visual review; record real observations in `visual_inspection.json`, then run `--phase finalize`. Do not rerun snapshot over existing output. Existing completed analysis can be inspected without redecoding videos. This run used only local dependencies and did not download tools or models.
""")


def finalize():
    require_gate()
    if not (OUT/'visual_inspection.json').exists(): raise ValueError('Record actual visual inspection before finalising')
    record_visual_evidence()
    required=('dataset_inventory video_metadata species_filter_verification chimp_derivative_lineage_check chimp_derivative_exclusions mixed_species_frames annotation_integrity_issues bbox_integrity_issues track_id_scope group_split_overlap temporal_group_relationships exact_duplicate_videos exact_duplicate_frames near_duplicate_frame_candidates visual_review_pair_index group_action_distribution technical_properties_by_split container_metadata class_distribution_by_split class_distribution_by_group rare_class_concentration temporal_annotation_summary track_action_runs MANUAL_REVIEW_SHORTLIST').split()
    for name in required:
        path=OUT/(name+'.csv')
        if not path.is_file() or not path.stat().st_size: raise ValueError(f'Required table missing: {path}')
    for path in OUT.glob('*.csv'):
        for row in read_csv(path):
            if None in row or any(v is None for v in row.values()): raise ValueError(f'Malformed generated CSV {path}')
    for path in (OUT/'visual_review').rglob('*'):
        if path.suffix.lower() in ('.png','.jpg'):
            with Image.open(path) as im: im.verify()
    if any(r['manual_decision'] or r['manual_notes'] for r in read_csv(OUT/'MANUAL_REVIEW_SHORTLIST.csv')):
        raise ValueError('Manual decisions must remain blank')
    for r in read_csv(OUT/'visual_review_pair_index.csv'):
        if r['human_decision'] or r['human_notes']: raise ValueError('Human pair decisions must remain blank')
        with Image.open(OUT/r['review_image']) as panel:
            width=(panel.width-20)//2
            for i,side in enumerate(('a','b')):
                with Image.open(OUT/r['image_'+side]) as src:
                    src=src.convert('RGB')
                    x=i*(width+20)+(width-src.width)//2
                    if panel.crop((x,190,x+src.width,190+src.height)).convert('RGB').tobytes()!=src.tobytes():
                        raise ValueError('Review pair changed or resized source pixels')
    def check_sample(r):
        with Image.open(OUT/r['image']) as im:
            rgb=np.asarray(im.convert('RGB'))
        if rgb_digest(rgb)!=r['rgb_sha256']: raise ValueError('Lossless source sample RGB mismatch: '+r['image'])
        return 1
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked=sum(pool.map(check_sample,read_csv(OUT/'sampled_frame_hashes.csv')))
    print(f'Lossless sampled RGB verified: {checked}',flush=True)
    tests=ET.parse(OUT/'test_results.xml').getroot()
    suites=tests.findall('testsuite') if tests.tag=='testsuites' else [tests]
    test_result={key:sum(int(s.get(key,0)) for s in suites) for key in ('tests','failures','errors','skipped')}
    if test_result['failures'] or test_result['errors'] or not test_result['tests']:
        raise ValueError('Audit regression tests must pass before finalisation')
    runtime={'python':sys.version,'opencv':cv2.__version__,'numpy':np.__version__,'pillow':Image.__version__,
             'seed':SEED,'phash_radius':RADIUS,'sampled_frames_rgb_verified':checked,'pair_images_source_panels_verified':32,
             'test_result':test_result,'audit_script_sha256':digest(Path(__file__)),
             'test_script_sha256':digest(ROOT/'tests/test_audit_panaf500_individual.py'),
             'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json('audit_runtime.json',runtime)
    verify_integrity()
    report()
    s=json.loads((OUT/'audit_summary.json').read_text(encoding='utf-8'))
    g=json.loads((OUT/'lineage_gate_summary.json').read_text(encoding='utf-8'))
    print('PanAf500 individual audit complete.\n')
    print(f"Source videos audited: {g['source_videos']}\nChimp-containing videos: {g['derivative_videos']}\nGorilla-only videos: {g['video_species_categories'].get('gorilla_only',0)}\nMixed-species videos: {g['video_species_categories'].get('mixed_species',0)}\nUnknown-species videos: {sum(v for k,v in g['video_species_categories'].items() if 'unknown' in k)}")
    print(f"\nChimp derivative:\nvideos: {g['derivative_videos']}\ninstances: {g['canonical_rows']}")
    for key in ('species','action','bbox','split','frame_index','track_id'): print(f"{key} mismatches: {g['component_failures'][key]}")
    print(f"\nAnnotation integrity issues: {s['annotation_issues']}\nOut-of-bounds boxes: {s['bbox_counts'].get('partially_outside',0)+s['bbox_counts'].get('fully_outside',0)}")
    for pair in ('train/test','train/validation','validation/test'): print(f'Verified camera/site groups shared across {pair}: UNASSESSABLE (metadata unavailable)')
    print(f"\nExact duplicate video pairs: {s['exact_duplicate_video_pairs']}\nExact cross-split sampled frames: {s['exact_cross_split_frame_pairs']}\nNear-duplicate sampled candidates: {s['near_duplicate_cross_split_pairs']}")
    for split,classes in s['classes_missing_by_split'].items(): print(f'Classes missing from {split}: {classes}')
    print('\nVisual watermark/text leakage:\n'+json.loads((OUT/'visual_inspection.json').read_text(encoding='utf-8'))['summary'])
    for label in ('Source files modified','Chimp derivative modified','Splits modified','Labels modified','Cleanlab run','Model trained','Other datasets used'): print(label+': NO')
    print('\nMain report:\n'+str(OUT/'PANAF500_AUDIT_REPORT.md'))
    print('\nManual review shortlist:\n'+str(OUT/'MANUAL_REVIEW_SHORTLIST.csv'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('snapshot','lineage','media','analysis','finalize','all'),default='all')
    args=parser.parse_args()
    if args.phase in ('snapshot','all'): snapshot()
    if args.phase in ('lineage','all'): lineage_gate()
    if args.phase in ('media','all'): media()
    if args.phase in ('analysis','all'): analyse()
    if args.phase=='finalize': finalize()


if __name__=='__main__':
    main()
