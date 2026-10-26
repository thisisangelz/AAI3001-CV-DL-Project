"""Post-review only. No model, Cleanlab, feature extraction or annotation writes.

python analyse_reviews.py --reviews <export.csv> --output results/<new-name>.json
An empty/draft-only file does NOT produce manual precision estimates.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VOCAB={'FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE'}
def need(ok,message):
    if not ok:raise ValueError(message)
def load(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wilson(k,n):
    if n==0:return [None,None]
    z=1.959963984540054;den=1+z*z/n;c=(k/n+z*z/(2*n))/den
    h=z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/den
    return [max(0,c-h),min(1,c+h)]
def summarise(records):
    c=Counter(r['decision'] for r in records);den=c['FLAG_CORRECT']+c['FLAG_INCORRECT']
    return dict(reviewed_count=len(records),**{k:c[k] for k in sorted(VOCAB)},precision_denominator=den,manual_precision=c['FLAG_CORRECT']/den if den else None,descriptive_wilson_95=wilson(c['FLAG_CORRECT'],den),unique_samples=len({r['sample_id'] for r in records}),unique_videos=len({r['video'] for r in records}),parent_sessions=len({r['session_id'] for r in records}),independent_biological_episodes='NOT_ESTABLISHED',interpretation='EXPLORATORY; no significance claim; class mix and within-session correlation remain confounders')
def collect(paths):
    hidden={r['case_id']:r for r in load(ROOT/'metadata/REVIEW_CASES_HIDDEN.csv')}
    audit={r['case_id']:r for r in load(ROOT/'metadata/SELECTION_AUDIT.csv')}
    complete=[];drafts=[];seen=set()
    for file in paths:
        for r in load(file):
            need(r.get('case_id') in hidden,'Unknown/missing case identifier')
            h=hidden[r['case_id']]
            need(r.get('sample_id')==h['sample_id'] and r.get('candidate_class')==h['candidate_class'],'Changed stable sample/class identity')
            need(r.get('decision','') in VOCAB|{''},'Unsupported review decision')
            filled=bool(r.get('decision')) and bool(r.get('reviewer_name','').strip()) and bool(r.get('short_reason','').strip())
            if not filled:
                if any(r.get(k,'').strip() for k in ['decision','reviewer_name','short_reason','optional_notes']):drafts.append(dict(source_file=str(file),case_id=r['case_id']))
                continue
            key=(r['reviewer_name'].strip().casefold(),r['case_id'])
            need(key not in seen,'Duplicate reviewer/case: consolidate exports explicitly, do not count twice')
            seen.add(key)
            complete.append(dict(**r,tier=h['tier'],direction=h['direction'],video=audit[r['case_id']]['video'],session_id=audit[r['case_id']]['session_id']))
    return complete,drafts
def analyse(paths,output,validate_only=False):
    complete,drafts=collect(paths)
    if validate_only:
        print('PASS: review schema and stable IDs valid;',len(complete),'completed records;',len(drafts),'drafts. No outcomes calculated.');return
    need(complete,'No actual completed human decisions exist. No precision or outcome file created.')
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='EXPLORATORY_POST_HUMAN_REVIEW',sources={str(p):sha(p) for p in paths},incomplete_drafts=drafts,by_reviewer={})
    for reviewer in sorted({r['reviewer_name'].strip() for r in complete}):
        records=[r for r in complete if r['reviewer_name'].strip()==reviewer]
        grouped={}
        for title,keys in [('by_tier',['tier']),('by_class',['candidate_class']),('by_direction',['direction']),('by_tier_class',['tier','candidate_class']),('by_tier_direction',['tier','direction'])]:
            groups=defaultdict(list)
            for r in records:groups[tuple(r[k] for k in keys)].append(r)
            # Preserve every band, including genuinely zero reviewed cases.
            if title=='by_tier':
                for t in 'ABC':groups.setdefault((t,),[])
            grouped[title]=[dict(zip(keys,key),**summarise(rs)) for key,rs in sorted(groups.items())]
        result['by_reviewer'][reviewer]=dict(overall=summarise(records),**grouped)
    result['limitations']=['No aggregation of multiple reviewers as independent cases or automatic consensus.','Wilson intervals are descriptive binomial reference intervals, not session-cluster-adjusted inference.','Purposive diverse 10-case bands, differing class mix and prior exposure can confound comparisons.','These are disjoint portions of the same method/model, not independent model runs.','Not a dataset-wide annotation-error estimate, biological truth, global Cleanlab accuracy or classifier accuracy.','Uncertainty excluded from precision denominator but reported separately. No annotations corrected.']
    destination=Path(output).resolve();need(destination.is_relative_to((ROOT/'results').resolve()) and destination.suffix=='.json','New analysis output must be a JSON file inside results/')
    with destination.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('Saved exploratory post-review analysis:',destination)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reviews',type=Path,action='append',required=True);p.add_argument('--output',type=Path,default=ROOT/'results/manual_precision.json');p.add_argument('--validate-only',action='store_true');a=p.parse_args();analyse(a.reviews,a.output,a.validate_only)
