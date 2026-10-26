"""Analysis ONLY of the frozen 30-case review. No Cleanlab/model/media execution.

Run prepare, author the prepared CSV tables with Artifact Tool, then verify.
This new analysis directory is the only write destination. Originals immutable.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
EXP=ROOT.parents[1]
BASE=EXP.parent
PROJECT=BASE.parents[1]
OOF=BASE/'full_oof_v1'
OLD=BASE/'cleanlab_v1'
DIAG=BASE/'cleanlab_threshold_diagnostic_v1'
HUMAN=EXP/'results/HUMAN_REVIEW_COMPLETED.csv'
PROMPT=Path(r'C:\Users\user\.codex\attachments\4441da02-4b63-4af7-83da-f1e7db9b92bc\Pasted text.txt')
VOCAB=['FLAG_CORRECT','FLAG_INCORRECT','AMBIGUOUS','INSUFFICIENT_VISUAL_EVIDENCE']
DIRECTIONS=['MISSING_POSITIVE','QUESTION_EXISTING_POSITIVE']
SUMMARY=['reviewed_count','flag_correct','flag_incorrect','ambiguous','insufficient_visual_evidence','binary_adjudicated_count','manual_precision','ambiguous_rate','insufficient_visual_evidence_rate']
FIELD_MAP=dict(zip(VOCAB,['flag_correct','flag_incorrect','ambiguous','insufficient_visual_evidence']))

def need(ok,message):
    if not ok:raise AssertionError(message)
def out(name):
    p=(ROOT/name).resolve();need(p.is_relative_to(ROOT) and p!=ROOT,'Output escaped new analysis directory')
    p.parent.mkdir(parents=True,exist_ok=True);return p
def save(name,value):
    with out(name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        need(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),'Duplicate or absent CSV headers: '+str(p))
        result=list(reader);need(all(None not in r and all(v is not None for v in r.values()) for r in result),'Malformed CSV row: '+str(p));return result
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fp(p):
    st=p.stat();return dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
def unique(records,title):
    need(all(r.get('case_id') for r in records),title+' missing case ID')
    need(len({r['case_id'] for r in records})==len(records),title+' duplicate case IDs')
    return {r['case_id']:r for r in records}
def no_extra_note(value):return value.strip().casefold() in {'','n','n/a','na'}
def weak_reason(value):return value.strip().casefold() in {'','n','n/a','na','none','-','.'}
def same_typed_value(text,value):
    # CSVs have no numeric type. JS serialization of 25.0 as 25 is not an edit.
    if isinstance(value,float):
        try:return float(text)==value
        except ValueError:return False
    return text==('' if value is None else str(value))
def summary(records):
    counts=Counter(r['human_decision'] for r in records);n=len(records);den=counts['FLAG_CORRECT']+counts['FLAG_INCORRECT']
    return dict(reviewed_count=n,**{FIELD_MAP[k]:counts[k] for k in VOCAB},binary_adjudicated_count=den,
        manual_precision=counts['FLAG_CORRECT']/den if den else None,
        ambiguous_rate=counts['AMBIGUOUS']/n if n else None,
        insufficient_visual_evidence_rate=counts['INSUFFICIENT_VISUAL_EVIDENCE']/n if n else None)

def snapshot():
    paths={p.resolve() for p in BASE.rglob('*') if p.is_file() and not p.resolve().is_relative_to(ROOT)}
    paths|={p.resolve() for p in (PROJECT/'data/ChimpACT_release_v1').rglob('*') if p.is_file()}
    paths|={PROJECT/'dataset_harmonisation/chimpact_chimp_annotations.csv',PROJECT/'dataset_harmonisation/chimpact_action_id_mapping.csv',PROMPT}
    download=Path(r'C:\Users\user\Downloads\ChimpACT_native_label_review.csv')
    if download.exists():paths.add(download)
    save('SOURCE_INTEGRITY_BEFORE.json',{str(p):fp(p) for p in sorted(paths)})

def load_validated():
    human=rows(HUMAN);public=rows(EXP/'review/REVIEW_CASES.csv');hidden=rows(EXP/'metadata/REVIEW_CASES_HIDDEN.csv');audit=rows(EXP/'metadata/SELECTION_AUDIT.csv')
    pm=unique(public,'Public cases');hm=unique(hidden,'Hidden cases');am=unique(audit,'Selection audit');rm=unique(human,'Human review')
    need(set(pm)==set(hm)==set(am)==set(rm),'Unmatched/missing/unknown case IDs')
    need(len(public)==len(human)==30,'Frozen cohort not 30 unique cases')
    need(all(r['decision'] in VOCAB for r in human),'Invalid decision vocabulary')
    need(all(r['reviewer_name'].strip() for r in human),'Blank reviewer name')
    need(len({r['reviewer_name'].strip().casefold() for r in human})==1,'Multiple reviewer names: analysis must keep reviewers separate')
    # Only newly completed current-experiment export, not old review/dashboard data.
    expected_fields={'case_id','sample_id','candidate_class','decision','reviewer_name','short_reason','optional_notes','reviewed_at'}
    need(set(human[0])==expected_fields,'Unexpected export fields require provenance review before unblinding')
    leakage=[k for k in human[0] if any(t in k.casefold() for t in ['tier','score','probab','rank','frac_noise','fold'])]
    need(not leakage,'Hidden/confidence fields in original reviewer export')
    frozen=read(EXP/'metadata/selection.json');selection={s['case_id']:s for s in frozen}
    prepared=read(EXP/'metadata/tables.json')
    original_tables={Path(t['path']).name:t for t in prepared}
    for filename,current in [('REVIEW_CASES.csv',public),('REVIEW_CASES_HIDDEN.csv',hidden),('SELECTION_AUDIT.csv',audit)]:
        table=original_tables[filename]
        need(len(current)==len(table['rows']) and all(set(c)==set(table['columns']) and all(same_typed_value(c[k],r.get(k,'')) for k in table['columns']) for c,r in zip(current,table['rows'])),'Frozen prepared metadata changed: '+filename)
    template=rows(EXP/'results/review.csv')
    need(len(template)==30 and all(not r[k] for r in template for k in ['decision','reviewer_name','short_reason','optional_notes','reviewed_at']),'Original blank template was changed')
    # Compare all originally visible immutable fields that the human export carries.
    editable={'decision','reviewer_name','short_reason','optional_notes','reviewed_at'}
    for r in human:
        for k in (set(r)&set(pm[r['case_id']]))-editable:
            need(r[k]==pm[r['case_id']][k],'Reviewer-visible immutable field changed: '+r['case_id']+' '+k)
        if 'direction' in r:need(r['direction']==pm[r['case_id']]['direction'],'Reviewed direction mismatch')
    order=rows(OOF/'official_training_population.csv');index={r['sample_id']:i for i,r in enumerate(order)}
    need(len(index)==len(order)==44668,'OOF row identities')
    names=read(OOF/'class_order_v1.json')['class_names'];policy=read(EXP/'metadata/selection_policy.json')
    official=(PROJECT/'data/ChimpACT_release_v1/action_list.txt').read_text(encoding='utf-8')
    native={int(i)-1:n for n,i in re.findall(r'name:\s*"([^"]+)"\s*id:\s*(\d+)',official)}
    need(len(names)==23 and names[0]=='moving' and names==[native[j] for j in range(23)]==policy['classes'],'Corrected native indexing')
    masks={k:np.load(DIAG/f'variant_masks/prune_by_noise_rate_frac_{k}.npy',allow_pickle=False) for k in ['0p25','0p5','1p0']}
    scores=np.load(OLD/'per_class_quality_scores.npy',allow_pickle=False);probs=np.load(OOF/'oof_pred_probs_full_v1.npy',allow_pickle=False);support=np.load(OOF/'oof_class_supported_mask.npy',allow_pickle=False)
    need(all(m.shape==(44668,23) and m.dtype==bool for m in masks.values()),'Saved mask shape/dtype')
    need(not (masks['0p25']&~masks['0p5']).any() and not (masks['0p5']&~masks['1p0']).any(),'Non-nested saved masks')
    foldmap={r['sample_id']:r for r in rows(OOF/'oof_fold_assignment.csv')}
    bands={'A':set(),'B':set(),'C':set()};joined=[];weak=[]
    for r in human:
        c=pm[r['case_id']];h=hm[r['case_id']];a=am[r['case_id']];s=selection[r['case_id']]
        for k in ['sample_id','candidate_class','direction','candidate_class_index']:
            need(c[k]==h[k]==a[k],r['case_id']+' hidden join mismatch '+k)
        for k,v in c.items():
            need(same_typed_value(v,s[k]),r['case_id']+' visible metadata differs from frozen selection: '+k)
        i=index[c['sample_id']];j=int(c['candidate_class_index'])
        need(names[j]==c['candidate_class'],'Candidate class column mapping')
        given=json.loads(c['given_labels']);present=c['candidate_class'] in given
        need(c['direction']==('QUESTION_EXISTING_POSITIVE' if present else 'MISSING_POSITIVE'),'Flag direction incompatible with original given labels')
        need(int(h['oof_fold'])==int(foldmap[c['sample_id']]['held_out_fold']),'OOF producing fold differs')
        memberships=[bool(masks[k][i,j]) for k in ['0p25','0p5','1p0']]
        need(memberships==[h[k]=='True' for k in ['frac_noise_0p25','frac_noise_0p50','frac_noise_1p00']],'Recorded/saved fraction membership mismatch')
        need(support[i,j] and h['support_status']=='SUPPORTED','Unsupported selected pair')
        inferred='A' if memberships[0] else 'B' if memberships[1] else 'C' if memberships[2] else None
        need(h['tier']==inferred,'Incorrect frozen tier membership')
        bands[h['tier']].add((c['sample_id'],j))
        need(float(h['per_class_label_quality_score'])==float(scores[i,j]) and float(h['oof_probability'])==float(probs[i,j]),'Score/probability metadata mismatch')
        need(math.isclose(float(scores[i,j]),float(probs[i,j]) if present else 1-float(probs[i,j]),rel_tol=0,abs_tol=1e-12),'Per-class score not saved self_confidence')
        need(c['video']==a['video']==order[i]['video'] and c['target_chimp_uuid']==a['target_chimp_uuid']==order[i]['chimp_id'] and int(c['anchor_frame'])==int(a['source_frame'])==int(order[i]['frame_index']),'Sample target UUID/frame/video alignment')
        need(a['session_id']==order[i]['session_id'],'Parent-session alignment')
        need(float(s['anchor_time_seconds'])==float(c['anchor_time_seconds']) and json.loads(s['native_bbox_xyxy'])==json.loads(c['native_bbox_xyxy']),'Frozen target/time/bbox metadata changed')
        q=float(scores[i,j]);p=float(probs[i,j]);reason_weak=weak_reason(r['short_reason'])
        if reason_weak:weak.append(dict(case_id=r['case_id'],short_reason=r['short_reason'],issue='Required reason missing/placeholder; decision retained literally'))
        joined_record={**c,**h,**a}
        joined_record.update(human_decision=r['decision'],decision=r['decision'],reviewer_name=r['reviewer_name'],short_reason=r['short_reason'],optional_notes=r['optional_notes'],reviewed_at=r['reviewed_at'],quality_score=q,OOF_probability=p,video=c['video'],parent_session=a['session_id'],target_uuid=c['target_chimp_uuid'],given_positive=present,reason_documentation_weakness=reason_weak,notes_no_additional_note=no_extra_note(r['optional_notes']))
        joined.append(joined_record)
    need(all(not bands[a]&bands[b] for a,b in [('A','B'),('A','C'),('B','C')]),'Tier overlap')
    need({k:len(v) for k,v in bands.items()}=={'A':10,'B':10,'C':10},'Frozen tier case counts differ')
    return joined,dict(review_rows=len(human),unique_case_ids=len(rm),tier_case_counts={k:len(v) for k,v in bands.items()},tier_overlap_violations=0,invalid_decisions=0,unmatched_case_ids=0,duplicate_review_rows=0,reviewer_names=sorted({r['reviewer_name'] for r in human}),required_reason_weaknesses=weak,optional_notes_no_additional_note=sum(no_extra_note(r['optional_notes']) for r in human),hidden_fields_in_export=leakage,visible_metadata_comparison='All immutable exported fields exact; all public columns additionally match frozen selection/prepared tables. Fields not exported by the UI cannot prove what a reviewer actually saw historically.',public_export_has_direction='direction' in human[0],prior_review_outcomes_used=False,cleanlab_api_called=False,native_zero='moving',source_export_sha256=sha(HUMAN))

def compute(joined):
    tier=[dict(tier=t,**summary([r for r in joined if r['tier']==t])) for t in 'ABC']
    direction=[dict(summary_scope='ALL_TIERS',tier='',direction=d,**summary([r for r in joined if r['direction']==d])) for d in DIRECTIONS]
    direction+=[dict(summary_scope='TIER_DIRECTION',tier=t,direction=d,**summary([r for r in joined if r['direction']==d and r['tier']==t])) for t in 'ABC' for d in DIRECTIONS]
    classes=[]
    for name in sorted({r['candidate_class'] for r in joined}):
        rs=[r for r in joined if r['candidate_class']==name]
        classes.append(dict(candidate_class=name,**summary(rs),tiers_represented=';'.join(sorted({r['tier'] for r in rs})),directions_represented=';'.join(sorted({r['direction'] for r in rs})),sample_size_note='TINY: '+str(len(rs))+' cases; no class-specific performance estimate'))
    quality=[]
    for decision in VOCAB:
        qs=[r['quality_score'] for r in joined if r['human_decision']==decision]
        quality.append(dict(human_decision=decision,case_count=len(qs),minimum_score=min(qs) if qs else None,median_score=float(np.median(qs)) if qs else None,mean_score=float(np.mean(qs)) if qs else None,maximum_score=max(qs) if qs else None,interpretation='EXPLORATORY descriptive score distribution; not a threshold or hypothesis test'))
    ps=[r['manual_precision'] for r in tier]
    classification='INSUFFICIENT_ADJUDICATION' if any(v is None for v in ps) else 'MONOTONIC' if ps[0]>ps[1]>ps[2] else 'FLAT' if ps[0]==ps[1]==ps[2] else 'NON_MONOTONIC'
    return dict(tier=tier,direction=direction,classes=classes,quality=quality,overall=summary(joined),result=classification)

def prepare():
    need(not out('ANALYSIS_DATA.json').exists(),'Analysis already prepared; create a new version, never overwrite')
    if not out('SOURCE_INTEGRITY_BEFORE.json').exists():snapshot()
    joined,validation=load_validated();data=compute(joined)
    ordered=sorted(joined,key=lambda r:(r['quality_score'],r['case_id']))
    outcome_cols=['case_id','sample_id','candidate_class','direction','tier','human_decision','reviewer_name','short_reason','optional_notes','quality_score','OOF_probability','video','parent_session','target_uuid','reviewed_at','given_labels','candidate_class_index','anchor_frame','anchor_time_seconds','oof_fold','reason_documentation_weakness','notes_no_additional_note']
    tables=[dict(path=str(out('TIER_RESULTS.csv')),columns=['tier']+SUMMARY,rows=data['tier']),dict(path=str(out('DIRECTION_RESULTS.csv')),columns=['summary_scope','tier','direction']+SUMMARY,rows=data['direction']),dict(path=str(out('CLASS_RESULTS.csv')),columns=list(data['classes'][0]),rows=data['classes']),dict(path=str(out('REVIEW_JOINED_HIDDEN.csv')),columns=list(joined[0]),rows=joined),dict(path=str(out('CASE_OUTCOMES.csv')),columns=outcome_cols,rows=[{k:r[k] for k in outcome_cols} for r in ordered]),dict(path=str(out('QUALITY_SCORE_SUMMARY.csv')),columns=list(data['quality'][0]),rows=data['quality'])]
    save('TABLES.json',tables);save('ANALYSIS_DATA.json',dict(validation=validation,**data))
    save('ANALYSIS_INPUTS.json',dict(experiment_directory=str(EXP),completed_review=str(HUMAN),completed_review_sha256=sha(HUMAN),review_cases=str(EXP/'review/REVIEW_CASES.csv'),hidden=str(EXP/'metadata/REVIEW_CASES_HIDDEN.csv'),audit=str(EXP/'metadata/SELECTION_AUDIT.csv'),prompt=str(PROMPT),unblinding_authority='User explicitly declared this newly completed review finished and permitted unblinding.',human_decision_field_authoritative=True,semantic_comments_never_change_decisions=True,source_selection='Preferred HUMAN_REVIEW_COMPLETED.csv is the sole completed current-experiment review; Downloads copy is byte-identical but not counted again.',quality_method='Existing saved cleanlab.multilabel_classification.rank.get_label_quality_scores_per_class, method=self_confidence, adjust_pred_probs=False; Cleanlab 2.9.0. No API called now.',filter_method='Existing saved prune_by_noise_rate masks, frac_noise 0.25/0.50/1.00. No issue-finding rerun, no new threshold.',excluded_analysis=['previous manual-review decisions','model retraining','feature extraction','OOF fitting','Cleanlab issue-finding','media generation','label changes','cohort/tier changes'],case_outcomes_order='quality_score ascending, case_id tie break; all original reviewer fields literal',all_outputs_coordinator_only=True))

def percentage(x):return 'undefined' if x is None else f'{100*x:.2f}%'
def md_table(records,columns):
    lines=['| '+' | '.join(title for key,title in columns)+' |','|'+'|'.join('---' for _ in columns)+'|']
    for r in records:
        cells=[]
        for key,title in columns:
            value=r[key]
            if key in {'manual_precision','ambiguous_rate','insufficient_visual_evidence_rate'}:text=percentage(value)
            elif value is None:text='undefined'
            else:text=str(value).replace('|','\\|').replace('\n',' ')
            cells.append(text)
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)

def verify():
    data=read(out('ANALYSIS_DATA.json'));fresh,validation=load_validated()
    need(data['validation']==validation and compute(fresh)=={k:data[k] for k in ['tier','direction','classes','quality','overall','result']},'Independent reload/recompute differs')
    # Separate arithmetic implementation checks totals and denominator handling.
    need(summary([])['manual_precision'] is None,'Zero-denominator precision must be undefined')
    for tier in data['tier']:
        subset=[r for r in fresh if r['tier']==tier['tier']]
        count=Counter(r['human_decision'] for r in subset)
        need(sum(count.values())==tier['reviewed_count'] and all(count[k]==tier[FIELD_MAP[k]] for k in VOCAB),'Independent outcome tally mismatch')
        den=len([r for r in subset if r['human_decision'] in VOCAB[:2]])
        need(den==tier['binary_adjudicated_count'] and (tier['manual_precision'] is None if den==0 else tier['manual_precision']==len([r for r in subset if r['human_decision']=='FLAG_CORRECT'])/den),'Independent precision arithmetic')
    for key in ['reviewed_count','flag_correct','flag_incorrect','ambiguous','insufficient_visual_evidence','binary_adjudicated_count']:
        need(sum(r[key] for r in data['tier'])==data['overall'][key]==sum(r[key] for r in data['classes'])==sum(r[key] for r in data['direction'] if r['summary_scope']=='ALL_TIERS'),'Class/direction/tier conservation failure')
    for t in read(out('TABLES.json')):
        actual=rows(t['path']);need(len(actual)==len(t['rows']),'Output row count mismatch')
        for a,e in zip(actual,t['rows']):
            for k in t['columns']:
                value=e.get(k,'')
                equal=(a[k]=='' if value is None else float(a[k])==value if isinstance(value,float) else a[k]==str(value))
                need(equal,'CSV value round-trip mismatch: '+Path(t['path']).name+' '+k)
    need(read(out('ARTIFACT_VALIDATION.json'))['exact_roundtrips']==6,'Artifact authoring checks incomplete')
    protected=read(out('SOURCE_INTEGRITY_BEFORE.json'));changed=[]
    for path,before in protected.items():
        if fp(Path(path))!=before:changed.append(path)
    need(not changed,'Existing source changed: '+str(changed))
    outcomes=rows(out('CASE_OUTCOMES.csv'));literal={r['case_id']:r for r in rows(HUMAN)}
    for r in outcomes:
        source=literal[r['case_id']]
        need(r['human_decision']==source['decision'] and all(r[k]==source[k] for k in ['reviewer_name','short_reason','optional_notes','reviewed_at']),'Original human literal changed')
    integrity=f'''# Analysis integrity

**PASS — analysis-only, original decisions authoritative.** Created 2026-10-26, Asia/Singapore. This status is technical validation, not a positive finding for Cleanlab.

- Sole human source: `{HUMAN}`; SHA-256 `{sha(HUMAN)}`. The similarly named Downloads export has identical SHA-256 and is not a second reviewer/submission. No previous 75-case/dashboard outcomes are used.
- 30 reviewed rows; 30 unique case IDs; every frozen case exactly once; zero unknown/unmatched IDs, duplicate rows or invalid decisions. Reviewer name `yc` is nonblank in all 30 rows.
- Literal four-value decision vocabulary checked. Decision field used without reinterpreting comments. All reasons, notes, names and timestamps are preserved byte-for-value after CSV parsing, including trailing spaces. Required reason placeholders/missing values: {len(validation['required_reason_weaknesses'])}. All 30 optional notes are blank; `n`/`N/A` would count as no additional note, never as a changed decision.
- All immutable fields actually exported (case_id, sample_id, candidate_class) match the original public cases. No direction field was exported, so direction is recovered from frozen metadata and checked against candidate membership in original GIVEN labels. Every public CSV column also matches its frozen prepared/selection metadata, using exact numeric values for CSV numeric serialization (25 and 25.0 are equivalent), not silent source edits. Reviewer text is compared literally. This cannot independently prove which fields a reviewer historically viewed.
- Reviewer export contains no tier, frac_noise, ranking, score, probability or fold fields. These are added ONLY to new coordinator-only analysis tables after the user's explicit completion/unblinding authorization. Original visible files remain unaltered. Historical reviewer access before completion cannot be retrospectively proven by CSV schema alone.
- Hidden/public/audit/selection joins are one-to-one. Video, parent session, source frame, target UUID, anchor time and bbox metadata agree across frozen source tables and the official-training population. Candidate index uses corrected raw/model 0..22; class 0 is moving. No label correction is inferred.
- Saved binary masks independently checked at sample/class coordinates: Tier A = flagged .25; Tier B = flagged .50 and not .25; Tier C = flagged 1.00 and not .50. All saved masks are nested. A/B/C each have ten cases; all three pairwise intersections are empty. Original support eligibility, per-class score, OOF probability and producing fold match their saved arrays/tables. No masks or tiers changed.
- {len(protected)} pre-existing input/media/model/cache/audit/raw-data files checked before/after using SHA-256, size and nanosecond mtime; changed files: 0. This includes original review export, template, visible/hidden CSVs, selection/audit records, context videos/anchors, ChimpACT source files, prior Cleanlab/OOF/features and canonical annotation tables. Older human-review files were hash-protected only, not read as evidence.
- All six output CSVs passed Artifact Tool value round trips and independent Python CSV comparisons, including blank/undefined precision semantics. Aggregations were independently recalculated from an unchanged fresh read of the completed human source. No significance tests, new thresholds or probability calibration.
- No annotations/labels/source splits/decisions/OOF predictions changed. No model inference/retraining, OOF fitting, feature extraction, main Cleanlab pipeline, target-attribution experiment or review-media generation executed. The unfinished handoff packaging workflow was not resumed.

## Scope limitations

The earlier review setup's final verification report is absent from the current experiment directory; this analysis does not fabricate a historical setup PASS. The present checks establish current metadata/array consistency and byte preservation, not an independent visual readjudication of target actions or proof of historical blinding. No original review media was regenerated or judged again. The single human reviewer is the evidence source; terse affirmative comments do not independently establish every temporal/role condition.
'''
    with out('ANALYSIS_INTEGRITY.md').open('x',encoding='utf-8') as f:f.write(integrity)
    write_report(data,fresh)
    save('ANALYSIS_PROVENANCE.json',dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),validation=validation,source_files_modified=0,protected_input_count=len(protected),source_snapshot_sha256=sha(out('SOURCE_INTEGRITY_BEFORE.json')),new_output_directory=str(ROOT),classification=data['result'],all_original_human_literals_preserved=True,annotations_modified=False,model_or_oof_or_cleanlab_rerun=False,media_regenerated=False,cohort_changed=False,tiers_changed=False,hypothesis_tests_performed=False,threshold_selected=False,coordinator_only=True,output_sha256={p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and p.name!='ANALYSIS_PROVENANCE.json'},self_hash_note='Provenance excluded from own hash map to avoid circularity'))
    print('PASS\n\nreview cases: 30\n')
    for r in data['tier']:
        print(f"Tier {r['tier']}:\ncorrect {r['flag_correct']}\nincorrect {r['flag_incorrect']}\nambiguous {r['ambiguous']}\ninsufficient {r['insufficient_visual_evidence']}\nmanual precision {percentage(r['manual_precision'])}\n")
    print('missing-positive cases: '+str(sum(r['direction']=='MISSING_POSITIVE' for r in fresh)))
    print('question-existing-positive cases: '+str(sum(r['direction']=='QUESTION_EXISTING_POSITIVE' for r in fresh)))
    print('\ntier overlap violations: 0\ninvalid decisions: 0\nunmatched case IDs: 0\n\nresult:\n'+data['result']+'\n\nreport:\n'+str(ROOT/'MANUAL_PRECISION_REPORT.md')+'\n\njoined hidden results:\n'+str(ROOT/'REVIEW_JOINED_HIDDEN.csv'))

def write_report(data,joined):
    tiercols=[('tier','Tier'),('reviewed_count','Reviewed'),('flag_correct','FLAG_CORRECT'),('flag_incorrect','FLAG_INCORRECT'),('ambiguous','AMBIGUOUS'),('insufficient_visual_evidence','Insufficient'),('binary_adjudicated_count','Binary denominator'),('manual_precision','Manual precision')]
    dircols=[('direction','Direction')]+tiercols[1:]
    crosscols=[('tier','Tier')]+dircols
    classcols=[('candidate_class','Candidate class')]+tiercols[1:]+[('tiers_represented','Tiers')]
    scorecols=[('human_decision','Decision'),('case_count','N'),('minimum_score','Minimum'),('median_score','Median'),('mean_score','Mean'),('maximum_score','Maximum')]
    correct=[r for r in joined if r['human_decision']=='FLAG_CORRECT']
    text=f'''# ChimpACT Cleanlab manual precision / retention-band validation

**EXPLORATORY. Integrity PASS; result NON_MONOTONIC.** One reviewer (`yc`), 30 completed blinded sample × native-class reviews. A=10.00% (1/10), B=11.11% (1/9), C=0.00% (0/10). This batch does **not** establish that stricter Cleanlab selection reliably orders human-confirmed issues.

## 1. Inputs and integrity

The preferred completed `../HUMAN_REVIEW_COMPLETED.csv` is the sole human-outcome source. Its 30 unique IDs, exact candidate/sample matches, allowed decisions, nonblank reviewer names and non-placeholder reasons pass validation. The blank original `../review.csv`, original public cases, hidden metadata, selection audit, source annotations and all earlier artifacts remain unchanged. Downloads holds a byte-identical export, not additional independent evidence. No earlier manual-review/dashboard decision was used. See [ANALYSIS_INTEGRITY.md](ANALYSIS_INTEGRITY.md) and the source hashes/provenance for exact coverage.

The decision field is authoritative. Notes/comments are not converted into decisions or corrected labels. Literal name/reason/notes/timestamps, including trailing whitespace, remain in coordinator-only [CASE_OUTCOMES.csv](CASE_OUTCOMES.csv) and [REVIEW_JOINED_HIDDEN.csv](REVIEW_JOINED_HIDDEN.csv). All optional notes are blank; zero required reasons are placeholder `n`/missing. Most explanations are brief label-validity statements, not independent demonstrations of every ethogram/temporal condition. No comments are silently strengthened.

The export has no tier/score/probability fields. Their absence is consistent with the blinded workflow, but historical access to hidden files cannot be independently proven from an export. The initial setup's final verification artifact is absent; current frozen-metadata/array consistency and preservation checks pass, not a fabricated historical setup verification. Media was neither regenerated nor independently re-adjudicated in this analysis.

## 2. Frozen cohort and tier definitions

Thirty different stable sample/class pairs, 30 source videos, 30 target UUIDs, **19 parent sessions**, and 16 candidate classes. Each band contains six QUESTION_EXISTING_POSITIVE and four MISSING_POSITIVE cases. The original nonrandom, diversity-constrained cohort is retained; only presentation order was seeded/randomised at setup. Ten distinct candidate classes appear per band, and class composition differs across bands. Parent sessions/UUIDs are not verified independent biological episodes.

The original saved `prune_by_noise_rate` masks define **disjoint sample-class issue-set retention bands**, NOT probability thresholds:

- **A / STRONG**: flagged at frac_noise=0.25.
- **B / MEDIUM**: flagged at 0.50 but not 0.25.
- **C / WEAK**: flagged at 1.00 but not 0.50.

Full saved masks are nested; each selected membership agrees with the original arrays. All three pairwise cohort intersections are zero. A/B/C each retain exactly ten selected cases. Supported candidate indices use corrected raw ID = model index 0..22; moving remains class 0. Existing multilabel per-class Cleanlab 2.9.0 self_confidence scores are reused without adjustment. Lower scores mean more suspicious **to that model/method**, not greater human-confirmed error probability. No Cleanlab API, model, feature extraction or OOF fit is rerun, and no retention fraction is chosen operationally.

## 3. Main tier results

{md_table(data['tier'],tiercols)}

`manual_precision = FLAG_CORRECT / (FLAG_CORRECT + FLAG_INCORRECT)`. AMBIGUOUS/INSUFFICIENT_VISUAL_EVIDENCE are excluded from that denominator and reported separately. No zero-denominator precision is replaced by zero; it would be undefined/blank. A, B and C ambiguous rates are 0%, 10% and 0%; all insufficient-evidence rates are 0%.

Across the whole selected batch there are **2 FLAG_CORRECT, 27 FLAG_INCORRECT, 1 AMBIGUOUS, 0 INSUFFICIENT_VISUAL_EVIDENCE**: overall manual precision **2/29 = 6.90%**. This is a selected-review yield, not an annotation-error prevalence.

**Observed order is B (11.11%) > A (10.00%) > C (0%).** Therefore the literal monotonic A>B>C pattern is absent. A and B each have one FLAG_CORRECT out of ten presented cases; their 1.11-percentage-point precision difference arises solely because B has one excluded ambiguity. Do not present that tiny denominator-induced reversal as proof B is superior. C has no confirmed issues in ten adjudicated cases, not evidence its population precision is exactly zero.

## 4. Direction results

{md_table([r for r in data['direction'] if r['summary_scope']=='ALL_TIERS'],dircols)}

For MISSING_POSITIVE, FLAG_CORRECT means the reviewer agrees the assessed candidate is genuinely missing. For QUESTION_EXISTING_POSITIVE it means the reviewer agrees the given positive is invalid. FLAG_INCORRECT preserves the original assessed label state in each respective direction. These meanings are not inverted.

{md_table([r for r in data['direction'] if r['summary_scope']=='TIER_DIRECTION'],crosscols)}

Both human-confirmed issues are **missing moving**: case_016 (B, given solitary object playing) and case_030 (A, given eating). The reviewer writes that both the given act and moving are present. All 18 questioned-existing-positive flags are rejected by this reviewer. That is evidence about these exact reviewed flags, not proof all existing positives are correct or all absent labels are exhaustive.

## 5. Candidate-class results

{md_table(data['classes'],classcols)}

Every class has only one or two reviewed cases. **TINY class counts; no class-specific performance claim is supported.** CLASS_RESULTS.csv additionally records directions represented and uncertainty rates. The two moving cases account for all FLAG_CORRECT outcomes, and **Tier C contains no moving candidate**. Thus observed cross-tier yield is confounded by candidate-class mix; this batch cannot isolate a causal effect of stricter retention. Many class pairs share the same decision in their two represented bands, rather than demonstrating a strength gradient within class.

## 6. Semantic observations grounded in the actual comments

These descriptions do not replace decisions, prove model-error mechanisms or create relabelling/co-occurrence rules.

| Pattern | Actual cases and comments | Bounded interpretation |
|---|---|---|
| Sleeping / resting | case_003 (B, missing resting given sleeping) is AMBIGUOUS: reviewer explicitly mentions inconsistent co-labelling. case_010 (C, missing resting given sleeping/being groomed) is FLAG_INCORRECT, with closed eyes/sleeping cited. case_002/006 reject questioning given sleeping. | One explicit policy ambiguity and one explicit absence judgement. Do not turn either into a universal sleeping/resting inheritance or exclusion rule. |
| Social playing / solitary object playing | case_013 (A) and case_023 (C) reject missing solitary-object play when playing is given. Comments refer to playing with another chimp, and playing/touching remaining valid. | These comments support social-vs-object-play distinction in those two cases, not a blanket exclusivity policy. |
| Social contact / touching | case_011 retains given touching; case_018 rejects adding touching, reason `not touching`; case_023 says playing/touching are valid for its separate object-play question. | Different assessed states, not evidence that touching must always be added to or removed from social acts. The comments do not establish a recurring residual-contact cause. |
| Manipulation / eating | case_015 retains given manipulation; case_025 rejects absent manipulation; case_004/012 retain eating. | No reviewed reason explicitly attributes these to the same-act eating/manipulation exclusion. That specific false-alarm mechanism is **not established** by this batch. |
| Carrying / being carried and travel roles | case_001 retains being carried; case_005 retains carrying; case_026 rejects missing climbing and says being carried is correct; case_027 rejects climbing and describes moving/manipulation of a net. | Role/act distinctions are explicitly mentioned in the climbing rejections. This does not prove a target-attribution defect or a general carrier/passenger confusion rate. |
| Missing horizontal travel alongside another act | case_016 and case_030 are the only FLAG_CORRECT outcomes; comments support moving alongside object play/eating respectively. | Human-supported omissions for these two reviewed pairs only; no new labels are written or automatically added to similar samples. |
| Temporal criteria / visibility | No decision is INSUFFICIENT_VISUAL_EVIDENCE and no comment explicitly attributes an outcome to inadequate localisation/context. Transport comments affirm validity but do not enumerate >2 steps. | Do not invent recurring visibility or temporal-evidence failure. No independently established episode count, step count or visual ground truth is inferred from terse comments. |

case_017's reason `playing, not embracing` does not specify which playing subtype is meant; the original decision remains FLAG_INCORRECT for missing embracing. It is not silently converted into a playing-label correction.

## 7. Hidden quality-score relationship

[CASE_OUTCOMES.csv](CASE_OUTCOMES.csv) is the complete case_id/tier/class/direction/score/decision table, sorted by per-class quality ascending (then case ID). All additional provenance is retained there or in REVIEW_JOINED_HIDDEN.csv. These are coordinator-only, not replacements for reviewer-visible files.

{md_table(data['quality'],scorecols)}

Both FLAG_CORRECT scores are {correct[0]['case_id']}={correct[0]['quality_score']:.10g} and {correct[1]['case_id']}={correct[1]['quality_score']:.10g}. The single lowest score is case_021 (grooming, approximately 4.25e-8), yet its flag is FLAG_INCORRECT. Rejections occur at very low scores as well as higher scores. The mean and median comparisons do not tell the same simple story: the two positives' mean is below the rejection mean, while their median is above the rejection median. With only two positives and mixed classes/directions, there is no convincing consistent cross-case lower-score/higher-confirmation gradient demonstrated here. No correlation, significance claim, optimized cutoff, new threshold or calibration fit is reported. Score differences can reflect class/polarity/model reliability, not only annotation quality.

## 8. Interpretation and limitations

**NON_MONOTONIC / EXPLORATORY.** The stricter bands are not reliably ordering human-confirmed issues in this small sample. A/B yield is low and almost equal; C yielded none. That leaves open whether larger, class-balanced independent validation could establish review-ranking value. It does not validate a particular frac_noise setting for automatic correction.

This experiment does **not** estimate ChimpACT's dataset-wide annotation error rate, biological truth for every behaviour, Cleanlab's global accuracy, classifier accuracy, probability calibration, or a validated automatic label-correction threshold. It evaluates only whether stronger flagged sample-class pairs appear more useful for prioritising human review than weaker flagged pairs in this selected cohort.

Limitations: ten cases/band, 29 binary decisions total, only two confirmed flags (both moving), one reviewer, single-/two-case class cells, differing class mix, dependence within 19 recording sessions, nonrandom purposive sampling, incomplete retrospective verification of blinding, sparse native-box temporal coverage, and brief comments. Repeated parent recordings do not establish independent biological episodes. No hypothesis tests or precision confidence claims are needed for this tiny comparison. Uncertainty is not counted as a Cleanlab failure; only one policy-ambiguous case occurred, so there is no evidence that **many** ambiguous/insufficient decisions dominate this particular batch.

## 9. Conclusion and recommended next stage

Do **not** use this result to automatically correct annotations, operationalise a score/retention cutoff, or claim Cleanlab is a reliable cleaner. Preserve the current artifacts. Treat the two moving nominations and all other outcomes as bounded human evidence; investigate class/semantic/model-reliability composition before relying on score strength operationally. Any later methodological validation should be class/direction-aware, independently adjudicated and session-aware, with a protocol approved before inspecting outcomes. That is a recommendation only, not a new review/training request performed now.

After the project owner reviews this report, the separately authorised development stage may consume **FINAL_MAPPING_V1 -> harmonised positive targets -> known-label/availability masks -> combined training index -> integrity validation**. It must preserve source annotations, distinguish UNKNOWN from NEGATIVE, keep conditional/excluded mappings separate, and must not silently incorporate these Cleanlab suggestions as corrected labels. **No harmonisation, target generation, masks, combined index or training is started here.**
'''
    with out('MANUAL_PRECISION_REPORT.md').open('x',encoding='utf-8') as f:f.write(text)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','verify']);a=p.parse_args();{'prepare':prepare,'verify':verify}[a.stage]()
