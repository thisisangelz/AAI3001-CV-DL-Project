"""Separate diagnostic layer over immutable ChimpACT masks. Never runs a model."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import subprocess
import sys
import numpy as np

sys.dont_write_bytecode = True
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PROJECT=BASE.parents[1]
OOF=BASE/'full_oof_v1'
OLD=BASE/'cleanlab_v1'
DIAG=BASE/'cleanlab_threshold_diagnostic_v1'
CO=BASE/'label_cooccurrence_v1'
BUILD=Path(r'C:\Users\user\.codex\visualizations\2026\10\07\01a116e1-26ac-7411-ad7a-2a89786d2bd9\mapping_review_v2_build\ethogram_build')
SOURCE='https://arxiv.org/html/2310.16447v1#A1.T1'
GRID=[(a,l) for a in (.75,.80,.85) for l in (2.,3.,5.)]
REFERENCE=(.80,3.)
FRACTIONS=['1p0','0p5','0p25']
PRIORITIES=['HIGH','MEDIUM','LOW','SEMANTIC_FALSE_ALARM_CANDIDATE','UNSUPPORTED']
PAIRS=[(10,20),(19,20),(7,20),(8,20),(17,20),(5,6),(3,2),(19,0),(15,0),(1,0)]
NORMAL='NORMAL_CLEANLAB_DISAGREEMENT'
CANDIDATE='LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM'
CONFLICT='EXPLICIT_ETHOGRAM_CONFLICT'
TEMPORAL='REQUIRES_TEMPORAL_REVIEW'
UNRESOLVED='UNRESOLVED'
WEAK='WEAK_MODEL_EVIDENCE'
UNSUPPORTED='INSUFFICIENT_CLASS_SUPPORT'
DEFS=['Self-initiated horizontal travel.','Self-initiated vertical travel.','Staying stationary.','Rest with closed eyes.','Non-social, non-purposeful object exploration.','Food processing or consumption.','Inanimate-object handling except eating.','Cleaning another chimp.','Receiving cleaning.','Agonistic acts toward another chimp.','Arm-based hug, distinct from transport.','Requesting another chimp\'s food/object.','Receiving that request.','Acquiring another chimp\'s possession.','Having a possession taken.','Transporting another chimp beyond two steps.','Receiving such transport.','Female breastfeeding a young chimp with nipple contact.','Young chimp receiving breastfeeding with nipple contact.','Friendly, teasing or mock-fighting social contact.','Bodily contact outside the other social categories.','Male penile erection.','Male dominance display, directed or undirected.']

def log(x):print(x,flush=True)
def need(ok,msg):
    if not ok:raise AssertionError(msg)
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fp(path):
    s=path.stat();return dict(size_bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(path))
def save_build(name,data):
    BUILD.mkdir(parents=True,exist_ok=True)
    (BUILD/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def load_build(name):return json.loads((BUILD/name).read_text(encoding='utf-8'))
def destination(name):
    p=(ROOT/name).resolve()
    need(p.parent==ROOT.resolve() and not p.exists(),f'Refusing overwrite/unsafe output: {p}')
    return p
def num(x):return float(x) if x!='' else None
def grid_id(a,l):return f'AUC_{a:.2f}_LIFT_{l:g}'

def semantic(labels,j,given):
    """Hypotheses only. No inference of missing ground-truth labels."""
    s=set(labels)
    specific=s.intersection(range(7,20))
    if j==20 and specific:
        if not given:return CANDIDATE,'R_TOUCH_RESIDUAL','EXPLICIT_ETHOGRAM_RULE',sorted(specific),'Same-contact residual-category confusion is possible; a separate act/partner remains unresolved.'
        return CONFLICT,'R_TOUCH_RESIDUAL','EXPLICIT_ETHOGRAM_RULE',sorted(specific),'Potential definition tension only IF the co-labels describe the same contact; distinct contacts/partners may be valid.'
    if j in range(7,20) and given and 20 in s:
        return CONFLICT,'R_TOUCH_RESIDUAL','EXPLICIT_ETHOGRAM_RULE',[20],'Potential same-contact residual-category tension, not proof either native label is wrong.'
    if j==6 and 5 in s:
        return (CONFLICT if given else CANDIDATE),'R_EATING_EXCLUDED','EXPLICIT_ETHOGRAM_RULE',[5],'Food-processing act is excluded from object-manipulation coding; separate concurrent non-eating handling is unresolved.'
    if j==5 and given and 6 in s:
        return CONFLICT,'R_EATING_EXCLUDED','EXPLICIT_ETHOGRAM_RULE',[6],'Same-act definition tension only; do not impose global sample-level exclusivity.'
    if (j==2 and 3 in s) or (j==3 and 2 in s):
        return UNRESOLVED,'R_SLEEP_REST_CODING','UNRESOLVED',sorted(s.intersection({2,3})), 'Conceptual overlap does not document mandatory parent-label inheritance or global exclusion.'
    if (j==0 and 1 in s) or (j==1 and 0 in s):
        return TEMPORAL,'R_HORIZONTAL_VERTICAL','UNRESOLVED',sorted(s.intersection({0,1})),'Separate horizontal/vertical components and transitions require context; zero observed co-labels is not a prohibition.'
    if (j==0 and 19 in s) or (j==19 and 0 in s):
        return TEMPORAL,'R_PLAY_TRAVEL','UNRESOLVED',sorted(s.intersection({0,19})),'Social play need not imply horizontal travel; actual simultaneous travel must be reviewed.'
    if (j==0 and 15 in s) or (j==15 and 0 in s):
        return TEMPORAL,'R_CARRY_TRAVEL','EXPLICIT_ETHOGRAM_RULE',sorted(s.intersection({0,15})),'Paper permits carrying+moving; centre-frame self-travel and the >2-step carrying episode still need context.'
    if (j==10 and 15 in s) or (j==15 and 10 in s):
        return (CONFLICT if given else TEMPORAL),'R_EMBRACE_CARRY_DISTINCTION','EXPLICIT_ETHOGRAM_RULE',sorted(s.intersection({10,15})),'Hugging and transport must be distinguished for the same act; no global pair exclusion follows.'
    if j in {3,15,16}:
        return TEMPORAL,'R_TEMPORAL_CRITERION','EXPLICIT_ETHOGRAM_RULE',[],'Eyes/episode context or >2 steps cannot be established from a binary disagreement.'
    if j in {4,5,6,7,8,9,10,11,12,13,14,17,18,19,20,22}:
        return NORMAL,'R_NATIVE_SCOPE_ROLE','EXPLICIT_ETHOGRAM_RULE',[],'Check native role/intent/act definition during review; no special pair conflict established by existing labels.'
    return NORMAL,'R_NO_PAIR_RULE','UNRESOLVED',[],'No applicable explicit co-coding rule; retain as ordinary model/annotation disagreement.'

def rank_pass(metric,a,l):
    return metric['auroc'] is not None and metric['average_precision'] is not None and metric['auroc']>=a and metric['ap_prevalence_lift']>=l
def evidence(global_m,fold_m,a,l):
    if not rank_pass(global_m,a,l) or not rank_pass(fold_m,a,l):return 'WEAK_OR_UNRESOLVED_RANK_EVIDENCE'
    if global_m['brier_skill_vs_constant']>0 and fold_m['brier_skill_vs_constant']>0:return 'RANK_AND_BRIER_SKILL_SUPPORTED'
    return 'RANKING_ONLY_CALIBRATION_CAUTION'
def priority(supported,sem,ev):
    if not supported:return 'UNSUPPORTED'
    if sem==CANDIDATE:return 'SEMANTIC_FALSE_ALARM_CANDIDATE'
    if ev=='WEAK_OR_UNRESOLVED_RANK_EVIDENCE':return 'LOW'
    if sem in {CONFLICT,TEMPORAL,UNRESOLVED}:return 'MEDIUM'
    return 'HIGH' if ev=='RANK_AND_BRIER_SKILL_SUPPORTED' else 'MEDIUM'

def independent_metrics(y,p):
    """NumPy tie-aware AP/AUC plus identical 10-bin ECE and Brier reference."""
    p=p.astype(np.float64); y=y.astype(np.int64)
    n=len(y); pos=int(y.sum()); prev=float(y.mean())
    auc=ap=None
    if pos:
        order=np.argsort(-p,kind='stable'); sp=p[order]; sy=y[order]
        ends=np.r_[np.flatnonzero(np.diff(sp)),n-1]
        tp=np.cumsum(sy)[ends]; sizes=ends+1
        ap=float(np.sum(np.diff(np.r_[0,tp])*(tp/sizes))/pos)
    if 0<pos<n:
        # Integrate grouped ROC points, counting tied positive/negative pairs as 1/2.
        neg=sizes-tp
        xx=np.r_[0,neg]/(n-pos); yy=np.r_[0,tp]/pos
        auc=float(np.sum((xx[1:]-xx[:-1])*(yy[1:]+yy[:-1])/2))
    brier=float(np.mean((p-y)**2)); ref=prev*(1-prev)
    bins=np.minimum((p*10).astype(int),9); ece=0.
    for b in range(10):
        m=bins==b
        if m.any():ece+=float(m.mean()*abs(p[m].mean()-y[m].mean()))
    return dict(auroc=auc,average_precision=ap,label_prevalence=prev,ap_prevalence_lift=ap/prev if pos else None,brier=brier,brier_skill_vs_constant=1-brier/ref if 0<pos<n else None,ece_10_equal_width=ece)

def protected_paths():
    paths=set()
    for d in [OLD,DIAG,CO,BASE/'cleanlab_validation_v1',PROJECT/'data/ChimpACT_release_v1/labels']:
        paths.update(p for p in d.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    # Predictions, corrected targets, fold/checkpoint metadata: no feature tensor is loaded.
    paths.update(p for p in OOF.rglob('*') if p.is_file() and 'features' not in p.relative_to(OOF).parts and 'gpu_benchmark_fp16_v1' not in p.parts and '__pycache__' not in p.parts)
    paths.update([BASE/'LABEL_COOCCURRENCE_REPORT.md',PROJECT/'CHIMPACT_ANNOTATION_REVIEW_GUIDE.md',PROJECT/'data/ChimpACT_release_v1/action_list.txt'])
    return sorted(paths)

def table(name,records):
    need(records,f'Empty table {name}')
    file=BUILD/(name+'.jsonl')
    with file.open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(list(r.values()),ensure_ascii=False,allow_nan=False)+'\n')
    return dict(name=name,columns=list(records[0]),rows=len(records),input_jsonl=str(file),output=str(ROOT/name))

def prepare():
    need(not any(ROOT.glob('*.csv')) and not (ROOT/'provenance.json').exists(),'Existing diagnostic outputs present; do not overwrite')
    BUILD.mkdir(parents=True,exist_ok=True)
    log('Fingerprinting immutable source annotations, OOF/masks/results and existing human-review files (hashes only; no review outcomes read).')
    before={str(p):fp(p) for p in protected_paths()}
    save_build('protected_before.json',before)
    rows=read(OOF/'corrected_targets_full_v1.csv'); pop=read(OOF/'official_training_population.csv'); folds=read(OOF/'oof_fold_assignment.csv')
    names=json.loads((OOF/'class_order_v1.json').read_text())['class_names']
    need(len(rows)==len(pop)==len(folds)==44668 and len(names)==23 and names[0]=='moving','Population/class inventory mismatch')
    ids=[r['sample_id'] for r in rows]
    need(len(set(ids))==44668 and ids==[r['sample_id'] for r in pop]==[r['sample_id'] for r in folds],'Ordered sample IDs misaligned')
    y=np.zeros((44668,23),dtype=np.int64); sessions=np.array([r['session_id'] for r in rows]); fold_ids=np.array([int(f['held_out_fold']) for f in folds])
    raw_cache={}
    for i,r in enumerate(rows):
        labels=json.loads(r['raw_behavior_ids'])
        need(sorted(set(labels))==json.loads(r['corrected_model_indices']) and [names[j] for j in sorted(set(labels))]==json.loads(r['corrected_action_names']),'Corrected raw/model/name mapping mismatch')
        path=r['source_annotation']
        if path not in raw_cache:raw_cache[path]=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        ann=raw_cache[path]['annotations'][int(r['raw_annotation_position'])]
        need(ann['behaviors']==labels and str(ann['id'])==r['raw_annotation_id'] and ann['bbox_id_ori']==r['chimp_id'],'Raw annotation pointer mismatch')
        y[i,labels]=1
    need(y[:,0].sum()==2640 and int((y.sum(axis=1)==0).sum())==2,'Historical indexing regression')
    p=np.load(OOF/'oof_pred_probs_full_v1.npy',allow_pickle=False)
    support=np.load(OOF/'oof_class_supported_mask.npy',allow_pickle=False)
    has_examples=np.load(OOF/'oof_class_has_training_examples_mask.npy',allow_pickle=False)
    raw=np.load(OLD/'raw_issue_mask.npy',allow_pickle=False)
    quality=np.load(OLD/'per_class_quality_scores.npy',allow_pickle=False)
    need(all(a.shape==y.shape for a in [p,support,has_examples,raw,quality]),'Array shape mismatch')
    need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid OOF probabilities')
    need(np.array_equal(raw&support,np.load(OLD/'eligible_issue_mask.npy',allow_pickle=False)),'Original eligibility mismatch')
    masks={f:np.load(DIAG/f'variant_masks/prune_by_noise_rate_frac_{f}.npy',allow_pickle=False) for f in FRACTIONS}
    need(np.array_equal(masks['1p0'],raw),'Saved default mask differs from original')
    for f,m in masks.items():
        need(np.array_equal(m,np.load(DIAG/f'variant_masks/both_frac_{f}.npy',allow_pickle=False)),f'Filter agreement changed for {f}')
        need(not (m&~raw).any(),'Sensitivity contains flags outside original mask; unique-pair table would omit them')
    need(not(masks['0p25']&~masks['0p5']).any(),'Masks not nested')
    by_fold={(int(r['fold']),int(r['model_class_index'])):r for r in read(OOF/'fold_class_support.csv')}
    pos_sessions=[len(set(sessions[y[:,j]==1])) for j in range(23)]
    for f in range(4):
        train=fold_ids!=f; held=~train
        for j in range(23):
            positives=int(y[train,j].sum()); ps=len(set(sessions[train&(y[:,j]==1)])); negatives=int(train.sum())-positives
            expected=ps>=3 and negatives>0
            need(np.all(support[held,j]==expected) and np.all(has_examples[held,j]==(positives>0 and negatives>0)),'Support mask differs from rebuilt fold support')
            need(int(by_fold[(f,j)]['positive_training_sessions'])==ps,'Positive session metadata mismatch')
    # Independently recheck published co-occurrence counts, not predictions.
    pair_rows=read(CO/'all_pairs_long.csv'); pairs={}
    joint=y.T@y
    for r in pair_rows:
        a,b=int(r['first_raw_id']),int(r['second_raw_id'])
        need(int(r['both_count'])==joint[a,b] and int(r['first_total'])==y[:,a].sum(),'Co-occurrence evidence mismatch')
        pairs[(a,b)]=r
    metric_rows=read(DIAG/'oof_discrimination_calibration_by_class_and_fold.csv')
    metrics={}
    for r in metric_rows:
        f,j=r['fold'],int(r['class_index']); take=np.ones(len(y),bool) if f=='ALL' else fold_ids==int(f)
        values=independent_metrics(y[take,j],p[take,j])
        for k,v in values.items():
            previous=num(r[k]);need((v is None and previous is None) or (v is not None and previous is not None and abs(v-previous)<1e-8),f'Existing metric recheck failed {f}/{j}/{k}: {v} vs {previous}')
        metrics[(f,j)]={**r,**{k:num(r[k]) for k in ['auroc','average_precision','label_prevalence','ap_prevalence_lift','brier','brier_skill_vs_constant','ece_10_equal_width']}}
    need(len(metrics)==115,'Expected pooled plus four folds for every class')
    rankings={(r['sample_id'],int(r['class_index'])):r for r in read(OLD/'cleanlab_class_issue_ranking.csv')}
    ii,jj=np.nonzero(raw);need(len(ii)==67530 and int(raw.any(axis=1).sum())==35195,'Unexpected original raw counts')
    need(len(rankings)==len(ii),'Original class ranking is incomplete')
    log('Integrity PASS: all 44,668 raw targets and ordered IDs, 23 native columns, three immutable masks, fold-support masks and 115 discrimination/calibration rows verified.')
    rule_rows=[]
    exclusions={4:'Non-social and non-goal-directed criteria.',6:'Eating excluded for the coded act.',10:'Do not confuse the coded embrace with carrying.',20:'Residual: contact must not fit the preceding social categories.'}
    inclusions={0:'Horizontal self-travel.',1:'Vertical self-travel.',2:'Stationary posture.',3:'Eyes closed while resting.',4:'Object exploration; non-social; non-goal-directed.',5:'Food consumption/processing.',6:'Physical inanimate-object interaction by hands, feet or mouth; excludes eating.',7:'Provider cleans another chimp.',8:'Recipient receives cleaning.',9:'Agonistic act directed at another chimp.',10:'Embrace using arms.',11:'Requester role.',12:'Requested-from role.',13:'Acquires another chimp\'s object; resistance not required.',14:'Loses possession to another chimp.',15:'Carrier role; transport >2 steps; usual ages are examples, not requirements.',16:'Passenger role; transport >2 steps; usual ages are examples, not requirements.',17:'Female provider; infant/juvenile recipient; nipple contact.',18:'Infant/juvenile recipient; female provider; nipple contact.',19:'Friendly/teasing/mock-fighting physical interaction with another individual.',20:'Body contact with another chimp, outside prior social categories.',21:'Male with erect penis.',22:'Male dominance display; typical piloerection/erection/object strikes are not independent mandatory sublabels.'}
    for j,name in enumerate(names):
        selected=[pairs[(a,b)] for a,b in PAIRS if j in (a,b)]
        top=sorted((r for (a,b),r in pairs.items() if a==j and b!=j and int(r['both_count'])>0),key=lambda r:-int(r['both_count']))[:2]
        known=[dict(partner=r['second_action'],both=int(r['both_count']),conditional_percent=r['conditional_second_given_first_percent'],sessions=int(r['parent_sessions_both']),evidence_type='STATISTICAL_ASSOCIATION_ONLY') for r in top]
        if j in {0,15}:known.append(dict(partner='carrying' if j==0 else 'moving',evidence_type='EXPLICIT_ETHOGRAM_RULE',meaning='Section 3.3 permits concurrent coding; does not require it'))
        rule_rows.append(dict(class_id=j,raw_id=j,model_class_index=j,action_list_id=j+1,action_name=name,official_definition=DEFS[j],source_url=SOURCE,explicit_inclusion_rules=inclusions[j],explicit_exclusion_rules=exclusions.get(j,'No additional pairwise exclusion stated; do not infer one.'),definition_evidence_type='EXPLICIT_ETHOGRAM_RULE',residual_category_status='EXPLICIT_RESIDUAL_SOCIAL_CONTACT' if j==20 else 'NO_EXPLICIT_RESIDUAL_DEFINITION',known_overlap_relationships=json.dumps(known),observed_dataset_conventions=json.dumps([dict(first=r['first_action'],second=r['second_action'],both=int(r['both_count']),first_only=int(r['first_without_second_count']),conditional_percent=r['conditional_second_given_first_percent'],sessions=int(r['parent_sessions_both']),evidence_type='OBSERVED_DATASET_CONVENTION') for r in selected]),unsupported_inconclusive_relationships='UNRESOLVED: co-coding act/partner scope, temporal alignment and any unstated label inheritance. Zero joint counts never establish impossibility.'))
    class_rows=[]
    for j,name in enumerate(names):
        for f in ['ALL','0','1','2','3']:
            m=metrics[(f,j)]; elig=bool(np.all(support[:,j])) if f=='ALL' else bool(np.all(support[fold_ids==int(f),j]))
            out=dict(fold=f,class_id=j,action_name=name,support_status=m['support_status'],evidence_eligible=elig,samples=int(m['samples']),positives=int(m['positives']),positive_sessions=pos_sessions[j] if f=='ALL' else int(by_fold[(int(f),j)]['positive_held_out_sessions']),positive_training_sessions_min=min(int(by_fold[(q,j)]['positive_training_sessions']) for q in range(4)) if f=='ALL' else int(by_fold[(int(f),j)]['positive_training_sessions']),auroc=m['auroc'] if m['auroc'] is not None else '',average_precision=m['average_precision'] if m['average_precision'] is not None else '',prevalence=m['label_prevalence'],ap_prevalence_lift=m['ap_prevalence_lift'] if m['ap_prevalence_lift'] is not None else '',ece=m['ece_10_equal_width'],brier=m['brier'],brier_skill=m['brier_skill_vs_constant'] if m['brier_skill_vs_constant'] is not None else '',pooled_reference_rank_pass=rank_pass(metrics[('ALL',j)],*REFERENCE),reference_evidence_tier=evidence(metrics[('ALL',j)],m,*REFERENCE) if elig else 'INSUFFICIENT_CLASS_SUPPORT',metric_source='existing_oof_diagnostic_independently_verified',ece_used_as_gate=False)
            for a,l in GRID:out[grid_id(a,l)]=evidence(metrics[('ALL',j)],m,a,l) if elig else 'INSUFFICIENT_CLASS_SUPPORT'
            class_rows.append(out)
    flags=[]
    for n,(i,j) in enumerate(zip(ii,jj)):
        i,j=int(i),int(j);r=rows[i]; given=int(y[i,j]); f=int(fold_ids[i]); eligible=bool(support[i,j]); m=metrics[('ALL',j)]; fm=metrics[(str(f),j)]
        labels=json.loads(r['raw_behavior_ids']); sem,rule,etype,relevant,explanation=semantic(labels,j,given)
        ev=evidence(m,fm,*REFERENCE) if eligible else UNSUPPORTED
        interpretation=UNSUPPORTED if not eligible else sem if sem!=NORMAL else WEAK if ev=='WEAK_OR_UNRESOLVED_RANK_EVIDENCE' else NORMAL
        ranking=rankings[(ids[i],j)]
        need(int(ranking['given_target'])==given and abs(float(ranking['oof_probability'])-float(p[i,j]))<1e-12 and abs(float(ranking['cleanlab_issue_score'])-float(quality[i,j]))<1e-12,'Original ranking/quality metadata mismatch')
        flags.append(dict(sample_id=ids[i],sample_row=i,class_id=j,action_name=names[j],given_label_state=given,oof_probability=float(p[i,j]),cleanlab_flag=True,cleanlab_quality_score=float(quality[i,j]),cleanlab_original_pair_rank=int(ranking['rank']),support_status=by_fold[(f,j)]['support_status'],support_eligible=eligible,has_positive_negative_training_examples=bool(has_examples[i,j]),held_out_fold=f,positive_training_sessions=int(by_fold[(f,j)]['positive_training_sessions']),positive_sessions_overall=pos_sessions[j],class_ap=m['average_precision'] if m['average_precision'] is not None else '',class_prevalence=m['label_prevalence'],ap_prevalence_lift=m['ap_prevalence_lift'] if m['ap_prevalence_lift'] is not None else '',class_auroc=m['auroc'] if m['auroc'] is not None else '',class_ece=m['ece_10_equal_width'],class_brier_skill=m['brier_skill_vs_constant'] if m['brier_skill_vs_constant'] is not None else '',producing_fold_ap=fm['average_precision'] if fm['average_precision'] is not None else '',producing_fold_auroc=fm['auroc'] if fm['auroc'] is not None else '',producing_fold_ap_prevalence_lift=fm['ap_prevalence_lift'] if fm['ap_prevalence_lift'] is not None else '',producing_fold_brier_skill=fm['brier_skill_vs_constant'] if fm['brier_skill_vs_constant'] is not None else '',original_labels=json.dumps([names[k] for k in labels]),original_label_indices=json.dumps(labels),relevant_existing_labels=json.dumps([names[k] for k in relevant]),applicable_semantic_rule=rule,semantic_evidence_type=etype,semantic_interpretation=sem,rule_aware_interpretation=interpretation,interpretation_reason=explanation,reference_reliability_tier=ev,reference_priority=priority(eligible,sem,ev),reliability_reference_scenario=grid_id(*REFERENCE),flag_frac_noise_1p0=True,flag_frac_noise_0p5=bool(masks['0p5'][i,j]),flag_frac_noise_0p25=bool(masks['0p25'][i,j]),video=r['video'],centre_frame=int(r['frame_index']),chimp_id=r['chimp_id'],parent_session=r['session_id'],confirmed_annotation_error=False))
        if (n+1)%20000==0:log(f'Rule-aware diagnostic attribution: {n+1}/{len(ii)} original sample/class flags')
    counts=[];summary=[];grid_summary=[]
    # Store complete zero cells too; stages classify all evidence without deleting masks.
    for frac in FRACTIONS:
        active=np.array([bool(masks[frac][i,j]) for i,j in zip(ii,jj)])
        elig=np.array([r['support_eligible'] for r in flags]); sem=np.array([r['semantic_interpretation'] for r in flags]); classes=np.array(jj); si=np.array(ii)
        def count_row(take,stage,category='ALL',grid='',class_id='ALL'):
            ix=np.flatnonzero(take); unique=np.unique(si[ix]); given=y[ii[ix],jj[ix]] if len(ix) else np.array([])
            return dict(frac_noise=float(frac.replace('p','.')),filter_by='prune_by_noise_rate',stage=stage,category=category,reliability_scenario=grid,class_id=class_id,action_name='ALL' if class_id=='ALL' else names[class_id],flagged_pairs=len(ix),unique_samples=len(unique),parent_sessions=len(set(sessions[unique])),given_positive_pairs=int(given.sum()),given_absence_pairs=len(ix)-int(given.sum()),diagnostic_only=True)
        for cls in ['ALL']+list(range(23)):
            cm=np.ones(len(flags),bool) if cls=='ALL' else classes==cls
            counts.append(count_row(active&cm,'A_RAW',class_id=cls))
            counts.append(count_row(active&elig&cm,'B_SUPPORT_ELIGIBLE',class_id=cls))
            counts.append(count_row(active&elig&(sem!=CANDIDATE)&cm,'C_NON_SEMANTIC_CANDIDATE',class_id=cls))
            for category in [NORMAL,CANDIDATE,CONFLICT,TEMPORAL,UNRESOLVED]:counts.append(count_row(active&elig&(sem==category)&cm,'C_SEMANTIC_CLASSIFICATION',category,class_id=cls))
        for a,l in GRID:
            evidence_rows=[evidence(metrics[('ALL',int(j))],metrics[(str(int(fold_ids[i])),int(j))],a,l) if support[i,j] else UNSUPPORTED for i,j in zip(ii,jj)]
            ev=np.array(evidence_rows)
            pr=np.array([priority(flags[k]['support_eligible'],flags[k]['semantic_interpretation'],evidence_rows[k]) for k in range(len(flags))])
            for category in PRIORITIES:counts.append(count_row(active&(pr==category),'D_REVIEW_PRIORITY',category,grid_id(a,l)))
            for tier in ['WEAK_OR_UNRESOLVED_RANK_EVIDENCE','RANKING_ONLY_CALIBRATION_CAUTION','RANK_AND_BRIER_SKILL_SUPPORTED']:
                counts.append(count_row(active&elig&(ev==tier),'D_MODEL_RELIABILITY_CLASSIFICATION',tier,grid_id(a,l)))
            if (a,l)==REFERENCE:
                for cls in range(23):
                    for category in PRIORITIES:counts.append(count_row(active&(classes==cls)&(pr==category),'D_REVIEW_PRIORITY',category,grid_id(a,l),cls))
            rankadequate=ev!='WEAK_OR_UNRESOLVED_RANK_EVIDENCE'
            counts.append(count_row(active&elig&(sem!=CANDIDATE)&rankadequate,'D_RANK_EVIDENCE_AFTER_C',grid=grid_id(a,l)))
            counts.append(count_row(active&elig&(sem!=CANDIDATE)&(ev=='RANK_AND_BRIER_SKILL_SUPPORTED'),'D_BRIER_SKILL_AFTER_C',grid=grid_id(a,l)))
            gr=dict(frac_noise=float(frac.replace('p','.')),scenario=grid_id(a,l),**{cat:int((active&(pr==cat)).sum()) for cat in PRIORITIES})
            grid_summary.append(gr)
            if (a,l)==REFERENCE:summary.append(gr)
    # New review order, but original Cleanlab rank remains separately untouched.
    order={p:i for i,p in enumerate(PRIORITIES)}
    sorted_flags=sorted(flags,key=lambda r:(order[r['reference_priority']],r['cleanlab_quality_score'],r['sample_id'],r['class_id']))
    priorities=[]
    for n,r in enumerate(sorted_flags,1):
        priorities.append(dict(rule_aware_review_order=n,sample_id=r['sample_id'],class_id=r['class_id'],action_name=r['action_name'],priority=r['reference_priority'],rule_aware_interpretation=r['rule_aware_interpretation'],semantic_rule=r['applicable_semantic_rule'],semantic_interpretation=r['semantic_interpretation'],support_status=r['support_status'],model_evidence_tier=r['reference_reliability_tier'],cleanlab_quality_score=r['cleanlab_quality_score'],original_cleanlab_pair_rank=r['cleanlab_original_pair_rank'],flag_frac_noise_1p0=True,flag_frac_noise_0p5=r['flag_frac_noise_0p5'],flag_frac_noise_0p25=r['flag_frac_noise_0p25'],illustrative_reliability_scenario=grid_id(*REFERENCE),parent_session=r['parent_session'],no_automatic_correction=True))
    for result in summary:need(sum(result[c] for c in PRIORITIES)==int(masks[str(result['frac_noise']).replace('.','p')].sum()),'Priority partition incomplete')
    # Reproducible policy tests guard against accidental zero-count exclusions.
    need(semantic([19],20,0)[0]==CANDIDATE,'Residual-touch test failed')
    need(semantic([5],6,0)[0]==CANDIDATE,'Food-handling scope test failed')
    need(semantic([3],2,0)[0]==UNRESOLVED,'Sleeping parent inheritance invented')
    need(semantic([1],0,0)[0]==TEMPORAL,'Zero co-occurrence converted into hard exclusion')
    need(semantic([15],0,0)[0]==TEMPORAL,'Carrying moving must remain allowed')
    need(priority(False,CANDIDATE,'RANK_AND_BRIER_SKILL_SUPPORTED')=='UNSUPPORTED','Support precedence failed')
    for flag in flags:
        flag.pop('confirmed_annotation_error')
        flag['annotation_error_verdict']='NOT_ADJUDICATED_BY_THIS_DIAGNOSTIC'
    manifests=[table('ETHOGRAM_RULE_TABLE.csv',rule_rows),table('RULE_AWARE_FLAGS.csv',flags),table('CLASS_RELIABILITY.csv',class_rows),table('RULE_AWARE_FLAG_COUNTS.csv',counts),table('REVIEW_PRIORITY.csv',priorities)]
    save_build('table_manifest.json',manifests)
    examples={}
    example_groups=defaultdict(list)
    for r in flags:
        example_groups[r['applicable_semantic_rule']+' / '+r['semantic_interpretation']].append(r)
        if r['rule_aware_interpretation'] in {WEAK,UNSUPPORTED}:
            example_groups['EVIDENCE / '+r['rule_aware_interpretation']].append(r)
    for rule,group in example_groups.items():
        candidates=sorted(group,key=lambda r:r['cleanlab_original_pair_rank'])
        chosen=[];used=set()
        for r in candidates:
            if r['parent_session'] in used:continue
            chosen.append(r);used.add(r['parent_session'])
            if len(chosen)==3:break
        examples[rule]=chosen
    save_build('summary.json',dict(summary=summary,grid_summary=grid_summary,examples=examples,metrics=class_rows,pairs=[pairs[q] for q in PAIRS],raw_samples=35195,raw_pairs=67530,protected_count=len(before),original_mask_sha256=sha(OLD/'raw_issue_mask.npy'),semantic_rule_counts=dict(Counter(r['applicable_semantic_rule'] for r in flags)),semantic_candidates_by_rule=dict(Counter(r['applicable_semantic_rule'] for r in flags if r['reference_priority']=='SEMANTIC_FALSE_ALARM_CANDIDATE')),unique_semantic_samples=len({r['sample_id'] for r in flags if r['reference_priority']=='SEMANTIC_FALSE_ALARM_CANDIDATE'}),weak_classes=[names[j] for j in range(23) if support[:,j].any() and not rank_pass(metrics[('ALL',j)],*REFERENCE)],rank_classes=[names[j] for j in range(23) if support[:,j].any() and rank_pass(metrics[('ALL',j)],*REFERENCE)],positive_brier_classes=[names[j] for j in range(23) if support[:,j].any() and metrics[('ALL',j)]['brier_skill_vs_constant']>0]))
    log('Diagnostic calculations and policy tests PASS. Preparing only new flat CSV outputs; original masks and predictions have not been written.')

def finish():
    s=load_build('summary.json'); manifest=load_build('table_manifest.json');before=load_build('protected_before.json')
    names=json.loads((OOF/'class_order_v1.json').read_text())['class_names']
    probabilities=np.load(OOF/'oof_pred_probs_full_v1.npy',allow_pickle=False)
    targets=read(OOF/'corrected_targets_full_v1.csv')
    folds=read(OOF/'oof_fold_assignment.csv')
    session_folds=defaultdict(set)
    with (OOF/'oof_predictions_full_v1.csv').open(encoding='utf-8-sig',newline='') as stream:
        for i,(prediction,target,fold) in enumerate(zip(csv.DictReader(stream),targets,folds,strict=True)):
            need(prediction['sample_id']==target['sample_id']==fold['sample_id'] and prediction['session_id']==target['session_id']==fold['session_id'] and prediction['held_out_fold']==fold['held_out_fold'],'Prediction CSV row/metadata alignment failed')
            need(np.array_equal(np.array([float(prediction['prob_'+name]) for name in names]),probabilities[i,:].astype(np.float64)),'Prediction CSV/NPY probability alignment failed')
            session_folds[target['session_id']].add(fold['held_out_fold'])
    need(len(session_folds)==19 and all(len(v)==1 for v in session_folds.values()),'A parent session spans multiple held-out folds')
    log('Independent full-row probability CSV/NPY alignment and parent-session separation PASS.')
    # Independent saved-CSV verification against every serialized row (including precision).
    for t in manifest:
        with Path(t['output']).open(encoding='utf-8-sig',newline='') as f,Path(t['input_jsonl']).open(encoding='utf-8') as expected:
            reader=csv.DictReader(f);need(reader.fieldnames==t['columns'],'CSV schema mismatch')
            n=0
            for actual,line in zip(reader,expected,strict=True):
                for col,value in zip(t['columns'],json.loads(line),strict=True):
                    if isinstance(value,bool):need(actual[col]==str(value).lower(),'CSV boolean mismatch')
                    elif isinstance(value,(int,float)):need(float(actual[col])==value,'CSV numeric mismatch')
                    else:need(actual[col]==value,'CSV string mismatch')
                n+=1
            need(n==t['rows'],'CSV row count mismatch')
        log(f'Saved CSV round-trip PASS: {t["name"]} ({t["rows"]:,} rows)')
    for n,(path,expected) in enumerate(before.items(),1):
        need(fp(Path(path))==expected,f'Immutable input changed: {path}')
        if n%500==0:log(f'Immutable-source hash verification: {n}/{len(before)}')
    r=s['summary'][0];semantic_count=r['SEMANTIC_FALSE_ALARM_CANDIDATE']
    text=['# ChimpACT ethogram-aware Cleanlab diagnostic','', '**PASS. Diagnostic classifications only. No labels, probabilities, splits, masks, previous priorities or human decisions were edited.**','',
    '## 1. What is and is not established','',
    f"The immutable default contains **{s['raw_pairs']:,} sample/class flags** across **{s['raw_samples']:,} unique training samples**. These are different units. The separate conservative semantic screen identifies **{semantic_count:,} eligible flags in {s['unique_semantic_samples']:,} unique samples** as semantic-overlap false-alarm **candidates**, not confirmed causes. **The actual number caused by annotation-policy disagreement is not identifiable without human temporal/partner adjudication.** This count is neither an error estimate nor an annotation-noise rate.",
    '', 'The five review-priority categories form a partition of all original flagged pairs, including unsupported pairs. They are not a replacement Cleanlab mask. No LOW or semantic-candidate row is deleted. Probabilities are never used as ground truth.', '',
    '## 2. Inputs, indexing and preservation','',
    '44,668 official-training chimp/frame observations, 127 clips, 19 parent sessions and 23 native classes. Raw r = model column r (0..22); action_list.txt ID = r+1. Raw moving=0 survives in 2,640 samples; only two raw samples have no annotated action. Every corrected target was rechecked against its raw JSON pointer. Ordered IDs, fold-support masks, saved variant masks and all 115 existing pooled/fold metric rows were independently checked. No feature tensors, backbone, classifier, Cleanlab API, calibrator or videos were executed/loaded. Feature/probability extraction and OOF fitting were not rerun. Human-review files were fingerprinted only; decisions were not interpreted.', '',
    'Original method is Cleanlab 2.9.0, one-vs-rest multilabel prune_by_noise_rate, frac_noise 1.0, min_examples_per_class 1, internally estimated confident joints, n_jobs=1. It uses class-specific confident thresholds saved in the preceding diagnostic, not a new common probability cutoff. Saved masks at 0.5/0.25 are reused exactly. Saved both-filter masks are bitwise identical at each fraction; this is verified rather than treated as independent evidence. Quality scores/ranks are the existing per-class self-confidence scores/ranks. This layer does not estimate a new confident joint or select a new threshold.', '',
    '## 3. Rule evidence and exact semantic logic','',
    f'[Official Appendix A.1 Table A1]({SOURCE}) supplies the native meanings. [Section 3.3](https://arxiv.org/html/2310.16447v1#S3.SS3) permits multiple simultaneous labels and explicitly illustrates carrying with moving. The existing [co-occurrence report](../LABEL_COOCCURRENCE_REPORT.md) supplies annotation counts, not additional biological prohibitions. ETHOGRAM_RULE_TABLE.csv contains all 23 definitions, native/raw/action-list namespaces, role/condition constraints, residual status and separately typed observations. Definitions are concise paraphrases.', '',
    '- **EXPLICIT_ETHOGRAM_RULE:** touching is a residual social-contact code, object manipulation excludes the eating act, embracing must be distinguished from carrying, and carrying/being-carried use a >2-step criterion. Provider/receiver roles remain distinct. These constrain a coded act, not all simultaneous contacts, partners or temporal phases.',
    '- **OBSERVED_DATASET_CONVENTION:** the ten requested joint-coding counts below describe this official-training population. They are never used as a gate, learned constraint or automatic missing-label rule.',
    '- **STATISTICAL_ASSOCIATION_ONLY:** other frequent co-label partners are reported descriptively in the rule table. Neither frequent nor absent co-coding proves annotation correctness.',
    '- **UNRESOLVED:** mandatory sleeping-to-resting inheritance, diagonal horizontal/vertical coding, multiple contacts/partners, and other undocumented co-label inheritance. These are not invented exclusions.', '',
    'Semantic screen is direction-sensitive. A given-absent touching flag with an already-given specific social action (native 7..19) is LIKELY_SEMANTIC_OVERLAP_FALSE_ALARM: generic contact evidence might be mistaken for a missing residual label. A given-absent manipulating-object flag alongside given eating is the analogous same-act exclusion candidate. Either can still involve a separate valid act; no label is filled/deleted. Existing positive touching+specific-social or eating+manipulation pairs are EXPLICIT_ETHOGRAM_CONFLICT hypotheses **conditional on the same act/partner**. This category name never establishes an actual annotation conflict or tells which label to change. Sleeping/resting is UNRESOLVED; playing/moving, carrying/moving and climbing/moving require temporal review. Existing embracing/carrying combinations require distinguishing the act. All other flags retain ordinary disagreement with class-specific native scope/role guidance. A flag in an unsupported class has primary interpretation INSUFFICIENT_CLASS_SUPPORT even if a semantic question is present.', '',
    '| First / second | Both | First without second | Second given first | Joint sessions |','| --- | ---: | ---: | ---: | ---: |']
    for q in s['pairs']:text.append(f"| {q['first_action']} / {q['second_action']} | {int(q['both_count']):,} | {int(q['first_without_second_count']):,} | {float(q['conditional_second_given_first_percent']):.4f}% | {q['parent_sessions_both']} |")
    text += ['', 'Zero eating/manipulation and climbing/moving co-occurrence is **not proof of biological incompatibility**. Touching/social pairs can refer to different acts/partners. Sleeping/resting has one co-label despite conceptual overlap; this is not an automatic omission error. Parent-session counts are not counts of independent behavioural episodes.', '',
    '## 4. Model-reliability layer and transparent sensitivity','',
    'CLASS_RELIABILITY.csv retains all 23 pooled rows plus four producing-fold rows per class (115 total): AUROC, AP, prevalence, AP/prevalence lift, 10-equal-width-bin ECE, Brier/skill, positive session support and all nine review-tier sensitivity classifications. Support eligibility is the existing producing-fold >=3 positive-training-session mask with negative examples; it is not a ground-truth label mask.', '',
    'No OOF probability threshold is introduced. Review-tier boundaries are explicitly exploratory: every cross-product AUROC >= {0.75,0.80,0.85} and AP/prevalence lift >= {2,3,5} is reported. The named **illustrative reference AUC_0.80_LIFT_3** is a transparent reporting convention, not an optimised or final operating choice. Ranking evidence must pass the chosen boundaries both pooled and in the producing fold. Undefined held-out discrimination fails the evidence gate conservatively without rewriting the original class-support mask. Brier skill >0 is the natural improvement-over-constant-prevalence reference, required both pooled and in the producing fold for the stronger tier. Negative Brier skill is a calibration caution, not proof that ranking is useless. ECE is descriptive only (small ECE for rare classes can be misleading). All scores are evaluated against existing annotations, not independently adjudicated truth.', '',
    f"Pooled reference ranking passes for: **{', '.join(s['rank_classes'])}**. These justify carefully targeted human review, not automated correction. Pooled Brier skill is positive for only **{', '.join(s['positive_brier_classes'])}**; a producing-fold failure can still reduce a flag's priority. **Pooled classes to deprioritise under this illustrative rule:** {', '.join(s['weak_classes'])}. Rare/absent unsupported classes remain UNSUPPORTED regardless of a seemingly good metric. Seven global support-ineligible classes are aggressing, begging, being begged from, taking object, losing object, erection and displaying.", '',
    'Priority precedence: (1) unsupported -> UNSUPPORTED; (2) supported explicit residual/eating-overlap candidate -> SEMANTIC_FALSE_ALARM_CANDIDATE; (3) weak/undefined pooled or producing-fold ranking -> LOW; (4) unresolved/conflict/temporal semantic question -> MEDIUM; (5) ordinary disagreement with rank and Brier-skill evidence -> HIGH; otherwise ranking-only evidence -> MEDIUM. Within each category use existing class quality ascending, then stable sample ID/class. No extra quality-score cutoff is selected. REVIEW_PRIORITY.csv preserves all pairs and all three mask-membership indicators. It is a diagnostic review proposal, not a replacement for existing/blinded review ordering.', '',
    '## 5. Sensitivity counts (sample/class pairs)','',
    'Stages: A = untouched raw mask. B = existing support-eligible pairs. C = B minus explicit-overlap candidates **as a diagnostic counterfactual only**; those candidates remain in every output. D = C with pooled and producing-fold ranking evidence under each exploratory boundary. Separate semantic categories, per-class counts, sample/session unions and all nine D scenarios are in RULE_AWARE_FLAG_COUNTS.csv. Sets in the funnel are nested, but their sample unions are not additive and do not estimate precision.', '',
    '| frac_noise | A raw | B eligible | C non-candidate | D reference rank-evidence | HIGH | MEDIUM | LOW | Semantic candidates | Unsupported |','| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    cc=read(ROOT/'RULE_AWARE_FLAG_COUNTS.csv')
    for q in s['summary']:
        def c(stage):return next(int(x['flagged_pairs']) for x in cc if float(x['frac_noise'])==q['frac_noise'] and x['stage']==stage and x['class_id']=='ALL' and (not x['reliability_scenario'] or x['reliability_scenario']==grid_id(*REFERENCE)))
        text.append(f"| {q['frac_noise']:g} | {c('A_RAW'):,} | {c('B_SUPPORT_ELIGIBLE'):,} | {c('C_NON_SEMANTIC_CANDIDATE'):,} | {c('D_RANK_EVIDENCE_AFTER_C'):,} | {q['HIGH']:,} | {q['MEDIUM']:,} | {q['LOW']:,} | {q['SEMANTIC_FALSE_ALARM_CANDIDATE']:,} | {q['UNSUPPORTED']:,} |")
    text += ['', 'At the reference boundary, HIGH+MEDIUM share changes from '+', '.join(f"{100*(q['HIGH']+q['MEDIUM'])/sum(q[c] for c in PRIORITIES):.2f}% at frac_noise={q['frac_noise']:g}" for q in s['summary'])+'. Semantic-candidate share changes from '+', '.join(f"{100*q['SEMANTIC_FALSE_ALARM_CANDIDATE']/sum(q[c] for c in PRIORITIES):.2f}%" for q in s['summary'])+'. These observable proxies do not show a monotonic improvement from lower fractions. They are not human-confirmed precision estimates. The conservative semantic candidate screen accounts for only a minority of the original pair flags; weak/uncertain model evidence remains a much larger diagnostic category.', '', '| frac_noise | Boundary | HIGH | MEDIUM | LOW | Semantic candidates | Unsupported |','| ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for q in s['grid_summary']:text.append(f"| {q['frac_noise']:g} | {q['scenario']} | {q['HIGH']:,} | {q['MEDIUM']:,} | {q['LOW']:,} | {q['SEMANTIC_FALSE_ALARM_CANDIDATE']:,} | {q['UNSUPPORTED']:,} |")
    text += ['', '## 6. Concrete examples (not adjudicated errors)','', 'Examples retain exact original labels and immutable class flags. Up to three different parent sessions per rule are shown, selected by original class-pair rank; a category with fewer sessions is not padded with adjacent frames. No video was rendered and no existing human decision was consulted.']
    for rule,examples in s['examples'].items():
        text += ['',f'### {rule}','']
        for e in examples:text += [f"- `{e['sample_id']}`. Given **{e['original_labels']}**; flagged **{e['action_name']}**, given={e['given_label_state']}, p={e['oof_probability']:.6g}, original pair rank={e['cleanlab_original_pair_rank']}. {e['semantic_interpretation']}; **{e['reference_priority']}** ({e['reference_reliability_tier']}). {e['interpretation_reason']}"]
    absent=set(['R_EATING_EXCLUDED','R_EMBRACE_CARRY_DISTINCTION'])-set(s['semantic_rule_counts'])
    if absent:text += ['', 'No observed flags activate these rule categories: '+', '.join(sorted(absent))+'. This absence is reported rather than inventing an example.']
    text += ['', '## 7. Explicit answers and next decision','',
    f"1. **Semantic-policy contribution:** {semantic_count:,} eligible raw flags ({100*semantic_count/s['raw_pairs']:.2f}% of all raw pairs) are conservative semantic-overlap candidates under the explicit same-act rules, with rule breakdown {s['semantic_candidates_by_rule']}. This is a screened hypothesis count, not how many were actually caused by policy. Actual semantic false-alarm frequency requires human adjudication. Other unresolved/temporal categories remain separate, not inflated into that total.",
    '2. **Reliable enough for manual review:** see the pooled ranking-pass classes above and producing-fold tiers in the CSVs. These have useful discrimination against current annotations under the named illustrative boundaries. Sleeping/embracing have the strongest pooled Brier-reference evidence, but context and fold-level checks still apply. No class has model-only evidence sufficient for automatic correction.',
    '3. **Weak classes:** the pooled weak list above and any producing-fold weak/undefined metrics are LOW, not discarded. Unsupported classes are separate. Do not equate lack of model evidence with clean annotations.',
    '4. **Does lower frac_noise improve candidate quality?** Fewer flags and a changed semantic/model-evidence composition are measurable in the tables. **Actual precision/quality improvement is undetermined:** no new blinded human outcomes were analysed. The three settings are nested subsets of one unchanged model/method, not independent validation. Lower counts or more HIGH-tier share alone cannot establish improvement, and no fraction is chosen.',
    '5. **Are custom Cleanlab thresholds necessary?** Not established by these diagnostics. The rule-aware layer separates coding-policy questions and weak evidence without changing thresholds. Persistent negative Brier skill and session/fold heterogeneity remain limitations. First adjudicate a blinded, session/episode-diverse sample and compare genuine confirmed-error rates, model errors and policy uncertainty. Only a later authorised study could justify threshold/calibration changes. This task selected none.', '',
    '## 8. Reproducibility and limitations','',
    f'provenance.json records all {len(before):,} protected SHA-256/size/mtime fingerprints, current Git revision, source URLs, exact rule/tier logic, mask counts, output hashes and verification gates. All existing protected inputs matched after CSV verification. Saved scripts generate new outputs only and refuse overwrite. CSVs were authored in bounded blocks using the bundled artifact tool, then independently round-tripped against every prepared row. No XLSX/web page was created.', '',
    'The original weighted-BCE sigmoids are not guaranteed calibrated posteriors. AP/AUROC measure agreement with potentially imperfect existing annotations; no model is an oracle. Parent sessions and adjacent samples are correlated; no i.i.d. significance intervals or independent-episode totals are fabricated. Multiact/multipartner information is absent from simple per-chimp class sets. Interpretation labels containing LIKELY or CONFLICT are review hypotheses, not observed ground-truth findings. Any confirmed-error count remains unavailable until actual independent review. Existing human-review outcomes and original annotation-policy guides remain unchanged. STOP: no corrections, threshold selection, removal or training.','']
    destination('CLEANLAB_ETHOGRAM_DIAGNOSTIC.md').write_text('\n'.join(text),encoding='utf-8')
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=PROJECT,capture_output=True,text=True,check=True).stdout.strip()
    provenance=dict(completed_utc=datetime.now(timezone.utc).isoformat(),diagnostic_only=True,git_revision=git,python=sys.version,numpy=np.__version__,official_source=SOURCE,official_source_read='Appendix A.1 Table A1 and Section 3.3; fetched with browser during this diagnostic',population=44668,native_index_contract='raw r = model r; action_list r+1',mask_policy='saved original + saved fraction 0.5/0.25 masks only; both-filter equality checked; never rerun Cleanlab',reference_boundary=grid_id(*REFERENCE),boundary_grid=[grid_id(*g) for g in GRID],reference_is_illustrative_not_final=True,priority_precedence=['support','explicit-overlap candidate','weak pooled/fold ranking','semantic temporal/unresolved/conflict','rank+Brier','ranking only'],inputs=before,source_hash_verification_passed=True,raw_pairs=s['raw_pairs'],raw_samples=s['raw_samples'],priority_summary=s['summary'],semantic_candidate_count=semantic_count,actual_semantic_false_alarm_count=None,actual_candidate_precision=None,source_mask_sha256=s['original_mask_sha256'],output_tables={t['name']:dict(rows=t['rows'],sha256=sha(Path(t['output']))) for t in manifest},report_sha256=sha(ROOT/'CLEANLAB_ETHOGRAM_DIAGNOSTIC.md'),analysis_script_sha256=sha(Path(__file__)),csv_authoring_script_sha256=sha(BUILD/'author_diagnostic_csvs.mjs'),validation_tests=['raw target reconstruction','ordered unique IDs','full probability CSV/NPY row alignment','19 session single-fold separation','fold-support reconstruction','115 independent AP/AUC/ECE/Brier metric checks','529 co-occurrence count checks','default mask equality','fraction nesting and both-filter equality','all original flagged pairs retained','score/rank/probability alignment','semantic policy no-hard-zero regression tests','all saved CSV row/cell round trips','protected source hash/size/mtime checks'])
    destination('provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False),encoding='utf-8')
    log(json.dumps(dict(status='PASS',raw_issue_pairs=s['raw_pairs'],raw_issue_samples=s['raw_samples'],reference_priority=r,semantic_candidate_pairs=semantic_count,report=str(ROOT/'CLEANLAB_ETHOGRAM_DIAGNOSTIC.md')),indent=2))

if __name__=='__main__':
    {'prepare':prepare,'finish':finish}[sys.argv[1]]()
