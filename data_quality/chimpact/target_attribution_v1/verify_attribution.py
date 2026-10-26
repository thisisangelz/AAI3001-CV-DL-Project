"""Independent arithmetic, replay, media and preservation checks; no encoder."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode=True
import cv2
import numpy as np
import torch
from tqdm import tqdm
import diagnose_attribution as d
import summarize_attribution as summary


def main():
    torch.set_num_threads(2)
    s=d.read_json(d.ROOT/'selection.json');cases=s['cases']
    ids=[c['sample_id'] for c in cases]
    audit=d.rows(d.ROOT/'IDENTITY_ALIGNMENT_AUDIT.csv')
    results=d.rows(d.ROOT/'PERTURBATION_RESULTS.csv')
    aggregates=d.rows(d.ROOT/'ATTRIBUTION_SUMMARY.csv')
    reviews=d.rows(d.ROOT/'VISUAL_REVIEW_SUBSET.csv')
    features=d.load_pt(d.ROOT/'experimental_features.pt')
    probs=np.load(d.ROOT/'experimental_probabilities.npy')
    coverage=d.read_json(d.ROOT/'bbox_coverage.json')
    gate=d.read_json(d.ROOT/'baseline_reproduction.json')
    computed=d.read_json(d.ROOT/'computed_results.json')
    before=d.read_json(d.ROOT/'source_integrity_before.json')
    checks={}
    def check(name,test):
        d.require(test,name)
        checks[name]='PASS';print('PASS:',name,flush=True)
    check('40 unique official-training identities, all alignment PASS',len(ids)==len(set(ids))==40 and len(audit)==40 and all(r['identity_alignment_status']=='PASS' for r in audit))
    check('Feature/variant/class dimensions and ordered IDs',features['sample_ids']==ids and features['variants']==d.VARIANTS and features['features'].shape==(40,3,1024) and probs.shape==(40,3,23) and np.isfinite(probs).all() and torch.isfinite(features['features']).all())
    check('Baseline gates all pass, source precision matched',all(g['baseline_reproduction_status']=='PASS' for g in gate) and sum(g['precision']=='FP16' for g in gate)==35 and sum(g['precision']=='FP32' for g in gate)==5)
    max_replay_error=0.0
    for fold in range(4):
        cp=d.load_pt(d.OOF/f'fold_artifacts/fold_{fold}/head.pt');model=d.head_from(cp)
        positions=[i for i,c in enumerate(cases) if int(c['held_out_fold'])==fold]
        for i in positions:
            check_id=ids[i]
            d.require(check_id in cp['held_out_sample_ids'] and check_id not in cp['train_sample_ids'],'Fold sample leakage')
        with torch.inference_mode():
            value=torch.sigmoid(model(features['features'][positions].reshape(-1,1024))).numpy().reshape(len(positions),3,23)
        max_replay_error=max(max_replay_error,float(np.max(np.abs(value-probs[positions]))))
    check('Independent CPU producing-head replay for all 120 features',max_replay_error<2e-6)
    check('All 920 sample-class CSV rows match exact probabilities and deltas',len(results)==920)
    for i,c in enumerate(cases):
        rs=results[i*23:(i+1)*23]
        for j,r in enumerate(rs):
            d.require(r['sample_id']==c['sample_id'] and int(r['class_id'])==j and r['action_name']==s['class_names'][j],'Per-class CSV identity')
            for field,v in [('baseline_probability',probs[i,0,j]),('tight_probability',probs[i,1,j]),('other_chimps_blurred_probability',probs[i,2,j]),('delta_tight',probs[i,0,j]-probs[i,1,j]),('delta_other_blur',probs[i,0,j]-probs[i,2,j])]:
                d.require(abs(float(r[field])-float(v))<1e-12,'CSV arithmetic: '+field)
            expected=json.loads(c['given_labels'])
            d.require((r['is_given_positive'].lower()=='true') == (s['class_names'][j] in expected),'Given-positive CSV mask')
    check('Candidate and given-positive summary denominators/quantiles/bands',len(aggregates)==46)
    for a in aggregates:
        role=a['role'];scope=a['scope'];group=a['group'];field=a['intervention']
        rs=[r for r in results if r['is_assessed_candidate'].lower()=='true'] if role=='candidate' else [r for r in results if r['is_given_positive'].lower()=='true']
        if scope in {'candidate_class','given_class'}:rs=[r for r in rs if r['action_name']==group]
        if scope=='candidate_family':rs=[r for r in rs if (r['candidate_class'] in summary.SOCIAL)==(group=='social_role')]
        if scope=='moving_target_polarity':rs=[r for r in rs if r['candidate_class']=='moving' and (r['is_given_positive'].lower()=='true')==(group=='given_positive')]
        values=np.array([float(r[field]) for r in rs])
        d.require(len(rs)==int(a['n_pairs']),'Summary denominator mismatch')
        d.require(abs(float(a['mean_delta'])-float(values.mean()))<1e-12,'Summary mean')
        d.require(abs(float(a['median_delta'])-float(np.median(values)))<1e-12,'Summary median')
        for band in d.BANDS:
            key=str(band).replace('.','p')
            d.require(int(a['n_probability_drop_ge_'+key])==int((values>=band).sum()),'Summary drop band mismatch')
            d.require(int(a['n_probability_rise_ge_'+key])==int((values<=-band).sum()),'Summary rise band mismatch')
    check('Native coverage source indices, target protection and unknown-frame skip',all(c['target_pixels_unchanged'] and c['outside_other_bbox_pixels_unchanged'] and c['native_annotation_slots']==2 for c in coverage))
    for c,cov in zip(cases,coverage):
        expected=d.sample_centered_frame_indices(cov['frame_count'],int(c['anchor_frame']),16,64)
        d.require(expected==cov['sampled_frame_indices'],'Temporal window mismatch')
        native=d.Native(Path(c['video_filename']).stem)
        for m in cov['frame_details']:
            d.require(m['native_annotation_frame']==(m['source_frame'] in native.frame_images),'Native-frame coverage mismatch')
            d.require(m['target_verified']==(len(native.target(m['source_frame'],c['chimp_track_id']))==1),'Target coverage mismatch')
            if not m['target_verified']:
                d.require(m['changed_crop_pixels']==m['eligible_mask_pixels']==0,'Unverified target frame was blurred')
    untouched=[i for i,c in enumerate(coverage) if c['input_blur_identical_to_baseline']]
    check('11 no-op controls reproduce features/probabilities bitwise',len(untouched)==11 and all(torch.equal(features['features'][i,0],features['features'][i,2]) and np.array_equal(probs[i,0],probs[i,2]) for i in untouched))
    known_index=ids.index(d.KNOWN_ID)
    check('Known case correctly marked no-op / insufficient coverage',known_index in untouched and computed['cases'][known_index]['interpretation']=='INSUFFICIENT_BBOX_COVERAGE')
    # Recompute known variant arrays to validate pixel/crop claims, without encoder.
    variants,known_meta=d.make_variants(cases[known_index])
    check('Known no-op is exact RGB equality, not just saturated logits',np.array_equal(variants[0],variants[2]) and known_meta['changed_input_pixel_fraction']==0)
    top={r['sample_id'] for r in sorted(computed['cases'],key=lambda x:(-x['delta_other_blur'],x['sample_id']))[:10]}
    check('Ten largest signed blur deltas, shuffled without changing membership',len(reviews)==10 and {r['sample_id'] for r in reviews}==top)
    check('Human decisions remain blank; reviewer subset has no scores',all(not r[k] for r in reviews for k in ['target_behaviour_candidate_present','another_chimp_performs_candidate','reviewer_notes']) and not any(any(t in k.lower() for t in ['probability','score','priority','rank','delta']) for k in reviews[0]))
    manifest=d.read_json(d.ROOT/'media_verification.json')
    for item in tqdm(manifest,desc='Independent full video decode',unit='clip'):
        p=d.ROOT/item['path'];cap=cv2.VideoCapture(str(p));count=0
        d.require(cap.isOpened(),'Cannot open review clip')
        while True:
            ok,frame=cap.read()
            if not ok:break
            d.require(frame is not None and frame.shape[2]==3,'Bad review frame');count+=1
        cap.release();d.require(count==16,'Expected exactly 16 model slots')
    check('13 H264 comparison clips decode all 208 frames',len(manifest)==13)
    images=list((d.ROOT/'review_examples').rglob('*.jpg'))
    check('All 12 score-blinded review/known anchor/contact images open',len(images)==12 and all(cv2.imread(str(p)) is not None for p in images))
    full=d.load_pt(d.OOF/'features/full_training_features_v1.pt')
    check('Full feature-index metadata fingerprint unchanged',full['feature_index_sha256']==d.sha(d.OOF/'features/feature_index.csv'))
    prov=d.read_json(d.OOF/'features/fp16_v1/feature_provenance.json')
    check('Full frozen-feature provenance config unchanged',prov['config']==d.read_json(d.OOF/'features/fp16_v1/extraction_config.json'))
    del full
    changed=[];after={}
    for source,old in tqdm(before.items(),desc='Verify protected sources',unit='file'):
        p=Path(source)
        if not p.is_file():changed.append(dict(path=source,reason='missing'));continue
        st=p.stat();current=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=d.sha(p));after[source]=current
        if current!=old:changed.append(dict(path=source,reason='size/mtime/hash differs',before=old,after=current))
    d.write_json('source_integrity_after.json',dict(files_checked=len(before),changed=changed,all_sources_unchanged=not changed))
    check('All protected original dataset/features/heads/OOF/Cleanlab/human-review/dashboard files unchanged',not changed)
    check('Frozen encoder state unchanged',d.read_json(d.ROOT/'runtime.json')['encoder_state_sha256_before']==d.read_json(d.ROOT/'runtime.json')['encoder_state_sha256_after'])
    outputs={str(p.relative_to(d.ROOT)).replace('\\','/'):{'sha256':d.sha(p),'bytes':p.stat().st_size} for p in d.ROOT.rglob('*') if p.is_file() and p.name!='provenance.json'}
    try:git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=d.PROJECT,text=True).strip()
    except Exception:git_revision='UNAVAILABLE'
    d.write_json('provenance.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),status='PASS',
        recommendation='INCONCLUSIVE',identity_mismatches=0,identity_unverifiable=0,diagnostic_cases=40,
        baseline_reproduction_failures=0,context_sensitive_cases=computed['context_sensitive_cases'],
        non_target_leakage_candidates=computed['non_target_leakage_candidates'],inconclusive_primary_cases=computed['inconclusive_cases'],
        substantive_leakage_confirmations=0,human_review_outcomes_supplied=False,
        policy=s['policy'],case_ids=ids,class_names=s['class_names'],
        runtime=d.read_json(d.ROOT/'runtime.json'),git_revision=git_revision,
        independent_cpu_head_replay_max_abs=max_replay_error,protected_source_files=len(before),
        source_snapshot_before='source_integrity_before.json',source_integrity_after='source_integrity_after.json',
        checks=checks,outputs=outputs,output_fingerprint_note='Self-reference provenance.json excluded from own output hash map',
        write_scope=str(d.ROOT),read_only_inputs=True,no_model_training=True,no_cleanlab_run=True,
        native_frame_contract='Raw image filename ordinal * 10 = source frame; image_id is global identifier',
        class_namespace='raw r = model column r; action_list ID r+1; multi-label display list ordering is not semantic',
        development_validation_notes='Before inference, local diagnostic comparator was corrected to use native ordinal*10 frames and set-equivalent multi-label lists. Cohort membership did not change. No source pipeline repair was needed.',
        interpretation_limit='Three weak directional nominations include very small effects and do not confirm leakage. All 40 have sparse bbox coverage; known case C is a no-op. Overall attribution verdict INCONCLUSIVE.'))
    print('FINAL PASS:',len(checks),'checks;',len(before),'original files unchanged',flush=True)


if __name__=='__main__':main()
