"""Post-human-review unblinding only. Refuses outcome analysis before decisions."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import numpy as np
from review_server import DECISIONS, read_csv


def wilson(successes, count, z=1.959963984540054):
    if count == 0:
        return None, None
    if not 0 <= successes <= count:
        raise ValueError("Invalid binomial counts")
    p = successes/count
    divisor = 1+z*z/count
    center = (p+z*z/(2*count))/divisor
    radius = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/divisor
    return max(0.,center-radius), min(1.,center+radius)


def validate_completion(decisions, manifest, allow_partial=False):
    ids = [r['sample_id'] for r in manifest]
    if len(decisions) != len(ids) or len({r['sample_id'] for r in decisions}) != len(ids) or {r['sample_id'] for r in decisions} != set(ids):
        raise ValueError("Decision/sample alignment failure")
    completed=[]
    for row in decisions:
        if row['review_decision']:
            if row['review_decision'] not in DECISIONS or not row['reviewer'].strip() or not row['updated_utc'].strip():
                raise ValueError("Decision lacks valid human reviewer/time/category")
            if row['review_decision']=='CONFIRMED_ERROR' and row['corrected_labels']=='':
                raise ValueError("Confirmed annotation error lacks explicit corrected labels")
            completed.append(row)
    if not completed:
        raise ValueError("No human decisions exist. No unblinding or outcome calculations performed.")
    if len(completed)!=len(ids) and not allow_partial:
        raise ValueError(f"Only {len(completed)}/{len(ids)} human decisions saved. Complete blinded review before unblinding.")
    return completed


def calculate(decisions, mapping, replicates=5000, seed=20261024):
    """Call only after completion gate. Tests use synthetic, non-dataset fixtures."""
    lookup={r['sample_id']:r for r in mapping}
    if len(lookup)!=len(mapping) or any(r['sample_id'] not in lookup for r in decisions):
        raise ValueError("Private mapping does not align")
    joined=[dict(lookup[r['sample_id']], **{k:v for k,v in r.items() if k!='sample_id'}) for r in decisions]
    resolved_categories={'CORRECT','CONFIRMED_ERROR','MODEL_ERROR'}
    sessions=sorted({r['session_id'] for r in joined})
    groups=sorted({r['group'] for r in mapping})
    rng=np.random.default_rng(seed)
    bootstrap={group:[] for group in groups}
    for _ in range(replicates):
        counts=Counter(rng.choice(sessions,size=len(sessions),replace=True).tolist())
        for group in groups:
            resolved=[r for r in joined if r['group']==group and r['review_decision'] in resolved_categories]
            denominator=sum(counts[r['session_id']] for r in resolved)
            numerator=sum(counts[r['session_id']] for r in resolved if r['review_decision']=='CONFIRMED_ERROR')
            if denominator:
                bootstrap[group].append(numerator/denominator)
    output=[]
    for group in groups:
        selected=[r for r in mapping if r['group']==group]
        reviewed=[r for r in joined if r['group']==group]
        counts=Counter(r['review_decision'] for r in reviewed)
        resolved=sum(counts[c] for c in resolved_categories)
        errors=counts['CONFIRMED_ERROR']
        low,high=wilson(errors,resolved)
        draws=bootstrap[group]
        b_low,b_high=(float(np.quantile(draws,.025)),float(np.quantile(draws,.975))) if draws else (None,None)
        uncertain=counts['AMBIGUOUS']+counts['INSUFFICIENT_CONTEXT']+counts['ANNOTATION_POLICY_UNCERTAIN']
        missing=len(selected)-len(reviewed)
        output.append(dict(group=group,selected_samples=len(selected),reviewed_samples=len(reviewed),missing_decisions=missing,
                           resolved_samples=resolved,confirmed_annotation_errors=errors,
                           correct_label_decisions=counts['CORRECT'],model_error_hypotheses=counts['MODEL_ERROR'],
                           ambiguous=counts['AMBIGUOUS'],insufficient_context=counts['INSUFFICIENT_CONTEXT'],
                           annotation_policy_uncertain=counts['ANNOTATION_POLICY_UNCERTAIN'],
                           confirmed_error_rate_resolved=errors/resolved if resolved else None,
                           wilson_95_low=low,wilson_95_high=high,
                           session_bootstrap_95_low=b_low,session_bootstrap_95_high=b_high,
                           valid_bootstrap_replicates=len(draws),
                           confirmed_errors_over_all_reviewed=errors/len(reviewed) if reviewed else None,
                           all_selected_error_lower_bound=errors/len(selected),
                           all_selected_error_upper_bound=(errors+uncertain+missing)/len(selected),
                           distinct_episode_proxies_reviewed=len({r['episode_proxy_id'] for r in reviewed}),
                           distinct_episode_proxies_resolved=len({r['episode_proxy_id'] for r in reviewed if r['review_decision'] in resolved_categories}),
                           parent_sessions_reviewed=len({r['session_id'] for r in reviewed})))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unblind-after-review',action='store_true')
    parser.add_argument('--allow-partial',action='store_true',help='Explicit exploratory partial unblinding; do not use during initial adjudication')
    parser.add_argument('--check-ready',action='store_true',help='Only count saved decisions, without loading private mapping or computing outcomes')
    args=parser.parse_args()
    decisions_digest=hashlib.sha256((ROOT/'review_decisions.csv').read_bytes()).hexdigest()
    decisions=read_csv(ROOT/'review_decisions.csv')
    if hashlib.sha256((ROOT/'review_decisions.csv').read_bytes()).hexdigest()!=decisions_digest:
        raise SystemExit('STOP: decisions changed while being read; stop reviewing before analysis.')
    manifest=read_csv(ROOT/'blinded_review_manifest.csv')
    if args.check_ready:
        count=sum(bool(r['review_decision']) for r in decisions)
        print(f"Saved human decisions: {count}/{len(manifest)}. No mapping loaded or outcomes calculated.")
        return
    if not args.unblind_after_review:
        raise SystemExit('STOP: --unblind-after-review is required; no private mapping read or outcomes calculated.')
    try:
        completed=validate_completion(decisions,manifest,args.allow_partial)
    except ValueError as error:
        raise SystemExit('STOP: '+str(error))
    setup=json.loads((ROOT/'setup_provenance.json').read_text())
    for filename in ('review_group_mapping.csv','blinded_review_manifest.csv'):
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()!=setup['output_sha256'][filename]:
            raise SystemExit('STOP: immutable validation mapping/manifest changed.')
    # Intentionally do not even read the private mapping before these gates.
    mapping=read_csv(ROOT/'review_group_mapping.csv')
    if {r['sample_id'] for r in mapping}!={r['sample_id'] for r in manifest}:
        raise SystemExit('STOP: private mapping/sample mismatch')
    classes=json.loads((ROOT/'public_classes.json').read_text())
    for row in completed:
        if row['corrected_labels']:
            labels=json.loads(row['corrected_labels'])
            if not isinstance(labels,list) or any(label not in classes for label in labels):
                raise SystemExit('STOP: corrected labels do not use native taxonomy')
    result=calculate(completed,mapping)
    if hashlib.sha256((ROOT/'review_decisions.csv').read_bytes()).hexdigest()!=decisions_digest:
        raise SystemExit('STOP: decisions changed during analysis. No outcomes saved; finish adjudication first.')
    output=ROOT/'post_review_analysis_v1'
    if output.exists():
        raise SystemExit('STOP: post-review outputs exist; refusing overwrite')
    output.mkdir()
    with (output/'confirmed_error_rates.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[0]))
        writer.writeheader(); writer.writerows(result)
    with (output/'provenance.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(),seed=20261024,bootstrap_replicates=5000,
                       resampling_unit='parent recording session; shared cluster draws across groups',
                       decisions_sha256=decisions_digest,
                       mapping_sha256=hashlib.sha256((ROOT/'review_group_mapping.csv').read_bytes()).hexdigest(),
                       partial=args.allow_partial,source_data_modified=False),stream,indent=2)
    text=['# Post-human blinded validation results','',
          'These are adjudicated sample-group rates, not whole-dataset prevalence or causal estimates. Controls are session/behaviour-stratified and episode-spaced.',
          'Resolved = CORRECT + CONFIRMED_ERROR + MODEL_ERROR. Ambiguous, insufficient-context and annotation-policy-uncertain decisions are excluded from the primary rate, reported separately and included in unresolved identification bounds.',
          'MODEL_ERROR is a reviewer hypothesis, not independently verified model-error ground truth. The confirmed-error rate uses only CONFIRMED_ERROR.',
          'Wilson intervals assume independent Bernoulli outcomes; session-cluster bootstrap intervals acknowledge recording dependence. Both are descriptive with small groups.',
          'An empirical bootstrap can be degenerate when no errors or all errors are observed; do not interpret such a bootstrap interval as certainty. The Wilson interval remains informative at these boundaries.',
          'Distinct episode proxies are counted, not claimed to be proven independent biological events. Missing/ambiguous cases also have explicit all-selected identification bounds.','',
          '| Group | Reviewed / resolved | Confirmed errors | Rate | Wilson 95% | Session-bootstrap 95% | Episode proxies | Sessions |',
          '|---|---|---:|---|---|---|---:|---:|']
    for row in result:
        fmt=lambda value:'n/a' if value is None else f'{value:.2%}'
        text.append(f"| {row['group']} | {row['reviewed_samples']} / {row['resolved_samples']} | {row['confirmed_annotation_errors']} | "
                    f"{fmt(row['confirmed_error_rate_resolved'])} | {fmt(row['wilson_95_low'])}–{fmt(row['wilson_95_high'])} | "
                    f"{fmt(row['session_bootstrap_95_low'])}–{fmt(row['session_bootstrap_95_high'])} | "
                    f"{row['distinct_episode_proxies_reviewed']} | {row['parent_sessions_reviewed']} |")
    (output/'POST_REVIEW_REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Post-human analysis complete: '+str(output))


if __name__=='__main__':
    main()
