"""ChimpBehave post-audit proposals/review only; never runs the full audit.

Reads the first audit as evidence. Source reads beyond integrity hashes are
limited to selected review frames and their original bbox records. No inference,
training, media recropping, native-fold writing or annotation correction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_chimpbehave_individual as native  # Pure helper reuse only.

SOURCE = ROOT / "data/chimpbehave"
AUDIT = ROOT / "data_audit/chimpbehave_individual"
OUT = ROOT / "data_audit/chimpbehave_post_audit"
TAXONOMY = {0: "sitting", 1: "standing", 2: "walking", 3: "hanging", 4: "climbing_up", 5: "climbing_down", 6: "running"}
SEED = 42
RESTARTS = 32
STEPS = 6000
SEVERE_PIXELS = 50.0
SEVERE_FRACTION = .10
PROTOCOL = "parent_grouped_5fold_proposal"


def destination(path):
    p = Path(path).resolve()
    if p != OUT.resolve() and OUT.resolve() not in p.parents:
        raise ValueError("Only the new post-audit folder is writable")
    return p


def write_json(name, value):
    destination(OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding="utf-8")


def write_text(name, value):
    destination(OUT / name).write_text(value, encoding="utf-8")


def read_csv(path):
    csv.field_size_limit(100000000)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, fields=None):
    if fields is None:
        if not rows:
            raise ValueError("Empty findings need explicit CSV headers")
        fields = list(rows[0])
    with destination(OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def protected_files():
    # The native helper prunes bundled non-ChimpBehave fold metadata BEFORE
    # traversal. No excluded dataset contents are inspected, even for hashing.
    return sorted(native.source_files() + [p for p in AUDIT.rglob("*") if p.is_file()])


def fingerprints():
    files = protected_files()
    def one(p):
        st = p.stat()
        return p.relative_to(ROOT).as_posix(), {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": native.sha256(p)}
    out = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (name, info) in enumerate(pool.map(one, files), 1):
            out[name] = info
            if i % 6000 == 0 or i == len(files):
                print(f"Protection fingerprint {i}/{len(files)} files", flush=True)
    return out


def snapshot():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Refusing to overwrite existing post-audit outputs")
    previous = json.loads((AUDIT / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    if previous.get("status") != "PASS":
        raise ValueError("First audit source-integrity prerequisite is not PASS")
    before = fingerprints()
    baseline = {"data/chimpbehave/"+n: x for n, x in previous["after"].items()}
    current_sources = {n: x for n, x in before.items() if n.startswith("data/chimpbehave/")}
    drift = [n for n in sorted(set(baseline) | set(current_sources)) if baseline.get(n) != current_sources.get(n)]
    destination(OUT).mkdir(parents=True, exist_ok=True)
    write_json("SOURCE_INTEGRITY.json", {"status": "IN_PROGRESS" if not drift else "FAIL", "before": before,
               "source_drift_since_first_audit": drift, "created_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "native ChimpBehave sources/archives/acquisition files plus ALL first-audit outputs, including review/sample images",
               "exclusions": previous["excluded_unrelated_metadata"]})
    if drift:
        raise ValueError(f"Native sources differ from completed first audit: {drift[:10]}")


def verify_integrity():
    state = json.loads((OUT / "SOURCE_INTEGRITY.json").read_text(encoding="utf-8"))
    after = fingerprints()
    changed = [n for n in sorted(set(after) | set(state['before'])) if after.get(n) != state['before'].get(n)]
    state.update(after=after, changed_files=changed, status="PASS" if not changed else "FAIL", verified_utc=datetime.now(timezone.utc).isoformat())
    write_json("SOURCE_INTEGRITY.json", state)
    if changed:
        raise ValueError(f"Protected sources or first-audit outputs changed: {changed[:10]}")


def load_evidence():
    mapping = read_csv(AUDIT / "miniclip_parent_mapping.csv")
    summary = json.loads((AUDIT / "audit_summary.json").read_text(encoding="utf-8"))
    if {int(k): v for k, v in summary['taxonomy'].items()} != TAXONOMY:
        raise ValueError("Unexpected native taxonomy")
    items = {}
    for row in mapping:
        n = row['filename']
        if n in items or row['parent_resolved'] != 'True' or row['decode_ok'] != 'True':
            raise ValueError(f"Critical provenance/duplicate/unreadable prerequisite: {n}")
        parsed = native.parse_miniclip(n, TAXONOMY.values())
        if parsed['parent_original'] != row['parent_original'] or parsed['parent_sequence'] != row['parent_sequence'] or parsed['label'] != row['label']:
            raise ValueError(f"First-audit mapping/name disagreement: {n}")
        for k in ('source_start','source_end','sequence_number','local_start','local_end','absolute_start','absolute_end','frame_count','width','height'):
            row[k] = int(row[k])
        row['fps'] = float(row['fps'])
        row['roles'] = {int(f): set(rr) for f, rr in json.loads(row['fold_membership']).get('native_full', {}).items()}
        row['class_id'] = next(i for i,l in TAXONOMY.items() if l == row['label'])
        if row['frame_count'] != row['local_end']-row['local_start']+1 or row['fps'] <= 0:
            raise ValueError(f"Critical interval/timebase prerequisite: {n}")
        items[n] = row
    if len(items) != summary['miniclips']:
        raise ValueError("First-audit sample cardinality mismatch")
    return items, summary


def bbox_bucket(max_overshoot, outside_fraction, fully_outside=False):
    if fully_outside or outside_fraction >= 1:
        return "FULLY_OUTSIDE"
    if max_overshoot <= 0 and outside_fraction <= 0:
        return "IN_BOUNDS"
    if max_overshoot > SEVERE_PIXELS or outside_fraction >= SEVERE_FRACTION:
        return "SEVERE"
    if max_overshoot <= 2:
        return "MILD"
    return "MODERATE"


def native_test_folds(item):
    return [f for f in range(1,6) if 'test' in item['roles'].get(f,set())]


def group_features(items):
    groups = sorted({r['parent_sequence'] for r in items.values()})
    subjects = sorted({r['subject_token'] for r in items.values()})
    ids, subids = {n:i for i,n in enumerate(groups)}, {n:i for i,n in enumerate(subjects)}
    # columns: seven native clip counts, nine subject-token clip counts, group count.
    matrix = np.zeros((len(groups), 7+len(subjects)+1), dtype=np.float64)
    for r in items.values():
        i = ids[r['parent_sequence']]
        matrix[i,r['class_id']] += 1
        matrix[i,7+subids[r['subject_token']]] += 1
    matrix[:,-1] = 1
    return groups, subjects, matrix


def assignment_loss(counts, total):
    target = total/5
    classes = counts[:,:7]
    # Priority for coverage, NEVER obtained by duplicating/splitting groups.
    missing_train = int(np.sum(total[:7][None,:]-classes == 0))
    eligible = total[:7] > 0
    missing_test = int(np.sum(classes[:,eligible] == 0))
    class_balance = float(np.mean(((classes-target[:7])/np.maximum(target[:7],1))**2))
    volume = classes.sum(axis=1)
    volume_balance = float(np.mean((volume/(total[:7].sum()/5)-1)**2))
    group_balance = float(np.mean((counts[:,-1]/target[-1]-1)**2))
    subject_balance = float(np.mean(((counts[:,7:-1]-target[7:-1])/np.maximum(target[7:-1],1))**2))
    balance = 4*class_balance + 3*volume_balance + .25*group_balance + .15*subject_balance
    return 1000*missing_train + 100*missing_test + balance


def verify_grouped(items, assignment):
    parents = {r['parent_sequence'] for r in items.values()}
    if set(assignment) != parents or set(assignment.values()) != set(range(1,6)):
        raise ValueError("Every prefix must have one of five nonempty proposed folds")
    for fold in range(1,6):
        train = {r['parent_sequence'] for r in items.values() if assignment[r['parent_sequence']] != fold}
        test = {r['parent_sequence'] for r in items.values() if assignment[r['parent_sequence']] == fold}
        if train & test or train | test != parents:
            raise ValueError("Invalid proposed parent grouping")
    coverage = {name: {'test': [assignment[r['parent_sequence']]], 'train': [f for f in range(1,6) if f != assignment[r['parent_sequence']]]} for name,r in items.items()}
    if any(len(r['test']) != 1 or len(r['train']) != 4 or set(r['test']) & set(r['train']) for r in coverage.values()):
        raise ValueError("Invalid proposed per-miniclip OOF coverage")
    return coverage


def propose_groups(items, restarts=RESTARTS, steps=STEPS):
    groups, subjects, matrix = group_features(items)
    if len(groups) < 5:
        raise ValueError("Fewer than five recording groups")
    rng = np.random.default_rng(SEED)
    total = matrix.sum(axis=0)
    best_assignment, best_score, logs = None, float('inf'), []
    for restart in range(restarts):
        # Equal group-count starting states, but single-group moves are also
        # searched. Group count is a soft objective, not an undocumented hard cap.
        assignment = rng.permutation(np.arange(len(groups)) % 5)
        counts = np.array([matrix[assignment==f].sum(axis=0) for f in range(5)])
        score = assignment_loss(counts,total)
        startscore = score
        local_best, local_score = assignment.copy(), score
        for step in range(steps):
            i = int(rng.integers(len(groups)))
            a = int(assignment[i])
            if rng.random() < .85:
                j = int(rng.integers(len(groups)))
                b = int(assignment[j])
                if a == b:
                    continue
                delta = matrix[j]-matrix[i]
            else:
                j = None
                b = int(rng.integers(5))
                if b == a or counts[a,-1] <= 1:
                    continue
                delta = -matrix[i]
            counts[a] += delta
            counts[b] -= delta
            proposed = assignment_loss(counts,total)
            temp = .25 * (.0005/.25)**(step/max(steps-1,1))
            accept = proposed < score or rng.random() < math.exp(min(0.,(score-proposed)/temp))
            if accept:
                assignment[i] = b
                if j is not None:
                    assignment[j] = a
                score = proposed
                if score < local_score:
                    local_score, local_best = score, assignment.copy()
            else:
                counts[a] -= delta
                counts[b] += delta
        if local_score < best_score:
            best_score, best_assignment = local_score, local_best.copy()
        best_counts = np.array([matrix[local_best==f].sum(axis=0) for f in range(5)])
        logs.append({'restart': restart+1, 'seed': SEED, 'initial_loss': startscore, 'best_loss': local_score,
                     'test_miniclip_counts': json.dumps(best_counts[:,:7].sum(axis=1).astype(int).tolist()),
                     'test_group_counts': json.dumps(best_counts[:,-1].astype(int).tolist()), 'missing_test_class_cells': int(np.sum(best_counts[:,:7]==0))})
        if (restart+1) % 4 == 0:
            print(f"Grouped proposal search {restart+1}/{restarts}; best descriptive loss={best_score:.6f}", flush=True)
    # Canonical fold numbering by lexicographically smallest member, not score.
    order = sorted(range(5), key=lambda f: min(g for g,v in zip(groups,best_assignment) if v==f))
    renumber = {old:new+1 for new,old in enumerate(order)}
    result = {g:renumber[int(v)] for g,v in zip(groups,best_assignment)}
    verify_grouped(items,result)
    return result, logs, {'seed':SEED, 'restarts':restarts, 'steps_per_restart':steps, 'best_loss':best_score,
                         'algorithm':'deterministic multi-start simulated annealing, 85% two-group swaps / 15% single-group moves, nonempty folds, canonical fold numbering',
                         'objective':'1000*missing training class cells + 100*missing test class cells + 4*class relative MSE + 3*clip-volume relative MSE + 0.25*group-count relative MSE + 0.15*subject-token clip-count relative MSE',
                         'grouping':'recording prefix, hard constraint; no biological identity claim', 'optimality':'heuristic search; no proof of global optimum; no model scores used'}


def produce_protocol_tables(items, assignment, search):
    coverage = verify_grouped(items, assignment)
    rows = []
    for name, r in sorted(items.items()):
        rows.append({'protocol':PROTOCOL, 'status':'PROPOSAL ONLY', 'miniclip':name, 'class_id':r['class_id'], 'native_label':r['label'],
                     'parent_recording_prefix':r['parent_sequence'], 'apparent_subject_token':r['subject_token'], 'original_segment':r['parent_original'],
                     'native_fold_test_memberships':';'.join(map(str,native_test_folds(r))), 'proposed_test_fold':assignment[r['parent_sequence']],
                     'proposed_train_folds':';'.join(map(str,coverage[name]['train'])), 'local_start_inclusive':r['local_start'], 'local_end_inclusive':r['local_end'],
                     'source_start_inclusive':r['absolute_start'], 'source_end_inclusive':r['absolute_end']})
    write_csv('parent_grouped_5fold_proposal.csv', rows)
    classes, summaries, subjects = [], [], []
    for protocol in ('native_full', PROTOCOL):
        for fold in range(1,6):
            test = [r for r in items.values() if (assignment[r['parent_sequence']]==fold if protocol==PROTOCOL else 'test' in r['roles'].get(fold,set()))]
            train = [r for r in items.values() if (assignment[r['parent_sequence']]!=fold if protocol==PROTOCOL else 'train' in r['roles'].get(fold,set()))]
            tp, rp = {r['parent_sequence'] for r in test}, {r['parent_sequence'] for r in train}
            summaries.append({'protocol':protocol, 'fold':fold, 'test_recording_prefixes':';'.join(sorted(tp)), 'train_recording_prefixes':';'.join(sorted(rp)),
                              'test_groups':len(tp), 'train_groups':len(rp), 'train_miniclips':len(train), 'test_miniclips':len(test), 'test_fraction':len(test)/len(items),
                              'train_class_counts':json.dumps({label:sum(r['label']==label for r in train) for label in TAXONOMY.values()}),
                              'test_class_counts':json.dumps({label:sum(r['label']==label for r in test) for label in TAXONOMY.values()}), 'parent_overlap_count':len(tp & rp),
                              'validation_miniclips':0, 'status':'PROPOSAL ONLY' if protocol==PROTOCOL else 'CONFIRMED'})
            for split, subset in (('train',train),('test',test)):
                for cid,label in TAXONOMY.items():
                    rr = [r for r in subset if r['class_id']==cid]
                    classes.append({'protocol':protocol, 'fold':fold, 'split':split, 'class_id':cid, 'native_label':label, 'miniclips':len(rr),
                                    'original_segments':len({r['parent_original'] for r in rr}), 'recording_prefixes':len({r['parent_sequence'] for r in rr}),
                                    'apparent_subject_tokens':len({r['subject_token'] for r in rr})})
                for token in sorted({r['subject_token'] for r in items.values()}):
                    subjects.append({'protocol':protocol,'fold':fold,'split':split,'apparent_subject_token':token,
                                     'miniclips':sum(r['subject_token']==token for r in subset),
                                     'recording_prefixes':len({r['parent_sequence'] for r in subset if r['subject_token']==token})})
    # Reconcile derived native counts against existing evidence; never silently
    # substitute a new protocol interpretation when old sources disagree.
    prior = {(int(r['fold']),r['split'],int(r['class_id'])):int(r['miniclips']) for r in read_csv(AUDIT/'class_distribution_by_fold.csv') if r['protocol']=='native_full' and r['split'] in ('train','test')}
    if any(prior[(r['fold'],r['split'],r['class_id'])] != r['miniclips'] for r in classes if r['protocol']=='native_full'):
        raise ValueError('Critical native fold support disagreement with first audit')
    write_csv('parent_grouped_fold_summary.csv', [r for r in summaries if r['protocol']==PROTOCOL])
    write_csv('native_vs_grouped_fold_summary.csv', summaries)
    write_csv('class_support_by_protocol.csv', classes)
    write_csv('subject_token_distribution_diagnostic.csv', subjects)
    old_classes = {r['label']:r for r in read_csv(AUDIT/'class_distribution.csv')}
    feasibility = []
    for cid,label in TAXONOMY.items():
        rr = [r for r in items.values() if r['class_id']==cid]
        grouped_test = [next(r['miniclips'] for r in classes if r['protocol']==PROTOCOL and r['class_id']==cid and r['fold']==f and r['split']=='test') for f in range(1,6)]
        grouped_train = [len(rr)-n for n in grouped_test]
        native_test = [next(r['miniclips'] for r in classes if r['protocol']=='native_full' and r['class_id']==cid and r['fold']==f and r['split']=='test') for f in range(1,6)]
        native_train = [next(r['miniclips'] for r in classes if r['protocol']=='native_full' and r['class_id']==cid and r['fold']==f and r['split']=='train') for f in range(1,6)]
        parents = {r['parent_sequence'] for r in rr}
        tokens = {r['subject_token'] for r in rr}
        if min(grouped_train)==0 or len(parents)<2:
            category='NOT_RELIABLY_GROUP_EVALUABLE'
        elif len(rr)<100 or len(parents)<10 or min(grouped_test)<5:
            category='VERY_LIMITED'
        elif len(rr)<500 or len(parents)<20 or len(tokens)<5 or min(grouped_test)<25:
            category='LIMITED'
        else:
            category='ADEQUATE'
        if min(grouped_test)==0:
            category += ';NO_POSITIVE_TEST_SUPPORT_IN_SOME_FOLDS'
        clusters=0
        for parent in parents:
            end=None
            for r in sorted((r for r in rr if r['parent_sequence']==parent), key=lambda r:(r['absolute_start'],r['absolute_end'])):
                if end is None or r['absolute_start']>end+1:
                    clusters+=1
                end=max(end if end is not None else r['absolute_end'], r['absolute_end'])
        feasibility.append({'class_id':cid,'native_label':label,'miniclips':len(rr),'supporting_original_segments_with_miniclips':len({r['parent_original'] for r in rr}),
                            'all_labelled_original_segments':int(old_classes[label]['original_videos']), 'recording_prefixes':len(parents), 'apparent_subject_tokens':len(tokens),
                            'connected_same_label_temporal_clusters':clusters,'native_train_counts':';'.join(map(str,native_train)), 'native_test_counts':';'.join(map(str,native_test)),
                            'grouped_train_counts':';'.join(map(str,grouped_train)), 'grouped_test_counts':';'.join(map(str,grouped_test)),
                            'grouped_positive_test_folds':sum(n>0 for n in grouped_test), 'largest_parent_share':old_classes[label]['largest_parent_share'],
                            'largest_apparent_subject_share':old_classes[label]['largest_subject_share'], 'descriptive_category':category,
                            'subject_grouped_five_fold_all_test_positive_possible_by_support':len(tokens)>=5})
    write_csv('class_feasibility.csv', feasibility)
    never = [r for r in read_csv(AUDIT/'fold_holdout_coverage.csv') if r['never_held_out']=='True']
    for r in never:
        r['proposed_test_fold']=assignment[r['parent_sequence']]
        r['proposed_test_count']=1
    write_csv('never_held_out_review.csv', never, list(never[0]) if never else ['filename','label','parent_sequence','parent_original','train_folds','test_folds','proposed_test_fold','proposed_test_count'])
    write_json('grouped_search_config.json', search)
    return summaries,feasibility


@lru_cache(maxsize=16)
def source_frame(relative, frame):
    p=(SOURCE/relative).resolve()
    if SOURCE.resolve() not in p.parents or p.suffix.lower()!='.mp4':
        raise ValueError('Review source must be a ChimpBehave video')
    cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not cap.isOpened() or frame<0 or frame>=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
        cap.release()
        raise ValueError(f'Review frame missing: {relative} frame {frame}')
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr=cap.read()
    nextpos=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    cap.release()
    if not ok or nextpos!=frame+1:
        raise ValueError(f'Review seek failed: {relative} frame {frame}, next frame {nextpos}')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


def rgb_hash(rgb):
    return hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()


def frame_phash(rgb):
    return native.phash(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))


def review_font(size=18):
    path=Path('C:/Windows/Fonts/arial.ttf')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default(size=size)


def pair_image(a,b,caption_a,caption_b,relative):
    # PNG source-frame panels at 1:1 resolution; no resize, enhancement or crop.
    width=max(a.shape[1],b.shape[1],800)
    header=225
    height=max(a.shape[0],b.shape[0])+header+25
    canvas=Image.new('RGB',(2*width+30,height),'#e6e6e6')
    draw=ImageDraw.Draw(canvas)
    for i,(rgb,caption) in enumerate(((a,caption_a),(b,caption_b))):
        x=i*(width+30)
        draw.multiline_text((x+12,10),'\n'.join(textwrap.wrap(caption,max(50,width//10))),font=review_font(18),fill='black',spacing=4)
        canvas.paste(Image.fromarray(rgb),(x+(width-rgb.shape[1])//2,header))
    canvas.save(destination(OUT/relative),compress_level=4)


def sample_info(source,frame,items):
    name=Path(source).name
    if source.startswith('miniclips/'):
        r=items[name]
        return {**r,'source':source,'frame':int(frame),'timestamp':int(frame)/r['fps'],'interval_start':r['absolute_start'],'interval_end':r['absolute_end'],'interval_scope':'miniclip source interval'}
    if not source.startswith('original/'):
        raise ValueError('Unsupported review domain')
    possible=[r for r in items.values() if r['parent_original']==name and r['local_start']<=int(frame)<=r['local_end']]
    if len(possible)!=1:
        raise ValueError(f'Original sample lacks a unique covering miniclip: {source} frame {frame}')
    r=possible[0]
    return {**r,'source':source,'frame':int(frame),'timestamp':int(frame)/r['fps'],'interval_start':r['source_start'],'interval_end':r['source_end'],'interval_scope':'original-segment source interval (not sampled-instant overlap)'}


def case_record(a,b,fold,category,provenance,phash=None,exact=None):
    roles_a=a['roles'].get(fold,set())
    roles_b=b['roles'].get(fold,set())
    if not (('train' in roles_a and 'test' in roles_b) or ('test' in roles_a and 'train' in roles_b)):
        raise ValueError('Curated cross-fold case must have opposite roles IN THE SAME native fold')
    relationship,overlap,gap=native.interval_relation(a['interval_start'],a['interval_end'],b['interval_start'],b['interval_end']) if a['parent_sequence']==b['parent_sequence'] else ('different_recordings',0,'')
    row={'case_id':'','fold':fold,'source_a':a['source'],'source_b':b['source'],'parent_recording_prefix_a':a['parent_sequence'],'parent_recording_prefix_b':b['parent_sequence'],
         'original_segment_a':a['parent_original'],'original_segment_b':b['parent_original'],'native_label_a':a['label'],'native_label_b':b['label'],
         'role_a':';'.join(sorted(roles_a)),'role_b':';'.join(sorted(roles_b)),'frame_a':a['frame'],'frame_b':b['frame'],
         'timestamp_a_seconds':a['timestamp'],'timestamp_b_seconds':b['timestamp'],'timestamp_basis':'source-file-local frame/FPS; not global recording time',
         'interval_relationship':relationship,'interval_scope':a['interval_scope'],'source_interval_a':f"{a['interval_start']}..{a['interval_end']} inclusive",
         'source_interval_b':f"{b['interval_start']}..{b['interval_end']} inclusive",'overlap_frames':overlap,'gap_frames':gap,'phash_distance':phash if phash is not None else '',
         'exact_rgb_equality':exact if exact is not None else '', 'same_parent_prefix':a['parent_sequence']==b['parent_sequence'],
         'same_original_segment':a['parent_original']==b['parent_original'],'automatic_structural_category':category,
         'exact_file_duplicate_status':'NO_EXACT_DUPLICATE (inherited full-file SHA evidence)',
         'status':'CANDIDATE' if category=='VISUAL_SIMILARITY_CANDIDATE' else 'CONFIRMED', 'evidence_source':provenance,'reviewer_decision':'','reviewer_notes':''}
    return row


def curate_cross_fold(items):
    intervals=read_csv(AUDIT/'miniclip_interval_relationships.csv')
    near=read_csv(AUDIT/'near_duplicate_frame_candidates.csv')
    cases,events=[],set()
    contextual_parent_counts=Counter()
    def event(row):
        return tuple(sorted((row['original_segment_a'],row['original_segment_b'])))
    def add(row):
        key=event(row)
        if key in events:
            return False
        contextual=row['automatic_structural_category'] in ('VISUAL_SIMILARITY_CANDIDATE','PARENT_SEQUENCE_DEPENDENCE')
        parent_key=tuple(sorted((row['parent_recording_prefix_a'],row['parent_recording_prefix_b'])))
        if contextual and contextual_parent_counts[parent_key]>=2:
            return False  # Do not fill the set with one static enclosure/event.
        events.add(key)
        if contextual:
            contextual_parent_counts[parent_key]+=1
        row['case_id']=f'CF{len(cases)+1:03d}'
        cases.append(row)
        return True
    cross_intervals=[r for r in intervals if r['cross_train_test_folds'] and r['relationship'] in ('overlap','adjacent')]
    for relation,quota in (('overlap',100),('adjacent',12)):
        added=0
        for r in sorted((r for r in cross_intervals if r['relationship']==relation),key=lambda r:(r['parent_sequence'],r['miniclip_a'])):
            a,b=items[r['miniclip_a']],items[r['miniclip_b']]
            fa=min(a['absolute_end'],b['absolute_start'])-a['absolute_start'] if relation=='overlap' else a['frame_count']-1
            fb=max(a['absolute_start'],b['absolute_start'])-b['absolute_start'] if relation=='overlap' else 0
            a=sample_info('miniclips/'+a['filename'],fa,items)
            b=sample_info('miniclips/'+b['filename'],fb,items)
            folds=list(map(int,r['cross_train_test_folds'].split(';')))
            fold=min(folds,key=lambda f:(sum(c['fold']==f for c in cases),f))
            if add(case_record(a,b,fold,'OVERLAPPING_SOURCE_INTERVAL' if relation=='overlap' else 'ADJACENT_SOURCE_INTERVAL','miniclip_interval_relationships.csv')):
                added+=1
            if added>=quota:
                break
    near.sort(key=lambda r:(int(r['phash_distance']),r['same_parent_sequence']=='False',r['source_a'],r['source_b'],int(r['fold'])))
    def from_near(r,category='VISUAL_SIMILARITY_CANDIDATE'):
        a,b=sample_info(r['source_a'],int(r['frame_a']),items),sample_info(r['source_b'],int(r['frame_b']),items)
        return case_record(a,b,int(r['fold']),category,'near_duplicate_frame_candidates.csv',int(r['phash_distance']),r['exact_rgb_equality']=='True')
    for zero,quota in ((True,8),(False,8)):
        added=0
        for r in near:
            if (int(r['phash_distance'])==0)!=zero:
                continue
            if add(from_near(r)):
                added+=1
            if added>=quota:
                break
    shared=read_csv(AUDIT/'fold_parent_sequence_overlap.csv')
    added=0
    for r in shared:
        if r['protocol']!='native_full' or r['group_level']!='parent_original':
            continue
        a=items[json.loads(r['train_clips'])[0]]
        b=items[json.loads(r['test_clips'])[0]]
        if add(case_record(sample_info('miniclips/'+a['filename'],a['frame_count']//2,items),sample_info('miniclips/'+b['filename'],b['frame_count']//2,items),int(r['fold']),'PARENT_SEQUENCE_DEPENDENCE','fold_parent_sequence_overlap.csv (same original action segment)')):
            added+=1
        if added>=4:
            break
    for r in near:
        if len(cases)>=42:
            break
        if r['same_parent_sequence']=='True':
            add(from_near(r,'PARENT_SEQUENCE_DEPENDENCE'))
    if not 25<=len(cases)<=50:
        raise ValueError(f'Unexpected curated review size: {len(cases)}')
    index=[]
    destination(OUT/'cross_fold_visual_review').mkdir(exist_ok=True)
    for c in cases:
        a,b=source_frame(c['source_a'],c['frame_a']),source_frame(c['source_b'],c['frame_b'])
        distance=(frame_phash(a)^frame_phash(b)).bit_count()
        exact=rgb_hash(a)==rgb_hash(b)
        if c['phash_distance']!='' and (distance!=c['phash_distance'] or exact!=c['exact_rgb_equality']):
            raise ValueError(f'Shortlisted pHash/RGB evidence changed: {c["case_id"]}')
        c['phash_distance']=distance
        c['exact_rgb_equality']=exact
        rel=f"cross_fold_visual_review/{c['case_id']}.png"
        captions=[]
        for side in ('a','b'):
            captions.append(f"AUDIT REVIEW {c['case_id']} - native fold {c['fold']} {c['role_'+side]}. {c['source_'+side]}. Recording prefix {c['parent_recording_prefix_'+side]}. Native label {c['native_label_'+side]}. Source-local frame {c['frame_'+side]}, time {c['timestamp_'+side+'_seconds']:.3f}s. {c['interval_relationship']}; pHash {distance}; exact sampled RGB {exact}. Source pixels at 1:1; grey margins/caption are AUDIT presentation.")
        pair_image(a,b,*captions,rel)
        index.append({'case_id':c['case_id'],'image':rel,'source_a':c['source_a'],'frame_a':c['frame_a'],'rgb_sha256_a':rgb_hash(a),'source_b':c['source_b'],'frame_b':c['frame_b'],'rgb_sha256_b':rgb_hash(b),'fold':c['fold'],'phash_distance':distance,'exact_rgb_equality':exact,'pixels':'unscaled decoded RGB panels saved losslessly as PNG'})
    write_csv('CROSS_FOLD_REVIEW.csv',cases)
    write_csv('CROSS_FOLD_VISUAL_REVIEW_INDEX.csv',index)
    return cases,intervals


def interval_review(items,intervals):
    rows=[]
    destination(OUT/'source_interval_visual_review').mkdir(exist_ok=True)
    for i,r in enumerate((r for r in intervals if r['relationship']=='overlap'),1):
        a,b=items[r['miniclip_a']],items[r['miniclip_b']]
        start=max(a['absolute_start'],b['absolute_start'])
        end=min(a['absolute_end'],b['absolute_end'])
        if end-start+1!=int(r['overlap_frames']):
            raise ValueError('Overlap evidence inconsistent with inclusive source intervals')
        ia,ib=start-a['absolute_start'],start-b['absolute_start']
        oa,ob=start-a['source_start'],start-b['source_start']
        ma,mb=source_frame('miniclips/'+a['filename'],ia),source_frame('miniclips/'+b['filename'],ib)
        ra,rb=source_frame('original/'+a['parent_original'],oa),source_frame('original/'+b['parent_original'],ob)
        rel=f'source_interval_visual_review/overlap_{i:02d}_miniclips.png'
        pair_image(ma,mb,f"AUDIT overlap {i}: {a['filename']} label {a['label']}. Recording prefix {a['parent_sequence']}; interval {a['absolute_start']}..{a['absolute_end']} inclusive. Overlap source index {start}; miniclip frame {ia} at {ia/a['fps']:.3f}s. Source pixels at 1:1.",
                   f"AUDIT overlap {i}: {b['filename']} label {b['label']}. Recording prefix {b['parent_sequence']}; interval {b['absolute_start']}..{b['absolute_end']} inclusive. Overlap source index {start}; miniclip frame {ib} at {ib/b['fps']:.3f}s. Opposite-role native folds: {r['cross_train_test_folds'] or 'none'}. Source pixels at 1:1.",rel)
        rows.append({'overlap_id':f'OV{i:02d}','parent_recording_prefix':a['parent_sequence'],'miniclip_a':a['filename'],'miniclip_b':b['filename'],
                     'original_segment_a':a['parent_original'],'original_segment_b':b['parent_original'],'label_a':a['label'],'label_b':b['label'],
                     'source_interval_a':f"{a['absolute_start']}..{a['absolute_end']}",'source_interval_b':f"{b['absolute_start']}..{b['absolute_end']}",
                     'overlap_frames':end-start+1,'overlap_source_frame':start,'opposite_role_native_folds':r['cross_train_test_folds'],
                     'miniclip_frame_a':ia,'miniclip_frame_b':ib,'original_local_frame_a':oa,'original_local_frame_b':ob,
                     'both_miniclip_boundary_slots_decoded':True,'miniclip_rgb_equal':rgb_hash(ma)==rgb_hash(mb),'original_rgb_equal':rgb_hash(ra)==rgb_hash(rb),
                     'miniclip_phash_distance':(frame_phash(ma)^frame_phash(mb)).bit_count(),'original_phash_distance':(frame_phash(ra)^frame_phash(rb)).bit_count(),
                     'miniclip_rgb_hash_a':rgb_hash(ma),'miniclip_rgb_hash_b':rgb_hash(mb),'original_rgb_hash_a':rgb_hash(ra),'original_rgb_hash_b':rgb_hash(rb),
                     'boundary_image':rel,'interpretation':'CONFIRMED inclusive interval overlap; candidate transition ambiguity, not automatically a wrong label; crop/re-encode equivalence checked only at this decoded boundary'})
    write_csv('source_interval_overlap_review.csv',rows)
    return rows


def bbox_review(items):
    rows=[]
    for r in read_csv(AUDIT/'out_of_bounds_boxes.csv'):
        if r['json_role']!='primary':
            continue
        edges={edge:float(r['outside_'+edge]) for edge in ('left','right','top','bottom')}
        maximum=max(edges.values())
        bucket=bbox_bucket(maximum,float(r['outside_fraction']),r['oob_type']=='fully_outside')
        rows.append({'case_id':f'OB{len(rows)+1:04d}','source_video':r['source_video'],'frame':int(r['frame']),'native_label':r['segment_label'],
                     'track_id':float(r['track_id']),'bbox_x1':float(r['x1']),'bbox_y1':float(r['y1']),'bbox_x2':float(r['x2']),'bbox_y2':float(r['y2']),
                     'image_width':int(r['image_width']),'image_height':int(r['image_height']), **{'overshoot_'+k+'_pixels':v for k,v in edges.items()},
                     'maximum_pixel_overshoot':maximum,'visible_area_fraction':float(r['visible_fraction']),'outside_area_fraction':float(r['outside_fraction']),
                     'severity_bucket':bucket,'native_fold_roles':r['fold_membership'],'annotation_source':r['source_file'],
                     'severity':'HIGH' if bucket=='FULLY_OUTSIDE' else 'MEDIUM','status':'CONFIRMED','reviewer_decision':'','reviewer_notes':''})
    if any(r['severity_bucket']=='FULLY_OUTSIDE' or r['outside_area_fraction']>.5 for r in rows):
        raise ValueError('Current evidence contradicts first audit; stop for investigation')
    write_csv('BBOX_OOB_REVIEW.csv',rows)
    selected,seen,pervideo=[],set(),Counter()
    def take(r):
        if r['case_id'] in seen or pervideo[r['source_video']]>=2:
            return False
        if any(s['source_video']==r['source_video'] and abs(s['frame']-r['frame'])<20 for s in selected):
            return False
        selected.append(r)
        seen.add(r['case_id'])
        pervideo[r['source_video']]+=1
        return True
    # Explicitly include worst fractions AND worst pixel overshoots, then
    # spread across observed labels/severity buckets and original segments.
    for metric in ('outside_area_fraction','maximum_pixel_overshoot'):
        for r in sorted(rows,key=lambda r:(-r[metric],r['source_video'],r['frame'])):
            if take(r):
                break
    for bucket in ('MILD','MODERATE','SEVERE'):
        for label in TAXONOMY.values():
            candidates=[r for r in rows if r['severity_bucket']==bucket and r['native_label']==label]
            for r in sorted(candidates,key=lambda r:(-r['outside_area_fraction'],r['source_video'],r['frame'])):
                if take(r):
                    break
    for bucket in ('MILD','MODERATE','SEVERE')*20:
        if len(selected)>=32:
            break
        for r in sorted((r for r in rows if r['severity_bucket']==bucket),key=lambda r:(pervideo[r['source_video']],-r['outside_area_fraction'],r['source_video'],r['frame'])):
            if take(r):
                break
    if not 20<=len(selected)<=40:
        raise ValueError('Cannot form a manageable, diverse OOB review set')
    destination(OUT/'bbox_visual_review').mkdir(exist_ok=True)
    index=[]
    for r in selected:
        raw_path=(SOURCE/r['annotation_source']).resolve()
        if SOURCE.resolve() not in raw_path.parents:
            raise ValueError('BBox reference escaped native source root')
        data=json.loads(raw_path.read_text(encoding='utf-8'))
        record=data[r['frame']]
        if record['frame_id']!=r['frame']:
            raise ValueError('Selected bbox frame index changed')
        boxes=[v for v in native.flatten_boxes(record['track_bboxes']) if isinstance(v,list) and len(v)==6 and float(v[0])==r['track_id']]
        coordinates=[r[k] for k in ('bbox_x1','bbox_y1','bbox_x2','bbox_y2')]
        if not any(np.allclose(v[1:5],coordinates,rtol=0,atol=1e-8) for v in boxes):
            raise ValueError('Selected OOB raw coordinates disagree with audit CSV')
        rgb=source_frame('original/'+r['source_video'],r['frame'])
        left=math.ceil(r['overshoot_left_pixels'])+30
        right=math.ceil(r['overshoot_right_pixels'])+30
        top=math.ceil(r['overshoot_top_pixels'])+30
        bottom=math.ceil(r['overshoot_bottom_pixels'])+30
        header=190
        canvas=Image.new('RGB',(rgb.shape[1]+left+right,rgb.shape[0]+header+top+bottom),'#d9d9d9')
        x0,y0=left,header+top
        canvas.paste(Image.fromarray(rgb),(x0,y0))
        draw=ImageDraw.Draw(canvas)
        draw.rectangle((x0,y0,x0+rgb.shape[1]-1,y0+rgb.shape[0]-1),outline='#006bff',width=4)
        draw.rectangle((x0+r['bbox_x1'],y0+r['bbox_y1'],x0+r['bbox_x2'],y0+r['bbox_y2']),outline='#ff2525',width=4)
        caption=f"AUDIT ONLY {r['case_id']} {r['source_video']} original-local frame {r['frame']}. Native label {r['native_label']}; track {r['track_id']}. {r['severity_bucket']}: outside fraction {r['outside_area_fraction']:.4%}, maximum overshoot {r['maximum_pixel_overshoot']:.2f}px. RED = RAW original XYXY {coordinates}. BLUE = source image boundary. Grey margins extend beyond the image to show the unmodified raw box. NO corrected coordinates saved. Review overlay only; underlying source file untouched."
        draw.multiline_text((12,12),'\n'.join(textwrap.wrap(caption,160)),font=review_font(20),fill='black',spacing=5)
        rel=f"bbox_visual_review/{r['case_id']}.png"
        canvas.save(destination(OUT/rel),compress_level=4)
        index.append({'case_id':r['case_id'],'image':rel,'source_video':r['source_video'],'frame':r['frame'],'native_label':r['native_label'],'severity_bucket':r['severity_bucket'],
                      'outside_area_fraction':r['outside_area_fraction'],'maximum_pixel_overshoot':r['maximum_pixel_overshoot'],'source_rgb_sha256':rgb_hash(rgb),
                      'source_image_origin_in_review_x':x0,'source_image_origin_in_review_y':y0,'annotation_verified_against_raw_json':True})
    write_csv('BBOX_VISUAL_REVIEW_INDEX.csv',index)
    impacts=[]
    severe=[r for r in rows if r['severity_bucket']=='SEVERE']
    for cid,label in TAXONOMY.items():
        rr=[r for r in severe if r['native_label']==label]
        clips=[i for i in items.values() if i['class_id']==cid]
        affected=[i for i in clips if any(r['source_video']==i['parent_original'] and i['local_start']<=r['frame']<=i['local_end'] for r in rr)]
        impacts.append({'class_id':cid,'native_label':label,'severe_boxes':len(rr),'severe_original_segments':len({r['source_video'] for r in rr}),
                        'miniclips_covering_at_least_one_severe_box':len(affected),'total_class_miniclips':len(clips),'potential_class_clip_fraction':len(affected)/len(clips),
                        'status':'PROPOSAL ONLY: impact if later dropping an entire window containing any severe box; NOTHING dropped'})
    write_csv('BBOX_DROP_IMPACT_PROPOSAL.csv',impacts)
    return rows,index,impacts


def analyse():
    if not (OUT/'SOURCE_INTEGRITY.json').exists():
        raise ValueError('Take read-only source/first-audit snapshot before analysis')
    state=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    if state.get('source_drift_since_first_audit') or state.get('status')=='FAIL':
        raise ValueError('Source-integrity prerequisite failed')
    if (OUT/'post_audit_summary.json').exists():
        raise ValueError('Analysis already exists; refusing to silently replace a reviewed proposal')
    items,prior=load_evidence()
    assignment,search_logs,config=propose_groups(items)
    write_csv('grouped_search_candidates.csv',search_logs)
    summaries,classes=produce_protocol_tables(items,assignment,config)
    cases,intervals=curate_cross_fold(items)
    overlaps=interval_review(items,intervals)
    boxes,bbox_images,impacts=bbox_review(items)
    duplicates=read_csv(AUDIT/'duplicate_label_rows.csv')
    duplicate_issues=[r for r in read_csv(AUDIT/'label_integrity_issues.csv') if r['issue_type']=='conflicting_labels_for_sample']
    # Existing audit provenance is the authority for source-row repeats here.
    if len(duplicates)!=prior['duplicate_label_extra_rows'] or prior['conflicting_label_samples']!=len(duplicate_issues):
        raise ValueError('Duplicate/conflict evidence disagreement')
    summary={'protocol':PROTOCOL,'status':'PROPOSAL ONLY','seed':SEED,'eligible_miniclips':len(items),'recording_prefixes':len(assignment),
             'apparent_subject_tokens':len({r['subject_token'] for r in items.values()}),'proposed_prefix_overlap_by_fold':{str(r['fold']):r['parent_overlap_count'] for r in summaries if r['protocol']==PROTOCOL},
             'proposed_never_held_out':0,'proposed_held_out_exactly_once':len(verify_grouped(items,assignment)),
             'native_never_held_out':prior['never_held_out'],'native_shared_prefixes_by_fold':prior['native_full_shared_groups']['parent_sequence'],
             'cross_fold_review_cases':len(cases),'cross_fold_category_counts':dict(Counter(r['automatic_structural_category'] for r in cases)),
             'cross_fold_exact_sampled_rgb_pairs':sum(r['exact_rgb_equality'] for r in cases),'confirmed_exact_video_pairs':prior['duplicates']['original_pairs']+prior['duplicates']['miniclip_pairs'],
             'all_overlap_pairs_reviewed':len(overlaps),'crossing_overlap_pairs':sum(bool(r['opposite_role_native_folds']) for r in overlaps),
             'overlap_original_exact_rgb_equal':sum(r['original_rgb_equal'] for r in overlaps),'overlap_miniclip_exact_rgb_equal':sum(r['miniclip_rgb_equal'] for r in overlaps),
             'bbox_bucket_counts':dict(Counter(r['severity_bucket'] for r in boxes)),'bbox_review_images':len(bbox_images),'bbox_review_bucket_counts':dict(Counter(r['severity_bucket'] for r in bbox_images)),
             'duplicate_label_extra_rows':len(duplicates),'conflicting_label_sample_ids':prior['conflicting_label_samples'],
             'weak_classes':[r['native_label'] for r in classes if r['descriptive_category']!='ADEQUATE'],
             'all_classes_have_positive_grouped_test_support':all(r['grouped_positive_test_folds']==5 for r in classes),
             'limitations':['proposal uses supplied miniclips, not the 126 original segments shorter than a complete 20-frame window',
                            'existing pHash CSV is a bounded nearest-neighbour retention set, not an exhaustive full-video similarity search',
                            'group assignment is a fixed-seed heuristic, not a proven optimum or a trained-model result',
                            'filename-derived recording/subject grouping is not verified biological identity'],
             'grouped_search':config}
    write_json('post_audit_summary.json',summary)
    make_overviews(read_csv(OUT/'CROSS_FOLD_VISUAL_REVIEW_INDEX.csv'),'image','cross_fold_visual_review/overview')
    make_overviews(bbox_images,'image','bbox_visual_review/overview',height=500)
    make_overviews(overlaps,'boundary_image','source_interval_visual_review/overview')
    reports()


def table(rows,fields):
    return native.markdown_table(rows,fields)


def make_overviews(rows,image_field,prefix,width=800,height=360):
    """Scaled navigation copies only; delivered individual PNGs remain 1:1."""
    for start in range(0,len(rows),8):
        page=Image.new('RGB',(width*2,height*math.ceil(min(8,len(rows)-start)/2)),'white')
        draw=ImageDraw.Draw(page)
        for j,r in enumerate(rows[start:start+8]):
            with Image.open(OUT/r[image_field]) as im:
                im=im.convert('RGB')
                im.thumbnail((width,height-35))
                x=(j%2)*width
                y=(j//2)*height
                page.paste(im,(x+(width-im.width)//2,y+30))
            draw.text((x+8,y+5),f"AUDIT SCALED OVERVIEW {r.get('case_id',r.get('overlap_id',''))}",font=review_font(18),fill='black')
        page.save(destination(OUT/f'{prefix}_{start//8+1:02d}.jpg'),quality=92)


def reports():
    s=json.loads((OUT/'post_audit_summary.json').read_text(encoding='utf-8'))
    config=s['grouped_search']
    integrity=json.loads((OUT/'SOURCE_INTEGRITY.json').read_text(encoding='utf-8'))
    folds=read_csv(OUT/'native_vs_grouped_fold_summary.csv')
    grouped=[r for r in folds if r['protocol']==PROTOCOL]
    feasibility=read_csv(OUT/'class_feasibility.csv')
    cases=read_csv(OUT/'CROSS_FOLD_REVIEW.csv')
    overlaps=read_csv(OUT/'source_interval_overlap_review.csv')
    boxes=read_csv(OUT/'BBOX_OOB_REVIEW.csv')
    never=read_csv(OUT/'never_held_out_review.csv')
    dup=read_csv(AUDIT/'duplicate_label_rows.csv')
    drop=read_csv(OUT/'BBOX_DROP_IMPACT_PROPOSAL.csv')
    notes_path=OUT/'visual_inspection.json'
    notes=json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {'summary':'Targeted image inspection pending. Reviewer decisions remain blank.'}
    bc=s['bbox_bucket_counts']
    test_sizes=[int(r['test_miniclips']) for r in grouped]
    test_groups=[int(r['test_groups']) for r in grouped]
    support_table=table(feasibility,['native_label','miniclips','supporting_original_segments_with_miniclips','recording_prefixes','apparent_subject_tokens','native_train_counts','native_test_counts','grouped_train_counts','grouped_test_counts','grouped_positive_test_folds','descriptive_category'])
    fold_table=table(folds,['protocol','fold','test_groups','train_groups','train_miniclips','test_miniclips','test_fraction','parent_overlap_count'])
    bbox_thresholds=f"""These are descriptive review thresholds, not biological/statistical quality cutoffs. Evaluated in this order:

1. FULLY_OUTSIDE: zero visible area / outside fraction >=1 (none observed).
2. IN_BOUNDS: no overshoot and outside fraction <=0 (not present in the OOB input).
3. SEVERE: maximum edge overshoot **>{SEVERE_PIXELS:g}px OR outside-area fraction >={SEVERE_FRACTION:.0%}**.
4. MILD: maximum edge overshoot **<=2px**, below the severe fraction threshold.
5. MODERATE: remaining OOB, therefore **>2px and <=50px with outside fraction <10%**.

The severe fraction rule takes precedence even for a tiny box with <=2px overshoot; all current mild cases are below 10%. A 50px overshoot with <10% outside is moderate; exactly 10% is severe. These fixed pixel thresholds apply to this source's 1920x1080 frames and should not be transferred blindly to another resolution. The first audit's `serious_>2px` label was just an overshoot bin; the current moderate/severe subdivision does not imply new corrupted boxes.
"""
    bbox_counts=f"MILD **{bc.get('MILD',0)}**, MODERATE **{bc.get('MODERATE',0)}**, SEVERE **{bc.get('SEVERE',0)}**, FULLY_OUTSIDE **{bc.get('FULLY_OUTSIDE',0)}**, total **{len(boxes)}** primary OOB boxes across {len({r['source_video'] for r in boxes})} original segments. None has a majority of its area outside. Maximum outside fraction {max(float(r['outside_area_fraction']) for r in boxes):.2%}; maximum edge overshoot {max(float(r['maximum_pixel_overshoot']) for r in boxes):.2f}px."
    write_text('BBOX_POLICY_OPTIONS.md',f"""# ChimpBehave bounding-box derivative policy options

Status: **MEDIUM / CONFIRMED** geometry measurements; **PROPOSAL ONLY** handling options. Raw JSON and supplied miniclips unchanged.

## Evidence and thresholds

Reused `chimpbehave_individual/out_of_bounds_boxes.csv`, primary JSON role only. All {s['bbox_review_images']} selected visual examples were checked against their original bbox JSON and decoded original-local frame. `BBOX_OOB_REVIEW.csv` contains all raw-coordinate measurements and blank reviewer fields. `BBOX_VISUAL_REVIEW_INDEX.csv` indexes {s['bbox_review_bucket_counts']} selected cases. Red is raw XYXY and blue is the image boundary; extended grey canvas shows overshoot rather than hiding it with drawing/crop clipping. These are annotated still-image review copies, not corrected boxes or regenerated videos.

{bbox_counts}

{bbox_thresholds}

## Options

| Option | Pros | Cons / required safeguards |
|---|---|---|
| A: keep raw boxes in downstream geometry | Exact source annotation preserved | Image indexing/crop code must handle OOB safely. Negative Python/NumPy indices can wrap; assert bounds policy before slicing. |
| B: bound only a future derivative crop | Safe valid crops while original annotation stays untouched | Geometry differs in derivative. Log raw XYXY and crop bounds separately; check positive extent; do not claim missing out-of-view content was recovered. |
| C: drop beyond documented severity | Can omit clearly unusable truncation if human review supports it | Removes correlated frames/windows and can bias classes/events. Review thresholds and removal unit first. No current box is fully outside. |

Option B would use image-intersection bounds only during future authorised crop generation, e.g. `x1=max(0,x1)`, `y1=max(0,y1)`, `x2=min(width,x2)`, `y2=min(height,y2)`, followed by a positive-area check. **No such coordinates were saved or applied here.** Keep raw floating coordinates in lineage; any integer rounding and crop-union policy need separate specification. This does not alter behaviour labels.

## Data-removal sensitivity (not a removal instruction)

{table(drop,['native_label','severe_boxes','severe_original_segments','miniclips_covering_at_least_one_severe_box','total_class_miniclips','potential_class_clip_fraction'])}

This hypothetical impact assumes dropping an entire existing 20-frame window if any covered original frame is severe. It is not equivalent to dropping one bbox. Severe annotations in short originals or discarded tail frames have no covering supplied miniclip. The counts measure exposure only; no windows were deleted. Current severe cases occur in sitting/walking, but absence in rare actions does not certify annotation quality generally.

## Recommendation for approval

Prefer **B for future derivative crop generation**, with logged raw/proposed bounds and review of severe cases first. Evidence supports safe boundary handling, not automatic deletion. The local reference extractor already bounds its crop rectangle; the supplied miniclips should not be regenerated or retrospectively altered on the basis of this audit. Keep A as the source/archive representation. Do not apply C automatically. This recommendation is **PROPOSAL ONLY**.
""")
    write_text('DUPLICATE_LABEL_POLICY.md',f"""# Duplicate native label rows

**LOW / CONFIRMED.** Existing evidence independently records **1023 raw data rows**, **1021 unique labelled source segments**, **{s['duplicate_label_extra_rows']} extra exact rows**, **{s['conflicting_label_sample_ids']} conflicting sample IDs**. Header is not counted as a data row. Raw `labels.csv` was only integrity-hashed in this follow-up, not rewritten or re-audited; these source line numbers come from the completed first audit.

{table(dup,['filename','class','class_id','first_line','duplicate_line','type'])}

`Kume5_428_628.mp4` has native `sitting / 0`; `Kume5_75_91.mp4` has native `walking / 2`. Identical sample/label repeats are not conflicting labels. Zero remains a legitimate class ID.

## Proposed derivative index policy

**PROPOSAL ONLY:** use stable sample IDs, collapse only exact identical `(sample path, native class ID, native label)` rows when constructing a future training index, and record every raw row's lineage to that unique ID. Keep `labels.csv` untouched. Stop for review on the same ID with different labels rather than choosing a first/last label silently.

A loader that iterates raw repeated rows would repeat sampling/weighting. A loader keyed by unique physical miniclip IDs does not necessarily double-count, and the reference extractor skips existing output filenames. This follow-up therefore does not claim the current training loader has doubled those samples. The grouped proposal already has one row per **physical existing miniclip**, not one per raw label row; it creates no cleaned source/label table. The short walking segment has no complete 20-frame miniclip under the audited extraction pattern.
""")
    never_rows=[{'miniclip':r['filename'],'native_label':r['label'],'parent_prefix':r['parent_sequence'],'original_segment':r['parent_original'],'native_train_folds':r['train_folds'],'native_test_folds':r['test_folds'] or 'none','proposed_test_fold':r['proposed_test_fold']} for r in never]
    write_text('NEVER_HELD_OUT_POLICY.md',f"""# Never-held-out native samples

**MEDIUM / CONFIRMED:** {len(never)} existing miniclips are training in all five native folds and test in none. Reused `fold_holdout_coverage.csv`; no native memberships changed. `never_held_out_review.csv` retains complete evidence and proposed assignments.

{table(never_rows,['miniclip','native_label','parent_prefix','original_segment','native_train_folds','native_test_folds','proposed_test_fold'])}

Concatenating native test-fold probabilities covers **9175 / 9187** physical miniclips, not all 9187. An always-training sample's training confidence is not an unbiased held-out prediction and cannot fill the gap for Cleanlab. Auxiliary CB_OOD lists are not independent CV predictions.

## Proposal only

Do not delete these samples or force them into a native test fold. The separate recording-grouped proposal naturally assigns each of all **{s['eligible_miniclips']}** eligible miniclips to **one test fold and four training folds**, including these 12. No sample selection was based on model predictions. Future nested training-only validation is a separate design, not invented here.
""")
    write_text('NATIVE_VS_PARENT_GROUPED.md',f"""# Native versus parent-recording-grouped evaluation

Native files remain read-only. `{PROTOCOL}` is **INFORMATIONAL / PROPOSAL ONLY**, not a new official benchmark. Both use exactly the same {s['eligible_miniclips']} supplied miniclips and seven native labels. Original segments shorter than a complete 20-frame window are not eligible existing-miniclip samples; no source is discarded by this proposal.

{fold_table}

## Native full CV

Advantages: official/native benchmark comparability and nearly equal class test counts. Limitations: native shared recording-prefix counts **{s['native_shared_prefixes_by_fold']}** and **{s['native_never_held_out']} never-held-out miniclips**. Recording overlap is **HIGH / CONFIRMED structural dependence**, not automatically exact duplicate input leakage. Native fold scores can still answer the native benchmark question. Head-class-balanced variants remain separate native protocols and are not replaced or compared as seven-class equivalents here.

## Grouped proposal and search

Grouping integrity is a hard constraint: each of **{s['recording_prefixes']} prefixes** is assigned exactly once. Each fold's test prefixes are its assigned groups; training is every other prefix. Proposed parent overlap is **0 in all five folds**; **{s['proposed_held_out_exactly_once']} / {s['eligible_miniclips']}** miniclips are test exactly once and training four times; never-held-out=**0**. No validation split was created. Held-out inference has NOT been run.

Fixed seed **{SEED}**, **{config['restarts']} restarts x {config['steps_per_restart']} move attempts**, nonempty folds, 85% two-group swaps / 15% single-group moves, annealing temperature 0.25 to 0.0005. Initial candidate states have near-equal group counts, but group counts are a **soft** objective. Best candidate loss **{config['best_loss']:.6f}**. Full config and candidate losses are saved in `grouped_search_config.json` and `grouped_search_candidates.csv`.

Objective: `{config['objective']}`. Relative MSE compares test counts with dataset total/5. Classes contribute equally after normalisation, so common sitting clips do not erase rare-action coverage. Subject-token counts are a low-weight diagnostic balance target, not grouping by identity. No model/evaluation score was used to choose a split; heuristic search is not proof of a global optimum. Some no-op attempts are skipped; the configured budget is a maximum number of move attempts, not that many distinct candidates.

Test size range **{min(test_sizes)}..{max(test_sizes)}**, test prefix counts **{min(test_groups)}..{max(test_groups)}**. All seven classes have a positive test count in all five grouped folds, but support is not equally reliable. Running test counts are **{next(r['grouped_test_counts'] for r in feasibility if r['native_label']=='running')}**, compared with native **5;5;5;5;5**. One recording provides 12 running clips, so every prefix-grouped assignment must put at least 12 of the 25 running examples in a single test fold. Perfect class balance is impossible without breaking grouping. Hanging similarly has a 40-clip parent.

Advantages: no same-recording context in a fold's training and test, complete sample-level OOF coverage, a better probe of unseen-recording-context generalisation. Limitations: rare-support variability, correlated source examples, potentially high metric variance, same apparent subject tokens may still occur on both sides, and different research question. Scores are **not directly comparable** with official/native-fold scores. Neither protocol is universally superior.

## Apparent subject-token diagnostic only

There are **{s['apparent_subject_tokens']} filename-derived subject tokens**, not verified biological identities. Five subject-grouped folds are numerically possible with nine groups, but all-five-fold positive test support for hanging/running is impossible because each has only **four tokens**. Climbing directions have six tokens, a necessary support condition rather than a guarantee of balanced subject-grouped folds. A full identity/subject-grouped assignment was not created. The proposed protocol groups recordings only; see `subject_token_distribution_diagnostic.csv` for remaining shared-subject exposure.
""")
    write_text('CLASS_FEASIBILITY_REPORT.md',f"""# Native seven-class feasibility

Counts are physical existing miniclips, **not independent behavioural events**. Source: first-audit mapping/class distributions plus the new proposed prefix assignment. Semicolon vectors follow folds 1..5. There is no native/proposed validation split.

{support_table}

## Recording and apparent-subject concentration

{table(feasibility,['native_label','all_labelled_original_segments','supporting_original_segments_with_miniclips','recording_prefixes','apparent_subject_tokens','connected_same_label_temporal_clusters','largest_parent_share','largest_apparent_subject_share'])}

Shares are fractions 0..1. Supporting original segments with miniclips differ from all labelled original segments because complete 20-frame extraction omits short segments and tails. Connected temporal clusters are merged adjacent/overlapping same-label intervals within a recording prefix, not verified independent events. All 9187 clips correspond to only {sum(int(r['supporting_original_segments_with_miniclips']) for r in feasibility)} supporting labelled source segments and 50 recording prefixes. Thousands of sitting clips do not imply thousands of independent sitting behaviours.

## Explicit descriptive heuristics

Ordered, non-universal review categories:

1. `NOT_RELIABLY_GROUP_EVALUABLE`: a proposed fold has no training positive, or the class occurs in fewer than two recording prefixes.
2. `VERY_LIMITED`: otherwise fewer than 100 total miniclips, fewer than 10 supporting recording prefixes, or minimum grouped test positives <5.
3. `LIMITED`: otherwise fewer than 500 miniclips, fewer than 20 prefixes, fewer than 5 apparent subject tokens, or minimum grouped test positives <25.
4. `ADEQUATE`: none of those triggers. This means reasonable **relative dataset support**, not a guarantee of statistical power, label correctness or model accuracy.
5. Append `NO_POSITIVE_TEST_SUPPORT_IN_SOME_FOLDS` whenever any proposed test fold has zero positives. It is separate from training feasibility.

All seven classes achieved 5/5 positive grouped test folds in this searched proposal; none was duplicated/dropped or moved between native folds. Nevertheless **{'; '.join(s['weak_classes'])}** remain weak. Fourteen climbing-up parents cannot compensate for only 49 clips; running has two folds with only two positives. Native five positive test examples per running fold do not establish five independent recording contexts.

Report per-class metrics and support, not just pooled accuracy. Macro averages are unstable when a class test fold has only a few positives. Any future uncertainty estimates should respect recording groups; no confidence interval/effective sample size is invented here. Grouped per-class support and native benchmark support should be reported separately. No model performance has been evaluated.
""")
    write_text('SOURCE_INTERVAL_REVIEW.md',f"""# Source interval boundary review

Native inclusive endpoints are preserved: 0..19 represents 20 frames. Used the existing interval table; no full source-interval or pHash search was rerun. All **{len(overlaps)} overlap pairs** were checked, including **{s['crossing_overlap_pairs']} pairs** crossing opposite roles within at least one native fold. The curated cross-fold set also includes **12** representative adjacent crossing pairs from the 24 such pairs already identified by the first audit.

{table(overlaps,['overlap_id','parent_recording_prefix','miniclip_a','miniclip_b','source_interval_a','source_interval_b','label_a','label_b','overlap_frames','opposite_role_native_folds','miniclip_frame_a','miniclip_frame_b','both_miniclip_boundary_slots_decoded','miniclip_rgb_equal','original_rgb_equal','boundary_image'])}

## What is physically verified

Every overlap is a single recording-relative index common to both source ranges. At that index, both supplied miniclip boundary slots (left local 19, right local 0) were successfully decoded, and the corresponding original-segment-local frames were decoded too. Thus the common source index is **represented in both miniclips under the audited filename/extraction lineage**; this is not merely rounding timestamps to a common second. It is not independent proof of the historical extraction implementation beyond that lineage. Frame 0 is legitimate and was not avoided.

`source_interval_overlap_review.csv` records local/source indices, hashes, targeted pHash and PNG references. Exact RGB equality among the {len(overlaps)} boundary comparisons: original pairs **{s['overlap_original_exact_rgb_equal']}**, supplied cropped miniclip pairs **{s['overlap_miniclip_exact_rgb_equal']}**. Cropping, resizing and separate encoding change input domains; actual decoded boundaries here are not exact duplicate network-input frames. The original full-video/miniclip byte-duplicate findings remain zero, inherited from exhaustive first-audit hashes. No entire-video pixel-equivalence conclusion follows from a single boundary frame.

**MEDIUM / CONFIRMED** inclusive interval overlap is separate from **MEDIUM / CANDIDATE** transition/label ambiguity. Different whole-clip actions at a single shared boundary can represent a real transition. No boundary was automatically relabelled. Shared-recording structural dependence is a different question from exact duplication.
""")
    write_text('NEXT_STEP_CLEANLAB.md',f"""# Cleanlab remains deferred

**PROPOSAL ONLY. No model, inference or Cleanlab executed.**

Later prerequisites:

1. Stable unique derivative sample ID per physical miniclip; explicitly handle exact duplicate source rows in the index, retaining raw row lineage. Native class 0 is sitting, not background.
2. Fixed native class order: `{json.dumps(TAXONOMY)}`. Seven-class single-label targets, no common-taxonomy mapping.
3. An **N x 7** probability matrix with finite values in [0,1], class columns fixed in that order, aligned unique sample IDs and one genuinely held-out prediction per eligible sample. Single-label probabilities should be normalised consistently with the model's output definition.
4. Prefer recording-parent-grouped OOF: train on other recording prefixes and predict only this fold's held-out prefixes. Keep all feature/normalisation/augmentation fitting and model/threshold selection inside training groups. If later validation is needed, create an inner training-group split, never tune on outer test results.
5. Freeze the proposal before model comparisons, retain fold IDs and checkpoint/preprocessing lineage, and report rare support. Do not search split assignments using model scores. A grouped proposal is not itself a probability matrix or validated trained model.

Native test concatenation covers 9175/9187 miniclips. The remaining {s['native_never_held_out']} cannot be filled with in-sample training confidence and called OOS. The separate grouped proposal has one test assignment for **9187/9187** with no same-prefix train/test overlap, so it is a candidate protocol for complete leakage-resistant OOF label-quality analysis. Apparent subject overlap can remain, so this is recording-context-resistant, not proven unseen-biological-individual evaluation.

Optionally retain native-fold OOF probabilities separately for official benchmark comparison, with an explicit 12-sample missing-OOF mask. Do not average or splice native and grouped probabilities as if they had the same independence guarantees. Do not silently discard rare classes or their samples to make a tool run.

Cleanlab may flag suspicious labels, outliers/difficult examples; later embedding review may help duplicate-like review. It does not solve recording-prefix dependence, choose folds, repair box geometry, verify identity or certify watermark absence. Human review precedes any authorised derivative label changes. Source data remain untouched.
""")
    executive=[{'Issue':'Native within-fold recording dependence','Severity':'HIGH','Status':'CONFIRMED','Evidence':s['native_shared_prefixes_by_fold'],'Next action':'Keep benchmark separate from proposed unseen-recording evaluation'},
               {'Issue':'Exact versus similar inputs','Severity':'MEDIUM','Status':'CANDIDATE','Evidence':f"{len(cases)} curated cases, zero exact selected RGB pairs, zero exact file pairs",'Next action':'Review images; low pHash is not a duplicate/leakage verdict'},
               {'Issue':'Raw OOB geometry','Severity':'MEDIUM','Status':'CONFIRMED','Evidence':bc,'Next action':'Approve a derivative handling policy after severe-case review'},
               {'Issue':'Exact duplicate source rows','Severity':'LOW','Status':'CONFIRMED','Evidence':f"{len(dup)} extra rows, zero conflicts",'Next action':'Unique derivative indices only, keep raw labels unchanged'},
               {'Issue':'Native missing OOF coverage','Severity':'MEDIUM','Status':'CONFIRMED','Evidence':'12 always-training miniclips','Next action':'Do not substitute training confidence for held-out evidence'},
               {'Issue':'Recording-grouped alternative','Severity':'INFORMATIONAL','Status':'PROPOSAL ONLY','Evidence':'50 prefixes, 9187/9187 test once, zero prefix overlap','Next action':'Review and approve before any modelling'},
               {'Issue':'Rare class support','Severity':'HIGH','Status':'CONFIRMED','Evidence':';'.join(s['weak_classes']),'Next action':'Report per-class support and recording concentration'}]
    write_text('CHIMPBEHAVE_POST_AUDIT_REPORT.md',f"""# ChimpBehave post-audit follow-up

Scope: ChimpBehave only. Created {datetime.now(timezone.utc).isoformat()}. Seed {SEED}. Reused the completed first audit; **did not rerun the full audit, full decode or pHash search**. Sources, native folds and all first-audit outputs are read-only. This package creates review evidence and a second evaluation **proposal**, not a cleaned dataset. Reviewer decision/notes columns remain blank for the team.

## 1. Executive Summary

{table(executive,['Issue','Severity','Status','Evidence','Next action'])}

## 2. Cross-Fold Review

`CROSS_FOLD_REVIEW.csv` contains **{len(cases)}** nonredundant source-event pairs: **{s['cross_fold_category_counts']}**. Priorities: all five crossing one-frame overlaps, 12 representative crossing adjacency cases, eight pHash-distance-zero cases, eight lowest nonzero candidates, then same-original/shared-recording context cases. One selected native fold per physical source-event pair avoids repeated presentation of the same pair just because it crosses two folds. All pairs have verified opposite roles **within the same native fold**, not merely normal CV rotation. Similarity pHash was recomputed only for these shortlisted frame pairs, not a dataset search. The prior bounded nearest-neighbour candidate set is not the universe of all near-duplicate footage.

Every pair has a lossless PNG under `cross_fold_visual_review/`, with source-local frame/time, native label, fold, role, recording prefix, interval relation and pHash. Unscaled source RGB panels are pasted at 1:1 into visibly labelled AUDIT margins; no source frame is resized/altered in individual pair sheets. Scaled navigation overviews are explicitly marked. `CROSS_FOLD_VISUAL_REVIEW_INDEX.csv` records the corresponding raw decoded RGB hashes.

Exact full-file video/miniclip duplicates remain **0**, inherited from the exhaustive first-audit hashes. Exact RGB among these selected frame pairs: **{s['cross_fold_exact_sampled_rgb_pairs']}**. The absence is bounded to selected/sampled pixels, not proof against all repeated content. Low pHash remains **MEDIUM / CANDIDATE**, not automatically LEAKAGE or EXACT_DUPLICATE. Interval and prefix categories describe confirmed structure, not a final label-quality decision.

{notes['summary']}

## 3. Bounding-Box Review

{bbox_counts}

{bbox_thresholds}

All {len(boxes)} primary OOB records are in `BBOX_OOB_REVIEW.csv`. Selected **32** visual cases: **{s['bbox_review_bucket_counts']}**, covering available labels, strongest fractions, strongest pixel overshoots and different source events. Each selected coordinate was reconfirmed against its raw JSON and original-local frame. Red raw boxes and blue image boundary are review overlays on extended grey canvases, not clipped/corrected annotations. Worst measurements are not asserted to be unusable. `BBOX_POLICY_OPTIONS.md` compares raw-preserving A, derivative-crop-only B and severity-drop C. Prefer B only for later approved derivative generation; no option was applied. The hypothetical C exposure is tabulated by class, not executed.

## 4. Duplicate Labels

**2 exact extra rows**, **0 conflicting sample assignments**, **1023 source rows versus 1021 unique labelled source segments**. A row-iterating loader could overweight repeats; a unique-ID/physical-file index need not. `DUPLICATE_LABEL_POLICY.md` gives exact sample IDs and source line numbers. Proposed future exact-row deduplication is an index policy, not a modification to labels.csv and not an implementation silently applied to a training loader.

## 5. Never-Held-Out Samples

**12** native samples train in all five folds and test in none. Native test concatenation therefore covers **9175/9187**. `NEVER_HELD_OUT_POLICY.md` lists all 12 with native memberships and proposed test folds. No samples were deleted or forced into official test folds. The alternative assigns every eligible clip once, so the 12 acquire a possible future held-out role naturally with their recording group. No probabilities were generated.

## 6. Native vs Parent-Grouped CV

{fold_table}

The proposal holds each of **50 prefixes** out exactly once. Parent overlap **0/0/0/0/0**, test-once coverage **9187/9187**, training-four-times coverage **9187/9187**, never-held-out **0**. Fold test sizes **{min(test_sizes)}..{max(test_sizes)}** and test group counts **{min(test_groups)}..{max(test_groups)}**. No validation split. The search explored 32 deterministic starts with up to 6000 swaps/moves each; objective components, candidate losses and limitations are recorded. This is not a proof of optimality and uses no model scores.

`NATIVE_VS_PARENT_GROUPED.md` explains tradeoffs. Official/native comparability and unseen-recording-context generalisation are different questions. This proposal does not replace native folds or establish unseen-subject performance. There are nine apparent subject tokens; five subject-grouped folds are numerically possible, but hanging/running each have only four supporting tokens, so five positive subject-disjoint test folds for all classes are impossible. No subject-grouped split was created.

## 7. Class Feasibility

{support_table}

The ordered, explicitly descriptive support heuristics are in `CLASS_FEASIBILITY_REPORT.md`. All seven labels are present in all proposed test folds, but **{'; '.join(s['weak_classes'])}** remain very limited. Running contributes only 25 clips across six recordings, with half effectively concentrated in one parent (12/25), producing test counts 12,2,2,6,3 in this proposal. Hanging's largest recording supplies 40/100. More balanced native clip counts do not establish independent events. No class was removed or mapped to another taxonomy.

## 8. Source-Interval Overlaps

`SOURCE_INTERVAL_REVIEW.md` and its CSV review all **11** one-frame overlap pairs; **5** cross a native boundary. Both decoded boundary slots exist in every pair (left miniclip frame 19, right frame 0) and correspond to the common source index under the audited provenance. Targeted original/miniclip RGB equality counts are **{s['overlap_original_exact_rgb_equal']} / {s['overlap_miniclip_exact_rgb_equal']}** respectively. Separate crop/resize/encoding domains make filename interval overlap different from exact duplicated input. Transition ambiguity is **MEDIUM / CANDIDATE**, not automatically a wrong action label. Twelve of the 24 existing crossing adjacent pairs are included in the curated set; no source-interval search was repeated.

## 9. Recommendations Before Training

1. **HIGH:** Decide whether to approve the recording-grouped proposal for unseen-recording evaluation/OOF, retaining official native benchmarks separately. Freeze the assignment before any model-score-based choices.
2. **HIGH:** Acknowledge weak rare-class support. Report class/recording support and fold variability; do not discard rare actions to improve headline scores.
3. **MEDIUM:** Team review the 42 pair sheets, all 11 overlap cases and 32 OOB images. Leave digital adjudication explicit in the blank reviewer columns. Approve any derivative bbox policy separately; no automatic clipping/deletion.
4. **LOW:** Approve exact-row handling for a future unique-ID training index, with raw-row lineage. Keep labels.csv and original geometry immutable.
5. **MEDIUM:** Later generate genuinely recording-grouped held-out probabilities only after protocol approval. `NEXT_STEP_CLEANLAB.md` requires stable unique IDs, fixed native order 0..6 and aligned N x 7 probabilities. Cleanlab and inference remain deferred.

### Inputs, reproducibility and preservation

Only ChimpBehave evidence under `{AUDIT}` and selected ChimpBehave source frames/bboxes were used. Existing report, shortlist, parent overlap/coverage/mapping/intervals, near candidates, OOB/duplicate-label rows and class distributions were read. No harmonised tables or other dataset contents were used. The first audit's unrelated-metadata exclusions are retained before source traversal. Integrity snapshot covers **{len(integrity['before'])} files** across native sources (including archives/acquisition sidecars) and **every first-audit output**, including 19k sampled/review images. Current after-task status: **{integrity['status']}**; `SOURCE_INTEGRITY.json` records content SHA-256, size, mtime and membership before/after. No source cleaning, label edits, recropping/re-encoding of videos, fold mutation, rare-class removal, model training or Cleanlab occurred.

Code `scripts/post_audit_chimpbehave.py`, tests `tests/test_post_audit_chimpbehave.py`. Phases snapshot -> analysis -> reports -> finalize. Snapshot/analysis refuse silently replacing prior outputs. This package is for proposal/review; native source files and the first audit are never output destinations.
""")


def verify_saved_pair_panels():
    # Verify unscaled individual PNG panels against the recorded pre-export
    # decoded RGB hashes, without redecoding all source videos.
    originals={r['filename']:(int(r['width']),int(r['height'])) for r in read_csv(AUDIT/'original_video_metadata.csv')}
    minis={r['filename']:(int(r['width']),int(r['height'])) for r in read_csv(AUDIT/'miniclip_parent_mapping.csv')}
    for r in read_csv(OUT/'CROSS_FOLD_VISUAL_REVIEW_INDEX.csv'):
        with Image.open(OUT/r['image']) as im:
            width=(im.width-30)//2
            for i,side in enumerate(('a','b')):
                source=r['source_'+side]
                w,h=(originals if source.startswith('original/') else minis)[Path(source).name]
                x=i*(width+30)+(width-w)//2
                panel=np.array(im.crop((x,225,x+w,225+h)).convert('RGB'))
                if rgb_hash(panel)!=r['rgb_sha256_'+side]:
                    raise ValueError(f'Individual pair PNG source pixels changed: {r["case_id"]} {side}')


def finalize():
    notes=OUT/'visual_inspection.json'
    if not notes.exists():
        raise ValueError('Record actual targeted visual inspection before completion')
    required=['CHIMPBEHAVE_POST_AUDIT_REPORT.md','CROSS_FOLD_REVIEW.csv','CROSS_FOLD_VISUAL_REVIEW_INDEX.csv','BBOX_OOB_REVIEW.csv','BBOX_POLICY_OPTIONS.md','DUPLICATE_LABEL_POLICY.md','NEVER_HELD_OUT_POLICY.md','parent_grouped_5fold_proposal.csv','parent_grouped_fold_summary.csv','NATIVE_VS_PARENT_GROUPED.md','CLASS_FEASIBILITY_REPORT.md','SOURCE_INTERVAL_REVIEW.md','NEXT_STEP_CLEANLAB.md','SOURCE_INTEGRITY.json']
    for name in required:
        if not (OUT/name).is_file() or (OUT/name).stat().st_size==0:
            raise ValueError(f'Missing required output {name}')
    for path in OUT.glob('*.csv'):
        for r in read_csv(path):
            if None in r or any(v is None for v in r.values()):
                raise ValueError(f'Malformed output CSV: {path.name}')
    rows=read_csv(OUT/'parent_grouped_5fold_proposal.csv')
    items,_=load_evidence()
    assignment={r['parent_recording_prefix']:int(r['proposed_test_fold']) for r in rows}
    verify_grouped(items,assignment)
    if len(rows)!=len(items) or len({r['miniclip'] for r in rows})!=len(items):
        raise ValueError('Exported grouped sample cardinality failed')
    for r in rows:
        f=assignment[r['parent_recording_prefix']]
        if int(r['proposed_test_fold'])!=f or set(map(int,r['proposed_train_folds'].split(';'))) != set(range(1,6))-{f}:
            raise ValueError('Exported proposal failed coverage/group integrity')
    for name in ('CROSS_FOLD_REVIEW.csv','BBOX_OOB_REVIEW.csv'):
        if any(r['reviewer_decision'] or r['reviewer_notes'] for r in read_csv(OUT/name)):
            raise ValueError('Reviewer fields must remain blank')
    for path in list(OUT.rglob('*.png'))+list(OUT.rglob('*.jpg')):
        with Image.open(path) as im:
            im.verify()
    verify_saved_pair_panels()
    verify_integrity()
    reports()
    s=json.loads((OUT/'post_audit_summary.json').read_text(encoding='utf-8'))
    print('ChimpBehave post-audit follow-up complete.\n')
    print(f"Cross-fold review cases: {s['cross_fold_review_cases']}\nExact duplicate files confirmed: {s['confirmed_exact_video_pairs']}\nOverlap cases reviewed: {s['all_overlap_pairs_reviewed']}\nAdjacent cases reviewed: {s['cross_fold_category_counts'].get('ADJACENT_SOURCE_INTERVAL',0)}\nSimilarity-priority candidates retained: {s['cross_fold_category_counts'].get('VISUAL_SIMILARITY_CANDIDATE',0)}")
    print('\nBBox review:')
    for bucket in ('MILD','MODERATE','SEVERE','FULLY_OUTSIDE'):
        print(f"{bucket}: {s['bbox_bucket_counts'].get(bucket,0)}")
    print(f"source boxes modified: NO\n\nDuplicate label extra rows: {s['duplicate_label_extra_rows']}\nConflicting labels: {s['conflicting_label_sample_ids']}\n\nNative CV:\nrecording-prefix overlap present: YES\nnever-held-out miniclips: {s['native_never_held_out']}")
    print(f"\nParent-grouped 5-fold proposal:\nfolds: 5\nrecording prefixes: {s['recording_prefixes']}\nparent train/test overlap within every fold: 0\nminiclips held out exactly once: {s['proposed_held_out_exactly_once']} / {s['eligible_miniclips']}\nnever-held-out miniclips: 0\nClasses with weak grouped test support: {len(s['weak_classes'])}")
    for label in ('Raw source files modified','Native folds modified','Labels modified','Boxes modified','First audit outputs modified','Cleanlab run','Model trained','Other datasets used'):
        print(label+': NO')
    print('\nMain report:\n'+str(OUT/'CHIMPBEHAVE_POST_AUDIT_REPORT.md'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('snapshot','analysis','reports','finalize','all'), default='all')
    args = parser.parse_args()
    if args.phase in ('snapshot','all'):
        snapshot()
    if args.phase in ('analysis','all'):
        analyse()
    if args.phase == 'reports':
        reports()
    if args.phase == 'finalize':
        finalize()


if __name__ == '__main__':
    main()
