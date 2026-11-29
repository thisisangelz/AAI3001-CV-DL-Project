"""Add owner-only cutout preparation without changing shared training helpers."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'notebooks/mobilenet_augmentation.ipynb'
MARKER='### 4a. Better candidates and mask cleanup'


def cell(kind,text):
    text=text.strip()+'\n'
    if kind=='code':ast.parse(text)
    result=dict(cell_type=kind,id=hashlib.sha256(text.encode()).hexdigest()[:12],metadata={},source=text.splitlines(True))
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result


ADDITIONS=[cell('markdown','''### 4a. Better candidates and mask cleanup

Eight masks is a practical quality/diversity guard, not a statistical guarantee.
Keep 003 and 016, which you approved. Do not promote poor masks just to reach eight.
006/008 have genuinely obscured anatomy; reject them as complete foreground donors.
002/027/029 may benefit from mask cleanup, but remain unapproved until inspected.

The owner-only tool below finds additional TRAIN targets, including isolated
animals in multi-chimp frames. It checks target size in the actual square-512
coordinate system BEFORE recording limits, avoids other labelled animals in the
crop, spreads recordings and rejects some exposure/detail failures. These are
proxies; physical visibility still needs visual review. Existing images/approvals
are preserved. Candidates 032-055 have already been generated for this round.

Use `REVIEW_START=32`, then 40 and 48 to compare those candidates with their source
crops. Change it to 0 to revisit the original bank. Only the bank/annotations and
this owner's notebook change; your friends' ZIP and training helpers stay intact.
'''),cell('code','''if EXPERIMENT=='chimp_overlap':
    import importlib
    CUTOUT_TOOLS=next((p/'tools' for p in (BASE,*BASE.parents)
        if (p/'tools/mobilenet_cutout_preparation.py').exists()),None)
    if CUTOUT_TOOLS is None:
        raise FileNotFoundError('Use the original project notebook with tools/mobilenet_cutout_preparation.py for owner cutout preparation.')
    if str(CUTOUT_TOOLS) not in sys.path: sys.path.insert(0,str(CUTOUT_TOOLS))
    import mobilenet_cutout_preparation as cutouts
    cutouts=importlib.reload(cutouts)

GENERATE_MORE_CANDIDATES=False  # Append another batch only if the current bank is insufficient.
if EXPERIMENT=='chimp_overlap' and GENERATE_MORE_CANDIDATES:
    display(pd.DataFrame(cutouts.extend_candidates(SHARED_INPUTS,IMAGE_ROOT,ASSET_ROOT,count=24)))

REVIEW_START=32
REVIEW_COUNT=8
if EXPERIMENT=='chimp_overlap':
    review_figure=cutouts.gallery(SHARED_INPUTS,IMAGE_ROOT,ASSET_ROOT,start=REVIEW_START,count=REVIEW_COUNT)
    if review_figure is not None: display(review_figure); plt.close(review_figure)
'''),cell('markdown','''### 4b. Optional mask annotation and additional approvals

For 002/027/029, set `RUN_MASK_EDITOR=True` and choose a file. This opens a local
OpenCV annotation window: **left-drag marks chimp; right-drag marks background**.
Use small background strokes on attached leaves, ground or gaps between limbs,
and foreground strokes on genuine body parts if segmentation drops them. Press
**R** to refit, **C** to clear strokes, **+/-** for brush size, **S** to save a NEW
`*_refined_1.png` candidate, or **Esc** to cancel. Then set the switch back to False.
The original RGB pixels and old PNG are preserved. A new mask is not automatically
approved. Do not mark a log as foreground to invent the body behind it.

Use `ADD_APPROVED_CUTOUTS` only after checking a candidate or refined version.
This merges decisions with existing approvals. Approve one version of a given
animal/frame, and prefer multiple poses and recordings. Once at least eight good
donors are approved, continue to sections 5-6 and inspect real paste previews
before enabling full training. If a useful bank cannot be prepared in reasonable
time, reconsider this experiment rather than relaxing mask quality.
'''),cell('code','''RUN_MASK_EDITOR=False
CLEANUP_FILE='cutout_002.png'
if EXPERIMENT=='chimp_overlap' and RUN_MASK_EDITOR:
    refined_file=cutouts.edit_mask(SHARED_INPUTS,IMAGE_ROOT,ASSET_ROOT,CLEANUP_FILE)
    print('Saved new unapproved candidate:',refined_file)

ADD_APPROVED_CUTOUTS=[]  # e.g. ['cutout_002_refined_1.png']; inspect before adding.
REJECT_CUTOUTS=[]
if EXPERIMENT=='chimp_overlap':
    if ADD_APPROVED_CUTOUTS or REJECT_CUTOUTS:
        cutouts.record_review(ASSET_ROOT,approved=ADD_APPROVED_CUTOUTS,rejected=REJECT_CUTOUTS)
    cutout_review=pd.DataFrame(aug.read(ASSET_ROOT/'review.json'))
    approved_cutouts=cutout_review.loc[cutout_review.approved]
    display(approved_cutouts[['file','source_id','component_uid']])
    print('Approved:',len(approved_cutouts),'of',len(cutout_review),
          '| distinct TRAIN frames:',approved_cutouts.sample_id.nunique())
    print('Continue only after at least eight good, varied foregrounds are approved.')
''')]


if __name__=='__main__':
    raw=NOTEBOOK.read_bytes(); notebook=json.loads(raw)
    if any(MARKER in ''.join(c['source']) for c in notebook['cells']):raise SystemExit('Owner cutout cells already exist; notebook preserved')
    for c in notebook['cells']:
        s=''.join(c['source'])
        if c['cell_type']=='code' and s.startswith('EXPERIMENT='):
            s=s.replace("EXPERIMENT='obstruction'","EXPERIMENT='chimp_overlap'",1)
            c['source']=s.splitlines(True)
        if c['cell_type']=='code' and s.startswith('APPROVED_CUTOUT_FILES='):
            s='''APPROVED_CUTOUT_FILES=[]  # Add only reviewed filenames; existing approvals are retained.
if EXPERIMENT=='chimp_overlap':
    if APPROVED_CUTOUT_FILES:
        previous={r['file'] for r in aug.read(ASSET_ROOT/'review.json') if r.get('approved')}
        aug.approve_cutouts(ASSET_ROOT,sorted(previous|set(APPROVED_CUTOUT_FILES)))
    approved_now=[r['file'] for r in aug.read(ASSET_ROOT/'review.json') if r.get('approved')]
    print('Approved masks:',len(approved_now),approved_now)
    if len(approved_now)<8: print('Use section 4a/4b to build a better bank before preparing training.')
'''
            ast.parse(s);c['source']=s.splitlines(True);c['outputs']=[];c['execution_count']=None
        if c['cell_type']=='code' and s.startswith('CREATE_CUTOUT_CANDIDATES='):
            s=s.replace("    display(aug.cutout_gallery(ASSET_ROOT)); plt.close('all')",
                "    print('Candidate bank exists. Use section 4a for paginated source-crop comparisons.')")
            c['source']=s.splitlines(True)
    position=next(i for i,c in enumerate(notebook['cells']) if '## 5. Prepare or reopen' in ''.join(c['source']))
    notebook['cells'][position:position]=ADDITIONS
    if NOTEBOOK.read_bytes()!=raw: raise RuntimeError('Notebook changed concurrently; no write')
    temporary=NOTEBOOK.with_suffix('.ipynb.tmp')
    temporary.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    temporary.replace(NOTEBOOK)
    print('Added owner-only cutout cells; training helpers and shared ZIP unchanged.')
