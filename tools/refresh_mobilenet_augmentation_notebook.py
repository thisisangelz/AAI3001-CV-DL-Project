"""Refresh our template while preserving unchanged cells and their saved output."""
from pathlib import Path
import ast
import hashlib
import json
import runpy

ROOT=Path(__file__).resolve().parents[1]
template=ROOT/'tools/build_mobilenet_augmentation_notebook.py'
replacements={
    'Training is OFF by default.': 'Training is OFF by default. Friend 1 can run `obstruction`, Friend 2 `lighting`, and the owner `chimp_overlap` with cutout preparation. First use Run All with `RUN_FULL_EXPERIMENT=False` to inspect previews. Then set `PREVIEWS_REVIEWED=True` and `RUN_FULL_EXPERIMENT=True` and use Run All again. This one run switch enables preflight, training and final reporting. Resume the same run with Run All and unchanged settings. Recovery uses the last durable optimizer boundary; completed validation shards are reused. Up to approximately 25 updates plus unfinished accumulation may replay. Every training epoch is saved before validation. Keep local outputs; do not have two people write into one synced run directory.',
    'Enable `RUN_PREFLIGHT=True`': 'This runs automatically when `RUN_FULL_EXPERIMENT=True`. It checks worker/draw reproducibility, augmented RGB/boxes, positive and empty-image native loss and finite gradients on a disposable model, with **zero optimizer updates**. It checks correctness, not augmentation effectiveness. A passed result for this exact run identity is reused on resume. Training data loading, flip and augmentation RNG are deterministic per epoch/draw and independent of network RNG.',
    'Set `RUN_TRAINING=True`': 'Set `RUN_FULL_EXPERIMENT=True`. All 25 epochs use full validation. This is the full experiment, not a learning pilot. Kernel Interrupt discards unfinished work since the latest durable optimizer checkpoint; use Run All to continue. For a graceful stop, use `SESSION_MINUTES` or create the `STOP` file shown below; remove it before resuming. Pending validation resumes without retraining that epoch. A hard process kill can replay up to the save interval; atomic checkpoints and completed prediction shards survive.\n\n`models/<experiment>/last.pt` contains model, optimizer, scheduler, RNG and draw cursor. `epochs/epoch_NNNN.pt` archives each validated epoch; `best.pt` is the best validated model. Pending validation uses the trained epoch saved in `last.pt`. Keep the whole run folder for resume. If settings/code/environment change alongside an existing recovery checkpoint, preparation stops rather than silently starting from epoch 0.',
    'Enable after all 25 epochs.': 'Runs automatically after all 25 epochs when `RUN_FULL_EXPERIMENT=True`. An interrupted or session-limited run skips this report until it finishes. The selected checkpoint maximizes full-validation equal-source AP50:95, with earliest epoch winning ties. Report both sources, AP50, AP75 and AR100; inspect ordinary cases as well as difficult ones. Per-recording metrics, source-specific augmentation counts and session timings are also saved. Condition tables use **box-overlap proxies**, not physical-occlusion labels. Group AP differences mix size/count/recording conditions and are descriptive, not a causal attribution.',
}


if __name__=='__main__':
    original=template.read_text(encoding='utf-8'); updated=[]
    for line in original.splitlines():
        for prefix,replacement in replacements.items():
            if line.startswith(prefix):
                suffix="''')" if line.endswith("''')") else ''
                line=replacement+suffix
                break
        updated.append(line)
    new='\n'.join(updated)+'\n'; ast.parse(new)
    template.write_text(new,encoding='utf-8')
    notebook=ROOT/'notebooks/mobilenet_augmentation.ipynb'
    raw=notebook.read_bytes(); doc=json.loads(raw)
    old={''.join(c['source']):c for c in doc['cells']}
    fresh=runpy.run_path(str(template),run_name='notebook_template')['cells']
    for i,c in enumerate(fresh):
        text=''.join(c['source'])
        if text in old: fresh[i]=old[text]
        else: c['id']=hashlib.sha256(text.encode()).hexdigest()[:12]
    doc['cells']=fresh
    if notebook.read_bytes()!=raw: raise RuntimeError('Notebook changed concurrently; not overwritten')
    temporary=notebook.with_suffix('.ipynb.tmp')
    temporary.write_text(json.dumps(doc,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    temporary.replace(notebook)
    print('Refreshed',len(fresh),'cells, preserving unchanged cells and outputs')
