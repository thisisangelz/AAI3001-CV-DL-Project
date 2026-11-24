"""Fill the user's empty notebook, preserving any existing work."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'notebooks/mobilenet_augmentation.ipynb'
cells=[]
def md(s):
    cells.append(dict(cell_type='markdown',metadata={},source=(s.strip()+'\n').splitlines(True)))
def code(s):
    ast.parse(s); cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=(s.strip()+'\n').splitlines(True)))

md('''# MobileNet: targeted augmentation experiments

**Question:** Can domain-specific augmentation improve original-validation **AP50:95**, especially on zoo-like ChimpACT scenes, within the original training budget?

| `EXPERIMENT` | Assigned run | Starting hypothesis |
|---|---|---|
| `obstruction` | Person 1 | Partial branch/foliage obstruction improves recognition/localisation from incomplete appearance |
| `chimp_overlap` | Person 2 | Checked foreground copy-paste improves separation of overlapping animals |
| `lighting` | Person 3 | Uneven shadows and exposure variation improve robustness to enclosure lighting |
| `control` | Optional matched reference | Original flip only, using this exact execution engine |

Each run starts from the **same original COCO weights and seeded two-class head**, never a trained chimp checkpoint. Preserve original equal-source sampling **with replacement**, 15,264 presentations / 954 updates per epoch, RGB square 512, FP32, physical batch 2/effective 16, native losses, flip .5, SGD and the epoch-15 LR drop. No ranking loss or budget sampling. Run **25 fixed epochs**, with full original validation every epoch and strict-best equal-source AP50:95 selection. This matches the completed historical run's length; adaptive early stopping is disabled so augmentation arms receive equal updates.

Most images retain the ordinary shared flip only. Obstruction/lighting attempt probability .30; overlap .25. Safety rejections reduce the actual rate, which is recorded. These are predeclared starting settings, not proven optimal values. Augmentation is TRAIN-only; validation and friend-labelled/test frames are never transformed or used to build assets. The prior frozen-model screen demonstrated sensitivity, not learning gains.

Training is OFF by default. Friend 1 can run `obstruction`, Friend 2 `lighting`, and the owner `chimp_overlap` with cutout preparation. First use Run All with `RUN_FULL_EXPERIMENT=False` to inspect previews. Then set `PREVIEWS_REVIEWED=True` and `RUN_FULL_EXPERIMENT=True` and use Run All again. This one run switch enables preflight, training and final reporting. Resume the same run with Run All and unchanged settings. Recovery uses the last durable optimizer boundary; completed validation shards are reused. Up to approximately 25 updates plus unfinished accumulation may replay. Every training epoch is saved before validation. Keep local outputs; do not have two people write into one synced run directory.
''')
md('''## 1. Setup
Use the existing `cvdl` CUDA kernel or a compatible environment. No automatic installations/downloads. In the shared package, put `video_pipeline/` alongside this notebook. On the project checkout, helpers live under `notebooks/`. PyTorch and torchvision must be a compatible CUDA pair; the original versions were 2.5.1+cu118 / 0.20.1+cu118. Different hardware may change results/timings and is recorded.''')
code('''from pathlib import Path
import sys, json, copy
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
HERE=Path.cwd().resolve()
HELPER_ROOT=next((p for q in (HERE,*HERE.parents) for p in (q,q/'notebooks')
    if (p/'video_pipeline/mobilenet_augmentation.py').is_file()),None)
if HELPER_ROOT is None: raise FileNotFoundError('Keep the shared video_pipeline folder with this notebook.')
if str(HELPER_ROOT) not in sys.path: sys.path.insert(0,str(HELPER_ROOT))
from video_pipeline import mobilenet_augmentation as aug
BASE=HELPER_ROOT
print('Helpers:',HELPER_ROOT)
''')
md('''## 2. Experiment selector, paths and switches
Each person changes `EXPERIMENT` and local paths. Use the same scientific settings for all three runs. Runtime workers may be adjusted for each computer **before** preparation; changing runtime later creates a separate run. Use workers 0 for the most portable first execution; workers 2 may improve throughput after preflight passes. Validation batch remains 4. No notebook variable from another experiment is needed.''')
code('''EXPERIMENT='obstruction'  # Friend 1: obstruction; Friend 2: lighting; owner: chimp_overlap
SHARED_INPUTS=BASE/'shared' if (BASE/'shared').exists() else BASE/'work/mobilenet_augmentation_shared'
IMAGE_ROOT=BASE/'images' if (BASE/'images').exists() else BASE/'work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
# Or set IMAGE_ROOT=Path(r'D:/chimp_images') to the complete decoded JPEG folder.
ASSET_ROOT=BASE/'chimp_cutouts'
OUTPUT_ROOT=BASE/'work/mobilenet_augmentation_artifacts/final_seed42_v1'
RUN_FULL_EXPERIMENT=False  # After checking previews, True runs/resumes 25 epochs + report.
PREVIEWS_REVIEWED=False    # True after someone inspects section 6 for this experiment.

# Leave the following settings unchanged for the shared comparison.
SETTINGS=copy.deepcopy(aug.DEFAULTS)
EXECUTION=copy.deepcopy(aug.RUNTIME)
EXECUTION.update(workers=0, validation_batch=4, checkpoint_updates=25)
RUN_TRAINING=RUN_FULL_EXPERIMENT
TRAIN_TO_EPOCH=25
SESSION_MINUTES=None  # Optional clean session limit; resume the same run later.
RUN_PREFLIGHT=RUN_FULL_EXPERIMENT
RUN_FINAL_REPORT=RUN_FULL_EXPERIMENT
if RUN_FULL_EXPERIMENT and not PREVIEWS_REVIEWED:
    raise ValueError('First run with RUN_FULL_EXPERIMENT=False, inspect section 6, then set PREVIEWS_REVIEWED=True.')
''')
md('''## 3. Shared inputs and dataset audit
On the original project, the first execution creates portable manifests, the original JPEG checksum ledger and released pretrained weights from existing artifacts. Friends use that exported `shared/` folder: they need no original videos, trained control checkpoint, budget results or inventory. Images remain in a separate JPEG store with unchanged filenames/bytes. Counts and recording separation are checked before training. First-use image checksum verification is cached in each loader process.

Preparation creates only an epoch-0 snapshot. It verifies the exact original initial state hash. It never updates a model. Keep `recipe.json`, manifests and pretrained weights together.''')
code('''if not (SHARED_INPUTS/'recipe.json').exists():
    project=BASE.parent if BASE.name=='notebooks' else BASE
    aug.export_shared(project,SHARED_INPUTS)
recipe=aug.read(SHARED_INPUTS/'recipe.json')
display(pd.DataFrame([recipe['config']]))
train_manifest=aug.bench.data.load_manifest(SHARED_INPUTS/'train.csv')
val_manifest=aug.bench.data.load_manifest(SHARED_INPUTS/'val.csv')
display(pd.concat([train_manifest,val_manifest]).groupby(['split','source_id']).agg(
    frames=('sample_id','size'), recordings=('component_uid','nunique'),chimps=('num_chimps','sum')))
print('Image folder:',IMAGE_ROOT,'; shared inputs:',SHARED_INPUTS)
''')
md('''## 4. Chimp-overlap assets: propose, inspect, approve
Only the overlap person needs this section. Generate a small TRAIN-only candidate bank using GrabCut, then inspect every proposed foreground carefully. GrabCut masks are **not automatically trustworthy**. Approve only complete, recognisable chimp cutouts with clean boundaries and no extra chimp, log, vegetation or substantial background attached. Prefer varied poses, recordings and both sources. Reject ambiguous/heavily obscured donors; regenerate in a new folder or edit PNG alpha masks externally if necessary. At least eight approved masks are required. The preview gallery uses transparent PNGs; inspect full-resolution files if uncertain.

Obstruction uses inexpensive textured tapered branches/leaf shapes. These are synthetic occlusion regularisation, not photorealistic rendered zoo images. The visuals must be reviewed before use. The copy-paste rule conservatively puts a smaller complete donor inside the host box, protects every original target's box extrema and caps covered box area. This preserves extent supervision but limits arrangement realism; reject implausible previews. Coverage is **box area**, never a measured fraction of visible body. Existing physical occlusion is unknown.''')
code('''CREATE_CUTOUT_CANDIDATES=False
if EXPERIMENT=='chimp_overlap' and CREATE_CUTOUT_CANDIDATES:
    display(pd.DataFrame(aug.make_cutout_candidates(SHARED_INPUTS,IMAGE_ROOT,ASSET_ROOT,count=32)))
if EXPERIMENT=='chimp_overlap' and (ASSET_ROOT/'review.json').exists():
    display(aug.cutout_gallery(ASSET_ROOT)); plt.close('all')
''')
code('''APPROVED_CUTOUT_FILES=[]  # e.g. ['cutout_000.png', ...]; select ONLY after inspection.
if EXPERIMENT=='chimp_overlap' and APPROVED_CUTOUT_FILES:
    aug.approve_cutouts(ASSET_ROOT,APPROVED_CUTOUT_FILES)
if EXPERIMENT=='chimp_overlap':
    print('Approved masks:',len(aug.asset_bank(ASSET_ROOT,train_manifest)))
''')
md('''## 5. Prepare or reopen this run
Changed settings, code, asset hashes or runtime create a separate identity. Reopening the same identity preserves recovery checkpoints and validation shards. Do not modify helper files mid-run. The overlap asset list is pinned and checked on resume; after editing an approved cutout, reapprove it and prepare a new run.''')
code('''CONTEXT=aug.prepare(SHARED_INPUTS,IMAGE_ROOT,OUTPUT_ROOT,arm=EXPERIMENT,
    assets=ASSET_ROOT if EXPERIMENT=='chimp_overlap' else None,
    settings=SETTINGS,runtime=EXECUTION)
print('Run:',CONTEXT['run_dir'])
display(aug.status(CONTEXT))
''')
md('''## 6. Augmentation previews and annotation review
Compare original/shared-flip and augmented images. Cyan boxes are original targets; yellow is the added chimp. Preview attempts force probability 1 to expose the transform, whereas actual training uses section 2 probabilities and safety rejections. Check body visibility, overlap plausibility, boundaries, scale and labels. Single-target/box-overlap geometry does not certify visibility; some original frames already contain external occlusion. Adjust the design before training if these previews are poor. Set `PREVIEWS_REVIEWED=True` in section 2 only after inspection.''')
code('''fig,preview_table=aug.preview(CONTEXT,count=8)
display(fig); plt.close(fig)
display(preview_table)
print('Saved:',CONTEXT['run_dir']/'augmentation_preview.png')
''')
md('''## 7. Disposable preflight
This runs automatically when `RUN_FULL_EXPERIMENT=True`. It checks worker/draw reproducibility, augmented RGB/boxes, positive and empty-image native loss and finite gradients on a disposable model, with **zero optimizer updates**. It checks correctness, not augmentation effectiveness. A passed result for this exact run identity is reused on resume. Training data loading, flip and augmentation RNG are deterministic per epoch/draw and independent of network RNG.''')
code('''if RUN_PREFLIGHT:
    p=CONTEXT['run_dir']/'preflight.json'
    cached=aug.read(p) if p.exists() else None
    if cached and cached.get('run')==aug._signature(CONTEXT) and cached.get('passed'):
        print('Reusing passed preflight for this exact run.'); display(cached)
    else:
        display(aug.preflight(CONTEXT,reviewed=PREVIEWS_REVIEWED))
else:
    p=CONTEXT['run_dir']/'preflight.json'
    display(aug.read(p) if p.exists() else {'preflight':'not yet run'})
''')
md('''## 8. Full training, recovery and timing
Set `RUN_FULL_EXPERIMENT=True`. All 25 epochs use full validation. This is the full experiment, not a learning pilot. Kernel Interrupt discards unfinished work since the latest durable optimizer checkpoint; use Run All to continue. For a graceful stop, use `SESSION_MINUTES` or create the `STOP` file shown below; remove it before resuming. Pending validation resumes without retraining that epoch. A hard process kill can replay up to the save interval; atomic checkpoints and completed prediction shards survive.

`models/<experiment>/last.pt` contains model, optimizer, scheduler, RNG and draw cursor. `epochs/epoch_NNNN.pt` archives each validated epoch; `best.pt` is the best validated model. Pending validation uses the trained epoch saved in `last.pt`. Keep the whole run folder for resume. If settings/code/environment change alongside an existing recovery checkpoint, preparation stops rather than silently starting from epoch 0.

Telemetry records CPU load/available memory and GPU utilization, power, clock, temperature and memory approximately every ten seconds, when available. Check opening throughput and per-epoch times: the earlier fivefold slowdown was an execution issue, so historical hours are not a controlled speed reference. Do not compare different computers as augmentation-cost estimates. No detailed pipeline traces or per-video audits run inside training. Histories include actual augmentation frequency and added chimps. Safety rejections may make overlap augmentation rareâ€”inspect this rather than assuming the requested probability was achieved.''')
code('''model_folder=aug.model_dir(CONTEXT,EXPERIMENT)
print('Graceful stop file:',model_folder/'STOP')
if RUN_TRAINING:
    display(aug.train_session(CONTEXT,to_epoch=TRAIN_TO_EPOCH,session_minutes=SESSION_MINUTES))
else:
    display(aug.status(CONTEXT))
''')
md('''## 9. Learning curves, exposure and elapsed work
AP50:95 is primary; AP50/AP75/AR100 are secondary. Augmented training losses are not directly comparable with unaugmented losses. A smaller trainâ€“validation gap alone is not success. Report real validation improvement and ordinary-case preservation. Validation loss was not saved in the original training, and this notebook does not reconstruct its history.''')
code('''history_path=model_folder/'history.csv'
if history_path.exists():
    history=pd.read_csv(history_path)
    if 'val_source_macro_AP50_95' in history:
        display(history[['epoch','train_loss','val_source_macro_AP50_95','val_chimpact_AP50_95',
            'val_panaf500_chimp_AP50_95','augmented_images','presented_images','added_chimps']])
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        history.plot(x='epoch',y='train_loss',ax=axes[0])
        history.plot(x='epoch',y=['val_source_macro_AP50_95','val_chimpact_AP50_95','val_panaf500_chimp_AP50_95'],ax=axes[1])
        history.assign(train_minutes=history.train_seconds/60,val_minutes=history.val_seconds/60).plot(
            x='epoch',y=['train_minutes','val_minutes'],ax=axes[2])
        plt.tight_layout(); plt.show()
        print('Actual augmented fraction:',history.augmented_images.sum()/history.presented_images.sum())
        print('Recorded training / validation hours:',history.train_seconds.sum()/3600,history.val_seconds.sum()/3600)
else: print('No committed epochs yet.')
''')
md('''## 10. Final statistical report
Runs automatically after all 25 epochs when `RUN_FULL_EXPERIMENT=True`. An interrupted or session-limited run skips this report until it finishes. The selected checkpoint maximizes full-validation equal-source AP50:95, with earliest epoch winning ties. Report both sources, AP50, AP75 and AR100; inspect ordinary cases as well as difficult ones. Per-recording metrics, source-specific augmentation counts and session timings are also saved. Condition tables use **box-overlap proxies**, not physical-occlusion labels. Group AP differences mix size/count/recording conditions and are descriptive, not a causal attribution.

The three augmented models can be compared to the historical epoch-20 control as a practical reference. Small gains need a matched current-code `control` or repeat seed before a reliable improvement claim. Do not use the friend-labelled dataset to tune augmentation settings. The report does not claim overfitting has been solved.''')
code('''training_finished=bool(aug.status(CONTEXT).iloc[0]['finished'])
if RUN_FINAL_REPORT and training_finished:
    full_metrics,condition_metrics=aug.report(CONTEXT)
    display(full_metrics); display(condition_metrics)
    comparison=CONTEXT['run_dir']/'results/historical_AP50_95_comparison.csv'
    if comparison.exists(): display(pd.read_csv(comparison))
    display(aug.validation_gallery(CONTEXT)); plt.close('all')
    print('Transfer this small results folder:',CONTEXT['run_dir']/'results')
elif RUN_FINAL_REPORT:
    print('Training is safely paused/incomplete. Rerun Run All with the same settings to resume; final reports wait until epoch 25.')
else: print('Preview mode: training and final report are disabled.')
''')
md('''## 11. Share the same notebook and assets
The original-project owner creates a fresh package below. It includes this notebook, helpers, portable manifests/checksums, original pretrained weights, and optional reviewed cutouts. Friends change the experiment selector and `IMAGE_ROOT`. The complete decoded JPEG store must be copied separately **with original filenames and bytes**; no original videos are needed. Keep local outputs separate. GPU/OS/library differences are recorded; exact numeric equality across machines is not guaranteed. Return each run's `results/` folder for metrics and keep `models/` to retain trained weights. No sharing tool sends anything automatically.''')
code('''BUILD_SHARE_PACKAGE=False
PACKAGE_DESTINATION=BASE/'work/mobilenet_augmentation_share_v2'
if BUILD_SHARE_PACKAGE:
    project=BASE.parent if BASE.name=='notebooks' else BASE
    print(aug.make_share_package(project,SHARED_INPUTS,PACKAGE_DESTINATION,
        assets=ASSET_ROOT if ASSET_ROOT.exists() else None))
''')

if __name__=='__main__':
    if DEST.exists() and DEST.stat().st_size: raise SystemExit('Notebook is not empty; refusing overwrite')
    for c in cells: c['id']=hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12]
    DEST.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='cvdl',language='python',name='python3'),
        language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5),indent=1)+'\n',encoding='utf-8')
    print('Created',len(cells),'cells in',DEST)
