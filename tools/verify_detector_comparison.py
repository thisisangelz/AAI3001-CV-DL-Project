"""Run optional native interface checks and the notebook's safe default cells.

No downloads or long training. Artifacts remain inside the benchmark folder.
"""
from contextlib import redirect_stdout, redirect_stderr
import argparse
import base64
import copy
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))


def native_checks():
    import torch
    from video_pipeline import detector_benchmark as b
    directory=ROOT/'notebooks/work/detector_model_comparison_artifacts/_validation'
    b.environment(directory)
    config=copy.deepcopy(b.DEFAULTS);config.update(resolution=128,max_epochs=1,draws_per_epoch=16)
    weights=b.weight_paths(ROOT,directory)
    rows=[]
    # All architectures without downloads; existing released weights get an extra check.
    cases=[(k,False) for k in b.MODELS]+[(k,True) for k in b.MODELS if weights[k].is_file()]
    for key,pretrained in cases:
        print('Native interface:',key,'released_weights=',pretrained,flush=True)
        b.seed_all(42)
        adapter=b.Adapter(key,config,weights[key] if pretrained else None,pretrained=pretrained,device='cuda')
        images=torch.rand(2,3,128,128)
        boxes=[torch.tensor([[20.,20.,80.,100.]]),torch.empty((0,4))]
        optimizer=adapter.optimizer();loss=adapter.loss(images,boxes)
        assert torch.isfinite(loss);loss.backward();optimizer.step()
        adapter.epoch(1)
        pred=adapter.predict(images)
        assert len(pred)==2 and all(len(x)==len(y) for x,y in pred)
        for boxes,scores in pred:
            assert all(0<=s<=1 for s in scores)
            assert all(0<=x1<x2<=128 and 0<=y1<y2<=128 for x1,y1,x2,y2 in boxes)
        # Check native state can reload into a fresh architecture without downloading.
        snapshot=copy.deepcopy({k:v.detach().cpu() for k,v in adapter.model.state_dict().items()})
        rows.append(dict(model=key,pretrained=pretrained,loss=float(loss.detach()),
                         detection_counts=[len(x) for x,y in pred],state_tensors=len(snapshot)))
        del adapter,optimizer,loss,pred;gc.collect();torch.cuda.empty_cache()
        new=b.Adapter(key,config,pretrained=False,device='cuda');new.model.load_state_dict(snapshot)
        del new,snapshot;gc.collect();torch.cuda.empty_cache()
    b.atomic_json(dict(runtime=b.runtime(),checks=rows),directory/'native_interface_checks.json')
    return rows


def execute_notebook(reuse_verified_images=False):
    import matplotlib
    matplotlib.use('Agg',force=True)  # Never block a headless run on plt.show().
    path=ROOT/'notebooks/detector_model_comparison.ipynb'
    initial=path.read_bytes();notebook=json.loads(initial)
    scope={'__name__':'__main__'};counts=0
    for index,cell in enumerate(notebook['cells']):
        if cell['cell_type']!='code':continue
        source=''.join(cell['source']);compile(source,str(path)+f':cell{index}','exec')
        outputs=[];buffer=io.StringIO()
        def display(value):
            # Flush stdout before rich displays to preserve readable output ordering.
            s=buffer.getvalue()
            if s:outputs.append(dict(output_type='stream',name='stdout',text=s.splitlines(keepends=True)));buffer.seek(0);buffer.truncate()
            if hasattr(value,'_repr_png_'):
                data=value._repr_png_()
                if isinstance(data,tuple):data=data[0]
                if data:
                    encoded=data if isinstance(data,str) else base64.b64encode(data).decode()
                    outputs.append(dict(output_type='display_data',data={'image/png':encoded,'text/plain':['Saved review image']},metadata={}))
                    return
            if hasattr(value,'to_html'):
                outputs.append(dict(output_type='display_data',data={'text/html':[value.to_html(index=False)],'text/plain':[value.to_string(index=False)]},metadata={}))
            else:outputs.append(dict(output_type='display_data',data={'text/plain':[str(value)]},metadata={}))
        # The setup cell imports IPython.display; replace only after its execution.
        scope['display']=display
        if reuse_verified_images and index==6:
            # A prior verification in this same audit already hashed the complete store.
            # Reuse that evidence explicitly; do not spend minutes hashing it a second time.
            from video_pipeline import detector_benchmark as b
            proof=json.loads((scope['OUTPUT_ROOT']/'image_verification.json').read_text())
            assert proof['ledger_sha256']==b.rf.file_hash(scope['DATA_REFERENCE_DIR']/'data/image_index.json')
            scope['VERIFY_IMAGE_HASHES']=False
        counts+=1;t=time.perf_counter();print('Notebook cell',index,flush=True)
        try:
            with redirect_stdout(buffer),redirect_stderr(buffer):exec(compile(source,str(path)+f':cell{index}','exec'),scope)
        except Exception as exc:
            outputs.append(dict(output_type='error',ename=type(exc).__name__,evalue=str(exc),traceback=traceback.format_exc().splitlines()))
            raise
        finally:
            s=buffer.getvalue()
            if s:outputs.append(dict(output_type='stream',name='stdout',text=s.splitlines(keepends=True)))
            cell['outputs']=outputs;cell['execution_count']=counts
        print('Passed in',round(time.perf_counter()-t,1),'seconds',flush=True)
    assert path.read_bytes()==initial,'Notebook changed during execution; preserving user edits'
    notebook['metadata']['validation_execution']='fresh namespace; safe default switches; real frozen v3 data'
    notebook['metadata']['validation_reused_completed_image_verification']=reuse_verified_images
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Saved',counts,'executed code cells',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--native',action='store_true');parser.add_argument('--notebook',action='store_true');parser.add_argument('--reuse-verified-images',action='store_true');args=parser.parse_args()
    if args.native:native_checks()
    if args.notebook:execute_notebook(args.reuse_verified_images)
