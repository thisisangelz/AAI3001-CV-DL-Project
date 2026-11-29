"""Verify the real eight-mask bank and native training path; no optimizer steps."""
from pathlib import Path
import os
import sys
import json
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
from PIL import Image
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import mobilenet_cutout_preparation as p
a=p.aug


def main():
    shared=ROOT/'notebooks/work/mobilenet_augmentation_shared'
    images=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
    bank=ROOT/'notebooks/chimp_cutouts'
    out=ROOT/'notebooks/work/mobilenet_augmentation_artifacts/cutout_finalisation_v1'
    rows,ledger=p.manifest(shared,images)
    approved=a.asset_bank(bank,rows)
    assert len(approved)==8 and len({r['sample_id'] for r in approved})==8
    for r in approved:
        if not r.get('parent_cutout'): continue
        rgb,_=p.source_crop(r,rows,ledger)
        with Image.open(bank/r['file']) as im: rgba=np.array(im)
        assert np.array_equal(rgba[:,:,:3],rgb)
    masks={i:np.asarray(Image.open(out/f'draft_{i:03}.png').getchannel('A')) for i in (52,46,2,27)}
    assert masks[52][230,39]>0, 'Restored hand pixels missing'
    assert masks[46][200,140]==0, 'Mesh retained between limbs'
    assert masks[46][208,195]>0, 'Visible near forearm was removed'
    assert masks[2][126,58]==0, 'Background remains between limbs'
    context=a.prepare(shared,images,ROOT/'notebooks/work/mobilenet_augmentation_artifacts/final_seed42_v1',
        arm='chimp_overlap',assets=bank)
    print('RUN',context['run_dir'],flush=True)
    figure,meta=a.preview(context,count=8)
    import matplotlib.pyplot as plt
    plt.close(figure)
    print('PREVIEW',meta.to_dict('records'),flush=True)
    basic=a.preflight(context,reviewed=True)
    # Force a real pasted-positive example: first sequential training rows can
    # all be crowded and therefore fail the annotation safety gates.
    probes=pd.concat([rows.loc[rows.source_id.eq(s)&rows.num_chimps.eq(1)].sample(
        n=32,random_state=739) for s in ('chimpact','panaf500_chimp')]).reset_index(drop=True)
    forced={**context,'settings':{**context['settings'],'overlap_probability':1.}}
    dataset=a.AugmentedFrames(forced,probes)
    positive=None
    for i in range(len(probes)):
        item=dataset[(i,i,0)]
        if item[2]['augmentation']['added']==1:
            positive=item; break
    assert positive is not None, 'No real donor could be pasted into eligible probes'
    empty_rows=rows.loc[rows.num_chimps.eq(0)].head(1).reset_index(drop=True)
    empty=a.AugmentedFrames(context,empty_rows)[0]
    images_batch,boxes_batch,_=a.bench.collate([positive,empty])
    adapter=a.build_adapter(context);adapter.model.train()
    with a.lean.native_loss_guard():
        loss=a.lean._loss(adapter,images_batch,boxes_batch);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in adapter.model.parameters() if v.grad is not None)
    result=dict(approved=[r['file'] for r in approved],RGB_unchanged=True,
        restored_hand=True,mesh_removed=True,forearm_retained=True,optimizer_updates=0,
        basic_preflight=basic,real_paste_positive=dict(sample_id=positive[2]['sample_id'],
            boxes=len(positive[1]),native_loss=float(loss.detach())),run_directory=str(context['run_dir']))
    a.atomic_json(result,out/'pipeline_check.json')
    print('PASS',json.dumps(result),flush=True)


if __name__=='__main__':main()
