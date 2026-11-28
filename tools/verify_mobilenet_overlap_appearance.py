"""Small real-asset/GPU check for the revised owner recipe; zero optimizer steps."""
from pathlib import Path
import json
import os
import random
import sys
import time
import types
import uuid
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
os.environ.setdefault('MPLBACKEND','Agg')
from video_pipeline import mobilenet_augmentation as a


def main():
    shared=ROOT/'notebooks/work/mobilenet_augmentation_shared'
    recipe=a.read(shared/'recipe.json')
    train=a.bench.data.load_manifest(shared/'train.csv')
    images=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images'
    train['image_path']=[str(images/Path(p).name) for p in train.image_path]
    assets=ROOT/'notebooks/chimp_cutouts'; bank=a.asset_bank(assets,train)
    output=ROOT/'notebooks/work/mobilenet_augmentation_artifacts/overlap_appearance_checks'/uuid.uuid4().hex[:12]
    output.mkdir(parents=True)
    context=dict(train=train,ledger=a.read(shared/'ledger.json'),identity=dict(arm='chimp_overlap',assets=bank),
        settings=a.DEFAULTS,assets_dir=assets,run_dir=output)
    a.environment(output)
    fig,table=a.preview(context,count=8)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print('PREVIEW',output/'augmentation_preview.png',flush=True)
    # Read-only legacy import: no pycache or writes into friends' frozen package.
    legacy_path=ROOT/'notebooks/work/mobilenet_augmentation_share_v2/video_pipeline/mobilenet_augmentation.py'
    legacy=types.ModuleType('video_pipeline._legacy_augmentation')
    legacy.__package__='video_pipeline'; legacy.__file__=str(legacy_path)
    exec(compile(legacy_path.read_text(encoding='utf-8'),str(legacy_path),'exec'),legacy.__dict__)
    data=a.AugmentedFrames(context)
    image,boxes,_=a.lean.VerifiedFrames(train,512,context['ledger'])[0]
    rgb=np.uint8(np.rint(image.permute(1,2,0).numpy()*255)); gt=boxes.numpy()
    for arm in ('control','lighting','obstruction'):
        for seed in range(12):
            old=legacy.augment(rgb,gt,arm=arm,settings=legacy.DEFAULTS,rng=random.Random(seed))
            new=a.augment(rgb,gt,arm=arm,settings=a.DEFAULTS,rng=random.Random(seed))
            assert np.array_equal(old[0],new[0]) and np.array_equal(old[1],new[1]) and old[2]==new[2]
    timings={}
    for name,fn,settings in [('previous',legacy.augment,legacy.DEFAULTS),('revised',a.augment,a.DEFAULTS)]:
        started=time.perf_counter()
        for seed in range(128):
            fn(rgb,gt,arm='chimp_overlap',settings=settings,rng=random.Random(seed),donors=data.donors)
        timings[name+'_CPU_ms_per_image']=1000*(time.perf_counter()-started)/128
    # Force both operations for a real positive + a real empty TRAIN frame.
    forced={**context,'settings':{**a.DEFAULTS,'overlap_probability':1.,'overlap_photo_probability':1.}}
    ds=a.AugmentedFrames(forced); positive=None
    for i in train.loc[train.num_chimps.gt(0)].sample(n=128,random_state=2).index:
        sample=ds[(int(i),int(i),0)]
        if sample[2]['augmentation']['added']:
            positive=sample; break
    assert positive is not None
    empty_index=int(train.loc[train.num_chimps.eq(0)].index[0])
    empty=ds[(empty_index,empty_index,0)]; assert len(empty[1])==0
    assert positive[2]['augmentation']['photometric_applied'] and empty[2]['augmentation']['photometric_applied']
    a.bench.seed_all(42)
    adapter=a.bench.Adapter('fasterrcnn_mobile',recipe['config'],shared/'pretrained.pth',device='cpu')
    assert a.lean.state_hash(adapter.model.state_dict())==a.EXPECTED_INITIAL
    assert torch.cuda.is_available()
    adapter.device=torch.device('cuda');adapter.model.to('cuda');adapter.model.train()
    batch,targets,_=a.bench.collate([positive,empty])
    with a.lean.native_loss_guard():
        loss=a.lean._loss(adapter,batch,targets);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in adapter.model.parameters() if p.grad is not None)
    result=dict(directory=str(output),original_initial_state_verified=True,optimizer_updates=0,
        native_positive_and_empty_loss=float(loss.detach()),donor_metadata=positive[2]['augmentation'],
        unchanged_other_modes=True,CPU_transform_probe=timings,
        timing_limit='Cached in-memory CPU transforms only, not a full training throughput measurement.')
    a.atomic_json(result,output/'verification.json')
    print('VERIFIED',json.dumps(result),flush=True)


if __name__=='__main__': main()
