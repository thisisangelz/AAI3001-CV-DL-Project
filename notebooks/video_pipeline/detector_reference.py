"""Evaluate an existing native RF-DETR Small run through the common detector API.

This imports its documented training history, not a new comparison-suite training
identity. No reference checkpoint, configuration, prediction or history is edited.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from . import detector_benchmark as bench


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checkpoint(source):
    return Path(source)/'checkpoint_best_total.pth'


def audit(source,key,rows,pin,config):
    source=Path(source).resolve();root=source.parent.parent
    bench.require(key=='rfdetr_small','Only RF-DETR Small native references are supported')
    native=read(root/'run_config.json');state=read(source/'pilot_status.json')
    bench.require(state['identity']==native and bench.rf.digest(native)==state['signature'],
                  'Native training configuration/status identity mismatch')
    bench.require(state['status']=='finished','Native reference training is not finished')
    bench.require(native['resolution']==config['resolution'],'Reference resolution differs')
    bench.require(native['dataset']==pin['dataset']['dataset_signature'],'Reference dataset differs')
    for field in ['selected_frames_sha256','split_sha256','sources','annotation_policy','recording_unit']:
        bench.require(native['dataset_identity'][field]==pin['dataset'][field],'Reference task/split differs: '+field)
    pool=bench.rf.digest(rows.drop(columns=['image_path','video_path']).to_dict('records'))
    bench.require(pool==native['dataset_identity']['selected_frames_sha256'],'Reference frame/box pool differs')
    integrity=read(root/'manifest_integrity.json')
    bench.require(bench.rf.file_hash(root/'frame_manifest.csv')==integrity['frames']
                  and integrity['dataset']==native['dataset'],'Native reference manifest changed')
    bench.require(set(rows.split)=={'train','val'} and not rows.sample_id.duplicated().any(),'Unsafe task pool')
    bench.require(set(rows.loc[rows.split.eq('train'),'component_uid']).isdisjoint(
        rows.loc[rows.split.eq('val'),'component_uid']),'Reference component leakage')
    runtime=bench.runtime()
    for package,version in runtime['packages'].items():
        bench.require(native['versions'].get(package)==version,'Reference package version differs: '+package)
    path=checkpoint(source);bench.require(path.is_file(),'Native selected checkpoint missing')
    history=pd.read_csv(source/'pilot_history.csv');progress=state['progress']
    bench.require(history.epoch.tolist()==list(range(1,progress['completed_epochs']+1)),'Native history is incomplete')
    recipe='native augmentation + EMA'
    if native.get('crop_policy'):recipe+=' + context crop '+str(native['crop_policy']['probability'])
    # The native run did not pin a training GPU in its identity. Do not invent one.
    training_runtime=dict(packages=native['versions'],device='not recorded in native training identity',gpu_bytes=None)
    identity=dict(role='existing_native_reference',native_signature=state['signature'],
        native_config_sha256=bench.rf.file_hash(root/'run_config.json'),evaluation_config=config)
    return dict(model=key,source=str(source),signature=bench.rf.digest(identity),
        code_checks={'native_reference':'documented separately'},code_description='native reference (separate recipe)',
        completed_epochs=progress['completed_epochs'],status='finished',best_epoch=progress['best_epoch'],
        best_sha256=bench.rf.file_hash(path),config_sha256=identity['native_config_sha256'],
        source_training_runtime=training_runtime,current_runtime=runtime,
        training_stages=[dict(start_epoch=1,end_epoch=progress['completed_epochs'],runtime=training_runtime)],
        equivalent_task_pool=True,full_master_identity_equal=native['dataset_identity']==pin['dataset'],
        comparison_role='existing_native_reference',training_recipe_label=recipe,
        native_training_config=str(root/'run_config.json'),native_checkpoint=str(path),
        reference_adapter_sha256=bench.rf.file_hash(__file__),
        note='Common current evaluation; historical curves use native EMA validation and include native validation-loss cost.')


def export_history(source,target,audit):
    """Write normalized report sidecars only under the new analysis directory."""
    source=Path(source);target=Path(target)
    history=pd.read_csv(source/'pilot_history.csv').copy()
    history['source_macro_AP50_95']=history['val_AP50_95']
    history['lr']=history['lr_pg0_parameters']
    history['peak_allocated_bytes']=np.nan  # No matching epoch VRAM ledger was saved.
    history.to_csv(target/'history.csv',index=False)
    state=read(source/'pilot_status.json')
    bench.atomic_json(dict(model='rfdetr_small',status='finished',
        completed_epochs=audit['completed_epochs'],best_epoch=audit['best_epoch'],
        best_macro=state['progress']['best_ap'],signature=audit['signature'],
        stop_reason=state['completion_reason'],comparison_role=audit['comparison_role'],
        training_recipe=audit['training_recipe_label']),target/'status.json')


def load(source,config,audit,device):
    """Use selected native EMA weights with the suite's RGB/resize/postprocess API."""
    path=checkpoint(source)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    bench.require(saved['model_name']=='RFDETRSmall','Checkpoint architecture differs')
    bench.require(saved['epoch']+1==audit['best_epoch'],'Native selected epoch differs from history')
    bench.require(saved.get('best_total_source')=='ema','Expected selected native EMA checkpoint')
    bench.require(saved['model_config']['resolution']==config['resolution']
                  and saved['model_config']['num_classes']==1,'Native model resolution/classes differ')
    adapter=bench.Adapter('rfdetr_small',config,pretrained=False,device=device)
    adapter.model.load_state_dict(saved['model'],strict=True)
    adapter.model.eval()
    bench.require(bench.rf.file_hash(path)==audit['best_sha256'],'Native checkpoint changed during loading')
    return adapter,path
