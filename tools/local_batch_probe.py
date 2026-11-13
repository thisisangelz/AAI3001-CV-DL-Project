"""Bounded local RF-DETR batch-size comparison; probe weights are never saved.

Uses exported v3 train/validation images read-only, the released initialization,
native augmentation/AMP/optimizer/EMA, and an isolated child process per trial.
Never changes production helpers/configuration, GPU clocks or power limits.
"""
from __future__ import annotations
import argparse, ctypes, gc, json, os, statistics, subprocess, sys, threading, time
from copy import deepcopy
from pathlib import Path

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('PYTHONIOENCODING','utf-8')
for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))

TEMPERATURE_STOP_C=78
TOTAL_MEMORY_STOP_MIB=6500
ALLOCATOR_FRACTION=.75
COOLDOWN_START_C=60
WARM_TRAIN_IMAGES=64
WARM_VAL_IMAGES=32
TRAIN_DRAWS=192
PHASE_TIME_LIMIT_SECONDS=120


class StopProbe(RuntimeError):pass


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def gpu_read():
    result=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used,temperature.gpu,power.draw,utilization.gpu',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise StopProbe('GPU monitoring is unavailable')
    parts=[x.strip() for x in result.stdout.splitlines()[0].split(',')]
    def number(s):
        try:return float(s)
        except ValueError:return None
    return {'time':time.time(),'name':parts[0],'total_mib':number(parts[1]),'used_mib':number(parts[2]),
            'temperature_c':number(parts[3]),'power_w':number(parts[4]),'utilization_pct':number(parts[5])}


def ac_power():
    if os.name!='nt':return None
    buffer=ctypes.create_string_buffer(12)
    if not ctypes.windll.kernel32.GetSystemPowerStatus(buffer):return None
    return buffer.raw[0]==1


class Monitor:
    def __init__(self):
        self.rows=[];self.error=None;self.done=threading.Event();self.latest=gpu_read()
        self.thread=threading.Thread(target=self.loop,daemon=True)
    def loop(self):
        while not self.done.is_set():
            try:
                self.latest=gpu_read();self.rows.append(self.latest)
            except Exception as e:self.error=str(e)
            self.done.wait(1)
    def start(self):self.thread.start()
    def close(self):self.done.set();self.thread.join(timeout=6)
    def check(self):
        if ac_power() is False:raise StopProbe('AC power disconnected; stopping the probe')
        if self.error or time.time()-self.latest['time']>8:raise StopProbe('Telemetry unavailable; stopping conservatively')
        if self.latest['temperature_c'] is None:raise StopProbe('GPU temperature unavailable')
        if self.latest['temperature_c']>=TEMPERATURE_STOP_C:raise StopProbe('Conservative temperature stop reached')
        if self.latest['used_mib']>=TOTAL_MEMORY_STOP_MIB:raise StopProbe('Conservative VRAM headroom stop reached')


def prepare(destination):
    import pandas as pd
    from video_pipeline import rfdetr_baseline as rf, rfdetr_merged_data as data
    production=ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1'
    full=json.loads((production/'run_config.json').read_text())
    integrity=json.loads((production/'manifest_integrity.json').read_text())
    manifest=production/'frame_manifest.csv'
    if rf.file_hash(manifest)!=integrity['frames']:raise StopProbe('Production frame manifest integrity mismatch')
    rows=data.load_manifest(manifest)
    index=json.loads((production/'data/image_index.json').read_text())
    parts=[]
    # Include crowded scenes, large source images, empties and diverse components.
    for source,split,count in [('chimpact','train',96),('panaf500_chimp','train',96),
                               ('chimpact','val',16),('panaf500_chimp','val',144)]:
        pool=rows.loc[rows.source_id.eq(source)&rows.split.eq(split)].copy()
        pool['pixels']=pool.width*pool.height
        shuffled=pool.sample(frac=1,random_state=42)
        candidates=pd.concat([pool.nlargest(6,'num_chimps'),pool.nlargest(2,'pixels'),
            shuffled.loc[shuffled.num_chimps.eq(0)].head(2),
            shuffled.drop_duplicates('component_uid'),shuffled]).drop_duplicates('sample_id').head(count)
        if len(candidates)!=count:raise StopProbe('Insufficient probe images')
        parts.append(candidates.drop(columns='pixels'))
    chosen=pd.concat(parts).sort_values(['split','source_id','video_id','centre_frame']).reset_index(drop=True)
    for r in chosen.itertuples():
        if not Path(r.image_path).is_file() or rf.file_hash(r.image_path)!=index.get(r.sample_id):
            raise StopProbe('Selected JPEG missing or changed: '+r.sample_id)
    assert set(chosen.split)=={'train','val'}
    data.save_manifest(chosen,destination/'probe_frames.csv')
    dataset=destination/'data'
    dataset.mkdir(parents=True,exist_ok=True)
    signature=rf.digest({'production':full['dataset'],'samples':chosen.sample_id.tolist()})
    rf.atomic_json({'dataset':signature,'jpeg_quality':95,'format':1},dataset/'export_identity.json')
    rf.atomic_json({s:index[s] for s in chosen.sample_id},dataset/'image_index.json')
    for folder,split in [('train','train'),('valid','val'),('test','val')]:
        target=dataset/'coco'/folder
        records=chosen.loc[chosen.split.eq(split)].to_dict('records')
        for r in records:r['file_name']=Path(os.path.relpath(r['image_path'],target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records),target/'_annotations.coco.json')
    rf.validate_export(chosen,dataset,signature)
    pretrained=ROOT/'notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/library_cache/rfdetr/rf-detr-small.pth'
    if rf.file_hash(pretrained)!=full['initialization_sha256']:raise StopProbe('Released initialization differs from production')
    protected=[production/'run_config.json',production/'frame_manifest.csv',
        ROOT/'data/chimp_merge_v3/CURRENT.json',
        ROOT/'notebooks/work/chimp_rfdetr_tuning_artifacts/resolution640_v1/run_config.json']
    info={'production':str(production),'signature':signature,'pretrained':str(pretrained),
          'protected_files':{str(p):rf.file_hash(p) for p in protected},
          'counts':data.frame_counts(chosen).to_dict('records'),
          'max_boxes':int(chosen.num_chimps.max()),'shared_images_are_read_only':True}
    write_json(destination/'probe_inputs.json',info)
    return info


def child(destination,label,batch,accumulation,eval_batch):
    import numpy as np
    import torch
    from pytorch_lightning import Callback
    from pytorch_lightning.callbacks import ModelCheckpoint
    from unittest.mock import patch
    import rfdetr.training as native
    from video_pipeline import rfdetr_baseline as rf, rfdetr_merged as training, rfdetr_merged_data as data
    if ac_power() is False:raise StopProbe('Laptop is on battery; no GPU probe started')
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_FRACTION,0)
    rows=data.load_manifest(destination/'probe_frames.csv')
    inputs=json.loads((destination/'probe_inputs.json').read_text())
    production=Path(inputs['production']);full=json.loads((production/'run_config.json').read_text())
    directory=destination/label;directory.mkdir(exist_ok=False)
    training.configure_environment(directory,42)
    config=deepcopy(full)
    config['experiment']='local_batch_probe_'+label
    config['recipe'].update(epochs=1,batch_size=batch,grad_accum_steps=accumulation,
        eval_batch_size=eval_batch,progress_bar=None)
    config['stopping'].update(max_epochs=1,first_eligible_epoch=1,patience=1)
    config['sampler']['epoch_draws']=TRAIN_DRAWS
    identity=config['dataset_identity']
    identity['selected_frames_sha256']=rf.digest(rows.drop(columns=['image_path','video_path']).to_dict('records'))
    identity['batch_probe_only']=True
    identity['dataset_signature']=rf.digest({k:v for k,v in identity.items() if k!='dataset_signature'})
    config['dataset']=identity['dataset_signature']
    data.save_manifest(rows,directory/'frame_manifest.csv')
    rf.atomic_json({'frames':rf.file_hash(directory/'frame_manifest.csv'),'dataset':config['dataset']},directory/'manifest_integrity.json')
    # COCO points to verified, shared JPEGs; only tiny indices live in each trial.
    import shutil
    shutil.copytree(destination/'data',directory/'data')
    # COCO relative paths gain one directory level for a child trial.
    for folder,split in [('train','train'),('valid','val'),('test','val')]:
        target=directory/'data/coco'/folder
        records=rows.loc[rows.split.eq(split)].to_dict('records')
        for r in records:r['file_name']=Path(os.path.relpath(r['image_path'],target)).as_posix()
        rf.atomic_json(rf.coco_annotations(records),target/'_annotations.coco.json')
    rf.atomic_json({'dataset':config['dataset'],'jpeg_quality':95,'format':1},directory/'data/export_identity.json')
    write_json(directory/'run_config.json',config)
    weights=training.sampler_weights(rows,config['sampler']['balance'])
    indices=training.epoch_sample_indices(weights,TRAIN_DRAWS,42,0)
    # Deliberately exercise the most crowded training images during warm-up.
    train=rows.loc[rows.split.eq('train')].reset_index(drop=True)
    indices[:8]=train.nlargest(8,'num_chimps').index.tolist()
    monitor=Monitor();measure={'label':label,'batch':batch,'accumulation':accumulation,
        'effective_batch':batch*accumulation,'eval_batch':eval_batch,'status':'running'}
    monitor.start()
    class Timing(Callback):
        def on_train_epoch_start(self,trainer,module):
            monitor.check();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            self.previous=time.perf_counter();self.started=self.previous;self.images=0;self.intervals=[]
            measure['train_start_unix']=time.time()
        def on_train_batch_start(self,*args,**kwargs):
            monitor.check()
            if time.perf_counter()-self.started>PHASE_TIME_LIMIT_SECONDS:raise StopProbe('Bounded trial duration reached')
        def on_train_batch_end(self,trainer,module,outputs,batch_data,batch_idx):
            torch.cuda.synchronize();now=time.perf_counter();n=len(batch_data[1]);self.images+=n
            if self.images>WARM_TRAIN_IMAGES:self.intervals.append((n,now-self.previous))
            measure.update(train_processed_images=self.images,train_elapsed_seconds=now-self.started)
            if self.intervals:
                measure['partial_train_images_per_second']=sum(n for n,t in self.intervals)/sum(t for n,t in self.intervals)
            self.previous=now;monitor.check()
        def on_validation_start(self,trainer,module):
            torch.cuda.synchronize();now=time.perf_counter()
            measure.update(train_total_seconds=now-self.started,
                train_end_unix=time.time(),
                train_images_per_second=sum(n for n,t in self.intervals)/sum(t for n,t in self.intervals),
                train_measured_images=sum(n for n,t in self.intervals),
                train_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                train_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                precision=str(trainer.precision),optimizer_steps=int(trainer.global_step))
            self.val_start=self.previous=now;self.val_images=0;self.val_intervals=[]
            torch.cuda.reset_peak_memory_stats()
        def on_validation_batch_start(self,*args,**kwargs):monitor.check()
        def on_validation_batch_end(self,trainer,module,outputs,batch_data,batch_idx,dataloader_idx=0):
            torch.cuda.synchronize();now=time.perf_counter();n=len(batch_data[1]);self.val_images+=n
            if self.val_images>WARM_VAL_IMAGES:self.val_intervals.append((n,now-self.previous))
            self.previous=now;monitor.check()
        def on_validation_end(self,trainer,module):
            torch.cuda.synchronize()
            measure.update(validation_total_seconds=time.perf_counter()-self.val_start,
                validation_images_per_second=sum(n for n,t in self.val_intervals)/sum(t for n,t in self.val_intervals),
                validation_measured_images=sum(n for n,t in self.val_intervals),
                validation_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                validation_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            monitor.check()
    class NoCheckpoint(Callback):
        pass
    original=native.build_trainer
    def factory(*args,**kwargs):
        trainer=original(*args,**kwargs,logger=False,enable_model_summary=False)
        trainer.callbacks.append(Timing())
        return trainer
    try:
        run=training.make_run(directory/'models/rfdetr_small',config)
        with patch.object(native,'build_trainer',factory),patch.object(training,'rf_pilot_callback',lambda _:NoCheckpoint()),\
             patch.object(training,'epoch_sample_indices',lambda *args:indices):
            training.train(run,rows,directory,Path(inputs['pretrained']))
        measure['status']='completed'
        assert measure['optimizer_steps']==TRAIN_DRAWS//16
        assert not list(directory.rglob('*.pth')) and not list(directory.rglob('*.ckpt'))
    except (torch.cuda.OutOfMemoryError,StopProbe) as e:
        measure.update(status='stopped_conservatively',reason=str(e))
    except Exception as e:
        measure.update(status='failed',reason=type(e).__name__+': '+str(e))
        raise
    finally:
        monitor.close()
        write_json(directory/'gpu_telemetry.json',monitor.rows)
        if monitor.rows:
            measure.update(max_temperature_c=max(r['temperature_c'] for r in monitor.rows if r['temperature_c'] is not None),
                max_total_gpu_used_mib=max(r['used_mib'] for r in monitor.rows),
                max_power_w=max((r['power_w'] for r in monitor.rows if r['power_w'] is not None),default=None))
        write_json(directory/'result.json',measure)
        print('PROBE_RESULT',json.dumps(measure),flush=True)
        gc.collect();torch.cuda.empty_cache()


def main():
    global TRAIN_DRAWS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',action='store_true');parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--label');parser.add_argument('--batch',type=int);parser.add_argument('--accumulation',type=int);parser.add_argument('--eval-batch',type=int)
    parser.add_argument('--train-draws',type=int)
    parser.add_argument('--thermal-check',action='store_true',help='One bounded batch-4 trial with 1024 training draws')
    args=parser.parse_args()
    TRAIN_DRAWS=args.train_draws if args.train_draws is not None else (1024 if args.thermal_check else 192)
    if TRAIN_DRAWS<128 or TRAIN_DRAWS>1024 or TRAIN_DRAWS%16:
        raise StopProbe('Use 128..1024 training draws divisible by 16')
    if args.child:
        child(args.run_dir,args.label,args.batch,args.accumulation,args.eval_batch);return
    from video_pipeline import rfdetr_baseline as rf
    if ac_power() is False:raise StopProbe('Plug in AC power before running this local probe')
    destination=args.run_dir or ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/local_batch_probe_v1'
    if destination.exists():raise StopProbe('Probe directory already exists; inspect its results rather than overwriting it')
    destination.mkdir(parents=True)
    print('INITIAL_GPU',json.dumps(gpu_read()),flush=True)
    write_json(destination/'safety_limits.json',{'temperature_stop_c':TEMPERATURE_STOP_C,
        'total_memory_stop_mib':TOTAL_MEMORY_STOP_MIB,'torch_allocator_fraction':ALLOCATOR_FRACTION,
        'per_trial_seconds':PHASE_TIME_LIMIT_SECONDS,'thermal_limit_is_precaution_not_damage_threshold':True,
        'clocks_or_power_limits_changed':False})
    inputs=prepare(destination)
    plan=([('batch4_thermal',4,4,8)] if args.thermal_check else
          [('baseline_1',2,8,2),('batch4_eval4',4,4,4),('batch4_eval8',4,4,8),('baseline_2',2,8,2)])
    results=[]
    for label,batch,accum,ev in plan:
        deadline=time.monotonic()+90
        while gpu_read()['temperature_c']>COOLDOWN_START_C:
            if time.monotonic()>deadline:raise StopProbe('GPU did not cool sufficiently; ending the probe')
            time.sleep(3)
        print('STARTING',label,flush=True)
        with (destination/(label+'.log')).open('w',encoding='utf-8') as log:
            command=[sys.executable,str(Path(__file__).resolve()),'--child','--run-dir',str(destination),
                '--label',label,'--batch',str(batch),'--accumulation',str(accum),'--eval-batch',str(ev),
                '--train-draws',str(TRAIN_DRAWS)]
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:code=process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                process.terminate();process.wait(timeout=15)
                raise StopProbe('Own benchmark child exceeded its wall-time bound')
        path=destination/label/'result.json'
        if code or not path.exists():raise StopProbe('Trial failed; inspect '+str(destination/(label+'.log')))
        result=json.loads(path.read_text());results.append(result)
        print('FINISHED',json.dumps(result),flush=True)
        if result['status']!='completed':break
        time.sleep(5)
    assert all(rf.file_hash(p)==h for p,h in inputs['protected_files'].items())
    report={'gpu':gpu_read()['name'],'trials':results,'protected_files_unchanged':True,
        'no_benchmark_weights_saved':True,'training_effective_batch':16,
        'scope':f'Planned {TRAIN_DRAWS} sampled training draws and 160 validation images per trial; interrupted trials may not reach validation. First 64/32 images excluded from throughput; native augmentation, AMP, optimizer, EMA, validation loss and metrics retained; logging and checkpoint writes disabled',
        'limitations':'Short subset test, not final accuracy or a long-duration thermal soak. File/cache state and background workloads can affect throughput. No full-run speed guarantee.'}
    baseline=[r['train_images_per_second'] for r in results if r['batch']==2 and r['status']=='completed']
    candidate=[r['train_images_per_second'] for r in results if r['batch']==4 and r['status']=='completed']
    if baseline and candidate:
        report['median_train_speedup_batch4']=statistics.median(candidate)/statistics.median(baseline)
    write_json(destination/'report.json',report)
    print('FINAL_REPORT',json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
