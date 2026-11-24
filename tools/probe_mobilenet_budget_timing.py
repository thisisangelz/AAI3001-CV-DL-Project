"""Trace saved timing phases and benchmark disposable, identical native models.

Never executes notebook training cells or writes an experiment checkpoint.
The optional short GPU probe makes updates ONLY to a disposable model clone.
"""
import argparse
from contextlib import suppress
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))
from video_pipeline import detector_benchmark as bench
from video_pipeline import mobilenet_sampling_experiment as lean

ARMS = ("historical_control", "budget_random", "budget_informed")
LOCAL = timezone(timedelta(hours=8), "Asia/Singapore")


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def digest(value): return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def timing_phases(run, output):
    rows = []
    for arm in ARMS[1:]:
        history = pd.read_csv(run/"models"/arm/"history.csv")
        for row in history.itertuples():
            directory = run/"predictions"/arm/f"epoch_{row.epoch:04d}"/"val"
            shards = sorted((directory/"shards").glob("*.json"))
            stamps = np.asarray([p.stat().st_mtime for p in shards])
            intervals = np.diff(stamps)
            rows.append(dict(arm=arm, epoch=row.epoch, train_seconds=row.train_seconds,
                validation_seconds=row.val_seconds, selection_seconds=row.selection_seconds,
                first_shard_local=datetime.fromtimestamp(stamps[0],LOCAL).isoformat(),
                last_shard_local=datetime.fromtimestamp(stamps[-1],LOCAL).isoformat(),
                shard_span_seconds=float(stamps[-1]-stamps[0]),
                median_interior_256frame_seconds=float(np.median(intervals[9:-1])),
                longest_shard_gap_seconds=float(intervals.max()),
                CPU_post_inference_seconds=(directory/"metrics.json").stat().st_mtime-stamps[-1],
                prediction_MB=sum(p.stat().st_size for p in shards)/1024**2,
                resumed_epoch=row.epoch==17 and arm=="budget_informed"))
    table=pd.DataFrame(rows);table.to_csv(output/"historical_timing_phases.csv",index=False)
    return table


def gpu_monitor(output, phase):
    executable=shutil.which("nvidia-smi")
    if not executable: return lambda:None
    fields="timestamp,pstate,power.draw,clocks.current.graphics,clocks.current.memory,temperature.gpu,utilization.gpu,memory.used,clocks_event_reasons.active"
    process=subprocess.Popen([executable,"--query-gpu="+fields,"--format=csv,noheader,nounits","-lms","500"],
        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    records=[]
    def collect():
        for line in process.stdout:
            records.append(dict(time_utc=datetime.now(timezone.utc).isoformat(),phase=phase[0],raw=line.strip()))
    thread=threading.Thread(target=collect,daemon=True);thread.start()
    def finish():
        process.terminate()
        with suppress(subprocess.TimeoutExpired): process.wait(timeout=3)
        thread.join(timeout=3)
        pd.DataFrame(records).to_csv(output/"gpu_telemetry.csv",index=False)
    return finish


def cpu_scoring_probe(run, output):
    directory=run/"predictions/budget_informed/epoch_0013/val"
    records=[r for path in sorted((directory/"shards").glob("*.json")) for r in read(path)["records"]]
    expected=pd.read_csv(directory/"metrics.csv").set_index("source")
    started=time.perf_counter();metrics=lean.score(records);elapsed=time.perf_counter()-started
    for row in metrics.itertuples(): assert abs(row.AP50_95-expected.loc[row.source,"AP50_95"])<1e-6
    result=dict(seconds=elapsed,frames=len(records),same_cached_predictions_and_metric_code=True,
        note="Pure CPU re-scoring of exactly the informed selected checkpoint's detections; not detector inference")
    (output/"CPU_scoring_probe.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("CPU_RESCORING",result,flush=True)
    return result


def matched_probe(run, identity, output, *, timed_updates=6, warmup_updates=2):
    assert torch.cuda.is_available()
    from video_pipeline.pilot import cpu_state
    bench.environment(output,seed=42)
    train=bench.data.load_manifest(run/"inputs/train.csv")
    val=bench.data.load_manifest(run/"inputs/val.csv")
    ledger=read(ROOT/identity["dataset_pin"]["reference"]/"data/image_index.json")
    control=ROOT/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt"
    assert bench.rf.file_hash(control)==identity["control_sha256"]
    released=torch.load(control,map_location="cpu",weights_only=False)
    state=cpu_state(released["model"])
    count=(warmup_updates+timed_updates)*identity["config"]["effective_batch"]
    native=bench.draw_indices(train,identity["native_config"]["draws_per_epoch"],42,24)
    choices={"historical_control":native[:count]}
    for arm in ARMS[1:]: choices[arm]=read(run/"sampling"/arm/"epoch_0025.json")["indices"][:count]
    runtime=identity["runtime"]
    sampler=lean.DrawSampler()
    loader=lean._loader(lean.VerifiedFrames(train,512,ledger,42,.5),sampler,2,runtime,9371)
    validation_loader=None;adapter=None;rows=[];phase=["priming"]
    finish_monitor=gpu_monitor(output,phase)
    try:
        # Warm file/cache verification for every exact frame used in the probe.
        sampler.set(sorted({i for selected in choices.values() for i in selected}),epoch=24)
        for _ in loader:pass
        adapter=bench.Adapter("fasterrcnn_mobile",identity["config"],pretrained=False,device="cuda")
        for number,arm in enumerate((*ARMS,*reversed(ARMS)),1):
            phase[0]=f"train_{number}_{arm}"
            adapter.model.load_state_dict(state,strict=True);adapter.model.train();bench.seed_all(42)
            optimizer=adapter.optimizer();optimizer.zero_grad(set_to_none=True)
            sampler.set(choices[arm],epoch=24)
            iterator=iter(loader);accumulation=identity["config"]["effective_batch"]//2
            elapsed=data_wait=0.;tick=None;micro=0
            with lean.native_loss_guard():
                for update in range(warmup_updates+timed_updates):
                    if update==warmup_updates:
                        bench.sync("cuda");tick=time.perf_counter()
                    for _ in range(accumulation):
                        before=time.perf_counter();images,boxes,_=next(iterator)
                        if update>=warmup_updates:data_wait+=time.perf_counter()-before
                        loss=lean._loss(adapter,images,boxes);(loss/accumulation).backward();micro+=1
                    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(),identity["config"]["clip_grad"],error_if_nonfinite=True)
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                bench.sync("cuda");elapsed=time.perf_counter()-tick
            rows.append(dict(arm=arm,repeat=1 if number<=3 else 2,timed_updates=timed_updates,
                seconds=elapsed,seconds_per_update=elapsed/timed_updates,data_wait_seconds=data_wait,
                images=timed_updates*identity["config"]["effective_batch"],warmup_updates=warmup_updates,
                same_starting_weights=True,physical_batch=2,effective_batch=16,precision="fp32"))
            print("MATCHED_TRAINING",rows[-1],flush=True)
            del optimizer
        # One common validation workload and common trained model for all samplers.
        phase[0]="validation"
        adapter.model.load_state_dict(state,strict=True)
        positions=np.linspace(0,len(val)-1,512,dtype=int)
        val=val.iloc[positions].reset_index(drop=True)
        val_sampler=lean.DrawSampler();val_sampler.set(list(range(len(val))))
        validation_loader=lean._loader(lean.VerifiedFrames(val,512,ledger),val_sampler,4,runtime,12345)
        started=None;frames=0
        for number,(images,_,batch) in enumerate(validation_loader):
            if number==4:bench.sync("cuda");started=time.perf_counter()
            adapter.predict(images)
            if number>=4:frames+=len(batch)
        bench.sync("cuda");seconds=time.perf_counter()-started
        validation=dict(frames=frames,seconds=seconds,images_per_second=frames/seconds,
            note="Short source-proportional spaced validation probe, same weights/batch 4; not a full-epoch time guarantee")
        (output/"matched_validation_probe.json").write_text(json.dumps(validation,indent=2)+"\n",encoding="utf-8")
        print("MATCHED_VALIDATION",validation,flush=True)
    finally:
        lean._close_loader(loader)
        if validation_loader is not None:lean._close_loader(validation_loader)
        del adapter
        torch.cuda.empty_cache();finish_monitor()
    pd.DataFrame(rows).to_csv(output/"matched_training_probe.csv",index=False)
    return rows,validation


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--benchmark",action="store_true")
    args=parser.parse_args();sys.stdout.reconfigure(encoding="utf-8")
    root=ROOT/"notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1"
    run=Path(read(root/"LATEST.json")["directory"]);identity=read(run/"identity.json")
    for name,expected in identity["code"].items():assert bench.rf.file_hash(ROOT/"notebooks/video_pipeline"/(name+".py"))==expected
    protocol=dict(run=digest(identity),tool=bench.rf.file_hash(__file__),benchmark=args.benchmark,
        created_utc=datetime.now(timezone.utc).isoformat(),
        detector_experiment_updates=0,disposable_model_only=True,
        trace=repr(sys.gettrace()),profile=repr(sys.getprofile()),torch_threads=torch.get_num_threads())
    output=run/"reports/timing_diagnosis"/digest(protocol)[:16];output.mkdir(parents=True,exist_ok=True)
    phases=timing_phases(run,output)
    print("TIMING_PHASES",output,flush=True)
    for label,subset in (("informed_fast",phases.query("arm=='budget_informed' and epoch>=19")),
                         ("informed_slow",phases.query("arm=='budget_informed' and epoch>=7 and epoch<=16 and epoch!=13"))):
        print(label,subset[["train_seconds","median_interior_256frame_seconds","CPU_post_inference_seconds"]].median().to_dict(),flush=True)
    cpu=cpu_scoring_probe(run,output)
    if args.benchmark:
        rows,val=matched_probe(run,identity,output)
        protocol.update(disposable_optimizer_updates=48,validation_probe=val)
    protocol.update(directory=str(output),cpu_scoring=cpu)
    (output/"summary.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    print("TIMING_PROBE_COMPLETE",output,flush=True)


if __name__=="__main__":main()
