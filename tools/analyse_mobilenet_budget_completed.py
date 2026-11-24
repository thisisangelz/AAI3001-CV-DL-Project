"""CPU-only analysis of completed random/informed budget runs and native control.

Uses saved selections, histories and full-validation detections. No training,
detector forwards, notebook edits or edits to fingerprinted experiment helpers.
"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))
from video_pipeline import mobilenet_sampling_experiment as lean
from video_pipeline import mobilenet_condition_comparison as conditions
from video_pipeline.comparison import coco_annotations

ARMS = ("historical_control", "budget_random", "budget_informed")
LABELS = {"historical_control":"Full-budget control", "budget_random":"Random 75%", "budget_informed":"Informed 75%"}
COLORS = dict(zip(ARMS, ("#3975b7", "#e68a2e", "#389663")))


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def file_hash(path): return sha256(Path(path).read_bytes()).hexdigest()


def manifest(path):
    result = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    for column in ("gt_boxes", "gt_chimp_ids", "instance_uids"):
        result[column] = result[column].map(json.loads)
    return result


def exposure(run, identity, train, clusters, histories, output):
    n = len(train); source = train.source_id.to_numpy()
    weights = torch.tensor(1/train.groupby("source_id").sample_id.transform("size").to_numpy(float), dtype=torch.double)
    counts = {arm:np.zeros(n, np.int64) for arm in ARMS}
    group_index, _ = pd.factorize(clusters.anchor_id)
    strata = pd.factorize(pd.MultiIndex.from_frame(clusters[["source", "component_uid", "group", "size_bin", "any_edge"]]))[0]
    rows = []
    for epoch in range(1, 26):
        native = torch.multinomial(weights, int(identity["native_config"]["draws_per_epoch"]), replacement=True,
            generator=torch.Generator().manual_seed(identity["config"]["seed"]+epoch-1)).tolist()
        assert digest(native) == histories["historical_control"].set_index("epoch").loc[epoch,"draw_sequence_sha256"]
        choices = {"historical_control":native}
        for arm in ARMS[1:]:
            saved = read(run/"sampling"/arm/f"epoch_{epoch:04d}.json")
            assert saved["run"] == digest(identity) and saved["epoch"] == epoch
            assert saved["sha256"] == digest(saved["indices"])
            assert saved["sha256"] == histories[arm].set_index("epoch").loc[epoch,"draw_sequence_sha256"]
            assert len(saved["indices"]) == len(set(saved["indices"])) == identity["config"]["draws_per_epoch"]
            choices[arm] = saved["indices"]
        assert np.array_equal(np.bincount(strata[choices["budget_random"]], minlength=int(strata.max())+1),
                              np.bincount(strata[choices["budget_informed"]], minlength=int(strata.max())+1))
        for arm, indices in choices.items():
            selected = np.asarray(indices, dtype=np.int64)
            counts[arm] += np.bincount(selected, minlength=n)
            for s in sorted(train.source_id.unique()):
                mask = source == s; part = selected[source[selected] == s]
                seen = counts[arm][mask]
                rows.append(dict(arm=arm, epoch=epoch, source=s, draws=len(part), unique_frames=len(np.unique(part)),
                    visual_groups=len(np.unique(group_index[part])), clips=clusters.iloc[part].video_id.nunique(),
                    recordings=clusters.iloc[part].component_uid.nunique(),
                    cumulative_frames=int((seen > 0).sum()), pool_frames=int(mask.sum()),
                    cumulative_mean_presentations=float(seen.mean())))
    per_epoch = pd.DataFrame(rows); per_epoch.to_csv(output/"exposure_by_epoch.csv", index=False)
    summary = []
    for arm in ARMS:
        for s in sorted(train.source_id.unique()):
            mask = source == s; seen = counts[arm][mask]
            part = clusters.loc[mask]
            summary.append(dict(arm=arm, source=s, pool_frames=len(part), seen_frames=int((seen>0).sum()),
                unseen_frames=int((seen==0).sum()), mean_frame_presentations=float(seen.mean()),
                seen_recordings=part.loc[seen>0].component_uid.nunique(), seen_clips=part.loc[seen>0].video_id.nunique(),
                mean_visual_groups_per_epoch=float(per_epoch.query("arm==@arm and source==@s").visual_groups.mean()),
                mean_unique_frames_per_epoch=float(per_epoch.query("arm==@arm and source==@s").unique_frames.mean())))
    summary = pd.DataFrame(summary); summary.to_csv(output/"exposure_summary.csv", index=False)
    return per_epoch, summary


def predictions(run, identity, val, best_epochs):
    provenance = read(run/"historical_prediction_provenance.json")
    assert file_hash(provenance["cache"]) == provenance["sha256"]
    historical = read(provenance["cache"])
    assert historical["identity"]["checkpoint"] == identity["control_sha256"]
    assert historical["identity"]["config"] == identity["native_config"]
    result = {"historical_control":historical["records"]}
    for arm in ARMS[1:]:
        directory = run/"predictions"/arm/f"epoch_{best_epochs[arm]:04d}"/"val"
        signature = read(directory/"identity.json")
        assert signature["run"] == digest(identity) and signature["epoch"] == best_epochs[arm]
        records = []
        for path in sorted((directory/"shards").glob("*.json")):
            shard = read(path); assert shard["identity"] == digest(signature)
            records.extend(shard["records"])
        result[arm] = records
    for records in result.values(): lean._verify_records(records, val)
    return result


def precision_by_iou(records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with redirect_stdout(StringIO()):
        gt = COCO(); gt.dataset = coco_annotations(records); gt.createIndex()
        detections = [dict(image_id=i, category_id=0, score=float(s), bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]])
            for i,r in enumerate(records,1) for b,s in zip(r["pred_boxes"],r["scores"],strict=True)]
        found = gt.loadRes(detections)
        evaluation = COCOeval(gt, found, "bbox"); evaluation.evaluate(); evaluation.accumulate()
    precision = evaluation.eval["precision"][:, :, 0, 0, -1]
    return [100*float(p[p>=0].mean()) for p in precision]


def iou_curves(records, comparison, output):
    rows = []
    for arm in ARMS:
        for source in ("chimpact", "panaf500_chimp"):
            print("Scoring cached IoU curve", arm, source, flush=True)
            values = precision_by_iou([r for r in records[arm] if r["source_id"] == source])
            expected = comparison.loc[comparison.arm.eq(arm)&comparison.source.eq(source)].iloc[0]
            assert abs(np.mean(values)-expected.AP50_95)<1e-5
            assert abs(values[0]-expected.AP50)<1e-5 and abs(values[5]-expected.AP75)<1e-5
            rows.extend(dict(arm=arm,source=source,IoU=round(.5+.05*i,2),AP=value) for i,value in enumerate(values))
    table = pd.DataFrame(rows)
    macro = table.groupby(["arm","IoU"],as_index=False).AP.mean().assign(source="source_macro")
    table = pd.concat([table,macro],ignore_index=True)
    table.to_csv(output/"AP_by_IoU.csv",index=False)
    return table


def plots(comparison, runtime, histories, exposures, curves, identity, output):
    fig,axes = plt.subplots(2,2,figsize=(15,10),layout="constrained")
    sources = ("source_macro","chimpact","panaf500_chimp")
    x=np.arange(3)
    for j,arm in enumerate(ARMS):
        p=comparison.loc[comparison.arm.eq(arm)].set_index("source").loc[list(sources)]
        axes[0,0].bar(x+(j-1)*.25,p.AP50_95,width=.25,label=LABELS[arm],color=COLORS[arm])
    axes[0,0].set(xticks=x,xticklabels=["Equal-source mean","ChimpACT","PanAf"],ylabel="AP50:95 (%)",title="Selected full-validation checkpoints")
    axes[0,0].legend(fontsize=8)
    rt=runtime.set_index("arm").loc[list(ARMS)]
    axes[0,1].bar(x,rt.committed_train_seconds/3600,label="Training")
    axes[0,1].bar(x,rt.committed_validation_seconds/3600,bottom=rt.committed_train_seconds/3600,label="Full validation")
    axes[0,1].set(xticks=x,xticklabels=[LABELS[a] for a in ARMS],ylabel="Recorded work (hours)",title="Actual logged time; throughput was not controlled")
    axes[0,1].legend(fontsize=8)
    for arm,h in histories.items():
        axes[1,0].plot(h.epoch,(h.train_seconds+h.val_seconds)/60,"o-",label=LABELS[arm],color=COLORS[arm])
    axes[1,0].set(xlabel="Completed epoch",ylabel="Training + validation (minutes)",title="Large timing regime changes within runs")
    axes[1,0].legend(fontsize=8);axes[1,0].grid(alpha=.2)
    e=exposures.groupby(["arm","source"]).visual_groups.mean().unstack("arm").loc[["chimpact","panaf500_chimp"]]
    for j,arm in enumerate(ARMS): axes[1,1].bar(np.arange(2)+(j-1)*.25,e[arm],width=.25,color=COLORS[arm],label=LABELS[arm])
    axes[1,1].set(xticks=[0,1],xticklabels=["ChimpACT","PanAf"],ylabel="Distinct strict visual groups per epoch",title="Did selection change the intended exposure?")
    axes[1,1].legend(fontsize=8)
    fig.savefig(output/"performance_time_and_exposure.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout="constrained")
    for arm,h in histories.items():
        native=arm=="historical_control"; key="native_config" if native else "config"
        updates=identity[key]["draws_per_epoch"]//identity[key]["effective_batch"]
        macro=h.source_macro_AP50_95*100 if native else h.val_source_macro_AP50_95
        chimp=h.chimpact_AP50_95*100 if native else h.val_chimpact_AP50_95
        axes[0,0].plot(h.epoch*updates,macro,"o-",color=COLORS[arm],label=LABELS[arm])
        axes[0,1].plot(h.epoch,chimp,"o-",color=COLORS[arm],label=LABELS[arm])
        for j,source in enumerate(("chimpact","panaf500_chimp")):
            part=curves.loc[curves.arm.eq(arm)&curves.source.eq(source)].sort_values("IoU")
            axes[1,j].plot(part.IoU,part.AP,"o-",color=COLORS[arm],label=LABELS[arm])
    axes[0,0].set(title="Full-validation mean AP by update count",xlabel="Optimiser updates",ylabel="AP50:95 (%)")
    axes[0,1].set(title="Full-validation ChimpACT AP",xlabel="Completed epoch",ylabel="AP50:95 (%)")
    for j,source in enumerate(("ChimpACT","PanAf")): axes[1,j].set(title=source+": localisation strictness",xlabel="IoU threshold",ylabel="AP at this IoU (%)")
    for ax in axes.flat: ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(output/"learning_and_IoU_curves.png",dpi=140);plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root=ROOT/"notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1"
    run=Path(read(root/"LATEST.json")["directory"]);identity=read(run/"identity.json")
    control=ROOT/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile"
    histories={"historical_control":pd.read_csv(control/"history.csv")}
    best={"historical_control":20}
    for arm in ARMS[1:]:
        status=read(run/"models"/arm/"status.json");assert status["finished"] and status["completed_epochs"]==25
        h=pd.read_csv(run/"models"/arm/"history.csv");assert h.epoch.tolist()==list(range(1,26))
        histories[arm]=h
        best[arm]=int(h.sort_values(["val_source_macro_AP50_95","epoch"],ascending=[False,True]).iloc[0].epoch)
        assert best[arm]==status["best_epoch"]
    for name,expected in identity["code"].items(): assert file_hash(ROOT/"notebooks/video_pipeline"/(name+".py"))==expected
    comparison=pd.read_csv(run/"reports/final/comparison.csv")
    runtime=pd.read_csv(run/"reports/final/runtime.csv")
    protocol=dict(run=digest(identity),histories={a:file_hash((control if a=="historical_control" else run/"models"/a)/"history.csv") for a in ARMS},
        comparison=file_hash(run/"reports/final/comparison.csv"),tool=file_hash(__file__),selected_epochs=best,
        completed_epochs=25,detector_forwards=0,optimiser_steps=0,single_seed=True)
    output=run/"reports/completed_budget_analysis"/digest(protocol)[:16];output.mkdir(parents=True,exist_ok=True)
    train,val=manifest(run/"inputs/train.csv"),manifest(run/"inputs/val.csv")
    clusters=pd.read_csv(run/"inputs/strict_clusters.csv");assert clusters.sample_id.tolist()==train.sample_id.tolist()
    print("Auditing all three actual exposure sequences",flush=True)
    epochs,summary=exposure(run,identity,train,clusters,histories,output)
    print(summary.round(3).to_string(index=False),flush=True)
    records=predictions(run,identity,val,best)
    curves=iou_curves(records,comparison,output)
    plots(comparison,runtime,histories,epochs,curves,identity,output)
    comparison.to_csv(output/"selected_checkpoint_metrics.csv",index=False)
    runtime.to_csv(output/"actual_runtime.csv",index=False)
    protocol["directory"]=str(output)
    (output/"summary.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    print("IOU_CURVES\n",curves.pivot(index=["source","IoU"],columns="arm",values="AP").round(3).to_string(),flush=True)
    print("COMPLETED_ANALYSIS",output,flush=True)


if __name__=="__main__":main()
