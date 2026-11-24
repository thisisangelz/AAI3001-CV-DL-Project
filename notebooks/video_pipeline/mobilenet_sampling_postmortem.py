"""Read-only postmortem of the fixed epoch-12 sampling experiment.

Cached full-validation predictions locate regressions. A predeclared, component-
stratified sample and separately marked illustrative cases receive native stage
traces. No model, training helper, checkpoint or original report is modified.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import mobilenet_sampling_experiment as sampling
from . import mobilenet_sampling_reference as reference
from . import detector_pipeline_audit as pipeline
from . import detector_stage_diagnostic as stage
from .detection import box_iou_matrix

MODELS = ("original12", "balanced12", "balanced6")
STAGES = ("rpn_all", "roi_decoded_all", "roi_before_nms", "roi_after_nms_uncapped",
          "final_native_floor", "final_conf_0.50")


def prepare(project):
    project = Path(project).resolve()
    output = project / "notebooks/work/mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot"
    run = Path(sampling.read(output / "LATEST.json")["directory"])
    identity = sampling.read(run / "identity.json")
    for name, digest in identity["code"].items():
        sampling.bench.require(sampling.bench.rf.file_hash(Path(sampling.__file__).with_name(name + ".py")) == digest,
                               "Training helper changed: " + name)
    train = sampling.bench.data.load_manifest(run / "inputs/train.csv")
    val = sampling.bench.data.load_manifest(run / "inputs/val.csv")
    ref_dir = next(d for d in (run / "original_epoch12_reference").iterdir()
                   if (d / "comparison.csv").is_file())
    suite = project / "notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
    checkpoints = dict(original12=suite / "models/fasterrcnn_mobile/best.pt",
        balanced12=run / "models/source_component/epochs/epoch_0012.pt",
        balanced6=run / "models/source_component/epochs/epoch_0006.pt")
    hashes = {name: sampling.bench.rf.file_hash(path) for name, path in checkpoints.items()}
    sampling.bench.require(hashes["original12"] == reference.EXPECTED_EPOCH12, "Wrong original checkpoint")
    ledger_path = project / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/image_index.json"
    audit_identity = dict(schema=1, base_run=sampling.bench.rf.digest(identity), checkpoints=hashes,
        helper_sha256=sampling.bench.rf.file_hash(__file__),
        pipeline_sha256=sampling.bench.rf.file_hash(pipeline.__file__),
        stage_sha256=sampling.bench.rf.file_hash(stage.__file__),
        stage_sampling="96 ChimpACT val (32/component), 52 PanAf val (2/component), 32 ChimpACT train (2/component)",
        diagnostic_only=True, primary_metric="equal-source full-validation AP50:95")
    directory = run / "sampling_postmortem" / sampling.bench.rf.digest(audit_identity)[:16]
    sampling.bench.rf.guard_config(directory / "identity.json", audit_identity)
    paths = dict(original12=ref_dir / "predictions/original_source_frame/epoch_0012/val/shards",
        balanced12=run / "predictions/source_component/epoch_0012/val/shards",
        balanced6=run / "predictions/source_component/epoch_0006/val/shards")
    return dict(project=project, run=run, directory=directory, config=identity["config"],
                train=train, val=val, checkpoints=checkpoints, hashes=hashes,
                paths=paths, ledger=sampling.read(ledger_path), reference=ref_dir, identity=audit_identity)


def predictions(context, model):
    records = [r for p in sorted(context["paths"][model].glob("*.json"))
               for r in sampling.read(p)["records"]]
    sampling._verify_records(records, context["val"])
    return {r["sample_id"]: r for r in records}


def frame_metrics(record):
    boxes, gt = record["pred_boxes"], record["gt_boxes"]
    scores = np.asarray(record["scores"])
    ious = box_iou_matrix(boxes, gt)
    out = dict(GT=len(gt), detections=len(boxes))
    for confidence, label in [(0.001, "floor"), (.5, "c50")]:
        selected = np.flatnonzero(scores >= confidence)
        sub = ious[selected]
        for threshold, suffix in [(.5, "50"), (.75, "75")]:
            matches = pipeline._score_matches(sub, scores[selected], threshold)
            out[f"TP{suffix}_{label}"] = len(matches)
            out[f"FN{suffix}_{label}"] = len(gt) - len(matches)
            out[f"FP{suffix}_{label}"] = len(selected) - len(matches)
        best = sub.max(axis=0) if len(selected) else np.zeros(len(gt))
        out["mean_best_IoU_" + label] = float(best.mean()) if len(best) else np.nan
    return out


def exposure(context):
    rows, count = context["train"], context["config"]["draws_per_epoch"]
    metadata = []
    for r in rows.to_dict("records"):
        metadata.append(pipeline._categories(r, pipeline.DEFAULTS))
    meta = pd.DataFrame(metadata)
    summaries, components, epochs = [], [], []
    for arm in sampling.ARMS:
        weights = sampling.weights(rows, arm)
        cumulative = np.zeros(len(rows), dtype=np.int64)
        for epoch in range(12):
            indices = sampling.draw_indices(rows, arm, count, 42, epoch)
            counts = np.bincount(indices, minlength=len(rows)); cumulative += counts
            for source in sorted(rows.source_id.unique()):
                mask = rows.source_id.eq(source).to_numpy()
                epochs.append(dict(arm=arm, epoch=epoch+1, source=source, draws=int(counts[mask].sum()),
                    unique_frames=int((counts[mask] > 0).sum()),
                    cumulative_unique_frames=int((cumulative[mask] > 0).sum())))
        for source, group in rows.groupby("source_id"):
            index = group.index.to_numpy(); probability = weights[index]/weights[index].sum()
            summaries.append(dict(arm=arm, source=source, pool_frames=len(group),
                expected_crowded_pct=100*float(np.dot(probability, meta.loc[index,"crowded"])),
                expected_overlapping_pct=100*float(np.dot(probability, meta.loc[index,"overlapping"])),
                expected_small_frame_pct=100*float(np.dot(probability, meta.loc[index,"small"])),
                expected_empty_pct=100*float(np.dot(probability, group.num_chimps.eq(0))),
                expected_chimps_per_frame=float(np.dot(probability, group.num_chimps)),
                expected_fps50_pct=100*float(np.dot(probability, group.fps.ge(49))),
                draws_12_epochs=int(cumulative[index].sum()), unique_frames_12_epochs=int((cumulative[index] > 0).sum()),
                never_drawn_frames_12_epochs=int((cumulative[index] == 0).sum())))
        for (source, component), group in rows.groupby(["source_id","component_uid"]):
            idx = group.index.to_numpy()
            components.append(dict(arm=arm, source=source, component_uid=component, frames=len(group),
                draws=int(cumulative[idx].sum()), draws_per_pool_frame=float(cumulative[idx].mean()),
                unique_drawn_frames=int((cumulative[idx] > 0).sum()), mean_chimps=group.num_chimps.mean(),
                crowded_pct=100*meta.loc[idx,"crowded"].mean(), overlapping_pct=100*meta.loc[idx,"overlapping"].mean(),
                fps50_pct=100*group.fps.ge(49).mean()))
    out=context["directory"]
    pd.DataFrame(summaries).to_csv(out / "exposure_summary.csv",index=False)
    pd.DataFrame(components).to_csv(out / "exposure_components.csv",index=False)
    pd.DataFrame(epochs).to_csv(out / "exposure_epochs.csv",index=False)


def cached_analysis(context):
    out=context["directory"]; exposure(context)
    rows=context["val"].set_index("sample_id").to_dict("index")
    tables=[]
    for model in MODELS:
        records=predictions(context,model)
        data=[]
        for sid,record in records.items():
            row=rows[sid]
            data.append(dict(model=model,sample_id=sid,source=row["source_id"],component_uid=row["component_uid"],
                video_id=row["video_id"],centre_frame=row["centre_frame"],
                **pipeline._categories(row,pipeline.DEFAULTS),**frame_metrics(record)))
        table=pd.DataFrame(data);tables.append(table)
        table.to_csv(out / f"frames_{model}.csv",index=False)
        # Per-component AP is computed only for ChimpACT (all 1,900 frames).
        full=[]
        for component, group in context["val"].loc[context["val"].source_id.eq("chimpact")].groupby("component_uid"):
            full.append(dict(model=model,component_uid=component,frames=len(group),
                **sampling.ap_metrics([records[s] for s in group.sample_id])))
        pd.DataFrame(full).to_csv(out/f"full_chimpact_components_{model}.csv",index=False)
        print("Cached predictions analysed:",model,flush=True)
        del records
    joined=pd.concat(tables,ignore_index=True)
    numeric=[c for c in joined if c.startswith(("TP","FP","FN")) or c in ["GT","detections"]]
    joined.groupby(["model","source","component_uid"])[numeric].sum().reset_index().to_csv(out/"component_counts.csv",index=False)
    cohort=[]
    for (model,source),group in joined.groupby(["model","source"]):
        for category in ["all","crowded","overlapping","small","ordinary","empty"]:
            part=group if category=="all" else group.loc[group[category]]
            cohort.append(dict(model=model,source=source,cohort=category,frames=len(part),
                **{c:part[c].sum() for c in numeric}))
    pd.DataFrame(cohort).to_csv(out/"cohort_counts.csv",index=False)
    original=tables[0].set_index("sample_id");balanced=tables[1].set_index("sample_id")
    comparison=original[["source","component_uid","video_id","centre_frame","GT"]].copy()
    comparison["lost_TP75_c50"]=original.TP75_c50-balanced.TP75_c50
    comparison["lost_TP75_floor"]=original.TP75_floor-balanced.TP75_floor
    comparison["lost_IoU"]=original.mean_best_IoU_floor-balanced.mean_best_IoU_floor
    comparison["extra_FP50_c50"]=balanced.FP50_c50-original.FP50_c50
    comparison.to_csv(out/"frame_deltas.csv")
    # Three regressions: one per ChimpACT component; PanAf improvement and a stable control.
    cases=[]
    for i,(component,part) in enumerate(comparison.loc[comparison.source.eq("chimpact")].groupby("component_uid"),1):
        picked=part.sort_values(["lost_TP75_floor","lost_TP75_c50","lost_IoU"],ascending=False).iloc[0]
        cases.append(dict(case_id=f"R{i}",sample_id=picked.name,kind="largest tight-box regression in component"))
    pan=comparison.loc[comparison.source.eq("panaf500_chimp")]
    pick=pan.sort_values(["lost_TP75_floor","lost_TP75_c50","lost_IoU"]).iloc[0]
    cases.append(dict(case_id="P1",sample_id=pick.name,kind="PanAf improvement counterexample"))
    stable=comparison.loc[comparison.source.eq("chimpact") & comparison.GT.between(1,3)
        & comparison.lost_TP75_floor.eq(0) & comparison.lost_TP75_c50.eq(0)]
    best=original.loc[stable.index].sort_values(["TP75_floor","TP75_c50"],ascending=False)
    if len(best):cases.append(dict(case_id="C1",sample_id=best.index[0],kind="stable successful comparison"))
    pd.DataFrame(cases).to_csv(out/"cases.csv",index=False)
    selected=[]
    for split,source,n in [("val","chimpact",32),("val","panaf500_chimp",2),("train","chimpact",2)]:
        pool=context[split].loc[context[split].source_id.eq(source)]
        for component,part in pool.groupby("component_uid"):
            part=part.copy();part["rank"]=[pipeline._rank(42,"sampling-postmortem-stage",s) for s in part.sample_id]
            sample=part.sort_values("rank").head(n).drop(columns="rank")
            for row in sample.to_dict("records"):
                selected.append(row|dict(panel="representative",population_weight=len(part)/len(sample),
                    case_id="representative",is_focus=False,representative=True,geometry_stress=False,review_stress=False,
                    **pipeline._categories(row,pipeline.DEFAULTS)))
    existing={r["sample_id"] for r in selected}
    for case in cases:
        if case["sample_id"] in existing:continue
        row=context["val"].loc[context["val"].sample_id.eq(case["sample_id"])].iloc[0].to_dict()
        selected.append(row|dict(panel="illustration",population_weight=0.,case_id=case["case_id"],is_focus=True,
            representative=False,geometry_stress=False,review_stress=True,**pipeline._categories(row,pipeline.DEFAULTS)))
    sampling.bench.data.save_manifest(pd.DataFrame(selected),out/"stage_sample.csv")
    print("Selected stage frames:",len(selected),"; illustrations excluded from aggregate stage estimates",flush=True)


def trace(context):
    rows=sampling.bench.data.load_manifest(context["directory"] / "stage_sample.csv")
    for model in MODELS:
        pool=rows if model!="balanced6" else rows.loc[rows.source_id.eq("chimpact") & rows.split.eq("val")]
        pending=[r for r in pool.to_dict("records") if not (context["directory"] / "traces" / model / (r["sample_id"]+".json")).is_file()]
        if not pending:continue
        payload=torch.load(context["checkpoints"][model],map_location="cpu",weights_only=False)
        adapter=sampling.bench.Adapter("fasterrcnn_mobile",context["config"],pretrained=False,device="cuda")
        adapter.model.load_state_dict(payload["model"],strict=True);adapter.model.eval();del payload
        try:
            for i,row in enumerate(pending,1):
                sampling.bench.require(sampling.bench.rf.file_hash(row["image_path"])==context["ledger"][row["sample_id"]],"JPEG changed")
                image,_,_=sampling.bench.Frames(pd.DataFrame([row]),512)[0]
                record=pipeline.trace_frame(adapter,image,row,pipeline.DEFAULTS)
                record.update(model=model,analysis_identity=sampling.bench.rf.digest(context["identity"]),panel=row["panel"])
                sampling.atomic_json(record,context["directory"] / "traces" / model / (row["sample_id"]+".json"))
                if i%16==0 or i==len(pending):print("Traced",model,i,"/",len(pending),flush=True)
        finally:
            del adapter;gc.collect();torch.cuda.empty_cache()
    stage_analysis(context)


def stage_analysis(context):
    out=context["directory"];gt_rows=[];frame_rows=[]
    for model in MODELS:
        for path in sorted((out/"traces"/model).glob("*.json")):
            record=sampling.read(path)
            sampling.bench.require(record["analysis_identity"]==sampling.bench.rf.digest(context["identity"]),"Foreign trace")
            metrics,gt,_,_=pipeline.analyse_trace(record,pipeline.DEFAULTS)
            key=dict(model=model,sample_id=record["sample_id"],source=record["source_id"],split=record["split"],
                component_uid=record["component_uid"],representative=record["representative"],weight=record["population_weight"])
            for m in metrics:
                if m["stage"] in STAGES:frame_rows.append(key|{k:v for k,v in m.items() if k!="best_IoU"})
            for g in gt:
                values={name:float(g[name+"_best_IoU"]) for name in STAGES}
                if values["roi_decoded_all"]<.75:reason="no_refined_box_at_75"
                elif values["roi_before_nms"]<.75:reason="tight_box_removed_by_score_floor_or_size"
                elif values["roi_after_nms_uncapped"]<.75:reason="all_tight_boxes_lost_at_NMS"
                elif values["final_native_floor"]<.75:reason="tight_box_lost_at_count_cap"
                elif values["final_conf_0.50"]<.75:reason="tight_box_only_below_confidence_0.50"
                else:reason="tight_box_survives_confidence_0.50"
                gt_rows.append(key|g|dict(failure_stage_75=reason))
    per_gt=pd.DataFrame(gt_rows);frames=pd.DataFrame(frame_rows)
    per_gt.to_csv(out/"stage_per_gt.csv",index=False);frames.to_csv(out/"stage_per_frame.csv",index=False)
    sample=frames.loc[frames.representative]
    summary=[]
    for (model,source,split,name),part in sample.groupby(["model","source","split","stage"]):
        gt=float(np.dot(part.weight,part.GT))
        summary.append(dict(model=model,source=source,split=split,stage=name,frames=len(part),GT=int(part.GT.sum()),
            weighted_GT=gt,**{k+"_pct":100*float(np.dot(part.weight,part[k]))/gt if gt else np.nan
                            for k in ["covered_50","covered_75","potential_matches_50","potential_matches_75"]}))
    pd.DataFrame(summary).to_csv(out/"stage_summary.csv",index=False)
    counts=[]
    for key,part in per_gt.loc[per_gt.representative].groupby(["model","source","split","failure_stage_75"]):
        counts.append(dict(zip(["model","source","split","reason"],key))|dict(GT=len(part),weighted_GT=part.weight.sum()))
    pd.DataFrame(counts).to_csv(out/"stage_failure_counts.csv",index=False)
    print("Stage summaries saved",flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=["cache","trace","summarise"],default="cache")
    args=parser.parse_args();context=prepare(Path(__file__).resolve().parents[2])
    print("REPORT",context["directory"],flush=True)
    if args.phase=="cache":cached_analysis(context)
    elif args.phase=="trace":trace(context)
    else:stage_analysis(context)


if __name__=="__main__":main()
