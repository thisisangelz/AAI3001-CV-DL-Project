"""Diagnostic counterfactuals on temporary models and saved candidate boxes."""
from pathlib import Path
import gc
import sys

import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_sampling_postmortem as analysis
from video_pipeline import mobilenet_sampling_experiment as sampling
from video_pipeline import detector_pipeline_audit as pipeline
from video_pipeline.detection import box_iou_matrix


def oracle_nms(context):
    output=[]
    for model in analysis.MODELS:
        for path in (context["directory"]/"traces"/model).glob("*.json"):
            r=sampling.read(path)
            if not r["representative"]:continue
            before=r["stages"]["roi_before_nms"]
            ious=box_iou_matrix(before["boxes"],r["gt_boxes"])
            if len(before["boxes"]) and len(r["gt_boxes"]):
                oracle=ious.max(axis=1)
                keep=nms(torch.tensor(before["boxes"],dtype=torch.float64),
                         torch.tensor(oracle,dtype=torch.float64),r["settings"]["roi_nms"]).tolist()
                # Same native output cap; only the ordering score changes.
                keep=keep[:r["settings"]["roi_detection_limit"]]
            else:keep=[]
            native=box_iou_matrix(r["stages"]["final_native_floor"]["boxes"],r["gt_boxes"])
            output.append(dict(model=model,source=r["source_id"],split=r["split"],sample_id=r["sample_id"],
                weight=r["population_weight"],GT=len(r["gt_boxes"]),
                before=len(pipeline.maximum_matches(ious,.75)),
                native=len(pipeline.maximum_matches(native,.75)),
                oracle=len(pipeline.maximum_matches(ious[keep],.75))))
    frame=pd.DataFrame(output);frame.to_csv(context["directory"]/"oracle_nms_frames.csv",index=False)
    summary=[]
    for key,part in frame.groupby(["model","source","split"]):
        total=np.dot(part.weight,part.GT)
        summary.append(dict(zip(["model","source","split"],key))|
            {k+"_geometric_recall75_pct":100*np.dot(part.weight,part[k])/total for k in ["before","native","oracle"]})
    pd.DataFrame(summary).to_csv(context["directory"]/"oracle_nms_summary.csv",index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False),flush=True)


def normalisation(context):
    directory=context["directory"]/"normalisation_probe"
    identity=dict(postmortem=sampling.bench.rf.digest(context["identity"]),
        helper=sampling.bench.rf.file_hash(__file__),
        note="Exploratory buffer-swap diagnostic, not training or a proposed deployable model")
    sampling.bench.rf.guard_config(directory/"identity.json",identity)
    rows=sampling.bench.data.load_manifest(context["directory"]/"stage_sample.csv")
    rows=rows.loc[rows.representative & rows.split.eq("val")].reset_index(drop=True)
    states={name:torch.load(path,map_location="cpu",weights_only=False)["model"] for name,path in context["checkpoints"].items()}
    buffers=[k for k in states["balanced12"] if k.endswith(("running_mean","running_var","num_batches_tracked"))]
    result=[]
    for variant,donor in [("balanced12_native","balanced12"),("balanced12_with_epoch6_BN","balanced6"),
                          ("balanced12_with_original12_BN","original12")]:
        path=directory/(variant+".json")
        if path.exists():records=sampling.read(path)["records"]
        else:
            state={k:(states[donor][k] if k in buffers else value) for k,value in states["balanced12"].items()}
            adapter=sampling.bench.Adapter("fasterrcnn_mobile",context["config"],pretrained=False,device="cuda")
            adapter.model.load_state_dict(state,strict=True);adapter.model.eval()
            digest=sampling.state_hash(adapter.model.state_dict())
            records=[]
            dataset=sampling.VerifiedFrames(rows,512,context["ledger"])
            loader=torch.utils.data.DataLoader(dataset,batch_size=4,num_workers=0,collate_fn=sampling.bench.collate)
            try:
                for images,_,batch in loader:
                    output=adapter.predict(images)
                    for row,(boxes,scores) in zip(batch,output,strict=True):
                        scale=np.asarray([row["width"],row["height"]]*2)/512
                        records.append({k:row[k] for k in ["sample_id","source_id","video_id","component_uid","width","height","gt_boxes"]}|
                            dict(pred_boxes=(np.asarray(boxes).reshape(-1,4)*scale).tolist(),scores=scores))
                assert sampling.state_hash(adapter.model.state_dict())==digest
                sampling.atomic_json(dict(identity=sampling.bench.rf.digest(identity),variant=variant,BN_donor=donor,
                    buffer_count=len(buffers),records=records),path)
            finally:
                del adapter;gc.collect();torch.cuda.empty_cache()
        table=sampling.score(records).assign(variant=variant,scope="unweighted component-balanced 148-frame validation subset")
        result.append(table)
        print("Normalisation probe:",variant,table[["source","AP50_95"]].round(3).to_dict("records"),flush=True)
    pd.concat(result,ignore_index=True).to_csv(directory/"metrics.csv",index=False)


if __name__=="__main__":
    context=analysis.prepare(Path(__file__).resolve().parents[1])
    oracle_nms(context)
    normalisation(context)
    assert all(sampling.bench.rf.file_hash(p)==context["hashes"][name] for name,p in context["checkpoints"].items())
