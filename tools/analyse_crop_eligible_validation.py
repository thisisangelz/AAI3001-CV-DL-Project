"""Audit real crop exposure and compare untouched, crop-eligible validation frames."""
import ast
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
import gc
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import random
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts"
BASE = ART / "merged512_v3_draw75_v1"
CROP = ART / "merged512_v3_contextcrop20_v1"
OUT = ROOT / "notebooks/work/augmentation_comparison/crop_eligible_analysis"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    import numpy as np
    config = json.loads((CROP / "run_config.json").read_text())
    status = json.loads((CROP / "models/rfdetr_small/pilot_status.json").read_text())
    selected_epoch = status["progress"]["best_epoch"]
    assert selected_epoch == 13
    helper_path = ROOT / "notebooks/video_pipeline/rfdetr_context_crop.py"
    assert hashlib.sha256(helper_path.read_bytes()).hexdigest() == config["crop_implementation"]
    # Load the saved run's exact pure geometry functions, avoiding model/GPU imports.
    names = {"validate_policy", "_seed", "groups", "crop_membership", "choose_crop"}
    nodes = [n for n in ast.parse(helper_path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(np=np, json=json, math=math, random=random, hashlib=hashlib, DEFAULT_POLICY=config["crop_policy"])
    exec(compile(ast.Module(body=nodes,type_ignores=[]), str(helper_path), "exec"),scope)
    choose, make_seed = scope["choose_crop"],scope["_seed"]
    all_frames = read_csv(CROP / "frame_manifest.csv")
    train = [r for r in all_frames if r["split"] == "train"]
    validation = [r for r in all_frames if r["split"] == "val"]
    lookup = {r["sample_id"]:r for r in all_frames}
    for row in all_frames:
        row["boxes"] = json.loads(row["gt_boxes"])

    exposure = {r["sample_id"]:Counter() for r in train}
    source_audit = defaultdict(Counter)
    zooms = defaultdict(list)
    p40 = defaultdict(Counter)
    higher_policy = {**config["crop_policy"],"probability":.4}
    for epoch in range(1,selected_epoch+1):
        trace = read_csv(CROP / f"crop_audit/epoch_{epoch:04d}.csv")
        assert len(trace) == config["sampler"]["epoch_draws"]
        for draw,r in enumerate(trace):
            row = train[int(r["train_index"])]
            assert row["sample_id"] == r["sample_id"] and int(r["draw"]) == draw
            source = r["source_id"]
            selected,applied = int(r["selected"]),int(r["applied"])
            counts = exposure[r["sample_id"]]
            counts.update(draws=1,attempted=selected,applied=applied,native=1-applied)
            source_audit[source].update(draws=1,attempted=selected,applied=applied)
            source_audit[source]["reason_"+r["reason"]] += 1
            if applied:
                zooms[source].append(int(row["width"])/int(r["width"]))
            # Exact draw/seed replay of a 40% gate, without any model training.
            seed = make_seed(config["seed"],epoch-1,draw,row["sample_id"],"crop")
            u = random.Random(seed).random()
            assert selected == int(u < .2)
            if selected:
                p40[source].update(selected=1,applied=applied)
            elif u < .4:
                d = choose(row["boxes"],int(row["width"]),int(row["height"]),higher_policy,seed)
                assert d["selected"]
                p40[source].update(selected=1,applied=int(d["applied"]))
        print("Audited training epoch",epoch,flush=True)
    audit_rows = []
    frame_exposure = []
    for row in train:
        counts = exposure[row["sample_id"]]
        frame_exposure.append(dict(sample_id=row["sample_id"],source_id=row["source_id"],video_id=row["video_id"],
            component_uid=row["component_uid"],draws=counts["draws"],attempted=counts["attempted"],applied=counts["applied"],native=counts["native"]))
    write_csv("training_frame_exposure.csv",frame_exposure)
    write_csv("actually_cropped_training_frames.csv",[r for r in frame_exposure if r["applied"]])
    for source,c in source_audit.items():
        rows = [r for r in frame_exposure if r["source_id"] == source]
        audit_rows.append(dict(source=source,selected_epoch=selected_epoch,pool_frames=len(rows),**dict(c),
            unique_frames_drawn=sum(r["draws"]>0 for r in rows),unique_frames_attempted=sum(r["attempted"]>0 for r in rows),
            unique_frames_cropped=sum(r["applied"]>0 for r in rows),
            cropped_frames_also_native=sum(r["applied"]>0 and r["native"]>0 for r in rows),
            applied_percent=100*c["applied"]/c["draws"],attempt_success_percent=100*c["applied"]/c["attempted"],
            median_linear_zoom=median(zooms[source]),simulated_p40_applied=p40[source]["applied"],
            simulated_p40_applied_percent=100*p40[source]["applied"]/c["draws"]))
    write_csv("training_exposure_summary.csv",audit_rows)
    print("EXPOSURE",json.dumps(audit_rows),flush=True)

    cohorts = {}
    eligibility_rows = []
    for row in validation:
        seed = make_seed(config["seed"],0,0,row["sample_id"],"validation_crop_eligibility_v1")
        d = choose(row["boxes"],int(row["width"]),int(row["height"]),config["crop_policy"],seed,force=True)
        label = "safe_crop_found" if d["applied"] else "candidate_no_safe_crop_found" if d["reason"]=="no_safe_crop" else "no_candidate"
        cohorts[row["sample_id"]] = label
        eligibility_rows.append(dict(sample_id=row["sample_id"],source=row["source_id"],component_uid=row["component_uid"],
            video_id=row["video_id"],cohort=label,GT=len(row["boxes"]),seed=seed,roi=json.dumps(d["roi"]),retained=d["retained"]))
    write_csv("validation_frame_eligibility.csv",eligibility_rows)
    print("VALIDATION COHORTS",dict(Counter((r["source"],r["cohort"]) for r in eligibility_rows)),flush=True)
    errors = read_csv(CROP / "metrics/frame_errors.csv")
    counters = defaultdict(Counter)
    for r in errors:
        key=(r["model"],r["source_id"],cohorts[r["sample_id"]])
        c=counters[key]
        c.update(frames=1,TP=int(r["TP"]),FP=int(r["FP"]),FN=int(r["FN"]))
        if r["component_uid"] != "panaf500_chimp/AUTO-037":
            counters[(r["model"],r["source_id"],cohorts[r["sample_id"]]+"_exclude_AUTO037")].update(
                frames=1,TP=int(r["TP"]),FP=int(r["FP"]),FN=int(r["FN"]))
    scores = []
    for (model,source,cohort),c in counters.items():
        precision=c["TP"]/max(c["TP"]+c["FP"],1)
        recall=c["TP"]/max(c["TP"]+c["FN"],1)
        scores.append(dict(model=model,source=source,cohort=cohort,**dict(c),GT=c["TP"]+c["FN"],
            precision=100*precision,recall=100*recall,F1=100*2*precision*recall/max(precision+recall,1e-12)))
    write_csv("validation_frame_cohort_counts.csv",scores)
    paired = read_csv(ROOT / "notebooks/work/augmentation_comparison/full_validation_analysis/paired_objects.csv")
    object_scores = []
    for source in ["chimpact","panaf500_chimp"]:
        for cohort in ["safe_crop_found","candidate_no_safe_crop_found","no_candidate"]:
            subset = [r for r in paired if r["source"]==source and cohorts[r["sample_id"]]==cohort]
            for category,flag in [("all",None),("small","small"),("overlap","overlap"),("small_and_overlap","joint")]:
                rows=[r for r in subset if flag is None or (r["small"]=="True" and r["overlap"]=="True" if flag=="joint" else r[flag]=="True")]
                if not rows:
                    continue
                counts=[sum(int(r[m+"_TP"]) for r in rows) for m in ["baseline_512","contextcrop_512"]]
                object_scores.append(dict(source=source,cohort=cohort,category=category,GT=len(rows),baseline_TP=counts[0],crop_TP=counts[1],
                    baseline_recall=100*counts[0]/len(rows),crop_recall=100*counts[1]/len(rows),delta_pp=100*(counts[1]-counts[0])/len(rows)))
    write_csv("validation_cohort_object_recall.csv",object_scores)

    # Score full-frame native predictions for the GT-defined safe-crop cohort.
    tree=ast.parse((ROOT / "notebooks/video_pipeline/comparison.py").read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"coco_annotations","detection_ap"}]
    metric_scope=dict(np=np,redirect_stdout=redirect_stdout,StringIO=StringIO)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"repository_coco_metrics","exec"),metric_scope)
    ap=[]
    metadata={}
    for model,directory,filename in [("baseline_512",BASE,"merged_512_val.json"),("contextcrop_512",CROP,"contextcrop_512_val.json")]:
        print("Loading existing predictions for cohort AP:",model,flush=True)
        with (directory / "predictions" / filename).open(encoding="utf-8") as stream:
            payload=json.load(stream)
        meta=payload["metadata"]
        assert meta["frames"]==[r["sample_id"] for r in validation]
        with (directory / "models/rfdetr_small/checkpoint_best_total.pth").open("rb") as stream:
            assert meta["checkpoint_sha256"]==hashlib.file_digest(stream,"sha256").hexdigest()
        metadata[model]={k:meta[k] for k in ["checkpoint_sha256","pixels","min_score","max_detections","adapter"]}
        for source in ["chimpact","panaf500_chimp"]:
            subset=[r for r in payload["records"] if lookup[r["sample_id"]]["source_id"]==source and cohorts[r["sample_id"]]=="safe_crop_found"]
            assert all(r["gt_boxes"]==lookup[r["sample_id"]]["boxes"] for r in subset)
            print("Scoring",model,source,"safe-crop full frames:",len(subset),flush=True)
            values=metric_scope["detection_ap"](subset)
            ap.append(dict(model=model,source=source,cohort="safe_crop_found",frames=len(subset),**values))
            write_csv("validation_safe_cohort_ap.csv",ap)
            print("AP RESULT",ap[-1],flush=True)
            del subset
        del payload
        gc.collect()
    assert all(metadata["baseline_512"][k]==metadata["contextcrop_512"][k] for k in ["pixels","min_score","max_detections","adapter"])
    summary=dict(selected_epoch=selected_epoch,training_exposure=audit_rows,validation_cohort_counts=scores,
        validation_object_recall=object_scores,validation_cohort_ap=ap,metadata=metadata,
        definition="GT-only, fixed per-frame seed; original policy forced once with 12 geometry attempts, probability gate bypassed. Predictions remain unmodified full-frame validation inference.",
        limits=["No accuracy estimate for exact cropped training frames; crop-model training predictions are absent.",
                "A failure to find a safe window in 12 attempts is not proof that no safe window exists.",
                "Cohort analysis is post hoc and not an independent test set or a causal per-frame augmentation effect.",
                "The 40% replay predicts application frequency only; it does not predict model accuracy."])
    (OUT / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Saved analysis:",OUT,flush=True)


def exclusion_ap():
    """Check PanAf cohort AP after removing the recall-dominant recording group."""
    import numpy as np
    summary=json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    eligible={r["sample_id"] for r in read_csv(OUT / "validation_frame_eligibility.csv")
              if r["source"]=="panaf500_chimp" and r["cohort"]=="safe_crop_found"
              and r["component_uid"]!="panaf500_chimp/AUTO-037"}
    tree=ast.parse((ROOT / "notebooks/video_pipeline/comparison.py").read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"coco_annotations","detection_ap"}]
    scope=dict(np=np,redirect_stdout=redirect_stdout,StringIO=StringIO)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"repository_coco_metrics","exec"),scope)
    results=[]
    for model,directory,filename in [("baseline_512",BASE,"merged_512_val.json"),("contextcrop_512",CROP,"contextcrop_512_val.json")]:
        print("AP sensitivity excluding AUTO-037:",model,flush=True)
        with (directory / "predictions" / filename).open(encoding="utf-8") as stream:
            payload=json.load(stream)
        assert payload["metadata"]["checkpoint_sha256"]==summary["metadata"][model]["checkpoint_sha256"]
        subset=[r for r in payload["records"] if r["sample_id"] in eligible]
        assert len(subset)==len(eligible)==7358
        row=dict(model=model,source="panaf500_chimp",cohort="safe_crop_found_exclude_AUTO037",frames=len(subset),**scope["detection_ap"](subset))
        results.append(row)
        print(row,flush=True)
        del payload,subset
        gc.collect()
    write_csv("validation_safe_cohort_ap_exclude_AUTO037.csv",results)
    summary["AP_sensitivity_exclude_AUTO037"]=results
    (OUT / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


def make_plot():
    import os
    os.environ["MPLCONFIGDIR"]=str(OUT / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s=json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.8),layout="constrained")
    ax=axes[0,0]
    for offset,key,label in [(-.18,"applied_percent","Actual: 20% attempt policy"),(.18,"simulated_p40_applied_percent","Replay: 40% attempts (no training)")]:
        values=[r[key] for r in s["training_exposure"]]
        bars=ax.bar([i+offset for i in range(2)],values,width=.35,label=label)
        ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=9)
    ax.set_xticks([0,1],["ChimpACT","PanAf"])
    ax.set(title="Dose: percentage of training draws cropped",ylabel="Draws (%)",ylim=(0,20))
    ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    ap={(r["model"],r["source"]):r for r in s["validation_cohort_ap"]}
    deltas=[100*(ap[("contextcrop_512",src)]["AP50_95"]-ap[("baseline_512",src)]["AP50_95"]) for src in ["chimpact","panaf500_chimp"]]
    ax=axes[0,1]
    values=deltas+[mean(deltas)]
    bars=ax.bar(range(3),values,color=["#bd6151" if v<0 else "#548b55" for v in values])
    ax.bar_label(bars,fmt="%+.2f",padding=3)
    ax.set_xticks(range(3),["ChimpACT\n871 frames","PanAf\n7,755 frames","Equal-source mean"])
    ax.set(title="Full-frame AP50-95 on safe-crop-eligible scenes",ylabel="Crop minus baseline (percentage points)",ylim=(-.9,.8))
    ax.axhline(0,color="#555",lw=.8);ax.grid(axis="y",alpha=.2)
    ax=axes[1,0]
    values=[]
    for src in ["chimpact","panaf500_chimp"]:
        for category in ["small","overlap","small_and_overlap"]:
            values.append(next(r["delta_pp"] for r in s["validation_object_recall"] if r["source"]==src and r["cohort"]=="safe_crop_found" and r["category"]==category))
    bars=ax.bar(range(6),values,color=["#bd6151" if v<0 else "#548b55" for v in values])
    ax.bar_label(bars,fmt="%+.2f",padding=3,fontsize=8)
    ax.set_xticks(range(6),[f"{source}\n{kind}" for source in ["ChimpACT","PanAf"] for kind in ["Small","Overlap","Both"]],fontsize=8)
    ax.set(title="Recall on target objects within eligible scenes",ylabel="Change (points); confidence / IoU = 0.5",ylim=(-4,8))
    ax.axhline(0,color="#555",lw=.8);ax.grid(axis="y",alpha=.2)
    ax=axes[1,1]
    counts={(r["model"],r["source"],r["cohort"]):r for r in s["validation_cohort_counts"]}
    for offset,cohort,label in [(-.18,"safe_crop_found","All eligible PanAf scenes"),(.18,"safe_crop_found_exclude_AUTO037","Exclude AUTO-037 recording group")]:
        a,b=[counts[(m,"panaf500_chimp",cohort)] for m in ["baseline_512","contextcrop_512"]]
        if cohort=="safe_crop_found":
            ap_delta=deltas[1]
        else:
            by_model={r["model"]:r for r in s["AP_sensitivity_exclude_AUTO037"]}
            ap_delta=100*(by_model["contextcrop_512"]["AP50_95"]-by_model["baseline_512"]["AP50_95"])
        values=[b["recall"]-a["recall"],b["F1"]-a["F1"],ap_delta]
        bars=ax.bar([i+offset for i in range(3)],values,width=.35,label=label)
        ax.bar_label(bars,fmt="%+.2f",padding=3,fontsize=8)
    ax.set_xticks(range(3),["Recall at 0.5","F1 at 0.5","AP50-95"])
    ax.set(title="PanAf: recording-group sensitivity",ylabel="Crop minus baseline (percentage points)",ylim=(-.6,2.6))
    ax.axhline(0,color="#555",lw=.8);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Did crop training help the scenes it targets?\nHeld-out frame eligibility from GT and the original geometry policy; inference remains full-frame",fontsize=14)
    fig.savefig(OUT / "comparison.png",dpi=170);plt.close(fig)
    print("Saved figure:",OUT / "comparison.png",flush=True)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        make_plot()
    elif "--exclude-component-ap" in sys.argv:
        exclusion_ap()
    else:
        main()
