"""Compare saved section-15.6 predictions on CPU, including paired object slices."""
import ast
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts"
BASE = ART / "merged512_v3_draw75_v1"
CROP = ART / "merged512_v3_contextcrop20_v1"
OUT = ROOT / "notebooks/work/augmentation_comparison/full_validation_analysis"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib_cache")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    import numpy as np
    # Reuse the actual repository matcher without importing its GPU/model dependencies.
    tree = ast.parse((ROOT / "notebooks/video_pipeline/detection.py").read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"box_iou_matrix", "greedy_iou_match"}]
    assert len(nodes) == 2
    namespace = {"np": np, "Sequence": Sequence}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "repository_detection_matcher", "exec"), namespace)
    match = namespace["greedy_iou_match"]
    metrics = read_csv(CROP / "metrics/validation_detectors.csv")
    by_metric = {(r["model"], r["scope"]):r for r in metrics}
    comparisons = []
    fields = ["AP50_95", "AP50", "AP75", "AP_small", "AR100", "precision50", "recall50", "F1_50", "mean_matched_IoU", "complete_positive_frames", "TP", "FP", "FN", "detector_call_fps"]
    for scope in ["chimpact", "panaf500_chimp", "source_macro", "pooled"]:
        a,b = [by_metric[(model, scope)] for model in ["baseline_512", "contextcrop_512"]]
        for field in fields:
            if not a[field] or not b[field] or float(a[field]) < 0 or float(b[field]) < 0:
                continue
            x,y = float(a[field]), float(b[field])
            percent = field not in {"TP", "FP", "FN", "detector_call_fps"}
            comparisons.append(dict(scope=scope, metric=field, baseline=x*(100 if percent else 1),
                crop=y*(100 if percent else 1), delta=(y-x)*(100 if percent else 1),
                units="percentage_points" if percent else "count" if field in {"TP", "FP", "FN"} else "fps"))
    write_csv("metric_comparison.csv", comparisons)
    frames = [r for r in read_csv(CROP / "frame_manifest.csv") if r["split"] == "val"]
    assert len(frames) == 22044 and len({r["sample_id"] for r in frames}) == len(frames)
    expected_ids = [r["sample_id"] for r in frames]
    frozen = {r["sample_id"]:r for r in frames}
    errors = {(r["model"], r["sample_id"]):r for r in read_csv(CROP / "metrics/frame_errors.csv")}
    objects = {}
    empties = defaultdict(Counter)
    recording = defaultdict(Counter)
    metadata = {}

    for model,directory,filename in [("baseline_512",BASE,"merged_512_val.json"), ("contextcrop_512",CROP,"contextcrop_512_val.json")]:
        print("Reading saved predictions:", model, flush=True)
        with (directory / "predictions" / filename).open(encoding="utf-8") as stream:
            payload = json.load(stream)
        meta = payload["metadata"]
        assert meta["frames"] == expected_ids
        assert [r["sample_id"] for r in payload["records"]] == expected_ids
        assert meta["checkpoint_sha256"] == sha256(directory / "models/rfdetr_small/checkpoint_best_total.pth")
        assert meta["min_score"] == .01 and meta["max_detections"] == 100
        metadata[model] = {k:meta[k] for k in ["checkpoint_sha256", "pixels", "min_score", "max_detections", "device", "gpu", "adapter"]}
        totals = defaultdict(Counter)
        for record in payload["records"]:
            sid = record["sample_id"]
            row = frozen[sid]
            source = row["source_id"]
            gt = record["gt_boxes"]
            assert gt == json.loads(row["gt_boxes"])
            predictions = [b for b,s in zip(record["pred_boxes"], record["scores"], strict=True) if s >= .5]
            found,fp,fn = match(predictions,gt,min_iou=.5)
            found75,_,_ = match(predictions,gt,min_iou=.75)
            actual = dict(TP=len(found), FP=len(fp), FN=len(fn))
            assert all(actual[k] == int(float(errors[(model,sid)][k])) for k in actual)
            totals[source].update(actual)
            recording[(model,source,row["component_uid"])].update(actual)
            if not gt:
                empties[(model,source)].update(frames=1, false_alarm_frames=int(bool(fp)), false_detections=len(fp))
            detected = {g for _,g,_ in found}
            detected75 = {g for _,g,_ in found75}
            b = np.asarray(gt, dtype=float).reshape(-1,4)
            if len(b):
                sizes = np.minimum((b[:,2]-b[:,0])*512/int(row["width"]), (b[:,3]-b[:,1])*512/int(row["height"]))
                areas = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
                intersections = np.maximum(0, np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(2)
                overlap = intersections / np.minimum(areas[:,None], areas[None,:])
                np.fill_diagonal(overlap,0)
                overlaps = (overlap >= .30).any(1)
                for i,(size,is_overlap) in enumerate(zip(sizes,overlaps)):
                    key = (sid,i)
                    entry = objects.setdefault(key,dict(sample_id=sid,gt_index=i,source=source,component_uid=row["component_uid"],
                        video_id=row["video_id"],projected_short_side=float(size),small=bool(size<64),
                        overlap=bool(is_overlap),coco_small=bool(areas[i]<=1024)))
                    entry[model+"_TP"] = int(i in detected)
                    entry[model+"_TP75"] = int(i in detected75)
        for source,counts in totals.items():
            expected = by_metric[(model,source)]
            assert all(counts[k] == int(float(expected[k])) for k in ["TP","FP","FN"])
        print("Verified every frame and all operating counts:",dict(totals),flush=True)
        del payload, record
        gc.collect()
    assert all(metadata["baseline_512"][k] == metadata["contextcrop_512"][k] for k in ["pixels","min_score","max_detections","adapter"])

    object_rows = list(objects.values())
    write_csv("paired_objects.csv",object_rows)
    slices = []
    definitions = [("all",lambda r:True),("small_lt64_at512",lambda r:r["small"]),
        ("not_small_ge64_at512",lambda r:not r["small"]),("overlap_proxy_ge30pct",lambda r:r["overlap"]),
        ("no_overlap_proxy",lambda r:not r["overlap"]),("small_and_overlap",lambda r:r["small"] and r["overlap"]),
        ("COCO_small_area_le1024",lambda r:r["coco_small"])]
    for source in ["chimpact","panaf500_chimp","pooled"]:
        for name,predicate in definitions:
            rows = [r for r in object_rows if (source=="pooled" or r["source"]==source) and predicate(r)]
            if not rows:
                continue
            values = dict(source=source,slice=name,GT=len(rows),frames=len({r["sample_id"] for r in rows}),
                          components=len({r["component_uid"] for r in rows}))
            for suffix in ["TP","TP75"]:
                a,b = [sum(r[m+"_"+suffix] for r in rows) for m in ["baseline_512","contextcrop_512"]]
                values.update({"baseline_"+suffix:a,"crop_"+suffix:b,
                    "recall"+("50" if suffix=="TP" else "75")+"_delta_pp":100*(b-a)/len(rows)})
            values["newly_detected50"] = sum(not r["baseline_512_TP"] and r["contextcrop_512_TP"] for r in rows)
            values["newly_missed50"] = sum(r["baseline_512_TP"] and not r["contextcrop_512_TP"] for r in rows)
            slices.append(values)
    write_csv("object_recall_slices.csv",slices)
    empty_rows = [dict(model=m,source=s,**dict(v),false_alarm_percent=100*v["false_alarm_frames"]/v["frames"]) for (m,s),v in empties.items()]
    write_csv("empty_frames.csv",empty_rows)
    component_rows = []
    for source,component in sorted({(s,c) for _,s,c in recording}):
        a,b = [recording[(m,source,component)] for m in ["baseline_512","contextcrop_512"]]
        gt = a["TP"]+a["FN"]
        assert gt == b["TP"]+b["FN"]
        component_rows.append(dict(source=source,component=component,GT=gt,baseline_TP=a["TP"],crop_TP=b["TP"],
            delta_TP=b["TP"]-a["TP"],delta_FP=b["FP"]-a["FP"],
            recall_delta_pp=100*(b["TP"]-a["TP"])/gt if gt else None))
    write_csv("component_counts.csv",component_rows)
    videos = defaultdict(dict)
    for row in read_csv(CROP / "metrics/per_video.csv"):
        videos[row["video_id"]][row["model"]] = row
    wins = defaultdict(Counter)
    for pair in videos.values():
        a,b = [pair[m] for m in ["baseline_512","contextcrop_512"]]
        if a["AP50_95"] and b["AP50_95"]:
            delta = float(b["AP50_95"])-float(a["AP50_95"])
            wins[a["source_id"]]["improved" if delta>1e-12 else "worse" if delta < -1e-12 else "tied"] += 1
    summary = dict(metrics=comparisons,metadata=metadata,empty_frames=empty_rows,object_slices=slices,
        per_video_AP_direction={s:dict(v) for s,v in wins.items()},
        component_recall_direction={s:dict(Counter("improved" if r["delta_TP"]>0 else "worse" if r["delta_TP"]<0 else "tied"
          for r in component_rows if r["source"]==s and r["GT"]>0)) for s in ["chimpact","panaf500_chimp"]})
    (OUT / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)

    make_plot(comparisons,slices)


def make_plot(comparisons,slices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8.6),layout="constrained")
    scopes=["chimpact","panaf500_chimp","source_macro"]
    labels=["ChimpACT","PanAf","Equal-source mean"]
    for ax,fields,title in [(axes[0,0],["AP50_95","AP75"],"AP change across confidence thresholds"),
                            (axes[0,1],["precision50","recall50","F1_50"],"Operating point: confidence 0.5 / IoU 0.5")]:
        actual_scopes=scopes if fields[0]=="AP50_95" else ["chimpact","panaf500_chimp","pooled"]
        for j,field in enumerate(fields):
            vals=[next(r["delta"] for r in comparisons if r["scope"]==s and r["metric"]==field) for s in actual_scopes]
            width=.7/len(fields)
            names={"AP50_95":"AP50-95","AP75":"AP75","precision50":"Precision","recall50":"Recall","F1_50":"F1"}
            bars=ax.bar([i+(j-(len(fields)-1)/2)*width for i in range(3)],vals,width=width,label=names[field])
            ax.bar_label(bars,fmt="%+.2f",fontsize=8,padding=2)
        ax.set_xticks(range(3),labels if fields[0]=="AP50_95" else ["ChimpACT","PanAf","Pooled"])
        ax.set(title=title,ylabel="Crop minus baseline (percentage points)",ylim=(-1,1.6))
        ax.axhline(0,color="#555",lw=.8);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    ax=axes[1,0]
    selected=[next(r for r in slices if r["source"]==s and r["slice"]==sl) for s in ["chimpact","panaf500_chimp"]
              for sl in ["small_lt64_at512","overlap_proxy_ge30pct"]]
    xlabels=[f"{s}\n{sl}" for s in ["ChimpACT","PanAf"] for sl in ["Small","Overlap proxy"]]
    for offset,suffix,label in [(-.18,"50","Recall at IoU 0.5"),(.18,"75","Recall at IoU 0.75")]:
        vals=[r["recall"+suffix+"_delta_pp"] for r in selected]
        bars=ax.bar([i+offset for i in range(4)],vals,width=.35,label=label)
        ax.bar_label(bars,fmt="%+.2f",fontsize=8,padding=2)
    ax.set_xticks(range(4),xlabels);ax.set(title="Intended difficult cases: object recall",ylabel="Change (percentage points)")
    ax.axhline(0,color="#555",lw=.8);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2);ax.margins(y=.25)
    ax=axes[1,1]
    vals=[next(r["delta"] for r in comparisons if r["scope"]==s and r["metric"]==field)
          for s in ["chimpact","panaf500_chimp"] for field in ["FN","FP"]]
    bars=ax.bar(range(4),vals,color=["#548b55" if v<0 else "#bd6151" for v in vals])
    ax.bar_label(bars,fmt="%+.0f",padding=3)
    ax.set_xticks(range(4),["ChimpACT\nMissed GT","ChimpACT\nFalse positives","PanAf\nMissed GT","PanAf\nFalse positives"])
    ax.set(title="Error counts: negative change is better",ylabel="Crop minus baseline (count)")
    ax.axhline(0,color="#555",lw=.8);ax.margins(y=.2);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Section 15.6: selected crop checkpoint versus matched 512 baseline\nSame 22,044 validation frames; one training seed; native annotation benchmark",fontsize=14)
    fig.savefig(OUT / "comparison.png",dpi=170);plt.close(fig)
    print("Saved:",OUT,flush=True)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        summary=json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        make_plot(summary["metrics"],summary["object_slices"])
    else:
        main()
