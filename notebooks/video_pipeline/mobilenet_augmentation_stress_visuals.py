"""Read and present completed frozen difficulty evaluations. No inference."""
from pathlib import Path
import textwrap
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from . import mobilenet_augmentation_comparison as compare
from . import mobilenet_augmentation_stress as experiment

NAMES=dict(obstruction="Obstruction",lighting="Lighting",chimp_overlap="Overlap + appearance")


def quality_filter(predictions, exclusions):
    excluded=set(exclusions["original_sample_ids"])
    originals={r["original_sample_id"] for r in predictions["original_control"]}
    if not excluded<=originals:raise ValueError("Quality exclusion refers to an unknown original image")
    filtered={m:[r for r in rows if r["original_sample_id"] not in excluded] for m,rows in predictions.items()}
    baseline={r["sample_id"] for r in filtered["original_control"]}
    if any({r["sample_id"] for r in rows}!=baseline for rows in filtered.values()):
        raise ValueError("Quality exclusion produced unpaired model inputs")
    return filtered


def finalize_quality_report(stress, predictions):
    """Keep the frozen/native-GT primary result; audit a common exclusion separately."""
    directory=stress["directory"];quality_path=directory/"quality_exclusions_v2.json"
    if not quality_path.exists():return experiment.results(stress,predictions)
    previous=directory/"before_quality_audit";previous.mkdir(exist_ok=True)
    for name in ("all_metrics.csv","per_source_metrics.csv","requested_table.csv","paired_target_outcomes.csv",
                 "complete.json","presentation_table.csv","verification.json"):
        if (directory/name).exists() and not (previous/name).exists():shutil.copy2(directory/name,previous/name)
    result=experiment.results(stress,predictions)
    names=("all_metrics.csv","per_source_metrics.csv","requested_table.csv","paired_target_outcomes.csv","complete.json")
    primary={name:(directory/name).read_bytes() for name in names}
    filtered=quality_filter(predictions,compare.read(quality_path))
    experiment.results(stress,filtered)
    sensitivity=directory/"quality_sensitivity";sensitivity.mkdir(exist_ok=True)
    for name in names:shutil.copy2(directory/name,sensitivity/name)
    for name,value in primary.items():(directory/name).write_bytes(value)
    completion=compare.read(directory/"complete.json")
    completion.update(quality_sensitivity_exclusions_sha256=compare.file_hash(quality_path),
        quality_note="Primary uses the original pre-inference frozen panel/native GT. Common post-inference ambiguous-frame exclusion is sensitivity only.",
        raw_predictions_per_model={m:len(r) for m,r in predictions.items()},
        evaluated_predictions_per_model={m:len(r) for m,r in predictions.items()},
        sensitivity_predictions_per_model={m:len(r) for m,r in filtered.items()})
    experiment.write(directory/"complete.json",completion)
    return result


def open_report(context):
    stress=experiment.prepare(context);directory=stress["directory"]
    completion=compare.read(directory/"complete.json")
    if completion["identity"]!=stress["identity"]:raise ValueError("Completed stress identity differs")
    for filename,key in (("real_reviews.json","real_review_sha256"),("synthetic_manifest.json","synthetic_sha256")):
        if compare.file_hash(directory/filename)!=completion[key]:raise ValueError("Frozen review changed after scoring")
    predictions={};identity_hash=compare.digest(stress["identity"])
    for method in compare.METHODS:
        records=[]
        for p in sorted((directory/"predictions"/method).glob("*.json")):
            shard=compare.read(p)
            if shard["identity"]["stress"]!=identity_hash or shard["identity"]["weights"]!=context["provenance"][method]["weights"]:
                raise ValueError("Wrong frozen prediction shard")
            records.extend(shard["records"])
        if len({r["sample_id"] for r in records})!=len(records):raise ValueError("Duplicate difficulty predictions")
        predictions[method]={r["sample_id"]:r for r in records}
    baseline=predictions["original_control"]
    for method,records in predictions.items():
        if records.keys()!=baseline.keys():raise ValueError("Difficulty model coverage differs")
        for sid,r in records.items():
            for key in ("gt_boxes","image_sha256","original_sample_id","primary_targets","pasted_targets"):
                if r[key]!=baseline[sid][key]:raise ValueError("Unpaired difficulty inputs")
            boxes=np.asarray(r["pred_boxes"],float).reshape(-1,4);scores=np.asarray(r["scores"],float)
            if len(boxes)!=len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError("Invalid cached predictions")
    if "quality_exclusions_sha256" in completion:
        path=directory/"quality_exclusions_v2.json"
        if compare.file_hash(path)!=completion["quality_exclusions_sha256"]:raise ValueError("Quality filter changed after scoring")
        filtered=quality_filter({m:list(rr.values()) for m,rr in predictions.items()},compare.read(path))
        predictions={m:{r["sample_id"]:r for r in rr} for m,rr in filtered.items()}
    if "quality_sensitivity_exclusions_sha256" in completion:
        path=directory/"quality_exclusions_v2.json"
        if compare.file_hash(path)!=completion["quality_sensitivity_exclusions_sha256"]:raise ValueError("Sensitivity exclusion changed after scoring")
    return dict(context=context,directory=directory,predictions=predictions,
        metrics=pd.read_csv(directory/"all_metrics.csv"),summary=pd.read_csv(directory/"requested_table.csv"),
        by_source=pd.read_csv(directory/"per_source_metrics.csv"),paired=pd.read_csv(directory/"paired_target_outcomes.csv"),
        reviews=compare.read(directory/"real_reviews.json"),manifest=compare.read(directory/"synthetic_manifest.json"),
        protocol=compare.read(directory/"protocol.json"),policy=compare.read(directory/"review_policy.json"))


def requested_table(report):
    rows=[]
    for r in report["summary"].to_dict("records"):
        row={"Augmentation":NAMES[r["augmentation"]]}
        for prefix,title in (("real","Real"),("augmented","Augmented")):
            n=int(r[prefix+"_targets"]);before=int(r[prefix+"_detected_control"]);after=int(r[prefix+"_detected_model"])
            row[title+" affected chimps detected / total"]=f"{before}/{n} -> {after}/{n}"
            row[title+" frame AP50:95"]=f"{r[prefix+'_AP50_95_control']:.2f} -> {r[prefix+'_AP50_95_model']:.2f} ({r[prefix+'_delta_AP50_95']:+.2f})"
        rows.append(row)
    result=pd.DataFrame(rows);compare.save_csv(result,report["directory"]/"presentation_table.csv")
    return result


def overview(report):
    fig,axes=plt.subplots(2,2,figsize=(15,9),layout="constrained")
    arms=list(NAMES);x=np.arange(3)
    for row,domain in enumerate(("real_reviewed","synthetic_affected_original")):
        part=report["metrics"].loc[report["metrics"].domain.eq(domain)]
        for offset,method in zip([-.27,-.09,.09,.27],compare.METHODS):
            values=part.loc[part.method.eq(method)].set_index("condition").reindex(arms)
            for col,metric in enumerate(("recall50","AP50_95")):
                axes[row,col].bar(x+offset,values[metric],width=.18,color=compare.COLORS[method],label=compare.LABELS[method])
        for col in range(2):
            axes[row,col].set(xticks=x,xticklabels=["Obstruction","Lighting","Chimp overlap"],ylim=(0,100),
                ylabel="Affected-target recall at IoU .50 (%)" if col==0 else "All-GT frame-group AP50:95 (%)",
                title=("Real reviewed cases" if row==0 else "Fixed synthetic cases") + (": affected chimps" if col==0 else ": whole frames"))
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Same frozen inputs for all models; AP includes every GT, including pasted foregrounds",fontsize=12)
    fig.savefig(report["directory"]/"real_synthetic_comparison.png",dpi=130)
    return fig


def render_example(report, sample_id, condition):
    record=report["predictions"]["original_control"][sample_id]
    path=report["directory"]/record["image"]
    if compare.file_hash(path)!=record["image_sha256"]:raise ValueError("Evaluation image changed")
    if record["variant"]=="real":
        review=next(r for r in report["reviews"] if r["review_id"]==record["case_id"])
        affected=review["targets"].get(condition,[]);notes=review["notes"]
    else:
        affected=record["primary_targets"];notes="Fixed training-recipe stress transform; familiar training cutouts are reused for overlap."
    pasted=record["pasted_targets"]
    with Image.open(path) as source:image=source.convert("RGB")
    fig,axes=plt.subplots(2,3,figsize=(17,10),layout="constrained");axes=axes.ravel()
    for ax in axes[:5]:
        ax.imshow(image);ax.axis("off")
        for g,b in enumerate(record["gt_boxes"]):
            colour="orange" if g in affected else "yellow" if g in pasted else "cyan"
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=colour,lw=1.6))
            ax.text(b[0],b[1],f"G{g}",color=colour,fontsize=8,backgroundcolor="black")
    axes[0].set_title("Evaluation GT (network input at 512 square)")
    for ax,method in zip(axes[1:5],compare.METHODS):
        r=report["predictions"][method][sample_id]
        matches=compare.conditions.match_targets(r,.5,.5);assigned=dict(matches)
        ious=compare.conditions.iou_matrix(r["pred_boxes"],r["gt_boxes"])
        for p,(b,confidence) in enumerate(zip(r["pred_boxes"],r["scores"],strict=True)):
            if confidence<.5:continue
            colour="lime" if p in assigned else "magenta"
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=colour,lw=1.3,linestyle="--"))
            suffix=f" G{assigned[p]} IoU {ious[p,assigned[p]]:.2f}" if p in assigned else " unmatched"
            ax.text(b[0],b[3],f"{confidence:.2f}"+suffix,color=colour,fontsize=7,backgroundcolor="black")
        detected={g for _,g in matches};hits=sum(g in detected for g in affected)
        ax.set_title(f"{compare.LABELS[method]}\naffected originals detected: {hits}/{len(affected)}")
    axes[5].axis("off")
    text=(f"{sample_id}\n{record['source_id']}\n\n{notes}\n\nOrange: affected original GT\nYellow: pasted foreground GT\nCyan: other original GT\nLime: matched prediction\nMagenta: unmatched prediction\nConfidence >= .5, IoU >= .5\n\nFrame AP includes all GT.\nOriginal-host counts exclude pasted animals.")
    axes[5].text(0,1,"\n".join(textwrap.fill(line,48) for line in text.splitlines()),va="top",fontsize=10)
    p=report["directory"]/"figures"/(sample_id+".jpg");p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,dpi=110,bbox_inches="tight",pil_kwargs={"quality":91});plt.close(fig)
    return p
