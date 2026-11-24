"""Exact box/score overlays for the sampling postmortem; no model inference."""
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_sampling_postmortem as analysis
from video_pipeline import mobilenet_sampling_experiment as sampling
from video_pipeline.detection import box_iou_matrix

GOLD="#ffd43b";CYAN="#00e5ff";MAGENTA="#ff55cc";BLUE="#56aaff"


def box(ax,b,color,label=None,style="-",width=2):
    ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,
                           edgecolor=color,linewidth=width,linestyle=style))
    if label:
        ax.text(b[0]+2,b[1]+2,label,fontsize=8,color=color,va="top",
            bbox=dict(facecolor="black",alpha=.8,pad=1,edgecolor="none"))


def traces(context,case):
    return {model:sampling.read(context["directory"]/"traces"/model/(case.sample_id+".json"))
            for model in ["original12","balanced12"]}


def target_gt(records,kind):
    a,b=(records[k] for k in ["original12","balanced12"])
    def quality(r):
        q=box_iou_matrix(r["stages"]["final_native_floor"]["boxes"],r["gt_boxes"])
        return q.max(0) if len(q) else np.zeros(len(r["gt_boxes"]))
    old,new=quality(a),quality(b)
    if "improvement" in kind:return int((new-old).argmax())
    if "successful" in kind:return int(np.minimum(old,new).argmax())
    # Prefer an originally visible high-confidence detection when illustrating a regression.
    def visible(r):
        final=r["stages"]["final_native_floor"]
        boxes=[b for b,p in zip(final["boxes"],final["scores"]) if p>=.5]
        q=box_iou_matrix(boxes,r["gt_boxes"])
        return q.max(0) if len(q) else np.zeros(len(r["gt_boxes"]))
    old_visible,new_visible=visible(a),visible(b)
    score=old-new+2*((old_visible>=.75)&(new_visible<.75)).astype(float)
    return int(score.argmax())


def overview(context,case,records,row,target):
    image=Image.open(row.image_path).convert("RGB")
    fig,axes=plt.subplots(1,2,figsize=(13,6.3),layout="constrained")
    stats=[]
    for ax,model in zip(axes,["original12","balanced12"]):
        r=records[model];ax.imshow(image)
        gt=r["gt_boxes"]
        for g,b in enumerate(gt):box(ax,b,GOLD if g==target else BLUE,f"G{g}","--",2 if g==target else 1)
        final=r["stages"]["final_native_floor"]
        q=box_iou_matrix(final["boxes"],gt)
        eligible=[i for i,p in enumerate(final["scores"]) if p>=.5][:10]
        for i in eligible:
            best=float(q[i].max()) if len(gt) else 0
            color="#6bff7a" if best>=.75 else "#ffad42" if best>=.5 else "#ff6565"
            box(ax,final["boxes"][i],color,f"p={final['scores'][i]:.2f}, IoU={best:.2f}",width=1.5)
        best=int(q[:,target].argmax()) if len(q) else None
        value=float(q[best,target]) if best is not None else 0
        confidence=float(final["scores"][best]) if best is not None else 0
        stats.append(dict(case_id=case.case_id,sample_id=case.sample_id,model=model,target_gt=target,
                          final_best_target_IoU=value,score_of_final_best_target=confidence))
        title="Original sampler, epoch 12" if model=="original12" else "Balanced sampler, epoch 12"
        ax.set_title(title+f"\nBest retained box for G{target}: IoU {value:.3f}, score {confidence:.3f}",fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{case.case_id}: {row.native_video_id}, frame {int(row.centre_frame)}\n"
        "Dashed blue = annotated GT; gold = focus GT. Up to 10 predictions shown at score >= 0.50.\n"
        "Green / orange / red = best GT overlap >= .75 / >= .50 / < .50; colours do not resolve duplicates.",fontsize=10)
    path=context["directory"]/"figures"/(case.case_id+"_comparison.png")
    fig.savefig(path,dpi=160);plt.close(fig)
    return stats


def pipeline_case(context,case,records,row,target):
    image=Image.open(row.image_path).convert("RGB");gt=records["original12"]["gt_boxes"][target]
    # A fixed crop around the GT preserves direct scale comparison across models/stages.
    width,height=gt[2]-gt[0],gt[3]-gt[1]
    crop=[max(0,gt[0]-.45*width),min(row.width,gt[2]+.45*width),
          min(row.height,gt[3]+.45*height),max(0,gt[1]-.45*height)]
    fig,axes=plt.subplots(2,3,figsize=(13,9),layout="constrained")
    data=[]
    for rindex,model in enumerate(["original12","balanced12"]):
        r=records[model];st=r["stages"]
        def pick(stage):
            q=box_iou_matrix(st[stage]["boxes"],[gt]).reshape(-1)
            i=int(q.argmax()) if len(q) else None
            return i,float(q[i]) if i is not None else 0
        rpn,rpn_q=pick("rpn_all");raw,raw_q=pick("roi_decoded_all")
        best,best_q=pick("roi_before_nms");after,after_q=pick("final_native_floor")
        before=st["roi_before_nms"]
        q=box_iou_matrix(before["boxes"],r["gt_boxes"])
        assigned=[i for i in range(len(q)) if q[i].argmax()==target and q[i,target]>=.5]
        top=max(assigned,key=lambda i:before["scores"][i]) if assigned else best
        parent=r["native_parent_indices"][best] if best is not None else -1
        caption=[]
        for ax in axes[rindex]:
            ax.imshow(image);box(ax,gt,GOLD,style="--",width=2)
            ax.set_xlim(crop[:2]);ax.set_ylim(crop[2:]);ax.axis("off")
        if rpn is not None:box(axes[rindex,0],st["rpn_all"]["boxes"][rpn],CYAN)
        caption.append(f"Best RPN proposal #{rpn}: IoU {rpn_q:.3f}")
        if best is not None:box(axes[rindex,1],before["boxes"][best],CYAN)
        if top is not None and top!=best:box(axes[rindex,1],before["boxes"][top],MAGENTA)
        raw_p=st["roi_decoded_all"]["scores"][raw] if raw is not None else 0
        if raw is not None and raw_q>best_q+.05:
            box(axes[rindex,1],st["roi_decoded_all"]["boxes"][raw],"#eeeeee",style=":",width=2)
        best_p=before["scores"][best] if best is not None else 0
        top_p=before["scores"][top] if top is not None else 0
        top_q=float(q[top,target]) if top is not None else 0
        caption.append(f"All refined best: IoU {raw_q:.3f}, p {raw_p:.4f}\n"
                       f"Eligible best #{best}: IoU {best_q:.3f}, p {best_p:.3f}\n"
                       f"Highest same-GT score #{top}: IoU {top_q:.3f}, p {top_p:.3f}")
        if best is not None:
            box(axes[rindex,2],before["boxes"][best],CYAN,style="--" if parent>=0 else "-")
        if parent>=0:
            parent_q=float(q[parent,target]);parent_p=before["scores"][parent]
            box(axes[rindex,2],before["boxes"][parent],MAGENTA)
            detail=f"Suppressed by #{parent}: IoU {parent_q:.3f}, p {parent_p:.3f}"
        else:
            parent_q,parent_p=np.nan,np.nan
            detail="Best candidate survives native NMS" if best is not None else "No eligible candidate"
        caption.append(f"{detail}\nBest final IoU {after_q:.3f}")
        for ax,text in zip(axes[rindex],caption):ax.set_title(text,fontsize=10)
        axes[rindex,0].text(-.03,.5,"Original, epoch 12" if model=="original12" else "Balanced, epoch 12",
            transform=axes[rindex,0].transAxes,rotation=90,va="center",ha="right",fontsize=11)
        data.append(dict(case_id=case.case_id,sample_id=case.sample_id,target_gt=target,model=model,
            rpn_best_IoU=rpn_q,all_refined_best_IoU=raw_q,all_refined_best_score=raw_p,
            before_NMS_best_IoU=best_q,best_candidate_score=best_p,
            top_score_same_GT_IoU=top_q,top_score_same_GT_score=top_p,final_best_IoU=after_q,
            best_candidate_suppressed=parent>=0,suppressor_target_IoU=parent_q,suppressor_score=parent_p))
    fig.suptitle(f"{case.case_id}: G{target} through the native pipeline (same crop in all panels)\n"
        "Gold dashed = GT; cyan = best proposal/eligible candidate; pink = score competitor or actual NMS suppressor.\n"
        "Grey dotted = raw refined candidate removed before NMS. Eligible means passing native score/size filtering.\n"
        "Candidates are observed from normal inference; annotations are used only afterward for analysis.",fontsize=10)
    fig.savefig(context["directory"]/"figures"/(case.case_id+"_pipeline.png"),dpi=160);plt.close(fig)
    return data


def summary_plot(context):
    t=pd.read_csv(context["directory"]/"stage_summary.csv")
    names=["rpn_all","roi_decoded_all","roi_before_nms","roi_after_nms_uncapped","final_conf_0.50"]
    labels=["RPN proposals","Refined candidates","Before final NMS","After final NMS","Score >= 0.50"]
    fig,axes=plt.subplots(1,2,figsize=(13,4.9),layout="constrained")
    for ax,source in zip(axes,["chimpact","panaf500_chimp"]):
        for model,color in [("original12","#2266aa"),("balanced12","#dd6510"),("balanced6","#3a9b48")]:
            part=t.loc[t.source.eq(source)&t.split.eq("val")&t.model.eq(model)].set_index("stage")
            if part.empty:continue
            ax.plot(range(5),part.loc[names,"potential_matches_75_pct"],"o-",label=model,color=color)
        ax.set_xticks(range(5),labels,rotation=22,ha="right");ax.set_ylim(0,100)
        ax.set_title(source);ax.set_ylabel("One-to-one geometric recall at IoU >= .75 (%)")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Native pipeline on the fixed stratified validation sample\n"
        "Frame-population weights; diagnostic box availability, not AP or guaranteed recoverable AP.",fontsize=11)
    fig.savefig(context["directory"]/"figures/pipeline_summary.png",dpi=180);plt.close(fig)


def exposure_plot(context):
    table=pd.read_csv(context["directory"]/"exposure_components.csv")
    a=table.loc[table.arm.eq("source_frame")].merge(table.loc[table.arm.eq("source_component")],
        on=["source","component_uid"],suffixes=("_old","_new"))
    a=a.loc[a.source.eq("chimpact")].copy();a["ratio"]=a.draws_new/a.draws_old
    selected=pd.concat([a.nsmallest(2,"ratio"),a.nlargest(2,"ratio")])
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for col,component in enumerate(selected.itertuples()):
        pool=context["train"].loc[context["train"].component_uid.eq(component.component_uid)].sort_values("sample_id")
        examples=pool.iloc[np.linspace(0,len(pool)-1,2).astype(int)]
        for ax,(_,row) in zip(axes[:,col],examples.iterrows()):
            ax.imshow(Image.open(row.image_path));ax.axis("off")
            for b in row.gt_boxes:box(ax,b,BLUE,width=1)
        label=component.component_uid.split("/")[-1].replace("Azibo_ObsChimp_","")
        axes[0,col].set_title(f"{label}\nExposure x{component.ratio:.2f}; {component.frames_old} frames\n"
            f"{component.draws_old:,} -> {component.draws_new:,} draws",fontsize=10)
    fig.suptitle("Training components most decreased (left) and increased (right)\n"
        "Two fixed frame examples per component; boxes are original annotations. Views illustrate the exposure change, not its causal effect.",fontsize=11)
    fig.savefig(context["directory"]/"figures/training_exposure_examples.png",dpi=160);plt.close(fig)


def main():
    context=analysis.prepare(Path(__file__).resolve().parents[1]);out=context["directory"]
    (out/"figures").mkdir(exist_ok=True)
    cases=pd.read_csv(out/"cases.csv");lookup=context["val"].set_index("sample_id")
    cases_data=[];details=[]
    for case in cases.itertuples():
        records=traces(context,case);row=lookup.loc[case.sample_id]
        target=target_gt(records,case.kind)
        cases_data.extend(overview(context,case,records,row,target))
        details.extend(pipeline_case(context,case,records,row,target))
        if case.case_id=="R2":
            details.extend(pipeline_case(context,case._replace(case_id="R2_G0"),records,row,0))
    pd.DataFrame(cases_data).to_csv(out/"case_final_measurements.csv",index=False)
    pd.DataFrame(details).to_csv(out/"case_pipeline_measurements.csv",index=False)
    summary_plot(context);exposure_plot(context)
    print("Rendered",len(cases),"annotated cases and two summary figures:",out,flush=True)


if __name__=="__main__":main()
