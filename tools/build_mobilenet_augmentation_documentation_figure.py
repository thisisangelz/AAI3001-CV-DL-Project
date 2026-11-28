"""Compact six-panel real-case figure for the augmentation write-up.

Examples illustrate an obstruction gain, a lighting gain and an overlap
regression. They were selected after analysis and do not estimate frequencies.
Uses existing frozen predictions only; no inference, exposure edits or training.
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"notebooks"))
from video_pipeline.mobilenet_condition_comparison import match_targets, iou_matrix

REPORT=ROOT/"notebooks/work2/aug_test/aba6c64a63"
EXAMPLES=[
    dict(sample_id="R007_real",target=3,model="obstruction",title="A. Post + frame edge (ChimpACT)",
         model_label="Obstruction model",context_targets=[3],padding=1.3),
    dict(sample_id="R009_real",target=0,model="lighting",title="B. Low light (PanAf)",
         model_label="Lighting model",context_targets=[0],padding=2.),
    dict(sample_id="R026_real",target=0,model="chimp_overlap",title="C. Overlap + log (PanAf)",
         model_label="Overlap + appearance",context_targets=[0,1],padding=1.4),
]


def main():
    lookup={}
    for model in ["original_control","obstruction","lighting","chimp_overlap"]:
        records=[]
        for p in sorted((REPORT/"predictions"/model).glob("*.json")):
            records.extend(json.loads(p.read_text(encoding="utf-8"))["records"])
        lookup[model]={r["sample_id"]:r for r in records}
    fig,axes=plt.subplots(2,3,figsize=(7.6,5.35),layout="constrained")
    evidence=[]
    for column,case in enumerate(EXAMPLES):
        sid=case["sample_id"];g=case["target"];baseline=lookup["original_control"][sid]
        boxes=np.asarray(baseline["gt_boxes"]);region=boxes[case["context_targets"]]
        low=region[:,:2].min(axis=0);high=region[:,2:].max(axis=0);centre=(low+high)/2
        side=min(512,max(100,float((high-low).max()*case["padding"])))
        left,top=np.clip(centre-side/2,0,512-side)
        with Image.open(REPORT/baseline["image"]) as source:image=np.array(source.convert("RGB"))
        info={**case,"crop_xyxy":[float(left),float(top),float(left+side),float(top+side)],"comparisons":[]}
        for row,model in enumerate(["original_control",case["model"]]):
            record=lookup[model][sid];assert record["gt_boxes"]==baseline["gt_boxes"]
            matches=match_targets(record,.5,.5);matched=[p for p,t in matches if t==g]
            matrix=iou_matrix(record["pred_boxes"],record["gt_boxes"])
            selected=matched[0] if matched else int(matrix[:,g].argmax())
            confidence=float(record["scores"][selected]);iou=float(matrix[selected,g])
            if not matched:assert confidence<.5  # Grey legend refers to these exact sub-threshold boxes.
            ax=axes[row,column];ax.imshow(image,interpolation="nearest")
            ax.set(xlim=(left,left+side),ylim=(top+side,top));ax.axis("off")
            b=boxes[g];prediction=record["pred_boxes"][selected]
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color="#ffad32",lw=1.7))
            colour="#3ce86b" if matched else "#c7c7c7"
            ax.add_patch(Rectangle((prediction[0],prediction[1]),prediction[2]-prediction[0],prediction[3]-prediction[1],
                                   fill=False,color=colour,lw=1.4,linestyle="--"))
            ax.text(.03,.035,f"score {confidence:.2f} | IoU {iou:.2f}\n"+("qualifying detection" if matched else "below score cutoff"),
                transform=ax.transAxes,ha="left",va="bottom",fontsize=7.2,color="white",
                bbox=dict(facecolor="black",alpha=.85,edgecolor="none",pad=2))
            title=(case["title"]+"\nControl") if row==0 else case["model_label"]
            ax.set_title(title,fontsize=8.4,pad=4)
            info["comparisons"].append(dict(model=model,qualifying_match=bool(matched),score=confidence,IoU=iou,
                                               displayed_box="assigned target detection" if matched else "highest-IoU retained target box"))
        evidence.append(info)
    fig.suptitle("Real validation examples: two gains and a regression",fontsize=10)
    fig.supxlabel("Orange: target GT   |   Green: qualifying box   |   Grey: box below score cutoff 0.5",fontsize=7.5)
    directory=REPORT/"documentation";directory.mkdir(exist_ok=True)
    destination=directory/"compact_real_case_evidence.png"
    fig.savefig(destination,dpi=300,bbox_inches="tight",facecolor="white");plt.close(fig)
    meta=dict(examples=evidence,selection="outcome-selected illustrations after aggregate analysis; not frequency evidence",
        criterion="one-to-one matching against all GT, confidence >= .5 and IoU >= .5",
        image_display="network-input crops with original contrast/exposure; no enhancement",
        display_rule="Assigned target box if qualifying; otherwise highest-IoU retained box, visibly marked below score cutoff.",
        confounds="A includes post and edge clipping; C includes overlap and a log.")
    (directory/"compact_real_case_evidence.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(destination)
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":main()
