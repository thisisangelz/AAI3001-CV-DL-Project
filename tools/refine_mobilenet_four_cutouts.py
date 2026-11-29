"""Source-pixel alpha annotation for four reviewed donor cutouts.

No RGB synthesis, inpainting, recolouring or original-file replacement. Manual
foreground/background constraints are expressed in original crop pixel units.
Run without --publish to review drafts; --publish creates new approved versions.
"""
import argparse
from pathlib import Path
import os
import sys
import json
import hashlib
os.environ.setdefault('MPLBACKEND','Agg')
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import mobilenet_cutout_preparation as p


def polygon(shape,points):
    out=np.zeros(shape,np.uint8)
    cv2.fillPoly(out,[np.asarray(points,np.int32)],255)
    return out>0


def refine(number,rgb,old):
    labels=np.where(old>127,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype(np.uint8)
    labels[:3]=labels[-3:]=0;labels[:,:3]=labels[:,-3:]=0
    hints=dict(background_polygons=[],foreground_strokes=[],outline=None)
    def background(points):
        hints['background_polygons'].append(points);labels[polygon(old.shape,points)]=cv2.GC_BGD
    def foreground(points,radius=3):
        hints['foreground_strokes'].append(dict(points=points,radius=radius))
        cv2.polylines(labels,[np.array(points,np.int32)],False,cv2.GC_FGD,2*radius+1)
    if number==52:
        # Actual left hand/knuckles remain visible against the cast shadow.
        hand=[(34,211),(49,211),(51,219),(50,225),(46,232),(42,235),
              (36,236),(31,234),(28,231),(29,226),(31,219)]
        labels[polygon(old.shape,hand)]=cv2.GC_PR_FGD
        foreground([(41,207),(40,220),(39,229)],2)
        foreground([(35,230),(43,230)],2)
        foreground([(111,77),(155,91),(189,157)],5)
        foreground([(175,206),(177,219),(168,224)],2)
        foreground([(205,210),(199,235),(197,245)],4)
        background([(127,181),(143,188),(148,204),(150,213),(140,214),(130,205)])
        background([(130,231),(151,230),(164,236),(174,237),(173,248),(133,248)])
        background([(223,247),(241,246),(235,267),(213,266),(210,255)])
        background([(20,241),(59,242),(66,261),(17,259)])
    elif number==46:
        # Trace visible outer/inner limb boundaries; the large mesh patch is BG.
        outline=[(113,117),(127,97),(141,73),(157,55),(169,39),(189,29),
          (213,27),(233,31),(244,38),(249,50),(252,67),(250,91),(252,104),
          (262,111),(274,116),(284,122),(289,132),(289,144),(287,158),
          (287,170),(291,180),(291,188),(285,192),(274,197),(260,198),
          (251,192),(249,184),(254,175),(261,167),(265,154),(252,146),
          (235,141),(224,136),(223,148),(218,161),(214,174),(219,185),
          (224,190),(222,196),(215,200),(202,199),(195,190),(189,180),
          (183,171),(178,165),(176,182),(175,199),(177,209),(190,216),
          (196,225),(194,232),(191,235),(186,234),(183,240),(176,238),
          (169,232),(164,227),(163,215),(159,204),(154,193),(147,185),
          (141,175),(131,163),(125,156),(115,153),(106,161),(96,172),
          (90,178),(80,185),(69,190),(58,190),(46,193),(37,190),(32,184),
          (36,178),(44,173),(58,166),(73,151),(86,137),(99,126)]
        hints['outline']=outline
        guard=cv2.dilate(np.uint8(polygon(old.shape,outline)),np.ones((5,5),np.uint8))>0
        forearm=[(188,160),(202,157),(207,168),(208,184),(207,204),(205,218),
            (199,224),(202,230),(199,236),(193,240),(182,239),(174,234),
            (169,226),(172,218),(179,212),(182,198),(182,185),(185,174)]
        guard |= polygon(old.shape,forearm)
        hints['near_forearm_outline']=forearm
        labels[~guard]=cv2.GC_BGD
        labels[polygon(old.shape,forearm)]=cv2.GC_PR_FGD
        foreground([(189,60),(174,95),(151,131)],6)
        foreground([(119,139),(84,166),(49,182)],3)
        foreground([(198,155),(195,183),(195,208),(188,226)],3)
        foreground([(177,230),(192,231)],2)
        foreground([(215,135),(208,170),(213,191)],3)
        foreground([(245,117),(275,137),(275,176),(273,188)],3)
        background([(48,197),(117,170),(135,186),(151,206),(133,216),(56,218)])
        background([(135,180),(159,184),(177,179),(181,186),(180,205),
                    (173,216),(147,216),(135,204)])
        background([(225,178),(249,175),(244,198),(234,212),(212,216),(225,201)])
    elif number==2:
        foreground([(92,30),(69,53),(66,83),(68,106)],4)
        foreground([(41,113),(41,151),(44,160)],3)
        foreground([(80,117),(78,152),(77,162)],3)
        foreground([(110,60),(108,99),(103,133),(95,149)],3)
        background([(56,114),(60,114),(61,126),(64,137),(59,140),(54,135),(54,125)])
        background([(115,83),(134,83),(134,117),(119,113),(116,102)])
        background([(0,68),(17,67),(22,77),(19,88),(21,104),(17,124),(0,127)])
        background([(20,162),(31,164),(49,170),(77,174),(110,166),(134,163),(134,186),(0,186),(0,169)])
    elif number==27:
        # Conservative edge annotation. The low-resolution RGB is not sharpened.
        foreground([(57,24),(50,58),(53,87),(62,106)],4)
        foreground([(32,85),(32,105),(42,119)],3)
        foreground([(85,83),(94,99),(86,111)],3)
        background([(25,119),(33,123),(38,127),(47,129),(57,128),(65,125),
                    (72,126),(84,122),(90,120),(96,119),(101,126),(100,145),(0,145),(0,128)])
        background([(17,25),(25,17),(41,9),(47,6),(38,31),(29,41),(19,45)])
    cv2.setRNGSeed(42)
    cv2.grabCut(rgb,labels,None,np.zeros((1,65)),np.zeros((1,65)),7,cv2.GC_INIT_WITH_MASK)
    alpha=np.uint8(np.isin(labels,[1,3]))*255
    # Remove isolated non-body islands, but retain all explicitly annotated FG.
    count,components,stats,_=cv2.connectedComponentsWithStats(alpha,8)
    if count>1:
        largest=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        alpha=np.uint8((components==largest)|(labels==cv2.GC_FGD))*255
    if number==27:
        tidy=cv2.morphologyEx(alpha,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        alpha[117:]=tidy[117:]
    return alpha,hints


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    out=ROOT/'notebooks/work/mobilenet_augmentation_artifacts/cutout_finalisation_v1'
    out.mkdir(parents=True,exist_ok=True);bank=ROOT/'notebooks/chimp_cutouts'
    rows,ledger=p.manifest(ROOT/'notebooks/work/mobilenet_augmentation_shared',
        ROOT/'notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1/data/images')
    records=p.aug.read(bank/'review.json'); pairs=[];annotations={};saved=[]
    for number in [52,46,2,27]:
        record=next(r for r in records if r['file']==f'cutout_{number:03}.png')
        assert p.aug.bench.rf.file_hash(bank/record['file'])==record['sha256']
        rgb,bounds=p.source_crop(record,rows,ledger)
        with Image.open(bank/record['file']) as im: old=np.array(im.getchannel('A'))
        alpha,hints=refine(number,rgb,old)
        Image.fromarray(np.dstack([rgb,alpha]),'RGBA').save(out/f'draft_{number:03}.png')
        pairs.append((number,rgb,old,alpha));annotations[str(number)]=hints
        if args.publish:
            name=p.save_refined(bank,record['file'],rgb,alpha,bounds)
            with Image.open(bank/name) as im: assert np.array_equal(np.array(im)[:,:,:3],rgb)
            saved.append(name)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,3,figsize=(12,14))
    for axrow,(number,rgb,old,alpha) in zip(axes,pairs):
        checker=(np.indices(old.shape).sum(0)//10%2)*.25+.5
        for ax,mask,title in zip(axrow,[np.full_like(old,255),old,alpha],['Source','Before','After']):
            ax.imshow(np.repeat(checker[:,:,None],3,2))
            ax.imshow(np.dstack([rgb,mask]));ax.axis('off');ax.set_title(f'{number:03} - {title}',fontsize=11)
    fig.tight_layout();fig.savefig(out/'mask_comparison.png',dpi=140);plt.close(fig)
    p.aug.atomic_json(annotations,out/'annotation_constraints.json')
    if args.publish:
        updated=p.aug.read(bank/'review.json')
        for r in updated:
            if r['file'] in saved:
                r.update(approved=True,reviewer='assistant visual inspection; user-authorized mask refinement',
                    method='source_RGB_preserved_alpha_annotation',
                    annotation_sha256=p.aug.bench.rf.file_hash(out/'annotation_constraints.json'),
                    refinement_script_sha256=p.aug.bench.rf.file_hash(__file__),
                    review_note='Foreground mask reviewed against original TRAIN crop; RGB pixels unchanged.')
        assert sum(bool(r.get('approved')) for r in updated)==8
        p.write_review(updated,bank/'review.json')
        approved=p.aug.asset_bank(bank,rows)
        assert len({r['sample_id'] for r in approved})==8
        p.aug.atomic_json(dict(approved=[r['file'] for r in approved],
            unique_frames=8,recordings=len({r['component_uid'] for r in approved}),
            source_counts={s:sum(r['source_id']==s for r in approved) for s in ('chimpact','panaf500_chimp')},
            RGB_unchanged=True,optimizer_updates=0),out/'approved_bank.json')
        print('APPROVED',json.dumps([r['file'] for r in approved]),flush=True)
    print('Comparison:',out/'mask_comparison.png',flush=True)


if __name__=='__main__':main()
