"""Record the assistant's image-only review before any stress-model inference.

Reviewed: all seven real contact sheets, three enlarged native-image sheets,
six original/augmented host-crop sheets and four full-base-image sheets.
No prediction or new stress metric was used to accept/reject these cases.
"""
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(json.loads((ROOT/"notebooks/work2/aug_test/LATEST.json").read_text(encoding="utf-8"))["directory"])

TARGETS={
 "R002":{"lighting":[0]},
 "R004":{"obstruction":[0]},
 "R005":{"obstruction":[1,4],"chimp_overlap":[2]},
 "R006":{"chimp_overlap":[1]},
 "R007":{"chimp_overlap":[0,1],"obstruction":[3]},
 "R008":{"lighting":[0,1]},
 "R009":{"lighting":[0]},
 "R010":{"lighting":[0],"obstruction":[0]},
 "R013":{"obstruction":[2]},
 "R015":{"obstruction":[2,3],"chimp_overlap":[0]},
 "R017":{"obstruction":[2]},
 "R019":{"obstruction":[0]},
 "R021":{"obstruction":[2]},
 "R022":{"chimp_overlap":[0]},
 "R023":{"chimp_overlap":[1],"obstruction":[0]},
 "R024":{"obstruction":[0]},
 "R025":{"obstruction":[0]},
 "R026":{"chimp_overlap":[0],"obstruction":[1],"lighting":[0,1]},
 "R027":{"chimp_overlap":[0]},
 "R032":{"obstruction":[0]},
 "R034":{"lighting":[0]},
 "R036":{"obstruction":[1]},
 "R037":{"obstruction":[2]},
 "R038":{"lighting":[0,1],"obstruction":[0]},
 "R040":{"chimp_overlap":[2]},
 "R041":{"chimp_overlap":[2,3,4,5,6]},
 "R042":{"chimp_overlap":[0]},
 "R043":{"chimp_overlap":[1],"lighting":[0,1,2]},
 "R044":{"lighting":[0]},
 "R045":{"lighting":[0]},
 "R046":{"chimp_overlap":[2],"obstruction":[0]},
 "R050":{"chimp_overlap":[0]},
 "R051":{"chimp_overlap":[1,3]},
 "R054":{"chimp_overlap":[2,3,4,5,6]},
 "R055":{"chimp_overlap":[2,3,4,5,6]},
 "R057":{"lighting":[0]},
}
NOTES={
 "R001":"Small distant target and texture; no confidently assigned physical occluder or illumination difficulty.",
 "R002":"Target is in dark local shade against a much brighter forest opening; small/rear-view confound.",
 "R003":"Separated crowd with clipping/grass/tree confounds. Do not assign a precise occluded individual from this view.",
 "R004":"Foreground vegetation crosses G0's lower body; several other separated animals remain controls.",
 "R005":"Wooden post hides G1/G4; G2 is behind foreground animals. Mixed external and animal occlusion, mesh and edge clipping.",
 "R006":"Smaller right/rear chimp G1 is partly hidden by G0. Count the obscured participant, not both boxes automatically.",
 "R007":"G0/G1 are partly hidden in a grooming cluster; G3 is partly behind the post. Strong frame-edge confound.",
 "R008":"Very dark target regions; both animals also reach frame edges. Edge clipping alone is not an external obstruction label.",
 "R009":"Clearly dark monochrome night frame with low-contrast target.",
 "R010":"Backlit, shaded small target with foreground foliage. Mixed lighting, scale and obstruction.",
 "R011":"Native GT is empty despite apparent foreground body; excluded from labelled condition cohorts.",
 "R012":"No native GT; plausible empty background illustration, not a positive condition case.",
 "R013":"Thick climbing tyre/rope crosses part of G2. Other animals are separated; clipping and grass remain confounds.",
 "R014":"Separated crowd; tree/grass/clipping confounds, but no confident affected-target label assigned.",
 "R015":"Post substantially covers G2/G3; G0 is behind a nearer animal. Severe mixed visibility case.",
 "R016":"Separated animals at different scales; possible minor foliage is insufficiently clear for strict target labelling.",
 "R017":"G2 partly behind the left wooden post and also at the image edge.",
 "R018":"Visible unboxed bottom-edge animal; do not use this as a complete positive-frame condition benchmark.",
 "R019":"Small stump/foreground grass hides the lower part of the labelled chimp.",
 "R020":"Useful separated crowd control; no clear newly qualified target difficulty.",
 "R021":"Tree trunk hides part of G2. Other animals remain included in frame AP.",
 "R022":"Larger chimp G0 is partly hidden by the central foreground chimp G1; mesh/softness confound.",
 "R023":"Upper/rear G1 is partly behind G2; thick foreground climbing ropes cross G0. Mixed articulated poses/mesh.",
 "R024":"Tree/foliage partly hides the labelled animal; moderate size and forest texture confounds.",
 "R025":"Foreground leaves cross the labelled animal's lower outline. Rear view and uneven background illumination.",
 "R026":"Rear G0 is partly hidden by G1; log hides G1's lower body. Strong bright-background/shadow contrast affects both.",
 "R027":"Larger/rear G0 is partly hidden by nearer right chimp G1; thin branches and low image detail.",
 "R028":"Useful single-chimp control. Shared enclosure mesh alone is not labelled as physical obstruction.",
 "R029":"Useful single-chimp control; grass/mesh and pose, without clear substantial target hiding.",
 "R030":"Useful rear-view control; ordinary black fur against forest is not by itself a lighting label.",
 "R031":"Small separated forest targets; possible leaf hiding cannot be assigned confidently to precise indices here.",
 "R032":"Wooden post hides the animal's left side; lower image clipping is an additional confound.",
 "R033":"Walking single-chimp control; minor grass/mesh, no confident difficult-condition target.",
 "R034":"Dark monochrome night target.",
 "R035":"Rear-view single-chimp control; no target difficulty label assigned.",
 "R036":"Thick suspended tyre crosses G1; G0 remains spatially separated and largely visible.",
 "R037":"G2 is partly behind the left post; foreground platform and edge truncation mix conditions.",
 "R038":"Strong backlighting/local shadow affects both animals; foreground branch/structure also crosses G0.",
 "R039":"Two spatially separated animals; no clear physical overlap or qualified illumination difficulty.",
 "R040":"Smaller right/rear chimp G2 is partly hidden by adjacent G1; foreground G0 also reaches image edge.",
 "R041":"Grooming cluster; G2-G6 have body parts hidden by other animals. Native identities retained. Nearby related frames are not independent trials.",
 "R042":"Near-camera G0 is partly hidden by G1; both have strong frame-edge truncation.",
 "R043":"Small rider/rear chimp G1 is partly hidden by G0; bright-background/shaded animal contrast affects all three, with scale/vegetation confounds.",
 "R044":"Very dark monochrome night frame.",
 "R045":"Clearly underexposed forest target; foliage texture is an additional confound.",
 "R046":"Small rear G2 is behind foreground G0; post hides G0's right/lower part.",
 "R047":"Separated animals with largely visible outlines; control conditions.",
 "R048":"Clear near-camera animal with edge clipping. No external obstruction/lighting label assigned from clipping alone.",
 "R049":"Native empty scene; no positive target.",
 "R050":"Left/rear G0 partly hidden by nearer G1. Grass and moderate scale remain confounds.",
 "R051":"G1/G3 partly hidden in the foreground grooming group. Post, edge truncation and haze also occur.",
 "R052":"Native empty overexposed frame; cannot count a difficult chimp without a GT target.",
 "R053":"Rear-view single-chimp control in a bright opening.",
 "R054":"Grooming cluster: partly hidden G2-G6. Same recording/nearby view as other cluster examples, not independent evidence.",
 "R055":"Grooming cluster: partly hidden G2-G6. Native order differs for the clear adults; mixed mutual occlusion.",
 "R056":"Severe near-camera blur/overexposure; silhouette/annotation cannot be confidently interpreted, so no qualified condition target.",
 "R057":"Backlit/shaded chimp against a bright clearing; rear-view and foliage confounds.",
}

BASE_REJECTED={
 "S009":"Possible partial unboxed animal at the upper/left edge; scene annotation coverage is ambiguous.",
 "S010":"Body region above the hanging labelled animal makes full-scene annotation coverage ambiguous.",
 "S016":"Apparent additional partial chimp at upper-right, outside the native box.",
 "S018":"Obvious partial unboxed chimp at the bottom edge.",
 "S025":"Near-camera defocus/overexposed partial body prevents confident host-silhouette/occlusion review.",
 "S037":"Only an overexposed near-camera body/legs can be interpreted; host extent/new hiding is ambiguous.",
 "S046":"Near-camera severe blur/overexposure; cannot confidently certify host outline.",
}
VARIANT_REJECTED={
 ("S015","obstruction"):"Patch falls mainly on pre-existing grass/background; new body hiding is unclear.",
 ("S012","chimp_overlap"):"Pasted animal falls mainly in the leg gap; clear host-body occlusion not certified.",
 ("S043","chimp_overlap"):"Small paste falls mainly between/below the legs; clear host-body occlusion not certified.",
}


def main():
    if (BASE/"predictions").exists():
        raise RuntimeError("Labels must be frozen before inference; use a new experiment version for new labels.")
    real=json.loads((BASE/"real_reviews.json").read_text(encoding="utf-8"))
    manifest=json.loads((BASE/"synthetic_manifest.json").read_text(encoding="utf-8"))
    real_boxes={r["case_id"]:r["gt_boxes"] for r in manifest if r["variant"]=="real"}
    for case in real:
        rid=case["review_id"];targets=TARGETS.get(rid,{})
        assert rid in NOTES
        for ids in targets.values():assert all(type(g) is int and 0<=g<len(real_boxes[rid]) for g in ids)
        case.update(targets=targets,notes=NOTES[rid],reviewed=True,
            reviewer="assistant visual inspection of GT-only contact sheets and selected enlarged native frames")
    for r in manifest:
        reason=BASE_REJECTED.get(r["case_id"]) or VARIANT_REJECTED.get((r["case_id"],r["variant"]))
        r.update(reviewed=True,accepted=not bool(reason),reviewer="assistant image-only inspection before inference",
            review_note=reason or "Applied transformation intersects host appearance; real labels recorded separately.")
    policy=dict(review_scope="57 fixed real candidates and 48 fixed held-out bases; labels frozen before new inference",
        real_definitions=dict(
            obstruction="Visible non-animal object hides a body part; clipping alone or shared fine mesh alone is insufficient.",
            chimp_overlap="Affected chimp has a body part hidden by another chimp; count affected participants, not every intersecting GT box.",
            lighting="Clearly low exposure/night or strong bright-background versus shaded target contrast; black fur alone is insufficient."),
        mixed_conditions_allowed=True,precise_visibility_percentages_not_claimed=True,
        real_labels="assistant-reviewed; exploratory selected examples, not a representative human-adjudicated benchmark",
        synthetic_review="Full base images plus original/obstruction/light/overlap host crops; no model-output-based selection",
        training_donor_reuse=True,base_rejected=BASE_REJECTED,
        variant_rejected=[dict(case_id=k[0],variant=k[1],reason=v) for k,v in VARIANT_REJECTED.items()])
    for name,value in [("real_reviews.json",real),("synthetic_manifest.json",manifest),("review_policy.json",policy)]:
        (BASE/name).write_text(json.dumps(value,indent=2),encoding="utf-8")
    print('REAL_TARGET_COUNTS',dict(Counter({a:sum(len(r['targets'].get(a,[])) for r in real) for a in ['obstruction','lighting','chimp_overlap']})))
    print('ACCEPTED_IMAGES',dict(Counter(r['variant'] for r in manifest if r['accepted'])))
    print('FROZEN_REVIEW',BASE)


if __name__=="__main__":main()
