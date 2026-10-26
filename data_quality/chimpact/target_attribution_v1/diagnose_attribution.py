"""Read-only ChimpACT identity / target-context intervention diagnostic.

Writes only below this new diagnostic folder. No training or Cleanlab imports.
Stages are deliberately separated: identity first, baseline replay second,
perturbations only after both gates pass. CSV tables are authored separately.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
OOF = ROOT.parent / "full_oof_v1"
REVIEW = ROOT.parent / "cleanlab_manual_review_v1"
sys.path.insert(0, str(PROJECT))
import csv
import cv2
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from notebooks.video_pipeline.video import (
    crop_rgb_frames, expand_and_clip_bbox_xyxy, preprocess_frames_for_privi,
    read_video_centered, sample_centered_frame_indices,
)

SEED = 20261025
KNOWN_VIDEO = "Azibo_ObsChimp_2016_05_29_d_clip_3000_4000"
KNOWN_ID = KNOWN_VIDEO + "__f000350__chimp507d8aef-60e0-4699-a223-a92ea7a4139b"
QUOTAS = {"moving": 12, "climbing": 6, "carrying": 5, "being carried": 5,
          "grooming": 4, "manipulating object": 4, "embracing": 4}
VARIANTS = ["BASELINE_1P4", "TARGET_TIGHT_1P0", "OTHER_CHIMPS_BLURRED_1P4"]
BASELINE_ATOL = 0.005
BASELINE_COSINE_MIN = 0.9999
BANDS = [0.10, 0.25, 0.50]
JSON_ARGS = dict(indent=2, ensure_ascii=False, allow_nan=False)


def out(relative):
    p = (ROOT / relative).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT:
        raise ValueError("Output escaped new diagnostic folder")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(relative, value):
    out(relative).write_text(json.dumps(value, **JSON_ARGS) + "\n", encoding="utf-8")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def rows(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(test, message):
    if not test:
        raise RuntimeError(message)


def load_pt(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def table(name, records, columns=None):
    require(bool(records) or columns, "Empty table needs explicit columns")
    return dict(path=str(out(name)), columns=columns or list(records[0]), rows=records)


def protection_snapshot():
    # Protect old features/predictions/reviews and every original ChimpACT file.
    paths = [p for p in ROOT.parent.rglob("*") if p.is_file() and not p.is_relative_to(ROOT)]
    paths += [p for p in (PROJECT / "data/ChimpACT_release_v1").rglob("*") if p.is_file()]
    paths += [PROJECT / "dataset_harmonisation/chimpact_chimp_annotations.csv"]
    paths += [p for p in (PROJECT / "notebooks/work/privi_per_chimp_classifier_artifacts").glob("*") if p.is_file()]
    config = read_json(OOF / "features/fp16_v1/extraction_config.json")
    paths += [Path(config["checkpoint_path"]), PROJECT / "notebooks/video_pipeline/video.py"]
    paths += [PROJECT / "notebooks/privi-main/privi" / p for p in config["vendor_source_hashes"]]
    result = {}
    for p in tqdm(sorted(set(paths)), desc="Protect original inputs", unit="file"):
        stat = p.stat()
        result[str(p.resolve())] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha(p))
    write_json("source_integrity_before.json", result)
    return result


class Native:
    def __init__(self, video):
        self.path = PROJECT / "data/ChimpACT_release_v1/labels" / (video + ".json")
        self.value = read_json(self.path)
        self.images = {int(i["id"]): i for i in self.value["images"]}
        # Raw image filename is an annotation ordinal, NOT a source frame.
        # Native annotation ordinal k corresponds to source-video frame 10*k.
        self.frame_images = {int(Path(i["file_name"]).stem)*10: i for i in self.value["images"]}
        self.by_frame = defaultdict(list)
        for pos, ann in enumerate(self.value["annotations"]):
            frame = int(Path(self.images[int(ann["image_id"])]["file_name"]).stem)*10
            self.by_frame[frame].append((pos, ann))

    def target(self, frame, uuid):
        return [(pos, a) for pos, a in self.by_frame.get(int(frame), []) if str(a["bbox_id_ori"]) == uuid]


def bbox(ann):
    x, y, w, h = map(float, ann["bbox"])
    return [x, y, x+w, y+h]


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def head_from(checkpoint):
    head = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 23))
    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = head
        def forward(self, x):
            return self.net(x)
    model = Wrapped()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def prepare():
    locked = read_json(out("selection.json")) if out("selection.json").exists() else None
    if not out("source_integrity_before.json").exists():
        protection_snapshot()
    targets = rows(OOF / "corrected_targets_full_v1.csv")
    population = rows(OOF / "official_training_population.csv")
    feature_index = rows(OOF / "features/feature_index.csv")
    fold_rows = rows(OOF / "oof_fold_assignment.csv")
    pred_rows = rows(OOF / "oof_predictions_full_v1.csv")
    names = read_json(OOF / "class_order_v1.json")["class_names"]
    actions = (PROJECT / "data/ChimpACT_release_v1/action_list.txt").read_text()
    official = {int(i)-1: n for n, i in re.findall(r'name:\s*"([^"]+)"\s*id:\s*(\d+)', actions)}
    require([official[i] for i in range(23)] == names and names[0] == "moving", "Native ID namespace mismatch")
    lookup = {r["sample_id"]: (i, r) for i, r in enumerate(targets)}
    require(len(lookup) == len(targets) == 44668, "Wrong official training population")
    ordered = [r["sample_id"] for r in targets]
    require(all([r["sample_id"] for r in rs] == ordered for rs in [population, feature_index, fold_rows, pred_rows]), "Input row identity/order mismatch")
    features = load_pt(OOF / "features/full_training_features_v1.pt")
    truth = load_pt(OOF / "corrected_targets_full_v1.pt")
    probs = np.load(OOF / "oof_pred_probs_full_v1.npy")
    support = np.load(OOF / "oof_class_supported_mask.npy")
    require(features["sample_ids"] == truth["sample_ids"] == ordered, "Tensor identity/order mismatch")
    require(features["features"].shape == (44668,1024) and probs.shape == (44668,23), "Matrix dimensions mismatch")
    priority = rows(ROOT.parent / "cleanlab_ethogram_v1/REVIEW_PRIORITY.csv")
    eligible = {(r["sample_id"], r["action_name"]): r for r in priority if r["priority"] in {"HIGH","MEDIUM"} and r["support_status"] == "SUPPORTED"}
    master = rows(REVIEW / "MASTER_REVIEW.csv")
    js = (REVIEW / "review_data.js").read_text(encoding="utf-8")
    dashboard = json.loads(js.split("window.REVIEW_DATA = ",1)[1].rsplit(";",1)[0])
    dashboard = {r["review_id"]: r for r in dashboard["cases"]}
    native_cache = {}
    candidates = []
    for m in master:
        sid, action = m["sample_id"], m["candidate_class"]
        if action not in QUOTAS or (sid,action) not in eligible:
            continue
        i, t = lookup[sid]
        native = native_cache.setdefault(t["video"], Native(t["video"]))
        frame, chimp = int(t["frame_index"]), t["chimp_id"]
        im = native.frame_images[frame]
        bb = json.loads(t["bbox_xyxy"])
        expanded = expand_and_clip_bbox_xyxy(bb, int(im["width"]), int(im["height"]), 1.4)
        others = [a for _,a in native.by_frame[frame] if a["bbox_id_ori"] != chimp and overlap(bbox(a), expanded)>0]
        candidate = dict(m, matrix_row=i, session_id=t["session_id"], source_video_path=t["source_video_path"],
                         source_annotation=t["source_annotation"], bbox_xyxy=bb, class_id=names.index(action),
                         anchor_other_chimps_in_crop=len(others), priority=eligible[sid,action]["priority"],
                         source_feature_origin=feature_index[i]["feature_origin"],
                         source_inference_precision=feature_index[i]["inference_precision"])
        candidates.append(candidate)
    require(any(c["sample_id"] == KNOWN_ID for c in candidates), "Known dashboard example not linked")
    chosen = [next(c for c in candidates if c["sample_id"] == KNOWN_ID)]
    sessions = Counter(c["session_id"] for c in chosen)
    videos = Counter(c["video_filename"] for c in chosen)
    classes = Counter(c["candidate_class"] for c in chosen)
    tie = {c["review_id"]: hashlib.sha256((str(SEED)+c["sample_id"]).encode()).hexdigest() for c in candidates}
    # Class quotas locked before inference; rare embracing first; favour new sessions/videos
    # and potential other-chimp exposure, without using probabilities or human decisions.
    for action in ["embracing","manipulating object","grooming","carrying","being carried","climbing","moving"]:
        while classes[action] < QUOTAS[action]:
            pool = [c for c in candidates if c["candidate_class"]==action and c not in chosen
                    and sessions[c["session_id"]]<6 and videos[c["video_filename"]]<2
                    and all(not (c["session_id"]==p["session_id"] and c["chimp_track_id"]==p["chimp_track_id"]
                                     and abs(int(c["anchor_frame"])-int(p["anchor_frame"]))<=64)
                            for p in chosen)]
            require(pool, "Cannot fill eligible diverse class quota: "+action)
            c = min(pool, key=lambda q: (sessions[q["session_id"]], videos[q["video_filename"]],
                    -min(2,q["anchor_other_chimps_in_crop"]), tie[q["review_id"]]))
            chosen.append(c);sessions[c["session_id"]]+=1;videos[c["video_filename"]]+=1;classes[action]+=1
    require(len(chosen)==len({c["sample_id"] for c in chosen})==40, "Diagnostic cohort count/duplicates")
    if locked:
        require([(c['sample_id'],c['candidate_class']) for c in chosen] ==
                [(c['sample_id'],c['candidate_class']) for c in locked['cases']],
                "Locked selection differs; refusing any cohort change")
    canonical = defaultdict(list)
    keys = {(lookup[c["sample_id"]][1]["video"],int(c["anchor_frame"]),c["chimp_track_id"]) for c in chosen}
    for row in rows(PROJECT / "dataset_harmonisation/chimpact_chimp_annotations.csv"):
        key = (row["video_id"],int(row["frame_index"]),row["bbox_id_ori"])
        if key in keys:
            canonical[key].append(row)
    verifications = {r["review_id"]: r for r in rows(REVIEW / "PACKAGE_VERIFICATION.csv")}
    checkpoints = {k: load_pt(OOF / f"fold_artifacts/fold_{k}/head.pt") for k in range(4)}
    audit = []
    source_cache = {}
    for c in tqdm(chosen, desc="Identity chain", unit="case"):
        i, t = lookup[c["sample_id"]]
        checks, unavailable = [], []
        def chk(condition, message):
            if not condition: checks.append(message)
        native = native_cache[t["video"]]
        raw_matches = native.target(int(t["frame_index"]),t["chimp_id"])
        chk(len(raw_matches)==1, "Raw UUID/frame not unique")
        raw_ids, raw_bb = [], []
        if len(raw_matches)==1:
            pos, ann = raw_matches[0]
            raw_ids=list(dict.fromkeys(map(int,ann.get("behaviors",[]))));raw_bb=bbox(ann)
            chk(pos==int(t["raw_annotation_position"]) and str(ann["id"])==t["raw_annotation_id"], "Raw annotation pointer differs")
            raw_ordinal=int(Path(native.images[int(ann["image_id"])]["file_name"]).stem)
            chk(raw_ordinal==int(t["frame_id"]) and raw_ordinal*10==int(t["frame_index"]), "Raw annotation ordinal / source frame conversion differs")
            chk(np.allclose(raw_bb,json.loads(t["bbox_xyxy"]),atol=1e-6,rtol=0), "Raw/corrected bbox differs")
            chk(sorted(raw_ids)==sorted(json.loads(t["raw_behavior_ids"]))==json.loads(t["corrected_model_indices"]), "Raw/corrected model IDs differ")
            chk(sorted(names[j] for j in raw_ids)==sorted(json.loads(t["corrected_action_names"])), "Corrected action names differ")
            expected=np.zeros(23,dtype=np.float32);expected[raw_ids]=1
            chk(np.array_equal(expected,truth["targets"][i].numpy()), "Corrected tensor labels differ")
        key=t["video"],int(t["frame_index"]),t["chimp_id"]
        cr=canonical.get(key,[])
        chk(len(cr)==1, "Canonical target not unique")
        if len(cr)==1:
            r=cr[0]
            chk(r["split"]=="train", "Canonical sample is not official train")
            chk(sorted(json.loads(r["raw_action_id"]))==sorted(raw_ids) and sorted(json.loads(r["model_class_index"]))==sorted(raw_ids), "Canonical raw/model labels differ")
            chk(sorted(json.loads(r["action_list_id"]))==sorted(j+1 for j in raw_ids), "Canonical action-list conversion differs")
            chk(sorted(json.loads(r["original_action"]))==sorted(names[j] for j in raw_ids), "Canonical action names differ")
            chk(np.allclose([float(r[k]) for k in ['bbox_x1','bbox_y1','bbox_x2','bbox_y2']],raw_bb,atol=1e-6,rtol=0), "Canonical bbox differs")
        expected_id=f'{t["video"]}__f{int(t["frame_index"]):06d}__chimp{t["chimp_id"]}'
        chk(expected_id==c["sample_id"], "Constructed sample ID differs")
        fi=feature_index[i]
        chk(int(fi["matrix_row"])==i and features["sample_ids"][i]==c["sample_id"], "Feature row identity differs")
        source=Path(fi["source_file"])
        if source.is_file():
            if str(source) not in source_cache:
                source_cache[str(source)]=load_pt(source)
            cache=source_cache[str(source)];idx=int(fi["source_row"])
            chk(cache["sample_ids"][idx]==c["sample_id"], "Original feature source ID differs")
            chk(torch.equal(cache["features"][idx].float(),features["features"][i]), "Original feature source vector differs")
        else: unavailable.append("Original feature source missing")
        fold=int(fold_rows[i]["held_out_fold"]);cp=checkpoints[fold]
        chk(c["sample_id"] in cp["held_out_sample_ids"] and c["sample_id"] not in cp["train_sample_ids"], "Wrong producing head/sample membership")
        chk(t["session_id"] in cp["config"]["held_out_sessions"] and t["session_id"] not in cp["config"]["train_sessions"], "Wrong producing head/session membership")
        chk(cp["class_names"]==names, "Head class order differs")
        chk(int(pred_rows[i]["held_out_fold"])==fold, "OOF CSV fold differs")
        chk(np.array_equal(np.array([float(pred_rows[i]['prob_'+n]) for n in names],dtype=np.float32),probs[i]), "OOF CSV/NPY differs")
        chk(support[i,c["class_id"]], "Candidate not support eligible")
        m=next(r for r in master if r["review_id"]==c["review_id"]);d=dashboard[c["review_id"]];pv=verifications[c["review_id"]]
        chk(m["chimp_track_id"]==d["chimp_track_id"]==pv["target_track"]==t["chimp_id"], "Review/dashboard target UUID differs")
        chk(m["sample_id"]==d["sample_id"]==c["sample_id"], "Review/dashboard sample differs")
        chk(int(m["anchor_frame"])==int(d["anchor_frame"])==int(pv["anchor_frame"])==int(t["frame_index"]), "Review/dashboard frame differs")
        chk(json.loads(m["given_labels"])==d["given_labels"] and sorted(d["given_labels"])==sorted(names[j] for j in raw_ids), "Review/dashboard labels differ")
        chk(np.allclose(json.loads(pv["bbox"]),raw_bb,atol=1e-6,rtol=0), "Review media target bbox differs")
        status="MISMATCH" if checks else "UNVERIFIABLE" if unavailable else "PASS"
        c["held_out_fold"]=fold;c["identity_alignment_status"]=status
        audit.append(dict(review_id=c["review_id"],sample_id=c["sample_id"],video=c["video_filename"],frame=int(t["frame_index"]),
                chimp_uuid=t["chimp_id"],bbox_xyxy=json.dumps(raw_bb),raw_actions=json.dumps(raw_ids),
                canonical_actions=t["corrected_action_names"],model_indices=t["corrected_model_indices"],
                feature_row=i,source_feature_file=fi["source_file"],source_feature_row=int(fi["source_row"]),
                source_inference_precision=fi["inference_precision"],oof_row=i,oof_fold=fold,
                dashboard_target_uuid=d["chimp_track_id"],raw_annotation_id=t["raw_annotation_id"],
                raw_annotation_position=int(t["raw_annotation_position"]),identity_alignment_status=status,
                details="; ".join(checks+unavailable)))
    policy=dict(seed=SEED,case_count=40,class_quotas=QUOTAS,session_cap=6,video_cap=2,minimum_same_target_frame_separation_exclusive=64,
        selection="Existing eligible HIGH/MEDIUM 75-case rows only; fixed known case; structural diversity and anchor other-chimp exposure; deterministic SHA tie-break; no outcomes/probability deltas used",
        baseline_probability_atol=BASELINE_ATOL,baseline_feature_cosine_min=BASELINE_COSINE_MIN,
        cached_head_replay_atol=1e-7,cached_head_replay_rtol=1e-6,
        bands=BANDS,interpretation="Exploratory directional flags relative to 10x measured baseline numerical error, floor 1e-5; not a biological probability cutoff. No human error decisions. All three fixed probability-drop bands reported separately.",
        sparse_bbox_policy="Native same-frame only; if no native target box, skip blur; subtract native target rectangle from every blur mask; unverified frames untouched. Never interpolate/track.")
    write_json("selection.json",dict(policy=policy,cases=chosen,class_names=names,identity_audit=audit,
            session_counts=dict(sessions),video_counts=dict(videos),identity_mismatches=sum(r["identity_alignment_status"]=="MISMATCH" for r in audit)))
    write_json("tables_prepare.json",[table("IDENTITY_ALIGNMENT_AUDIT.csv",audit)])
    print("IDENTITY GATE:",Counter(r["identity_alignment_status"] for r in audit),flush=True)
    for r in audit:
        if r["identity_alignment_status"]!="PASS":print(r["review_id"],r["details"],flush=True)


def native_rectangle(box, width, height):
    return expand_and_clip_bbox_xyxy(box,width,height,1.0)


def make_variants(c, native=None):
    native=native or Native(Path(c["video_filename"]).stem)
    cap=cv2.VideoCapture(c["source_video_path"])
    require(cap.isOpened(),"Cannot open source video")
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));cap.release()
    indices=sample_centered_frame_indices(count,int(c["anchor_frame"]),16,64)
    frames=read_video_centered(c["source_video_path"],int(c["anchor_frame"]),16,64)
    h,w=frames.shape[1:3]
    fixed_crop=expand_and_clip_bbox_xyxy(c["bbox_xyxy"],w,h,1.4)
    blurred=frames.copy();metadata=[]
    other_union=set();protected_ok=True;background_ok=True
    for k,(frame_index,frame) in enumerate(zip(indices,frames)):
        target=native.target(frame_index,c["chimp_track_id"])
        others=[a for _,a in native.by_frame.get(frame_index,[]) if a["bbox_id_ori"]!=c["chimp_track_id"] and overlap(bbox(a),fixed_crop)>0]
        other_union.update(str(a["bbox_id_ori"]) for a in others)
        mask=np.zeros((h,w),bool);target_mask=np.zeros((h,w),bool)
        if len(target)==1:
            x1,y1,x2,y2=native_rectangle(bbox(target[0][1]),w,h);target_mask[y1:y2,x1:x2]=True
            # Each non-target ROI is blurred using its own pixels, not a guessed box.
            for a in others:
                x1,y1,x2,y2=native_rectangle(bbox(a),w,h)
                roi=frame[y1:y2,x1:x2]
                sigma=max(8.0,min(roi.shape[:2])*0.15)
                filtered=cv2.GaussianBlur(roi,(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_REFLECT_101)
                safe=~target_mask[y1:y2,x1:x2]
                blurred[k,y1:y2,x1:x2][safe]=filtered[safe]
                mask[y1:y2,x1:x2]|=safe
        protected_ok &= np.array_equal(blurred[k][target_mask],frame[target_mask])
        background_ok &= np.array_equal(blurred[k][~mask],frame[~mask])
        cx1,cy1,cx2,cy2=fixed_crop
        crop_mask=mask[cy1:cy2,cx1:cx2]
        changed=np.any(blurred[k,cy1:cy2,cx1:cx2] != frame[cy1:cy2,cx1:cx2],axis=2)
        metadata.append(dict(slot=k,source_frame=frame_index,native_annotation_frame=frame_index in native.frame_images,
            target_verified=len(target)==1,other_verified_in_crop=len(others),
            other_chimp_uuids=[str(a["bbox_id_ori"]) for a in others],
            eligible_mask_pixels=int(crop_mask.sum()),changed_crop_pixels=int(changed.sum()),
            crop_pixels=int(crop_mask.size),skipped_missing_target=bool(others and len(target)!=1),
            target_bbox=bbox(target[0][1]) if len(target)==1 else None,
            other_boxes=[dict(uuid=str(a["bbox_id_ori"]),bbox=bbox(a),raw_actions=a.get("behaviors",[])) for a in others]))
    require(protected_ok and background_ok,"Target/background preservation failure")
    a=crop_rgb_frames(frames,c["bbox_xyxy"],1.4)
    b=crop_rgb_frames(frames,c["bbox_xyxy"],1.0)
    d=crop_rgb_frames(blurred,c["bbox_xyxy"],1.4)
    meta=dict(sampled_frame_indices=indices,source_fps=fps,frame_count=count,fixed_crop_1p4=list(fixed_crop),
        fixed_crop_1p0=list(expand_and_clip_bbox_xyxy(c["bbox_xyxy"],w,h,1.0)),
        frame_details=metadata,unique_other_chimp_uuids=sorted(other_union),target_pixels_unchanged=bool(protected_ok),
        outside_other_bbox_pixels_unchanged=bool(background_ok),
        native_annotation_slots=sum(m["native_annotation_frame"] for m in metadata),
        target_verified_slots=sum(m["target_verified"] for m in metadata),
        other_verified_slots=sum(m["other_verified_in_crop"]>0 for m in metadata),
        changed_slots=sum(m["changed_crop_pixels"]>0 for m in metadata),
        changed_input_pixel_fraction=sum(m["changed_crop_pixels"] for m in metadata)/sum(m["crop_pixels"] for m in metadata),
        input_blur_identical_to_baseline=bool(np.array_equal(a,d)))
    return [a,b,d],meta


@torch.inference_mode()
def encode(model,clip,fp16):
    model.mixed_precision=bool(fp16)
    model.dtype=torch.float16 if fp16 else torch.float32
    x=preprocess_frames_for_privi(clip,224).unsqueeze(0).to("cuda")
    # The wrapper's nested autocast is explicitly configured, as in production.
    with torch.autocast("cuda",dtype=torch.float16,enabled=fp16):
        tokens=model(x)[23]
        result=tokens.mean(dim=1).float()
    require(result.shape==(1,1024) and torch.isfinite(result).all(),"Invalid feature")
    return result


@torch.inference_mode()
def probabilities(head,x):
    with torch.autocast("cuda",enabled=False):
        return torch.sigmoid(head(x.float())).cpu().numpy()[0]


def infer():
    selection=read_json(out("selection.json"))
    require(all(c["identity_alignment_status"]=="PASS" for c in selection["cases"]),"Identity gate failed: do not interpret Cleanlab or run perturbations")
    require(not out("experimental_features.pt").exists(),"Experimental inference already committed; do not rerun")
    config=read_json(OOF / "features/fp16_v1/extraction_config.json")
    require(sha(config["checkpoint_path"])==config["checkpoint_sha256"],"Backbone fingerprint differs")
    require(sha(PROJECT / "notebooks/video_pipeline/video.py")==config["preprocessing_source_sha256"],"Production preprocessing source differs")
    for relative,expected in config["vendor_source_hashes"].items():
        require(sha(PROJECT / "notebooks/privi-main/privi" / relative)==expected,"Vendor source differs: "+relative)
    require(torch.cuda.is_available(),"CUDA unavailable")
    torch.set_num_threads(2);cv2.setNumThreads(2)
    torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(PROJECT / "notebooks/privi-main"))
    from privi.backbones.vjepa import VJEPA
    capture=io.StringIO();start=time.perf_counter()
    with redirect_stdout(capture),redirect_stderr(capture):
        model=VJEPA(dict(pretrained_path=config["checkpoint_path"],training_mode="frozen",out_layers=[23],dtype="float16"),device="cuda")
    model.eval();model.requires_grad_(False)
    torch.cuda.synchronize();loading=time.perf_counter()-start
    out("model_initialization.txt").write_text(capture.getvalue(),encoding="utf-8")
    require(not model.encoder.training and not any(p.requires_grad for p in model.parameters()),"Encoder not frozen/eval")
    model_hash_before=hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    heads={k:head_from(load_pt(OOF/f"fold_artifacts/fold_{k}/head.pt")).to("cuda") for k in range(4)}
    stored=load_pt(OOF / "features/full_training_features_v1.pt")
    saved=np.load(OOF / "oof_pred_probs_full_v1.npy")
    cases=selection["cases"];names=selection["class_names"]
    feats=torch.empty((len(cases),3,1024),dtype=torch.float32)
    ps=np.full((len(cases),3,23),np.nan,dtype=np.float32)
    gate=[];coverage=[]
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for k,c in enumerate(tqdm(cases,desc="Baseline OOF reproduction",unit="case")):
        row=int(c["matrix_row"]);head=heads[int(c["held_out_fold"])];original=stored["features"][row].float()
        replay=probabilities(head,original.unsqueeze(0).to("cuda"))
        require(np.allclose(replay,saved[row],atol=1e-7,rtol=1e-6),"Cached feature / producing head replay failed")
        clips,meta=make_variants(c);coverage.append(meta)
        fp16="FP16" in c["source_inference_precision"]
        feature=encode(model,clips[0],fp16)
        probability=probabilities(head,feature);fresh=feature.cpu()[0]
        cosine=float(torch.nn.functional.cosine_similarity(fresh.unsqueeze(0),original.unsqueeze(0)))
        diff=float(np.max(np.abs(probability-saved[row])))
        status="PASS" if diff<=BASELINE_ATOL and cosine>=BASELINE_COSINE_MIN else "FAIL"
        gate.append(dict(review_id=c["review_id"],sample_id=c["sample_id"],producing_fold=int(c["held_out_fold"]),
            precision="FP16" if fp16 else "FP32",source_feature_origin=c["source_feature_origin"],
            cached_head_replay_max_abs=float(np.max(np.abs(replay-saved[row]))),fresh_baseline_max_probability_abs_error=diff,
            candidate_reproduction_abs_error=float(abs(probability[c["class_id"]]-saved[row,c["class_id"]])),
            feature_cosine=cosine,feature_relative_l2=float(torch.linalg.vector_norm(fresh-original)/torch.linalg.vector_norm(original)),
            baseline_reproduction_status=status))
        feats[k,0]=fresh;ps[k,0]=probability
    write_json("baseline_reproduction.json",gate);write_json("bbox_coverage.json",coverage)
    failures=[r for r in gate if r["baseline_reproduction_status"]!="PASS"]
    if failures:
        torch.save(dict(sample_ids=[c["sample_id"] for c in cases],features=feats[:,0],variant="BASELINE_1P4"),out("baseline_failed_gate_features.pt"))
        np.save(out("baseline_failed_gate_probabilities.npy"),ps[:,0])
        write_json("runtime.json",dict(model_loading_seconds=loading,baseline_reproduction_failures=len(failures),status="BASELINE_GATE_FAILED; NO PERTURBATION INTERPRETATION"))
        print("BASELINE GATE FAILED:",failures,flush=True)
        return
    print("BASELINE GATE PASS for",len(cases),"cases; max probability deviation",max(r["fresh_baseline_max_probability_abs_error"] for r in gate),flush=True)
    for k,c in enumerate(tqdm(cases,desc="Frozen tight / non-target blur",unit="case")):
        clips,_=make_variants(c)
        fp16="FP16" in c["source_inference_precision"];head=heads[int(c["held_out_fold"])]
        for variant in [1,2]:
            feature=encode(model,clips[variant],fp16)
            feats[k,variant]=feature.cpu()[0];ps[k,variant]=probabilities(head,feature)
        if coverage[k]["input_blur_identical_to_baseline"]:
            require(torch.equal(feats[k,0],feats[k,2]),"Identical blur input failed exact feature replay")
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    model_hash_after=hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    require(model_hash_before==model_hash_after,"Frozen encoder state changed")
    torch.save(dict(sample_ids=[c["sample_id"] for c in cases],variants=VARIANTS,features=feats,
               folds=[int(c["held_out_fold"]) for c in cases],class_names=names),out("experimental_features.pt"))
    np.save(out("experimental_probabilities.npy"),ps)
    write_json("runtime.json",dict(model_loading_seconds=loading,inference_and_preprocessing_wall_seconds=elapsed,
        baseline_reproduction_failures=0,encoder_state_sha256_before=model_hash_before,encoder_state_sha256_after=model_hash_after,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda_runtime=torch.version.cuda,
        batch_size=1,samples=len(cases),encoder_forwards=len(cases)*3,training=False,cleanlab_called=False,full_feature_regeneration=False,status="PASS"))
    print("Bounded diagnostic inference complete:",len(cases),"samples /",len(cases)*3,"variant forwards",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","infer"])
    args=parser.parse_args()
    if args.stage=="prepare":prepare()
    else:infer()


if __name__=="__main__":
    main()
