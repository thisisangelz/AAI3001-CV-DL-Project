"""Frozen real/synthetic difficulty evaluation; no optimiser or training calls.

Real labels and synthetic acceptance are recorded before new model inference.
All four models see byte-identical images; original and pasted targets stay separate.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import json
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch

from . import mobilenet_augmentation_comparison as compare
from . import mobilenet_augmentation as augmentation

ARMS = ("obstruction", "lighting", "chimp_overlap")
DEFAULTS = dict(seed=7319, per_source=24, score_cutoff=.5, iou_cutoff=.5,
                batch_size=4, shard_frames=16, max_placement_attempts=64)


def write(path, data):
    """Short atomic writes with bounded OneDrive-lock retries."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(10):
        try:
            temporary.replace(path); return
        except PermissionError:
            if attempt == 9: raise
            time.sleep(min(.2 * (attempt+1), 1.5))


def prepare(context, settings=None):
    settings = {**DEFAULTS, **(settings or {})}
    identities = context["identities"]
    key = dict(schema=1, settings=settings, predictions=context["provenance"],
        recipe={a: identities[a]["settings"] for a in ARMS},
        assets=identities["chimp_overlap"]["assets"],
        ledger=context["key"]["ledger"], code=compare.file_hash(__file__),
        augmentation_code=compare.file_hash(augmentation.__file__))
    directory = context["project"] / "notebooks/work2/aug_test" / compare.digest(key)[:10]
    directory.mkdir(parents=True, exist_ok=True); write(directory / "identity.json", key)
    return dict(context=context, directory=directory, settings=settings, identity=key)


def _font(size=16):
    try: return ImageFont.truetype("arial.ttf", size)
    except OSError: return ImageFont.load_default(size=size)


def _boxed_image(image, boxes, *, label="G", size=(470, 320)):
    image = image.copy().convert("RGB"); draw = ImageDraw.Draw(image)
    font = _font(max(16, round(image.width/45)))
    for g, b in enumerate(boxes):
        draw.rectangle(tuple(b), outline="cyan", width=max(2, round(image.width/300)))
        text = f"{label}{g}"; position = (b[0], max(0, b[1]-20))
        draw.text(position, text, fill="yellow", stroke_width=2, stroke_fill="black", font=font)
    image.thumbnail(size)
    canvas = Image.new("RGB", size, "#eeeeee")
    canvas.paste(image, ((size[0]-image.width)//2, (size[1]-image.height)//2))
    return canvas


def real_candidates(stress):
    context = stress["context"]
    previous = compare.reviewed_cases(context)
    panel = compare.read(context["directory"] / "condition_reviews.json")
    unique = {}
    for case in previous + panel:
        sid = case["sample_id"]
        if sid not in unique:
            unique[sid] = dict(sample_id=sid, aliases=[], image_sha256=case["image_sha256"],
                source=context["lookup"]["original_control"][sid]["source_id"],
                origin="existing reviewed examples plus fixed prediction-blind panel", targets={},
                notes="", reviewed=False)
        unique[sid]["aliases"].append(case["case_id"])
    records = []
    for index, item in enumerate(unique.values(), 1):
        item["review_id"] = f"R{index:03d}"; records.append(item)
    path = stress["directory"] / "real_reviews.json"
    if not path.exists(): write(path, records)
    reviews = compare.read(path)
    if {r["sample_id"] for r in reviews} != set(unique):
        raise ValueError("Real review membership changed")
    return reviews


def real_contact_sheets(stress):
    context = stress["context"]; cases = real_candidates(stress); sheets = []
    for start in range(0, len(cases), 9):
        image = Image.new("RGB", (1440, 1110), "white"); draw = ImageDraw.Draw(image)
        for j, case in enumerate(cases[start:start+9]):
            x, y = (j % 3)*480, (j//3)*370
            sid = case["sample_id"]; row = context["lookup"]["original_control"][sid]
            p = compare.image_path(context, sid)
            if compare.file_hash(p) != case["image_sha256"]: raise ValueError("Real review image changed")
            with Image.open(p) as source: thumb = _boxed_image(source, row["gt_boxes"])
            draw.text((x+5,y+5), case["review_id"] + " " + ",".join(case["aliases"])[:47], fill="black", font=_font(15))
            draw.text((x+5,y+26), f"{case['source']} | GT={len(row['gt_boxes'])}", fill="black", font=_font(14))
            image.paste(thumb, (x+5,y+48))
        path = stress["directory"] / "review" / f"real_{start//9+1:02d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True); image.save(path, quality=94); sheets.append(path)
    return sheets


def label_real(stress, labels):
    cases = real_candidates(stress)
    for case in cases:
        if case["review_id"] not in labels: continue
        update = labels[case["review_id"]]
        r = stress["context"]["lookup"]["original_control"][case["sample_id"]]
        targets = update.get("targets", {})
        if set(targets) - set(ARMS): raise ValueError("Unknown real difficulty label")
        for arm, indices in targets.items():
            if len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 or i >= len(r["gt_boxes"]) for i in indices):
                raise ValueError("Invalid real target indices: " + case["review_id"])
        case.update(targets=targets, notes=update["notes"], reviewed=True,
                    reviewer="assistant visual inspection; GT-only contact sheets and selected enlarged originals")
    write(stress["directory"] / "real_reviews.json", cases)
    return cases


class TraceRandom(random.Random):
    def __init__(self, seed):
        super().__init__(seed); self.host = None

    def choice(self, values):
        result = super().choice(values)
        if len(values) and all(type(v) is int for v in values): self.host = result
        return result


def generate(stress):
    context = stress["context"]; settings = stress["settings"]
    path = stress["directory"] / "synthetic_manifest.json"
    if path.exists(): return compare.read(path)
    # Single native chimp, away from the image edge, and sufficiently large for
    # the training recipe. Visual review still checks unboxed animals/obstacles.
    rows = []
    for r in context["predictions"]["original_control"]:
        if len(r["gt_boxes"]) != 1: continue
        b = np.asarray(r["gt_boxes"], dtype=np.float32) / np.array([r["width"],r["height"]]*2, dtype=np.float32) * 512
        wh = b[0,2:]-b[0,:2]
        if min(wh)<48 or np.prod(wh)<5000 or (b[0,:2]<=5.12).any() or (b[0,2:]>=506.88).any(): continue
        rows.append(dict(sample_id=r["sample_id"], source=r["source_id"], component_uid=r["component_uid"], video_id=r["video_id"]))
    pool = pd.DataFrame(rows); selected = []
    for source in compare.SOURCES:
        selected.extend(compare.conditions.balanced_pick(pool.loc[pool.source.eq(source)], settings["per_source"], settings["seed"]))
    donors = []
    assets = context["project"] / "notebooks/chimp_cutouts"
    for a in context["identities"]["chimp_overlap"]["assets"]:
        p = assets/a["file"]
        if compare.file_hash(p) != a["sha256"]: raise ValueError("Training donor asset changed")
        with Image.open(p) as source:
            rgba = source.convert("RGBA"); box = rgba.getchannel("A").point(lambda x:255 if x>127 else 0).getbbox()
            donors.append((a, rgba.crop(box)))
    entries = []
    for index, sid in enumerate(selected, 1):
        r = context["lookup"]["original_control"][sid]
        base_path = compare.image_path(context, sid)
        if compare.file_hash(base_path) != context["ledger"][sid]: raise ValueError("Synthetic base image changed")
        with Image.open(base_path) as source: base = source.convert("RGB").resize((512,512), Image.Resampling.BILINEAR)
        arr = np.asarray(base).copy()
        b = np.asarray(r["gt_boxes"],dtype=np.float32) / np.array([r["width"],r["height"]]*2,dtype=np.float32)*512
        prefix = f"S{index:03d}"; base_name = f"images/{prefix}_base.png"
        destination = stress["directory"]/base_name; destination.parent.mkdir(parents=True,exist_ok=True);base.save(destination)
        entries.append(dict(case_id=prefix, sample_id=sid, source_id=r["source_id"], component_uid=r["component_uid"],
            variant="base", image=base_name, image_sha256=compare.file_hash(destination), width=512,height=512,
            gt_boxes=b.tolist(), primary_targets=[0], pasted_targets=[], reviewed=False, accepted=False,
            metadata=dict(original_image_sha256=context["ledger"][sid])))
        for arm_index, arm in enumerate(ARMS):
            recipe = deepcopy(context["identities"][arm]["settings"])
            # A stress set contains applied transforms, not the unchanged draws
            # arising from the training probability. Strength/safety are unchanged.
            recipe["probability"] = 1.; recipe["overlap_probability"] = 1.
            for attempt in range(settings["max_placement_attempts"]):
                seed = settings["seed"] + index*100003 + arm_index*10000019 + attempt*982451653
                rng = TraceRandom(seed)
                transformed, boxes, info = augmentation.augment(arr, b, arm=arm, settings=recipe,
                    rng=rng, donors=donors, sample_id=sid)
                if arm == "chimp_overlap" and info.get("added") != 1: continue
                if not info["applied"]: continue
                break
            else: raise ValueError("No admissible synthetic transformation: " + prefix + " " + arm)
            if arm != "lighting" and rng.host != 0: raise ValueError("Single-host tracing changed")
            filename = f"images/{prefix}_{arm}.png"; p = stress["directory"]/filename
            Image.fromarray(transformed).save(p)
            entries.append(dict(case_id=prefix, sample_id=sid, source_id=r["source_id"],component_uid=r["component_uid"],
                variant=arm,image=filename,image_sha256=compare.file_hash(p),width=512,height=512,gt_boxes=boxes.tolist(),
                primary_targets=[0],pasted_targets=[1] if arm=="chimp_overlap" else [],
                reviewed=False, accepted=False, metadata={**info,"seed":seed,"placement_attempt":attempt+1}))
    # Re-evaluate the real review panel on this same device/inference path too.
    # Review labels are frozen before predict() is allowed to run.
    for case in real_candidates(stress):
        sid=case["sample_id"];r=context["lookup"]["original_control"][sid]
        p=compare.image_path(context,sid)
        if compare.file_hash(p)!=case["image_sha256"]:raise ValueError("Real image changed")
        filename=f"images/{case['review_id']}_real.png";destination=stress["directory"]/filename
        with Image.open(p) as source:source.convert("RGB").resize((512,512),Image.Resampling.BILINEAR).save(destination)
        b=np.asarray(r["gt_boxes"],dtype=np.float32).reshape(-1,4)/np.array([r["width"],r["height"]]*2,dtype=np.float32)*512
        entries.append(dict(case_id=case["review_id"],sample_id=sid,source_id=r["source_id"],component_uid=r["component_uid"],
            variant="real",image=filename,image_sha256=compare.file_hash(destination),width=512,height=512,gt_boxes=b.tolist(),
            primary_targets=[],pasted_targets=[],reviewed=False,accepted=False,metadata=dict(original_image_sha256=case["image_sha256"])))
    write(path, entries)
    write(stress["directory"] / "protocol.json", dict(
        selection="prediction-blind single native chimp, interior box, training-recipe size eligibility; source/recording rotation",
        base_frames=len(selected), synthetic_variants=3, models=list(compare.METHODS),
        reused_training_donors=True, synthetic_probability="forced application; original transform strengths/safety",
        real_selection="fixed pre-existing illustrative cases and prediction-blind panel, not a representative population sample",
        count_definition="reviewed affected original chimp; confidence >= .5 and IoU >= .5; one-to-one all-GT matching",
        AP_definition="pooled frame-group COCO AP50:95 on all annotated GT, including pasted foreground GT",
        limitations=["one seed/checkpoint per model", "validation reused for development", "familiar training donor cutouts",
                     "synthetic positive-frame stress panel", "assistant visual labels", "different real/synthetic difficulty distributions"]))
    return entries


def synthetic_contact_sheets(stress):
    entries = generate(stress); lookup = {(r["case_id"],r["variant"]):r for r in entries}
    cases = sorted({r["case_id"] for r in entries if r["variant"]=="base"}); outputs = []
    for start in range(0,len(cases),8):
        canvas=Image.new("RGB",(1060,2240),"white");draw=ImageDraw.Draw(canvas)
        for j,case in enumerate(cases[start:start+8]):
            b=np.asarray(lookup[(case,"base")]["gt_boxes"])[0];pad=.15*max(b[2]-b[0],b[3]-b[1])
            crop=(max(0,int(b[0]-pad)),max(0,int(b[1]-pad)),min(512,int(b[2]+pad)),min(512,int(b[3]+pad)))
            for k,variant in enumerate(("base",*ARMS)):
                r=lookup[(case,variant)];x=k*265;y=j*280
                with Image.open(stress["directory"]/r["image"]) as im: thumb=im.crop(crop).resize((250,250),Image.Resampling.LANCZOS)
                draw.text((x+4,y+3),f"{case} {variant}",fill="black",font=_font(15))
                canvas.paste(thumb,(x+4,y+26))
        p=stress["directory"]/"review"/f"synthetic_{start//8+1:02d}.jpg";p.parent.mkdir(parents=True,exist_ok=True)
        canvas.save(p,quality=94);outputs.append(p)
    return outputs


def accept_synthetic(stress, rejected, *, base_rejected=(), notes=None):
    """Freeze image-only acceptance before inference; record every rejection."""
    entries=generate(stress);notes=notes or {}
    for r in entries:
        reject=r["case_id"] in base_rejected or r["case_id"] in rejected.get(r["variant"],[])
        r.update(reviewed=True,accepted=not reject,reviewer="assistant GT-only base/augmentation contact-sheet inspection",
                 review_note=notes.get((r["case_id"],r["variant"]),"image-only review; no model predictions used"))
        if r["variant"]=="real":
            r.update(reviewer="see real_reviews.json",review_note="real-panel condition labels recorded separately before inference")
    write(stress["directory"]/"synthetic_manifest.json",entries)
    write(stress["directory"]/"synthetic_acceptance.json",dict(rejected=rejected,base_rejected=list(base_rejected),
        criteria="single labelled host with usable original annotation; inserted obstruction/foreground intersects host appearance; no rejection based on model outputs"))
    return entries


def checkpoint(stress, method):
    context=stress["context"]
    path=(context["project"]/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt"
          if method=="original_control" else context["paths"][method]/"models"/method/"best.pt")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    actual=(compare.file_hash(path) if method=="original_control" else compare.lean.state_hash(saved["model"]))
    if actual!=context["provenance"][method]["weights"]:
        raise ValueError("Selected checkpoint checksum mismatch: "+method)
    return saved["model"]


def predict(stress, *, device="cuda"):
    entries=generate(stress);settings=stress["settings"]
    if not all(r["reviewed"] for r in entries):raise ValueError("Review synthetic cases before inference")
    if not all(r["reviewed"] for r in real_candidates(stress)):raise ValueError("Freeze real difficulty labels before inference")
    chosen=[r for r in entries if r["accepted"]]
    outputs={};timing=[]
    for method in compare.METHODS:
        directory=stress["directory"]/"predictions"/method;directory.mkdir(parents=True,exist_ok=True)
        identity=dict(stress=compare.digest(stress["identity"]),weights=stress["context"]["provenance"][method]["weights"],
            images=compare.digest([{k:r[k] for k in ("case_id","variant","image_sha256","gt_boxes")} for r in chosen]))
        adapter=None;records=[];started=time.perf_counter()
        for start in range(0,len(chosen),settings["shard_frames"]):
            path=directory/f"{start:05d}.json";part=chosen[start:start+settings["shard_frames"]]
            if path.exists():
                cached=compare.read(path)
                if cached["identity"]!=identity:raise ValueError("Foreign synthetic prediction cache")
                records.extend(cached["records"]);continue
            if adapter is None:
                config=stress["context"]["identities"]["obstruction"]["config"]
                with torch.random.fork_rng(devices=[0] if device=="cuda" else []):
                    adapter=compare.bench.Adapter("fasterrcnn_mobile",config,pretrained=False,device=device)
                adapter.model.load_state_dict(checkpoint(stress,method),strict=True);adapter.model.eval()
            predicted=[]
            for offset in range(0,len(part),settings["batch_size"]):
                batch=part[offset:offset+settings["batch_size"]];images=[]
                for r in batch:
                    p=stress["directory"]/r["image"]
                    if compare.file_hash(p)!=r["image_sha256"]:raise ValueError("Synthetic image changed")
                    with Image.open(p) as source:arr=np.asarray(source.convert("RGB")).copy()
                    images.append(torch.from_numpy(arr).permute(2,0,1).float()/255)
                output=adapter.predict(torch.stack(images))
                for r,(boxes,scores) in zip(batch,output,strict=True):
                    predicted.append({**r,"sample_id":r["case_id"]+"_"+r["variant"],"original_sample_id":r["sample_id"],
                                      "pred_boxes":boxes,"scores":scores})
            write(path,dict(identity=identity,records=predicted));records.extend(predicted)
            print(f"{method}: {start+len(part)}/{len(chosen)} fixed images",flush=True)
        outputs[method]=records;timing.append(dict(method=method,seconds=time.perf_counter()-started,images=len(records),device=device))
        if adapter is not None:del adapter;gc.collect()
        if device=="cuda":torch.cuda.empty_cache()
    compare.save_csv(pd.DataFrame(timing),stress["directory"]/"inference_timing.csv")
    return outputs


def _metrics(records, targets, settings):
    total=hit50=hit75=0
    for r in records:
        ids=targets[r["sample_id"]]
        if any(type(i) is not int or not 0<=i<len(r["gt_boxes"]) for i in ids):raise ValueError("Invalid affected target")
        total+=len(ids)
        for threshold in (.5,.75):
            hits={g for _,g in compare.conditions.match_targets(r,settings["score_cutoff"],threshold)}
            if threshold==.5:hit50+=sum(i in hits for i in ids)
            else:hit75+=sum(i in hits for i in ids)
    scores=compare.lean.ap_metrics(records)
    return dict(frames=len(records),recordings=len({r["component_uid"] for r in records}),
        GT_affected=total,detected50=hit50,detected75=hit75,recall50=100*hit50/total if total else None,
        recall75=100*hit75/total if total else None,AP50_95=float(scores["AP50_95"]),AP50=float(scores["AP50"]),AP75=float(scores["AP75"]))


def results(stress, predictions):
    context=stress["context"];real=real_candidates(stress)
    if not all(r["reviewed"] for r in real):raise ValueError("Finish real-case visual review before scoring")
    result=[];source_results=[];cohorts={}
    def add(arm,domain,method,records,targets):
        cohorts[(arm,domain,method)]=(records,targets)
        result.append(dict(condition=arm,domain=domain,method=method,
                           **_metrics(records,targets,stress["settings"])))
        for source in compare.SOURCES:
            group=[r for r in records if r["source_id"]==source]
            if group:
                source_results.append(dict(condition=arm,domain=domain,method=method,source=source,
                    **_metrics(group,targets,stress["settings"])))
    for arm in ARMS:
        cases=[r for r in real if r["targets"].get(arm)]
        if not cases:raise ValueError("No verified real cases for "+arm)
        for method in compare.METHODS:
            selected={c["review_id"]:c for c in cases}
            records=[r for r in predictions[method] if r["variant"]=="real" and r["case_id"] in selected]
            targets={r["sample_id"]:selected[r["case_id"]]["targets"][arm] for r in records}
            add(arm,"real_reviewed",method,records,targets)
            artificial=[r for r in predictions[method] if r["variant"]==arm]
            target_map={r["sample_id"]:r["primary_targets"] for r in artificial}
            add(arm,"synthetic_affected_original",method,artificial,target_map)
            if arm=="chimp_overlap":
                pasted={r["sample_id"]:r["pasted_targets"] for r in artificial}
                add(arm,"synthetic_pasted_foreground",method,artificial,pasted)
            # Original versions of the exact accepted stress frames: separate
            # synthetic difficulty from initial base-image recognition quality.
            ids={r["original_sample_id"] for r in artificial}
            base=[context["lookup"][method][sid] for sid in sorted(ids)]
            add(arm,"matched_unaugmented_bases",method,base,{r["sample_id"]:[0] for r in base})
    table=pd.DataFrame(result);compare.save_csv(table,stress["directory"]/"all_metrics.csv")
    compare.save_csv(pd.DataFrame(source_results),stress["directory"]/"per_source_metrics.csv")
    paired=[]
    for arm in ARMS:
        for domain in ("real_reviewed","synthetic_affected_original"):
            base_records,targets=cohorts[(arm,domain,"original_control")]
            baseline={r["sample_id"]:r for r in base_records}
            for method in compare.METHODS[1:]:
                records,_=cohorts[(arm,domain,method)]
                if set(baseline)!={r["sample_id"] for r in records}:raise ValueError("Unpaired evaluation cohort")
                for r in records:
                    original=baseline[r["sample_id"]]
                    if original["gt_boxes"]!=r["gt_boxes"]:raise ValueError("Models evaluated on different annotations")
                    for threshold in (.5,.75):
                        control_hits={g for _,g in compare.conditions.match_targets(original,stress["settings"]["score_cutoff"],threshold)}
                        model_hits={g for _,g in compare.conditions.match_targets(r,stress["settings"]["score_cutoff"],threshold)}
                        for target in targets[r["sample_id"]]:
                            before=target in control_hits;after=target in model_hits
                            paired.append(dict(condition=arm,domain=domain,method=method,source=r["source_id"],
                                sample_id=r["sample_id"],GT_index=target,IoU=threshold,control_detected=before,
                                model_detected=after,gained=int(after and not before),lost=int(before and not after)))
    compare.save_csv(pd.DataFrame(paired),stress["directory"]/"paired_target_outcomes.csv")
    rows=[]
    for arm in ARMS:
        row=dict(augmentation=arm)
        for domain,prefix in (("real_reviewed","real"),("synthetic_affected_original","augmented")):
            part=table.loc[(table.condition==arm)&(table.domain==domain)].set_index("method")
            control=part.loc["original_control"];model=part.loc[arm]
            row[prefix+"_detected_control"]=int(control.detected50);row[prefix+"_detected_model"]=int(model.detected50)
            row[prefix+"_targets"]=int(model.GT_affected);row[prefix+"_frames"]=int(model.frames)
            row[prefix+"_AP50_95_control"]=float(control.AP50_95);row[prefix+"_AP50_95_model"]=float(model.AP50_95)
            row[prefix+"_delta_AP50_95"]=float(model.AP50_95-control.AP50_95)
        rows.append(row)
    summary=pd.DataFrame(rows);compare.save_csv(summary,stress["directory"]/"requested_table.csv")
    write(stress["directory"]/"complete.json",dict(identity=stress["identity"],real_review_sha256=compare.file_hash(stress["directory"]/"real_reviews.json"),
        synthetic_sha256=compare.file_hash(stress["directory"]/"synthetic_manifest.json"),
        comparisons="all four frozen models on all three real and synthetic difficulty groups; no training",
        AP_scope="pooled frame-group AP; original and pasted targets both remain in AP ground truth"))
    return table,summary
