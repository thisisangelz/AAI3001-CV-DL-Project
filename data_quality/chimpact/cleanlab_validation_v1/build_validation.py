"""Create 80 reproducible, episode-spaced blinded review items; no adjudication."""
from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "cleanlab_v1"
OOF = ROOT.parent / "full_oof_v1"
DIAGNOSTIC = ROOT.parent / "cleanlab_threshold_diagnostic_v1"
sys.path.insert(0, str(ORIGINAL))
import analyse_cleanlab as old
import review_server
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

SEED = 20261024
PRESENTATION_SEED = 20261025
MIN_SCENE_SEPARATION_SECONDS = 10.0
EXCERPT_FILTER = "scale=720:-2"


def destination(relative):
    rel = Path(relative)
    old.require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe validation output")
    target = (ROOT / rel).resolve()
    old.require(target.is_relative_to(ROOT) and target != ROOT and not target.exists(), f"Output exists/escapes: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(name, value):
    with destination(name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_text(name, text):
    with destination(name).open("x", encoding="utf-8") as stream:
        stream.write(text)


def write_csv(name, rows, fields=None):
    import csv
    with destination(name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episode_metadata(rows):
    tracks = defaultdict(list)
    frequencies = Counter(j for row in rows for j in json.loads(row["corrected_model_indices"]))
    for original in rows:
        row = dict(original)
        row["absolute_frame"] = int(re.search(r"_clip_(\d+)_\d+$", row["video"])[1]) + int(row["frame_index"])
        row["absolute_time_seconds"] = row["absolute_frame"] / float(row.get("source_fps",25.0))
        row["label_indices"] = tuple(sorted(json.loads(row["corrected_model_indices"])))
        row["anchor_class"] = min(row["label_indices"], key=lambda j: (frequencies[j], j)) if row["label_indices"] else -1
        tracks[row["session_id"], row["chimp_id"]].append(row)
    result = {}
    for key, track in sorted(tracks.items()):
        previous, episode = None, None
        for row in sorted(track, key=lambda r: (r["absolute_frame"], r["sample_id"])):
            if previous is None or row["absolute_frame"]-previous["absolute_frame"] > 20 or row["label_indices"] != previous["label_indices"]:
                episode = hashlib.sha256(json.dumps([*key, row["absolute_frame"], row["label_indices"]]).encode()).hexdigest()[:24]
            row["episode_proxy_id"] = episode
            result[row["sample_id"]] = row
            previous = row
    return result


def compatible(row, chosen):
    return all(row["sample_id"] != prior["sample_id"] and row["episode_proxy_id"] != prior["episode_proxy_id"] and
               (row["session_id"] != prior["session_id"] or
                abs(row.get("absolute_time_seconds",row["absolute_frame"]/float(row.get("source_fps",25.0)))-
                    prior.get("absolute_time_seconds",prior["absolute_frame"]/float(prior.get("source_fps",25.0)))) >=
                MIN_SCENE_SEPARATION_SECONDS) for prior in chosen)


def video_metadata(rows):
    metadata,sessions={},defaultdict(set)
    for row in rows:
        if row['video'] not in metadata:
            cap=cv2.VideoCapture(row['source_video_path'])
            old.require(cap.isOpened(),'Cannot inspect source FPS')
            fps,count=float(cap.get(cv2.CAP_PROP_FPS)),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            old.require(np.isfinite(fps) and fps>0 and count>0,'Invalid source video timing')
            metadata[row['video']]=(fps,count)
        sessions[row['session_id']].add(metadata[row['video']][0])
    old.require(all(len(fps)==1 for fps in sessions.values()),'Mixed FPS within a parent recording: cannot infer global time safely')
    return [dict(row,source_fps=metadata[row['video']][0],source_frame_count=metadata[row['video']][1]) for row in rows],metadata


def draw_stratified(pool, count, chosen, rng):
    """Random within balanced available session/anchor-behaviour strata."""
    selected, sessions, actions = [], Counter(), Counter()
    while len(selected) < count:
        available = [r for r in pool if compatible(r, chosen+selected)]
        old.require(available, "Episode/scene constraints exhausted candidate pool; stop rather than relax silently")
        by_session = defaultdict(list)
        for row in available:
            by_session[row["session_id"]].append(row)
        minimum = min(sessions[s] for s in by_session)
        session = rng.choice(sorted(s for s in by_session if sessions[s] == minimum))
        by_action = defaultdict(list)
        for row in by_session[session]:
            by_action[row["anchor_class"]].append(row)
        minimum = min(actions[a] for a in by_action)
        action = rng.choice(sorted(a for a in by_action if actions[a] == minimum))
        row = rng.choice(sorted(by_action[action], key=lambda r: r["sample_id"]))
        selected.append(row)
        sessions[session] += 1
        actions[action] += 1
    return selected


def sample_design(rows, priority):
    rows,media=video_metadata(rows)
    metadata = episode_metadata(rows)
    eligible = {r["sample_id"]: int(r["primary_review_rank"]) for r in priority if r["primary_review_rank"]}
    count = len(eligible)
    high_max, medium_min, medium_max = math.floor(count*.1), math.floor(count*.4)+1, math.floor(count*.6)
    rng, selected = random.Random(SEED), []
    # Controls first, from full population irrespective of flags/rank. This is
    # stratified random sampling, not population-proportional simple random sampling.
    groups = {"RANDOM_CONTROL": draw_stratified(list(metadata.values()), 40, [], rng)}
    selected += groups["RANDOM_CONTROL"]
    groups["HIGH"] = draw_stratified([r for s, r in metadata.items() if 1 <= eligible.get(s, 0) <= high_max], 20, selected, rng)
    selected += groups["HIGH"]
    groups["MEDIUM"] = draw_stratified([r for s, r in metadata.items() if medium_min <= eligible.get(s, 0) <= medium_max], 20, selected, rng)
    selected += groups["MEDIUM"]
    old.require(len(selected) == len({r["sample_id"] for r in selected}) == len({r["episode_proxy_id"] for r in selected}) == 80,
                "Selection not 80 unique sample/episode proxies")
    old.require(any(r["sample_id"] not in eligible for r in groups["RANDOM_CONTROL"]), "Random controls contain no unflagged item; inspect design")
    for i, row in enumerate(selected):
        old.require(compatible(row, selected[:i]), "Scene spacing/episode uniqueness failed")
    presentation = list(selected)
    random.Random(PRESENTATION_SEED).shuffle(presentation)
    group_lookup = {r["sample_id"]: group for group, subset in groups.items() for r in subset}
    return presentation, group_lookup, dict(seed=SEED, presentation_seed=PRESENTATION_SEED,
            eligible_pool=count, high_rank_bounds=[1, high_max], medium_rank_bounds=[medium_min, medium_max],
            control_pool="full official-training population, independent of rank/flag; drawn first",
            sampling="session-balanced; random within less-represented anchor-behaviour strata",
            anchor="least frequent given native label in full population; empty set=-1",
            episode_rule="same parent session + chimp UUID; contiguous global frames gap<=20 and identical given action set",
            episode_independence="proxy only, not verified biological/statistical independence",
            min_same_session_seconds=MIN_SCENE_SEPARATION_SECONDS,
            source_video_fps_distribution=dict(Counter(str(fps) for fps,count in media.values())),
            separation_note="10 seconds using verified per-recording FPS, regardless of chimp UUID; across clips and arms",
            groups={g: dict(samples=len(subset), sessions=len({r['session_id'] for r in subset}),
                           distinct_episode_proxies=len({r['episode_proxy_id'] for r in subset}),
                           unflagged_samples=sum(r['sample_id'] not in eligible for r in subset)) for g, subset in groups.items()})


def render_context(row, blind_id, annotations):
    cap = cv2.VideoCapture(row["source_video_path"])
    old.require(cap.isOpened(), "Cannot open selected video")
    fps, count = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    old.require(fps == row['source_fps'] and count > int(row["frame_index"]), "FPS/population changed; review design")
    center = int(row["frame_index"])
    raw_center = annotations[center, row["chimp_id"]]
    old.require(raw_center["behaviors"] == json.loads(row["raw_behavior_ids"]), "Centre labels do not match raw JSON")
    old.require(np.allclose(old.xyxy(raw_center), json.loads(row["bbox_xyxy"]), atol=1e-5), "Centre box mismatch")
    output = Image.new("RGB", (1440, 1170), "#142d40")
    draw, font = ImageDraw.Draw(output), old.font(21)
    draw.text((20,12), "Annotated chimp: "+row["chimp_id"], font=font, fill="white")
    labels = ", ".join(json.loads(row["corrected_action_names"])) or "[] — no annotated action"
    draw.text((20,44), "Original labels: "+labels, font=font, fill="white")
    frames, proof = old.temporal_indices(center, count), []
    center_rgb = None
    try:
        for tile, frame in enumerate(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            ok, bgr = cap.read()
            old.require(ok and actual == frame, "Exact context frame decode failed")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if tile == 4:
                center_rgb = rgb
            annotation = annotations.get((frame, row["chimp_id"]))
            box = old.xyxy(annotation) if annotation else json.loads(row["bbox_xyxy"])
            x1,y1,x2,y2 = box
            cx,cy=(x1+x2)/2,(y1+y2)/2
            w=max(240.,(x2-x1)*2.,max(180.,(y2-y1)*2.)*480/294)
            h=w*294/480
            left,top=max(0,int(cx-w/2)),max(0,int(cy-h/2))
            right,bottom=min(rgb.shape[1],int(cx+w/2)),min(rgb.shape[0],int(cy+h/2))
            crop=Image.fromarray(rgb).crop((left,top,right,bottom)).resize((480,294),Image.Resampling.LANCZOS)
            if annotation:
                ImageDraw.Draw(crop).rectangle([(x1-left)*480/(right-left),(y1-top)*294/(bottom-top),
                                                (x2-left)*480/(right-left),(y2-top)*294/(bottom-top)],outline="#00efff",width=3)
            tx,ty=(tile%3)*480,92+(tile//3)*330
            output.paste(crop,(tx,ty+36))
            text=("CENTRE | " if tile==4 else "")+f"frame {frame} | {frame/fps:.2f}s"+(" | no raw box" if not annotation else "")
            draw.text((tx+8,ty+5),text,font=font,fill="#ffe275" if tile==4 else "white")
            proof.append(dict(frame=frame,timestamp_seconds=frame/fps,raw_box_present=annotation is not None))
    finally:
        cap.release()
    draw.text((20,1095),"Cyan = matched raw annotation for this chimp. No raw box: context crop only, identity not inferred.",font=font,fill="white")
    draw.text((20,1129),"Chronological source frames; centre highlighted. Frame 0 and repeated boundary frames are valid.",font=font,fill="white")
    file = "assets/context_"+blind_id+".jpg"
    output.save(destination(file),format="JPEG",quality=88,subsampling=0)
    with Image.open(ROOT/file) as saved:
        saved.verify()
    return file, fps, count, center_rgb, proof


def make_excerpt(row, blind_id, fps, count, center_rgb, ffmpeg):
    center = int(row["frame_index"])
    length = min(count, int(fps*20))
    first = max(0, min(center-length//2, count-length))
    relative = "assets/excerpt_"+blind_id+".mp4"
    target = destination(relative)
    args = [ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-n","-ss",str(first/fps),"-i",row["source_video_path"],
            "-frames:v",str(length),"-t",str(length/fps),"-map","0:v:0","-map","0:a?","-vf",EXCERPT_FILTER,
            "-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p","-threads","2",
            "-c:a","aac","-b:a","96k","-map_metadata","-1","-movflags","+faststart",str(target)]
    completed = subprocess.run(args, capture_output=True, text=True)
    old.require(completed.returncode == 0, "Foreground excerpt encoding failed: "+completed.stderr[-1500:])
    cap = cv2.VideoCapture(str(target))
    old.require(cap.isOpened(), "Encoded excerpt not readable")
    try:
        actual_count,actual_fps=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),float(cap.get(cv2.CAP_PROP_FPS))
        old.require(actual_count == length and actual_fps == fps, "Excerpt frame/time alignment changed")
        cap.set(cv2.CAP_PROP_POS_FRAMES, center-first)
        ok,bgr=cap.read()
        old.require(ok,"Cannot decode excerpt centre")
        reference=cv2.resize(center_rgb,(bgr.shape[1],bgr.shape[0]),interpolation=cv2.INTER_AREA)
        mae=float(np.abs(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).astype(float)-reference.astype(float)).mean())
        old.require(mae < 15,"Excerpt centre differs materially from exact source frame")
    finally:
        cap.release()
    return relative,dict(start_seconds=first/fps,center_seconds=(center-first)/fps,duration_seconds=length/fps,
                         first_source_frame=first,source_frames=length,center_pixel_mae=mae,codec="H.264/yuv420p",
                         bytes=target.stat().st_size,sha256=old.sha256(target))


def build():
    old.require(not (ROOT/"blinded_review_manifest.csv").exists(),"Validation package exists; do not replace a review in progress")
    with destination("setup_runtime.log").open("x",encoding="utf-8") as log:
        with redirect_stdout(old.Tee(sys.stdout,log)),redirect_stderr(old.Tee(sys.stderr,log)):
            print("Validating existing training/OOF/ranking artifacts...",flush=True)
            targets,probabilities,ids,rows,folds,sessions,names,mask,statuses,gate=old.validate_inputs()
            for folder,record in ((ORIGINAL,"cleanlab_provenance.json"),(DIAGNOSTIC,"diagnostic_provenance.json")):
                for file,digest in json.loads((folder/record).read_text())["output_sha256"].items():
                    old.require(old.sha256(folder/file)==digest,"Source result hash mismatch: "+file)
            priority=old.read_csv(ORIGINAL/"review_priority.csv")
            expected={ids[i] for i in np.flatnonzero(np.load(ORIGINAL/"eligible_issue_mask.npy").any(1))}
            old.require({r["sample_id"] for r in priority if r["primary_review_rank"]}==expected,"Eligible ranking mismatch")
            print("Selecting episode-spaced, reproducible blinded items...",flush=True)
            presentation,groups,design=sample_design(rows,priority)
            repeated,groups_again,design_again=sample_design(rows,priority)
            old.require([r['sample_id'] for r in repeated]==[r['sample_id'] for r in presentation] and groups==groups_again and design==design_again,
                        "Sampling does not reproduce")
            paths=set(old.protected_paths(rows)) | {p.resolve() for folder in (ORIGINAL,DIAGNOSTIC) for p in folder.rglob('*') if p.is_file()}
            before=old.snapshot_sources(sorted(paths))
            write_json("source_integrity_before.json",before)
            rank_lookup={r['sample_id']:r for r in priority}
            ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_version=subprocess.check_output([ffmpeg,"-version"],text=True).splitlines()[0]
            manifest,mapping,asset_checks=[],[],[]
            annotations={}
            for position,row in enumerate(tqdm(presentation,desc="Building blinded context/excerpts",unit="samples",mininterval=2),1):
                sid=row["sample_id"]
                blind_id=hashlib.sha256(f"{PRESENTATION_SEED}:blind:{sid}".encode()).hexdigest()[:20]
                if row['source_annotation'] not in annotations:
                    annotations[row['source_annotation']]=old.raw_video_index(row['source_annotation'])
                image,fps,count,center_rgb,proof=render_context(row,blind_id,annotations[row['source_annotation']])
                video,excerpt=make_excerpt(row,blind_id,fps,count,center_rgb,ffmpeg)
                public=dict(presentation_index=position,blind_id=blind_id,sample_id=sid,video=row['video'],frame=int(row['frame_index']),
                            timestamp_seconds=int(row['frame_index'])/fps,session_id=row['session_id'],chimp_id=row['chimp_id'],
                            original_labels=row['corrected_action_names'],original_native_indices=row['corrected_model_indices'],
                            context_asset=image,excerpt_asset=video,excerpt_start_seconds=excerpt['start_seconds'],
                            excerpt_center_seconds=excerpt['center_seconds'],excerpt_duration_seconds=excerpt['duration_seconds'],
                            source_video_path=row['source_video_path'])
                old.require(set(public)==set(review_server.PUBLIC_KEYS),"Unsafe/missing public manifest field")
                manifest.append(public)
                ranking=rank_lookup[sid]
                mapping.append(dict(sample_id=sid,blind_id=blind_id,group=groups[sid],
                                     original_primary_review_rank=ranking['primary_review_rank'],original_all_class_rank=ranking['all_class_rank'],
                                     original_eligible_flagged=ranking['eligible_for_primary_review'],
                                     original_supported_quality=ranking['supported_label_quality_score'],
                                     episode_proxy_id=row['episode_proxy_id'],session_id=row['session_id'],
                                     absolute_frame=row['absolute_frame'],absolute_time_seconds=row['absolute_time_seconds'],
                                     source_fps=row['source_fps'],stratification_anchor_class=row['anchor_class']))
                asset_checks.append(dict(blind_id=blind_id,sample_id=sid,context_asset=image,context_sha256=old.sha256(ROOT/image),
                                         exact_context_frames=proof,excerpt_asset=video,excerpt=excerpt))
            write_csv("blinded_review_manifest.csv",manifest)
            write_csv("review_group_mapping.csv",mapping)
            decisions=[dict(sample_id=r['sample_id'],blind_id=r['blind_id'],review_decision='',corrected_labels='',notes='',
                            reviewer='',updated_utc='',revision=0) for r in manifest]
            write_csv("review_decisions.csv",decisions,list(review_server.FIELDS))
            write_json("public_classes.json",names)
            write_json("asset_verification.json",asset_checks)
            write_json("private_sampling_design.json",design)
            distributions=[]
            for group in ('HIGH','MEDIUM','RANDOM_CONTROL'):
                selected=[r for r in presentation if groups[r['sample_id']]==group]
                for session,count in sorted(Counter(r['session_id'] for r in selected).items()):
                    distributions.append(dict(group=group,dimension='session',label=session,samples=count))
                for j,count in sorted(Counter(j for r in selected for j in r['label_indices']).items()):
                    distributions.append(dict(group=group,dimension='given_native_action',label=names[j],samples=count))
            write_csv("private_sampling_distribution.csv",distributions)
            old.verify_sources(before)
            write_json("source_integrity_after.json",dict(passed=True,protected_sha256_count=len(before),
                       original_cleanlab_modified=False,labels_modified=False,oof_modified=False,splits_modified=False,
                       features_extracted=False,models_trained=False,thresholds_changed=False))
            write_text("REVIEW_README.md",readme())
            size=sum(p.stat().st_size for p in (ROOT/'assets').rglob('*') if p.is_file())/1024**2
            write_text("VALIDATION_SETUP_REPORT.md",setup_report(design,len(before),size,ffmpeg_version))
            write_json("setup_provenance.json",dict(seed=SEED,presentation_seed=PRESENTATION_SEED,samples=80,
                       sample_order_sha256=hashlib.sha256('\n'.join(r['sample_id'] for r in manifest).encode()).hexdigest(),
                       group_counts=dict(Counter(groups.values())),source_integrity_pass=True,protected_sources=len(before),
                       asset_count=160,asset_mib=size,ffmpeg_version=ffmpeg_version,
                       added_venv_dependency='imageio-ffmpeg==0.6.0 (no existing dependencies changed)',
                       human_decisions_created=False,outcome_analysis_performed=False,
                       output_sha256={str(p.relative_to(ROOT)):old.sha256(p) for p in ROOT.rglob('*') if p.is_file() and p.name!='setup_runtime.log'}))
            print("PASS — 80 blinded items; 160 validated assets; all 80 decisions blank.\n"
                  "No human-review outcomes calculated. Run review_server.py in the foreground to review.",flush=True)


def readme():
    return """# Blinded ChimpACT annotation review

Start in the project-root VS Code terminal (keep the server in the foreground):

```powershell
.\\.venv\\Scripts\\python.exe -B -u data_quality/chimpact/cleanlab_validation_v1/review_server.py --port 8765
```

Open http://127.0.0.1:8765/ . Ctrl+C stops the server; it does not erase saved work.
Restart the same command and reload to resume. No account, Internet connection,
cloud service or model execution is needed for reviewing this prepared package.

Judge the original annotation from the nine chronological frames. The annotated
chimp UUID and cyan raw-annotation box identify the target; the centre is clearly
marked. Frame 0 is legitimate; boundary repeats and missing raw boxes are explicit.
Use **Open longer original video excerpt** and **Go to annotated centre** for
up to 20 seconds of full-frame context. Its absolute interval and source-file path
are shown, so the original can be inspected separately if still insufficient.

Enter your reviewer name, choose a decision, add notes and click **Save decision**.
CONFIRMED_ERROR requires explicit corrected labels (including an explicit empty
list where appropriate). Do not guess a hidden model prediction. CORRECT means the
annotation is correct; MODEL_ERROR is only a reviewer hypothesis until a later,
separate unblinded comparison. AMBIGUOUS and INSUFFICIENT_CONTEXT are valid outcomes.

Decisions persist in review_decisions.csv keyed by stable sample ID. Every save is
atomic, backed up, revision-checked against competing tabs and recorded in
decision_history.jsonl. Export saved decisions for an additional backup. The
browser remembers the last item; the CSV is the authoritative saved state. Unsaved
edits are not durable, and navigation warns before discarding them.

## Blinding

The review interface and assets contain no prediction scores, issue flags, source
ranking, or group membership. The server only serves allowlisted public files and
does not serve the mapping, setup report, provenance or private sampling files.
The presentation order is independently randomised. Use reviewers who have not
seen the earlier unblinded pack; prior exposure cannot be undone technically.

The coordinator must keep review_group_mapping.csv, private_sampling_* and
VALIDATION_SETUP_REPORT.md away from reviewers until adjudication is complete.
This is application-level blinding, not filesystem encryption: someone with local
folder access can deliberately open private files. Do not share the whole folder
as a blinded review handout. Run the app locally for the reviewer instead.

## After human review only

Do not run outcome analysis while initial adjudication is in progress. The separate
analyse_validation.py refuses to unblind without --unblind-after-review and real
saved decisions; by default all 80 items must have been completed. The coordinator
may then run:

```powershell
.\\.venv\\Scripts\\python.exe -B data_quality/chimpact/cleanlab_validation_v1/analyse_validation.py --unblind-after-review
```

It writes new post-review outputs only: per-group confirmed-error rates, Wilson
95% intervals, recording-session bootstrap intervals, completion/ambiguity counts,
distinct episode-proxy and session counts. It does not change training data.
Episode IDs are deduplication proxies, not verified independent biological events.
The stratified, episode-spaced sample is not a population-prevalence survey.

One saved consensus decision is maintained per sample. For independent reviewers,
the coordinator should copy the prepared review folder before reviewing and keep
each reviewer's decisions separate; no automatic consensus is generated.
"""


def setup_report(design,source_count,size,ffmpeg_version):
    rows='\n'.join(f"| {g} | {r['samples']} | {r['sessions']} | {r['distinct_episode_proxies']} | {r['unflagged_samples']} |"
                   for g,r in design['groups'].items())
    return f"""# Blinded validation setup — coordinator only

**SETUP PASS. No human outcomes exist or have been calculated.**

## Reproducible selection

80 unique official-training instances, from existing corrected native targets and
the unchanged eligible primary ranking. Selection seed {SEED}; independent
presentation seed {PRESENTATION_SEED}. No threshold/filter changes, training,
feature extraction or relabelling.

HIGH pool: eligible ranks {design['high_rank_bounds']}; MEDIUM pool:
{design['medium_rank_bounds']}. Controls were drawn first from all 44,668 training
instances without filtering by flags/ranks. Sampling balances available sessions
and then less-represented given-behaviour anchor strata, choosing randomly within
strata. Anchor = least frequent given native label (empty=-1). Exact selection is
replayed before assets are written. This is **stratified random control sampling**,
not uniform population sampling. No known human outcomes influence selection.

| Hidden group | Samples | Sessions | Episode proxies | Unflagged |
|---|---:|---:|---:|---:|
{rows}

Every item has a distinct episode proxy across all three arms. The proxy joins
adjacent annotated observations for the same parent recording and chimp UUID when
the given action set is unchanged and absolute-frame gaps are <=20. Absolute frame
= clip-start filename offset + local frame. Additionally, any two selected items
from the same recording must be >=10 seconds apart using that recording's actual
source FPS (the dataset contains both 25 and 50 FPS videos),
even for different chimp UUIDs or different source clips. No guard is silently
relaxed. FPS counts across training videos: {design['source_video_fps_distribution']}.
The first setup attempt stopped at an explicit 25-FPS guard before any decision
rows existed. Its partial generated assets/log/hash snapshot are preserved under
setup_attempt_01_fps_guard/. No original artifact was changed; the fixed seeds
are retained and selection is rerun with correctly timed spacing.
An additional encoder guard found odd-height source frames incompatible with
H.264/yuv420p. That partial generated attempt is preserved under
setup_attempt_02_encoder_guard/. The final browser derivative uses width 720 and
an even, aspect-derived height; no source frame or annotation is changed.
80 proxy episodes do not establish 80 statistically independent biological
events; later intervals also resample parent sessions to reflect clustering.

## Blinding and assets

Presentation order is unrelated to original ranks. Opaque asset IDs depend on
stable sample ID and an independent presentation seed, not hidden group. Public
manifest keys are explicitly allowlisted. Review page/API, JPEG text and H.264
metadata do not expose groups, ranks, issue flags or OOF probabilities. The local
server returns 404 for mapping/report/provenance/private/source paths and traversal.
The mapping remains a separate coordinator-only CSV, not a server endpoint. Local
filesystem access is not encrypted; reviewers must not be handed private files.
Prior exposure to the older unblinded pack can invalidate blinding.

80 new nine-frame strips and 80 longer full-frame excerpts; asset size {size:.2f}
MiB. All exact centre labels/boxes are checked against raw JSON; context indices,
timestamps and source-video FPS are verified. Original source FMP4 is not reliably
browser-playable, so excerpts are H.264/yuv420p derivatives, up to 20 s, with audio
retained when present. They are not model inputs or predictions. Excerpt frame
counts/FPS and re-encoded centre pixels are checked (MAE<15 after size alignment).
Encoder: {ffmpeg_version}. The foreground builder waits for every encoder; no
hidden background service or cloud processing is used.

## Persistence and analysis boundary

review_decisions.csv has exactly 80 stable-ID rows with every decision/correction/
notes/reviewer/time field blank and revision 0. Saves will use atomic replacement,
prior-file backups, append-only change history and optimistic revisions. Restart
loads the persisted CSV; no decisions depend on a browser-only cache. The requested
MODEL_ERROR option is a hypothesis in a blind view; CORRECT is the appropriate
label-grounded decision when an annotation is correct and no hidden prediction is
known. No model-error truth is fabricated.

The separate outcome script requires explicit unblinding and human completion
before reading the group mapping. Default denominator is resolved decisions
(CORRECT, CONFIRMED_ERROR, MODEL_ERROR); ambiguous/insufficient cases and rates over
all completed cases are also reported. Wilson intervals are descriptive binomial
intervals; session-cluster bootstrap addresses recording dependence. Episode
counts are proxy counts and are not described as proven independence. Stratified
selection and small group sizes limit population/causal conclusions.

## Preservation

{source_count:,} protected SHA-256 checks passed before/after, covering raw videos/
JSON, old audits, original Cleanlab results, OOF artifacts, feature files and the
sensitivity diagnostic. Only this new validation directory was written, plus the
approved addition of imageio-ffmpeg 0.6.0 to the venv (no dependency upgrades).
No original annotations, probabilities, features, thresholds, heads or official
splits were changed. No reviewer decisions were invented.

Automated HTTP/persistence tests and browser verification are recorded separately
in INTERFACE_VERIFICATION.md after setup. No group-level human outcome is reported.
"""


if __name__ == '__main__':
    build()
