"""Decode selected training frames; display native boxes/actions without predictions."""
from pathlib import Path
import hashlib
import importlib.util
import json
import csv
import sys
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'notebooks'))
from video_pipeline.chimpbehave_review import ChimpBehaveReviewCatalog, FRIEND2
QA = ROOT / "artifacts_build/dataset_review"
OUT = ROOT / "docs/readme_assets/datasets"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("_dataset_fig_core", ROOT / "data/chimp_merge_v3/merge_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
specs = {x["video_uid"]: x for x in core.discover(ROOT / "data")[0]}
candidates = json.loads((QA / "example_candidates.json").read_text())
candidates['chimpact'][0] = dict(video_uid='chimpact/Azibo_ObsNatascha_2018_06_29_a_clip_14000_15000',frame_index=870,
    relative_video='data/ChimpACT_release_v1/videos_full/Azibo_ObsNatascha_2018_06_29_a_clip_14000_15000.mp4')
candidates['panaf500_chimp'][2] = dict(video_uid='panaf500_chimp/pbMMPocj0m',frame_index=0,
    relative_video='data/PanAf500_chimp/videos/pbMMPocj0m.mp4')
candidates['chimpbehave'][1] = dict(video_uid='chimpbehave/Benga2_2275_2477',frame_index=101,
    relative_video='data/chimpbehave/original/Benga2_2275_2477.mp4')
splits={r['video_uid']:r['project_split'] for r in csv.DictReader((ROOT/'docs/dataset_review/native_video_inventory.csv').open())}
catalog=ChimpBehaveReviewCatalog(ROOT)
font_path = "C:/Windows/Fonts/arial.ttf"
def font(size):
    return ImageFont.truetype(font_path, size)

names = {"chimpact":"ChimpACT: outdoor zoo enclosure", "panaf500_chimp":"PanAf500: forest camera trap", "chimpbehave":"ChimpBehave: indoor zoo enclosure"}
colors = ["#00e5ff", "#ffe600", "#76ff03", "#ff59e4", "#ff7043", "#91a7ff", "#ffffff"]
selected = {"chimpact":0, "panaf500_chimp":2, "chimpbehave":1}
manifest = []
for src, examples in candidates.items():
    panels = []
    for idx, example in enumerate(examples):
        item = specs[example["video_uid"]]
        meta = core.video_timing(item["media"])
        _, instances, _ = core.native_records(item, meta)
        animals = [a for a in instances if a["frame_index"] == example["frame_index"]]
        review_inputs={}
        if example['video_uid']=='chimpbehave/Benga2_2275_2477':
            _,sources,_=catalog.load_video('Benga2_2275_2477')
            reviewed=sources[FRIEND2].frames['Benga2_2275_2477',example['frame_index']]
            # Reviews identify a frame with an extra chimp, but only native boxes
            # and the native segment action are rendered in this dataset example.
            assert len(animals)==1 and len(reviewed)>=2
            export=catalog.tasks['Benga2_2275_2477']['export_path']
            review_inputs={str(export.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(export.read_bytes()).hexdigest()}
        cap = cv2.VideoCapture(str(item["media"]))
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, example["frame_index"])
        ok, bgr = cap.read()
        assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == example["frame_index"] + 1
        cap.release()
        raw = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        width = 730
        scale = width/raw.width
        raw = raw.resize((width, round(raw.height*scale)), Image.Resampling.LANCZOS)
        annotated = raw.copy()
        draw = ImageDraw.Draw(annotated)
        boxes=[]
        for n,a in enumerate(animals):
            box = [max(0,min(meta["width"] if k%2==0 else meta["height"],v))*scale for k,v in enumerate(a["bbox_xyxy"])]
            boxes.append(box)
            draw.rectangle(box,outline=colors[n],width=3)
        occupied=[]
        for n,(a,b) in enumerate(zip(animals,boxes)):
            text='\n'.join(a['native_labels'])
            bounds=draw.multiline_textbbox((0,0),text,font=font(22),spacing=2)
            tw,th=bounds[2]-bounds[0]+10,bounds[3]-bounds[1]+8
            options=[]
            for x in [b[0],b[2]-tw]:
                for y in [b[1]-th,b[3],b[1],b[3]-th]:
                    for shift in [0,-th,th,-2*th]:
                        xx=max(0,min(raw.width-tw,x));yy=max(0,min(raw.height-th,y+shift))
                        rect=[xx,yy,xx+tw,yy+th]
                        overlap=sum(max(0,min(rect[2],r[2])-max(rect[0],r[0]))*max(0,min(rect[3],r[3])-max(rect[1],r[1])) for r in occupied)
                        cost=overlap*10000+abs(xx-x)+abs(yy-(b[1]-th))
                        options.append((cost,rect))
            rect=min(options,key=lambda x:x[0])[1];occupied.append(rect)
            x,y=rect[:2]
            if abs(y-(b[1]-th))>4 or abs(x-b[0])>4:
                draw.line([(max(b[0],min(b[2],x+tw/2)),b[1]),(x+tw/2,y+th)],fill=colors[n],width=2)
            draw.rectangle(rect,fill=colors[n])
            draw.multiline_text((x+5,y+4-bounds[1]),text,font=font(22),fill='black',spacing=2)
        pair = Image.new("RGB", (1500, raw.height+102), "white")
        d = ImageDraw.Draw(pair)
        d.text((20,12), names[src], font=font(28), fill="#172a3a")
        d.text((20,52), "Raw frame",font=font(23),fill="#333333")
        annotation_heading = {
            'chimpact': 'Ground truth: multi-label',
            'panaf500_chimp': 'Ground truth: single-label',
            'chimpbehave': 'Ground truth: focal chimp only, single-label',
        }[src]
        d.text((770,52), annotation_heading,font=font(23),fill="#333333")
        pair.paste(raw,(20,88));pair.paste(annotated,(770,88))
        target=QA/f"{src}_candidate_{idx}.png"
        pair.save(target)
        if selected[src] == idx:
            pair.save(OUT/f"{src}_native.png")
        panels.append(pair.resize((750,round(pair.height/2))))
        manifest.append(dict(source=src,candidate=idx,video_uid=example["video_uid"],split=splits[example['video_uid']],
            relative_video=example["relative_video"],frame_index_zero_based=example["frame_index"],
            annotation=str(item["annotation"].relative_to(ROOT)).replace("\\","/"),
            annotation_sha256=hashlib.sha256(item["annotation"].read_bytes()).hexdigest(),
            instances=[dict(bbox_xyxy=a["bbox_xyxy"],native_labels=a["native_labels"]) for a in animals],
            review_inputs=review_inputs,review_inputs_role='Frame selection only; not rendered' if review_inputs else None,
            annotation_scope='native annotations'))
    h=max(p.height for p in panels)
    sheet=Image.new("RGB",(1500,h*2),"#dddddd")
    for i,p in enumerate(panels):sheet.paste(p,((i%2)*750,(i//2)*h))
    sheet.save(QA/f"{src}_candidates.jpg",quality=92)
(QA/"candidate_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
chosen = [m for m in manifest if selected[m["source"]] == m["candidate"]]
for m in chosen:
    target = OUT/f'{m["source"]}_native.png'
    m["figure"] = str(target.relative_to(ROOT)).replace("\\","/")
    m["figure_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
(ROOT/"docs/dataset_review/example_manifest.json").write_text(json.dumps({
    "selection":"Illustrations selected to contrast outdoor zoo, forest and indoor zoo environments. ChimpACT and ChimpBehave are master-train clips; PanAf is a previously inspected validation recording. Friend 2's extra box identifies the ChimpBehave example, but only original native focal annotations are rendered. No predictions or new accuracy measurements; not population performance evidence.",
    "display":"Same decoded pixels on both sides, equally resized. Native action labels beside boxes; no confidence scores, predictions or pose overlay. Short leaders connect displaced tags to their boxes.",
    "examples":chosen},indent=2),encoding="utf-8")
print("Rendered prediction-blind training candidates for all three sources.")
