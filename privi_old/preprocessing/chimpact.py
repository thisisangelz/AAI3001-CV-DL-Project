"""Convert the raw ChimpACT release into the AVA-style CSVs used by privi.

Replaces ChimpACT's tools/create_coco_format.py + tools/create_ava_dataset.py
without needing mmtrack or extracting frames to JPEG.

Only annotated keyframes (every 10th video frame) are written. ChimpACT's own
scripts additionally copy keyframe labels onto the 9 frames in between; those
rows are near-duplicates, and docs/EVAL_DATASETS.md recommends evaluating on
every 10th frame anyway.

Usage:
    python privi/preprocessing/chimpact.py --release_dir ../ChimpACT --output_dir data/ChimpACT_processed

Output (in <output_dir>/annotations/action/):
    {train,val,test}_action.ava.csv                     filename.mp4,frame,x1,y1,x2,y2,label,entity_id
    {train,val,test}_action.ava_excluded_timestamps.csv keyframes without any chimp
    action_list.json
"""
import argparse
import json
import re
from pathlib import Path

import decord

KEYFRAME_STRIDE = 10  # ChimpACT annotates every 10th frame

# Official splits, copied from ChimpACT tools/create_coco_format.py. All other videos are train.
VAL_VIDEOS = {
    "Azibo_ObsChimp_2015_11_25_d_clip_23000_24000",
    "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000",
    "Azibo_ObsChimp_2016_08_02_c_clip_32000_33000",
    "Azibo_ObsChimp_2017_02_27_a_clip_13000_14000",
    "Azibo_ObsChimp_2017_11_10_clip_7000_8000",
    "Azibo_ObsChimp_2017_11_10_clip_8000_9000",
    "Azibo_ObsChimp_2017_06_22_c_clip_46000_47000",
    "Azibo_ObsChimp_2017_06_22_c_clip_67000_68000",
    "Azibo_ObsChimp_2018_07_11_c_clip_0_1000",
    "Azibo_ObsChimp_2018_07_11_c_clip_1000_2000",
    "Azibo_ObsChimp_2018_07_11_c_clip_3000_4000",
    "Azibo_ObsChimp_2018_07_11_c_clip_6000_7000",
    "Azibo_ObsChimp_2018_07_11_c_clip_17000_18000",
    "Azibo_ObsChimp_2018_07_11_c_clip_18000_19000",
    "Azibo_ObsChimp_2018_08_06_a_clip_7000_8000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_15000_16000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_16000_17000",
}
TEST_VIDEOS = {
    "Azibo_ObsChimp_2015_11_25_d_clip_1000_2000",
    "Azibo_ObsChimp_2015_11_26_a_clip_0_1000",
    "Azibo_ObsChimp_2015_11_26_a_clip_2000_3000",
    "Azibo_ObsChimp_2016_08_02_c_clip_33000_34000",
    "Azibo_ObsChimp_2016_08_15_b_clip_2000_3000",
    "Azibo_ObsChimp_2016_10_27_c_clip_0_1000",
    "Azibo_ObsChimp_2017_02_27_a_clip_14000_15000",
    "Azibo_ObsChimp_2017_11_10_clip_6000_7000",
    "Azibo_ObsChimp_2017_06_22_c_clip_44000_45000",
    "Azibo_ObsChimp_2017_06_22_c_clip_68000_69000",
    "Azibo_ObsChimp_2018_07_06_d_clip_0_696",
    "Azibo_ObsChimp_2018_07_11_c_clip_2000_3000",
    "Azibo_ObsChimp_2018_07_11_c_clip_8000_9000",
    "Azibo_ObsChimp_2018_07_11_c_clip_16000_17000",
    "Azibo_ObsChimp_2018_07_11_c_clip_19000_20000",
    "Azibo_ObsChimp_2018_08_06_a_clip_6000_7000",
    "Azibo_ObsChimp_2018_08_06_a_clip_8000_9000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_14000_15000",
    "Azibo_ObsNatascha_2018_06_29_a_clip_17000_17712",
}


def split_of(video_name):
    if video_name in VAL_VIDEOS:
        return "val"
    if video_name in TEST_VIDEOS:
        return "test"
    return "train"


def parse_action_list(path):
    """Parse ChimpACT's protobuf-text action_list.txt into [{"name", "id", "label_type"}]."""
    text = Path(path).read_text()
    items = re.findall(r'name:\s*"([^"]+)"\s*id:\s*(\d+)\s*label_type:\s*([^\n}]+)', text)
    return [{"name": n, "id": int(i), "label_type": t.strip()} for n, i, t in items]


def convert_video(label_path, video_path):
    """Return (rows, excluded) for one video's keyframes."""
    labels = json.loads(label_path.read_text())
    n_frames = len(decord.VideoReader(str(video_path)))
    fname = video_path.name

    anns_by_image = {}
    for ann in labels["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    rows, excluded = [], []
    for img in labels["images"]:
        keyframe_idx = int(Path(img["file_name"]).stem)
        frame = keyframe_idx * KEYFRAME_STRIDE
        assert frame < n_frames, f"{fname}: keyframe {keyframe_idx} -> frame {frame} >= {n_frames} frames"
        w, h = img["width"], img["height"]

        anns = anns_by_image.get(img["id"], [])
        if not anns:
            excluded.append(f"{fname},{frame}\n")
            continue
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            box = f"{x / w:.3f},{y / h:.3f},{(x + bw) / w:.3f},{(y + bh) / h:.3f}"
            for behavior in ann["behaviors"]:  # 0-based in JSON, 1-based in AVA files
                rows.append(f"{fname},{frame},{box},{behavior + 1},{ann['bbox_id']}\n")
    return rows, excluded


def main(release_dir, output_dir):
    release_dir, output_dir = Path(release_dir), Path(output_dir)
    out = output_dir / "annotations" / "action"
    out.mkdir(parents=True, exist_ok=True)

    action_list = parse_action_list(release_dir / "action_list.txt")
    assert [a["id"] for a in action_list] == list(range(1, 24)), "expected 23 actions with ids 1..23"
    (out / "action_list.json").write_text(json.dumps(action_list, indent=2))

    splits = {s: {"rows": [], "excluded": [], "videos": 0} for s in ("train", "val", "test")}
    label_paths = sorted((release_dir / "labels").glob("*.json"))
    for label_path in label_paths:
        video_path = release_dir / "videos_full" / f"{label_path.stem}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        rows, excluded = convert_video(label_path, video_path)
        s = splits[split_of(label_path.stem)]
        s["rows"] += rows
        s["excluded"] += excluded
        s["videos"] += 1

    for split, s in splits.items():
        (out / f"{split}_action.ava.csv").write_text("".join(s["rows"]))
        (out / f"{split}_action.ava_excluded_timestamps.csv").write_text("".join(s["excluded"]))
        print(f"{split:5}: {s['videos']:3} videos, {len(s['rows']):6} label rows, "
              f"{len(s['excluded']):4} empty keyframes")
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release_dir", required=True, help="folder with videos_full/, labels/, action_list.txt")
    parser.add_argument("--output_dir", default="data/ChimpACT_processed")
    args = parser.parse_args()
    main(args.release_dir, args.output_dir)
