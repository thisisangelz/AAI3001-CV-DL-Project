"""Sampled crop-alignment review page for the chimp_merge_v3 action16 view (ChimpACT).

Why: every v3 behaviour window has training_approved = 0 until someone checks, on
decoded video, that the boxes and crops sit on the right chimp. Alignment errors are
usually systematic (a frame-rate group, interpolation at window ends, one video), so
one window per video across the risky groups is enough; checking all 47k is not needed.

Sample (defaults):
  * every ChimpACT video at 50 fps (35), plus 45 of the 128 videos at 25 fps,
    stratified by split, one window per video;
  * about a third of the windows come from fast behaviours (moving, climbing, playing),
    where interpolated boxes are most likely to drift.

Each window is shown as
  * the full anchor frame: target box (green), other annotated chimps (grey), crop (yellow);
  * its 16 crop tiles: annotated target box (solid green) or v3's linear interpolation
    between annotated frames (cyan), which is what the crop was built from.

Frames are decoded with exact presentation-time matching, the same rule as v3's
review_tools.decoded_images: a mismatch is reported on the card and counts as "bad".

Nothing in the build is modified. Approvals are still recorded by hand in
data/chimp_merge_v3/inputs/reviews.json, followed by a rebuild.

Usage, from the repo root with the project .venv (needs av and pillow):
    python tools/v3_alignment_review.py
Output: data/chimp_merge_v3/reviews/<build_id>/alignment_review_chimpact/review.html
"""
from __future__ import annotations

import argparse
import base64
import bisect
import csv
import hashlib
import html
import io
import json
import random
import sqlite3
import time
from collections import defaultdict
from datetime import date
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
FAST_BEHAVIOURS = {"moving", "climbing", "playing"}
TILE = 112          # crop tile size in the strip
FULL_WIDTH = 384    # anchor frame width on the page
COLOURS = {"target": "#22e05a", "interpolated": "#29d3ff", "other": "#b8b8b8", "crop": "#ffd400"}


class ReviewError(Exception):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--merge-dir", type=Path, default=REPO / "data" / "chimp_merge_v3")
    parser.add_argument("--data-root", type=Path, default=REPO / "data",
                        help="folder that the build's relative_path values resolve against")
    parser.add_argument("--n-25fps", type=int, default=45, help="25 fps videos to sample (all 50 fps videos are used)")
    parser.add_argument("--fast-share", type=float, default=1 / 3, help="share of windows taken from fast behaviours")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


# ---------------------------------------------------------------- data
def load_build(merge_dir):
    current = json.loads((merge_dir / "CURRENT.json").read_text(encoding="utf-8"))
    build = merge_dir / current["relative_build_path"]
    tasks = json.loads((build / "tasks.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(f"file:{(build / 'manifest.sqlite').as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return current["build_id"], build, tasks["chimpact_initial_training_labels"], db


def load_windows(build, class_names):
    by_video = defaultdict(list)
    with open(build / "views" / "behavior_action16.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["source_id"] != "chimpact":
                continue
            target = json.loads(row["native_target_json"])
            row["labels"] = [name for name, on in zip(class_names, target) if on]
            row["indices"] = json.loads(row["sample_indices_json"])
            row["crop"] = json.loads(row["crop_xyxy_json"])
            row["anchor"] = int(row["anchor_frame"])
            by_video[row["video_uid"]].append(row)
    return by_video


def load_videos(db, video_uids):
    videos = {}
    for uid in video_uids:
        v = db.execute("SELECT * FROM videos WHERE video_uid=?", (uid,)).fetchone()
        videos[uid] = {"uid": uid, "native_id": v["native_video_id"], "relative_path": v["relative_path"],
                       "split": v["split"], "width": v["width"], "height": v["height"],
                       "fps": Fraction(v["fps_num"], v["fps_den"]), "timescale": v["timescale"],
                       "pts": json.loads(v["pts_json"])}
    return videos


def track_boxes(db, video_uid):
    """Annotated boxes for every track in a video: track_uid -> sorted [(frame, box)]."""
    tracks = defaultdict(list)
    rows = db.execute("""SELECT f.frame_index, i.track_uid, i.bbox_xyxy_json FROM instances i
                         JOIN frames f USING(frame_uid) WHERE f.video_uid=? AND i.deleted=0""", (video_uid,))
    for frame_index, track, box in rows:
        box = json.loads(box) if box else None
        if box is not None and track:
            tracks[track].append((frame_index, box))
    for observations in tracks.values():
        observations.sort()
    return tracks


def box_at(observations, index):
    """The annotated box at this frame, or v3's linear interpolation between the bracketing ones."""
    frames = [f for f, _ in observations]
    pos = bisect.bisect_left(frames, index)
    if pos < len(frames) and frames[pos] == index:
        return observations[pos][1], "annotated"
    if pos == 0 or pos == len(frames):
        return None, None
    (f0, b0), (f1, b1) = observations[pos - 1], observations[pos]
    t = (index - f0) / (f1 - f0)
    return [a + (b - a) * t for a, b in zip(b0, b1)], "interpolated"


# ---------------------------------------------------------------- sampling
def largest_remainder(counts, total):
    grand = sum(counts.values())
    exact = {k: total * n / grand for k, n in counts.items()}
    quota = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), k))[: total - sum(quota.values())]:
        quota[k] += 1
    return quota


def choose_windows(by_video, videos, n_25fps, fast_share, seed):
    rng = random.Random(seed)
    at_50 = sorted(v for v in by_video if videos[v]["fps"] == 50)
    at_25 = defaultdict(list)
    for v in sorted(by_video):
        if videos[v]["fps"] != 50:
            at_25[videos[v]["split"]].append(v)
    quota = largest_remainder({s: len(vs) for s, vs in at_25.items()}, min(n_25fps, sum(map(len, at_25.values()))))
    chosen = at_50 + [v for split in sorted(at_25) for v in rng.sample(at_25[split], quota[split])]
    rng.shuffle(chosen)

    n_fast, picks = round(len(chosen) * fast_share), []
    for video_uid in chosen:
        windows = by_video[video_uid]
        fast = [w for w in windows if FAST_BEHAVIOURS & set(w["labels"])]
        if fast and sum(p["picked_for"] == "fast behaviour" for p in picks) < n_fast:
            window, reason = rng.choice(fast), "fast behaviour"
        else:
            window, reason = rng.choice(windows), "any behaviour"
        picks.append({"window": window, "video": videos[video_uid], "picked_for": reason})
    return picks


# ---------------------------------------------------------------- decoding and drawing
def decode_samples(path, video, indices):
    """Decode exactly these native frames, matching presentation times (no nearest-frame fallback)."""
    wanted = {Fraction(video["pts"][i], video["timescale"]): i for i in indices}
    images = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        first = next(container.decode(video=0))
        if first.pts is None:
            raise ReviewError("decoder gave no presentation timestamps")
        if (first.width, first.height) != (video["width"], video["height"]):
            raise ReviewError(f"decoded size {first.width}x{first.height} differs from the build's "
                              f"{video['width']}x{video['height']}")
        origin = first.pts * stream.time_base
        start, last = min(wanted), max(wanted)
        container.seek(int((origin + start) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ReviewError("decoded frame without a presentation timestamp")
            t = frame.pts * stream.time_base - origin
            if t in wanted:
                images[wanted[t]] = frame.to_image()
            if t >= last:
                break
    missing = [i for i in indices if i not in images]
    if missing:
        raise ReviewError(f"no decoded frame has the expected timestamp for native frames {missing}")
    return images


def to_jpeg_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_anchor(image, target_box, others, crop):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for box in others:
        draw.rectangle(box, outline=COLOURS["other"], width=2)
    draw.rectangle(crop, outline=COLOURS["crop"], width=2)
    if target_box is not None:
        draw.rectangle(target_box, outline=COLOURS["target"], width=4)
    scale = FULL_WIDTH / image.width
    return image.resize((FULL_WIDTH, round(image.height * scale)))


def render_strip(images, indices, anchor, crop, target_track):
    cols, label_h = 8, 16
    rows = (len(indices) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, rows * (TILE + label_h)), "#111111")
    draw = ImageDraw.Draw(sheet)
    x1, y1, x2, y2 = crop
    scale = TILE / max(x2 - x1, y2 - y1)
    tile_w, tile_h = round((x2 - x1) * scale), round((y2 - y1) * scale)
    offset_x, offset_y = (TILE - tile_w) // 2, (TILE - tile_h) // 2   # letterbox: keep the true shape
    for slot, index in enumerate(indices):
        x, y = slot % cols * TILE, slot // cols * (TILE + label_h)
        sheet.paste(images[index].crop(tuple(crop)).resize((tile_w, tile_h)), (x + offset_x, y + offset_y))
        box, kind = box_at(target_track, index)
        if box is not None:
            mapped = [x + offset_x + (box[0] - x1) * scale, y + offset_y + (box[1] - y1) * scale,
                      x + offset_x + (box[2] - x1) * scale, y + offset_y + (box[3] - y1) * scale]
            draw.rectangle(mapped, outline=COLOURS["target" if kind == "annotated" else "interpolated"],
                           width=2 if kind == "annotated" else 1)
        if index == anchor:
            draw.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=COLOURS["crop"], width=2)
        tag = "A" if kind == "annotated" else ("i" if kind else "-")
        draw.text((x + 3, y + TILE + 2), f"{slot}: f{index} {tag}" + (" *" if index == anchor else ""), fill="white")
    return sheet


# ---------------------------------------------------------------- page
PAGE_CSS = """
:root { --bg:#f6f6f4; --card:#ffffff; --ink:#1b1b1b; --muted:#5f6368; --line:#dcdcd8;
        --ok:#1e8e3e; --minor:#b06000; --bad:#c5221f; --chip:#eef1f5; }
@media (prefers-color-scheme: dark) { :root { --bg:#151515; --card:#1f1f1f; --ink:#ececec; --muted:#a0a0a0;
        --line:#333; --ok:#5bd17a; --minor:#f0a63a; --bad:#ff6b63; --chip:#2b2f36; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--card); border-bottom:1px solid var(--line);
         padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; }
header h1 { font-size:16px; margin:0; }
header .stat { font-variant-numeric:tabular-nums; color:var(--muted); }
header .stat b { color:var(--ink); }
button { font:inherit; padding:6px 12px; border-radius:6px; border:1px solid var(--line); background:var(--chip); color:var(--ink); cursor:pointer; }
input[type=text] { font:inherit; padding:5px 8px; border-radius:6px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
main { max-width:1360px; margin:0 auto; padding:16px; }
.intro { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-bottom:16px; }
.intro h2 { font-size:15px; margin:4px 0 6px; }
.intro ul { margin:4px 0 8px 18px; padding:0; }
.swatch { display:inline-block; width:12px; height:12px; border-radius:2px; vertical-align:-1px; margin-right:4px; }
.card { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:10px; padding:12px 14px; margin-bottom:14px; }
.card[data-decision=ok] { border-left-color:var(--ok); }
.card[data-decision=minor] { border-left-color:var(--minor); }
.card[data-decision=bad] { border-left-color:var(--bad); }
.meta { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:baseline; margin-bottom:8px; }
.meta .num { font-weight:700; }
.meta .muted { color:var(--muted); }
.chip { background:var(--chip); border-radius:999px; padding:1px 9px; font-size:12px; }
.chip.risk { outline:1px solid var(--minor); }
.images { display:flex; flex-wrap:wrap; gap:12px; align-items:flex-start; }
.images img { max-width:100%; height:auto; border-radius:4px; display:block; }
.error { color:var(--bad); font-weight:600; }
.decide { display:flex; flex-wrap:wrap; gap:8px 16px; align-items:center; margin-top:10px; }
.decide label { cursor:pointer; }
.decide input[type=text] { flex:1 1 260px; min-width:0; }
.uid { font-family:ui-monospace,Consolas,monospace; font-size:11px; color:var(--muted); }
"""

PAGE_JS = """
const KEY = "v3-alignment-review:" + document.body.dataset.key;
function store() { try { return JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { return {}; } }
function save(state) { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function refresh() {
  const cards = [...document.querySelectorAll(".card")];
  const counts = {ok: 0, minor: 0, bad: 0};
  cards.forEach(c => { if (counts[c.dataset.decision] !== undefined) counts[c.dataset.decision]++; });
  const done = counts.ok + counts.minor + counts.bad;
  document.getElementById("progress").innerHTML =
    `<b>${done}</b> / ${cards.length} reviewed · OK <b>${counts.ok}</b> · minor <b>${counts.minor}</b> · bad <b>${counts.bad}</b>`;
}
function restore() {
  const state = store();
  document.getElementById("reviewer").value = state.__reviewer || "";
  document.querySelectorAll(".card").forEach(card => {
    const saved = state[card.dataset.uid];
    if (!saved) return;
    card.dataset.decision = saved.decision || "";
    const radio = card.querySelector(`input[value="${saved.decision}"]`);
    if (radio) radio.checked = true;
    card.querySelector(".note").value = saved.notes || "";
  });
  refresh();
}
document.addEventListener("change", e => {
  const card = e.target.closest(".card");
  const state = store();
  if (e.target.id === "reviewer") { state.__reviewer = e.target.value; save(state); return; }
  if (!card) return;
  if (e.target.type === "radio") card.dataset.decision = e.target.value;
  state[card.dataset.uid] = {decision: card.dataset.decision || "", notes: card.querySelector(".note").value};
  save(state); refresh();
});
function csvCell(v) { v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
document.getElementById("download").addEventListener("click", () => {
  const reviewer = document.getElementById("reviewer").value;
  const fields = ["order","window_uid","video","split","fps","stratum","picked_for","labels","anchor_frame","decode_error"];
  const lines = [fields.concat(["decision","notes","reviewer","build_id"]).join(",")];
  document.querySelectorAll(".card").forEach(card => {
    const info = JSON.parse(card.dataset.info);
    lines.push(fields.map(f => csvCell(info[f])).concat(
      [card.dataset.decision || "", card.querySelector(".note").value, reviewer, document.body.dataset.build].map(csvCell)).join(","));
  });
  const blob = new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"});
  const a = Object.assign(document.createElement("a"), {href: URL.createObjectURL(blob), download: "alignment_review_decisions.csv"});
  document.body.appendChild(a); a.click(); a.remove();
});
restore();
"""


def card_html(order, pick, anchor_uri, strip_uri, error):
    w, v = pick["window"], pick["video"]
    fps = int(v["fps"]) if v["fps"].denominator == 1 else float(v["fps"])
    seconds = float(Fraction(v["pts"][w["anchor"]], v["timescale"]))
    info = {"order": order, "window_uid": w["window_uid"], "video": v["native_id"], "split": v["split"], "fps": fps,
            "stratum": f"{fps} fps", "picked_for": pick["picked_for"], "labels": "; ".join(w["labels"]),
            "anchor_frame": w["anchor"], "decode_error": error or ""}
    chips = "".join(f'<span class="chip{" risk" if label in FAST_BEHAVIOURS else ""}">{html.escape(label)}</span>'
                    for label in w["labels"])
    if error:
        images = f'<p class="error">Could not decode this window: {html.escape(error)}. Mark it bad.</p>'
    else:
        images = (f'<img src="{anchor_uri}" width="{FULL_WIDTH}" alt="Anchor frame with target box">'
                  f'<img src="{strip_uri}" width="{8 * TILE}" alt="16 crop tiles">')
    choices = "".join(f'<label><input type="radio" name="d{order}" value="{value}"> {text}</label>'
                      for value, text in (("ok", "OK"), ("minor", "Minor"), ("bad", "Bad")))
    return f"""
<section class="card" data-uid="{w['window_uid']}" data-decision="" data-info='{html.escape(json.dumps(info), quote=True)}'>
  <div class="meta"><span class="num">#{order}</span><span>{html.escape(v['native_id'])}</span>
    <span class="muted">{fps} fps · {v['split']} · frame {w['anchor']} ({seconds:.2f} s) · {w['interpolated_sample_count']}/16 interpolated · picked for {pick['picked_for']}</span>
    {chips}</div>
  <div class="images">{images}</div>
  <div class="decide">{choices}<input type="text" class="note" placeholder="Notes (what is wrong, which tiles)"></div>
  <div class="uid">{w['window_uid']}</div>
</section>"""


def page_html(build_id, cards, summary):
    legend = "".join(f'<span><span class="swatch" style="background:{COLOURS[k]}"></span>{text}</span> &nbsp; '
                     for k, text in (("target", "target chimp, annotated box"),
                                     ("interpolated", "target, v3's interpolated box"),
                                     ("other", "other annotated chimps"), ("crop", "crop / anchor tile")))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>v3 Alignment Review</title><style>{PAGE_CSS}</style></head>
<body data-key="{build_id}:{summary['sample_key']}" data-build="{build_id}">
<header><h1>v3 crop-alignment review · ChimpACT</h1><span class="stat" id="progress"></span>
  <label>Reviewer <input type="text" id="reviewer" size="12"></label><button id="download">Download decisions (CSV)</button></header>
<main>
<div class="intro">
  <h2>What to check in each window</h2>
  <ul>
    <li><b>OK</b>: the green/cyan box is on the same chimp in all 16 tiles, and that chimp stays inside the crop.</li>
    <li><b>Minor</b>: the chimp is partly cut off or the box is a little loose, but it is clearly the right chimp. Counts as OK.</li>
    <li><b>Bad</b>: the box is on background or a different chimp, the box drifts off the chimp (often at the first or last tiles), or the window did not decode.</li>
  </ul>
  <p>{legend}</p>
  <p>Tile labels: slot number, native frame, <b>A</b> = annotated box, <b>i</b> = interpolated, <b>*</b> = the labelled (anchor) frame.</p>
  <h2>Decision rule (agreed before reviewing)</h2>
  <ul>
    <li>0 bad: approve ChimpACT alignment in <code>inputs/reviews.json</code>, then rebuild.</li>
    <li>1–2 bad with no shared pattern: approve the source and mark only those videos as not approved.</li>
    <li>Bad windows share a pattern (frame rate, window ends, one video): do not approve; fix the cause, then review a fresh sample of that group.</li>
    <li>4 or more bad: stop and investigate before any training.</li>
  </ul>
  <p class="uid">Build {build_id} · {summary['n_windows']} windows from {summary['n_videos']} videos
    ({summary['n_50fps']} at 50 fps, {summary['n_25fps']} at 25 fps; {summary['n_fast']} picked from fast behaviours) · seed {summary['seed']} · generated {summary['generated']}.
    Decisions are kept in this browser only; download the CSV to keep or share them.</p>
</div>
{''.join(cards)}
</main><script>{PAGE_JS}</script></body></html>"""


def main():
    args = parse_args()
    build_id, build, class_names, db = load_build(args.merge_dir)
    by_video = load_windows(build, class_names)
    videos = load_videos(db, by_video)
    picks = choose_windows(by_video, videos, args.n_25fps, args.fast_share, args.seed)
    out = args.out or args.merge_dir / "reviews" / build_id / "alignment_review_chimpact"
    out.mkdir(parents=True, exist_ok=True)

    cards, sample_rows, errors, started = [], [], 0, time.time()
    for order, pick in enumerate(picks, 1):
        w, v = pick["window"], pick["video"]
        tracks = track_boxes(db, v["uid"])
        target = tracks.get(w["track_uid"], [])
        anchor_uri = strip_uri = error = None
        try:
            images = decode_samples(args.data_root / v["relative_path"], v, w["indices"])
            others = [box for track, obs in tracks.items() if track != w["track_uid"]
                      for frame, box in obs if frame == w["anchor"]]
            anchor_box, _ = box_at(target, w["anchor"])
            anchor_uri = to_jpeg_data_uri(render_anchor(images[w["anchor"]], anchor_box, others, w["crop"]))
            strip_uri = to_jpeg_data_uri(render_strip(images, w["indices"], w["anchor"], w["crop"], target))
        except (ReviewError, av.error.FFmpegError, OSError) as exc:
            error, errors = str(exc), errors + 1
        cards.append(card_html(order, pick, anchor_uri, strip_uri, error))
        sample_rows.append({"order": order, "window_uid": w["window_uid"], "video": v["native_id"], "split": v["split"],
                            "fps": float(v["fps"]), "picked_for": pick["picked_for"], "labels": "; ".join(w["labels"]),
                            "anchor_frame": w["anchor"], "decode_error": error or ""})
        print(f"\r{order}/{len(picks)} windows rendered ({errors} decode errors)", end="", flush=True)
    print(f" in {time.time() - started:.0f}s")

    summary = {"build_id": build_id, "seed": args.seed, "n_windows": len(picks), "n_videos": len(picks),
               "n_50fps": sum(p["video"]["fps"] == 50 for p in picks),
               "n_25fps": sum(p["video"]["fps"] != 50 for p in picks),
               "n_fast": sum(p["picked_for"] == "fast behaviour" for p in picks),
               "decode_errors": errors, "generated": date.today().isoformat(),
               "sample_key": hashlib.sha256("|".join(p["window"]["window_uid"] for p in picks).encode()).hexdigest()[:16]}
    (out / "review.html").write_text(page_html(build_id, cards, summary), encoding="utf-8")
    with open(out / "sample.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0]))
        writer.writeheader()
        writer.writerows(sample_rows)
    (out / "sample_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'review.html'}")
    print(json.dumps({k: summary[k] for k in ("n_windows", "n_50fps", "n_25fps", "n_fast", "decode_errors")}))


if __name__ == "__main__":
    main()
