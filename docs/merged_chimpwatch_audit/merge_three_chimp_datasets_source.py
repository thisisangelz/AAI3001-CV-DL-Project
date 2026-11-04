# Source snapshot for review; do not execute this file as a build script.
# Extracted from merged_chimpwatch_seed42_v1/merge_three_chimp_datasets.ipynb.
# Notebook code cells are preserved verbatim below.

# %% Notebook cell 1
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
import csv
import hashlib
import io
import json
import math
import platform
import re
import sqlite3
import zipfile
from importlib.metadata import version

import av
import numpy as np


# Find the repository from the notebook's working directory.
working_directory = Path.cwd().resolve()

REPO = next(
    (
        folder
        for folder in [working_directory, *working_directory.parents]
        if (folder / ".git").exists()
    ),
    None,
)

if REPO is None:
    REPO = Path(
        input("Full path to your local project repository: ").strip().strip('"')
    ).expanduser().resolve()


def ask_path(description, default):
    answer = input(
        f"{description}\n"
        f"Default: {default}\n"
        "Press Enter to use the default, or enter another path: "
    ).strip().strip('"')

    return Path(answer).expanduser().resolve() if answer else default.resolve()


DOWNLOADS = Path.home() / "Downloads"

CHIMPACT = ask_path(
    "ChimpACT dataset folder",
    DOWNLOADS / "ChimpACT_release_v1",
)

CHIMPBEHAVE = ask_path(
    "ChimpBehave ZIP",
    DOWNLOADS / "chimpbehave.zip",
)

PANAF = ask_path(
    "PanAf chimp-only ZIP",
    DOWNLOADS / "PanAf500_chimp-20261029T131835Z-1-001.zip",
)

NOTEBOOK = REPO / "notebooks/merge_three_chimp_datasets.ipynb"
OUTPUT = REPO / "audit_work/merged_chimpwatch_seed42_v1"

SEED = 42
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}

# These inputs are intentionally the supplied annotations.
# Cleanlab review corrections are not applied in this notebook.
APPLY_REVIEW_CORRECTIONS = False

# ChimpACT's normal multilabel convention treats unlisted actions as
# negative within its annotated 23-class vocabulary.
# Set False for a fully conservative positive-only interpretation.
CHIMPACT_UNLISTED_IS_NEGATIVE = True

EXPECTED_CHIMPBEHAVE_SHA256 = (
    "d2066ec29b4fc8598fac26242e4a507d4928242b832f1275d64eedccf04f73f6"
)

for path in (REPO, CHIMPACT, CHIMPBEHAVE, PANAF, NOTEBOOK):
    if not path.exists():
        raise FileNotFoundError(path)

assert not APPLY_REVIEW_CORRECTIONS
assert math.isclose(sum(SPLIT_RATIOS.values()), 1.0)
assert OUTPUT.resolve().is_relative_to((REPO / "audit_work").resolve())

VERSIONS = {
    "python": platform.python_version(),
    "numpy": version("numpy"),
    "av": version("av"),
    "sqlite": sqlite3.sqlite_version,
}

print("Environment:", VERSIONS)
print("Output:", OUTPUT)
print("The source datasets will be opened read-only.")

# %% Notebook cell 2
def canonical_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def sha256_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return sha256_stream(handle)


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def inspect_zip(path):
    with zipfile.ZipFile(path, "r") as archive:
        members = archive.infolist()
        names = [item.filename for item in members]

        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate ZIP member names: {path}")

        for item in members:
            name = item.filename.replace("\\", "/")
            if (
                name.startswith("/")
                or ".." in name.split("/")
                or re.match(r"^[A-Za-z]:", name)
            ):
                raise ValueError(f"Unsafe ZIP path: {item.filename}")

    return set(names)


CB_MEMBERS = inspect_zip(CHIMPBEHAVE)
PA_MEMBERS = inspect_zip(PANAF)

print("Fingerprinting the ZIP inputs. This may take a few minutes...")

INPUT_FINGERPRINTS = {
    "chimpbehave_zip": sha256_file(CHIMPBEHAVE),
    "panaf_chimp_zip": sha256_file(PANAF),
}

if INPUT_FINGERPRINTS["chimpbehave_zip"] != EXPECTED_CHIMPBEHAVE_SHA256:
    raise ValueError(
        "ChimpBehave does not match the pre-cleanup archive checked "
        "in this chat. Review the input before continuing."
    )

# Record saved notebook code, excluding outputs and execution counts.
notebook_document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
saved_code = [
    "".join(cell.get("source", []))
    for cell in notebook_document["cells"]
    if cell["cell_type"] == "code"
]
NOTEBOOK_CODE_SHA256 = sha256_text("\n\n".join(saved_code))


def read_json_member(archive, member):
    return json.loads(archive.read(member))


def read_csv_member(archive, member):
    text = archive.read(member).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text, newline=None)))


with zipfile.ZipFile(PANAF, "r") as archive:
    panaf_filter_report = read_json_member(
        archive, "PanAf500_chimp/manifests/filter_validation.json"
    )

assert panaf_filter_report["retained_videos"] == 359
assert panaf_filter_report["excluded_gorilla_only_videos"] == 141

print("Approved PanAf input: 359 retained chimp-only videos.")
print("ChimpBehave matches the pre-cleanup archive.")

# %% Notebook cell 3
action_text = (CHIMPACT / "action_list.txt").read_text(encoding="utf-8")
action_blocks = re.findall(r"item\s*\{(.*?)\}", action_text, re.S)

action_pairs = []
for block in action_blocks:
    name = re.search(r'name:\s*"([^"]+)"', block)
    action_id = re.search(r"id:\s*(\d+)", block)
    if name and action_id:
        action_pairs.append((int(action_id.group(1)), name.group(1)))

action_pairs.sort()

if [number for number, _ in action_pairs] != list(range(1, 24)):
    raise ValueError("Unexpected ChimpACT action list.")

# JSON behavior IDs are zero-based; action_list.txt is one-based.
LABEL_NAMES = [name for _, name in action_pairs]
LABEL_TO_ID = {name: index for index, name in enumerate(LABEL_NAMES)}

assert LABEL_NAMES[:4] == ["moving", "climbing", "resting", "sleeping"]

FINE_TO_SHARED = {
    "walking": "moving",
    "running": "moving",
    "climbing_up": "climbing",
    "climbing_down": "climbing",
    "sitting": "resting",
    "standing": "resting",

    # Preserve these native labels, but do not guess a shared label.
    "hanging": None,
    "sitting_on_back": None,
    "camera_interaction": None,
}

MAPPING_RECORD = {
    "version": 1,
    "target_vocabulary": "ChimpACT 23 behavior classes",
    "target_labels": LABEL_NAMES,
    "fine_to_shared": FINE_TO_SHARED,
    "source_labels_preserved": True,
    "unmapped_labels_preserved": True,
    "chimpact_json_id_offset_from_action_list": -1,
    "reference": "https://arxiv.org/html/2310.16447#A1",
    "interpretation": (
        "Mappings translate source annotation categories. "
        "They do not independently verify every clip's behavior."
    ),
}


def make_targets(dataset, native_labels):
    """
    1 = annotated positive
    0 = annotated negative under the selected annotation policy
   -1 = unknown / unannotated
    """
    targets = [-1] * len(LABEL_NAMES)

    if dataset == "chimpact":
        for name in native_labels:
            if name not in LABEL_TO_ID:
                raise ValueError(f"Unknown ChimpACT action: {name}")

        if native_labels and CHIMPACT_UNLISTED_IS_NEGATIVE:
            targets = [0] * len(LABEL_NAMES)

        positives = sorted(set(native_labels))
        status = "native" if positives else "no_behavior_annotation"

    else:
        positives = []
        unresolved = []

        for name in native_labels:
            if name not in FINE_TO_SHARED:
                raise ValueError(f"Unrecognized source behavior: {name}")

            mapped = FINE_TO_SHARED[name]
            if mapped is None:
                unresolved.append(name)
            else:
                positives.append(mapped)

        positives = sorted(set(positives))
        status = "needs_mapping_review" if unresolved else "mapped"

    for name in positives:
        targets[LABEL_TO_ID[name]] = 1

    return targets, positives, status


print("Shared prediction labels:", len(LABEL_NAMES))
for source_label, mapped_label in FINE_TO_SHARED.items():
    print(f"{source_label:20s} -> {mapped_label or 'REVIEW / UNMAPPED'}")

# %% Notebook cell 4
db = sqlite3.connect(":memory:")
db.row_factory = sqlite3.Row

db.executescript("""
CREATE TABLE videos (
    video_key TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    source_group TEXT NOT NULL,
    storage TEXT NOT NULL,
    container_path TEXT NOT NULL,
    member TEXT,
    sha256 TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps_num INTEGER NOT NULL,
    fps_den INTEGER NOT NULL,
    frame_count INTEGER NOT NULL,
    original_split TEXT,
    split TEXT,
    split_unit TEXT
);

CREATE TABLE samples (
    sample_id TEXT PRIMARY KEY,
    video_key TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    native_track_id TEXT NOT NULL,
    bbox_json TEXT NOT NULL,
    native_labels_json TEXT NOT NULL,
    shared_positive_labels_json TEXT NOT NULL,
    targets_json TEXT NOT NULL,
    mapping_status TEXT NOT NULL,
    source_annotation TEXT NOT NULL,
    source_record_key TEXT NOT NULL,
    box_outside_image INTEGER NOT NULL,
    box_usable INTEGER NOT NULL,
    duplicate_track_frame INTEGER NOT NULL DEFAULT 0,
    eligible_for_shared_training INTEGER NOT NULL,
    FOREIGN KEY(video_key) REFERENCES videos(video_key)
);
""")

INPUT_ANNOTATION_HASHES = {}
video_records = {}


def register_video(
    dataset, video_id, source_group, storage, path,
    member=None, original_split=None, archive=None
):
    key = f"{dataset}:{video_id}"

    if key in video_records:
        return key

    if storage == "file":
        with Path(path).open("rb") as handle:
            digest = sha256_stream(handle)
        handle = av.open(str(path))
    else:
        with archive.open(member, "r") as source:
            digest = sha256_stream(source)
        handle = av.open(io.BytesIO(archive.read(member)))

    with handle as video:
        if len(video.streams.video) != 1:
            raise ValueError(f"Expected one video stream: {key}")

        stream = video.streams.video[0]
        rate = stream.average_rate

        if rate is None or rate <= 0:
            raise ValueError(f"Invalid frame rate: {key}")

        count = stream.frames
        if not count:
            count = sum(1 for _ in video.decode(video=0))

        record = {
            "video_key": key,
            "dataset": dataset,
            "source_group": f"{dataset}:{source_group}",
            "storage": storage,
            "container_path": str(Path(path).resolve()),
            "member": member,
            "sha256": digest,
            "width": stream.width,
            "height": stream.height,
            "fps_num": rate.numerator,
            "fps_den": rate.denominator,
            "frame_count": count,
            "original_split": original_split,
            "split": None,
            "split_unit": None,
        }

    video_records[key] = record
    columns = list(record)
    db.execute(
        f"INSERT INTO videos ({','.join(columns)}) "
        f"VALUES ({','.join('?' for _ in columns)})",
        [record[column] for column in columns],
    )
    return key


def add_sample(
    sample_id, video_key, frame_index, native_track_id,
    bbox, native_labels, source_annotation, source_record_key
):
    video = video_records[video_key]

    if not 0 <= frame_index < video["frame_count"]:
        raise ValueError(f"Frame outside video: {sample_id}")

    box = [float(value) for value in bbox]
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError(f"Invalid bounding box: {sample_id}")

    x1, y1, x2, y2 = box
    width, height = video["width"], video["height"]

    usable = (
        x2 > x1 and y2 > y1
        and min(x2, width) > max(x1, 0)
        and min(y2, height) > max(y1, 0)
    )
    outside = x1 < 0 or y1 < 0 or x2 > width or y2 > height

    targets, positives, status = make_targets(
        video["dataset"], native_labels
    )

    record = {
        "sample_id": sample_id,
        "video_key": video_key,
        "frame_index": int(frame_index),
        "native_track_id": str(native_track_id),
        "bbox_json": canonical_json(box),
        "native_labels_json": canonical_json(native_labels),
        "shared_positive_labels_json": canonical_json(positives),
        "targets_json": canonical_json(targets),
        "mapping_status": status,
        "source_annotation": source_annotation,
        "source_record_key": str(source_record_key),
        "box_outside_image": int(outside),
        "box_usable": int(usable),
        "duplicate_track_frame": 0,
        "eligible_for_shared_training": int(
            usable and bool(positives) and status != "needs_mapping_review"
        ),
    }

    columns = list(record)
    db.execute(
        f"INSERT INTO samples ({','.join(columns)}) "
        f"VALUES ({','.join('?' for _ in columns)})",
        [record[column] for column in columns],
    )


# ---------- ChimpACT ----------
ca_annotations = sorted((CHIMPACT / "labels").glob("*.json"))
ca_videos = sorted((CHIMPACT / "videos_full").glob("*.mp4"))

assert len(ca_annotations) == len(ca_videos) == 163
assert {p.stem for p in ca_annotations} == {p.stem for p in ca_videos}

for number, annotation_path in enumerate(ca_annotations, start=1):
    raw = annotation_path.read_bytes()
    INPUT_ANNOTATION_HASHES[f"chimpact/{annotation_path.name}"] = (
        hashlib.sha256(raw).hexdigest()
    )
    document = json.loads(raw)
    video_id = annotation_path.stem
    source_group = video_id.rsplit("_clip_", 1)[0]

    video_key = register_video(
        "chimpact", video_id, source_group, "file",
        CHIMPACT / "videos_full" / f"{video_id}.mp4"
    )

    # ChimpACT labels every 10th frame. The image filename is the
    # annotation image index; the JSON image ID may be global.
    images = {image["id"]: image for image in document["images"]}

    for index, annotation in enumerate(document["annotations"]):
        image = images[annotation["image_id"]]
        frame_index = int(Path(image["file_name"]).stem) * 10

        behavior_ids = annotation["behaviors"]
        if any(not isinstance(i, int) or not 0 <= i < 23 for i in behavior_ids):
            raise ValueError("Unexpected ChimpACT JSON behavior IDs.")

        x, y, w, h = annotation["bbox"]
        add_sample(
            f"chimpact:{video_id}:annotation:{index}",
            video_key,
            frame_index,
            annotation["bbox_id"],
            [x, y, x + w, y + h],
            [LABEL_NAMES[i] for i in sorted(set(behavior_ids))],
            f"labels/{annotation_path.name}",
            annotation["id"],
        )

    if number % 40 == 0:
        print(f"ChimpACT: {number}/{len(ca_annotations)} videos")

INPUT_ANNOTATION_HASHES["chimpact/action_list.txt"] = sha256_file(
    CHIMPACT / "action_list.txt"
)


# ---------- ChimpBehave ----------
with zipfile.ZipFile(CHIMPBEHAVE, "r") as archive:
    label_rows = read_csv_member(archive, "chimpbehave/labels.csv")
    labels = {}

    for row in label_rows:
        name = row["new_filename_with_ext"]
        value = (row["class"], int(row["class_id"]))
        if name in labels and labels[name] != value:
            raise ValueError(f"Conflicting ChimpBehave labels: {name}")
        labels[name] = value

    assert len(labels) == 1021

    for number, (name, (label, label_id)) in enumerate(
        sorted(labels.items()), start=1
    ):
        stem = name.removesuffix(".mp4")
        source, first, last = stem.rsplit("_", 2)
        bbox_member = f"chimpbehave/bboxes/{stem}_bboxes.json"
        annotations = read_json_member(archive, bbox_member)

        if len(annotations) != int(last) - int(first) + 1:
            raise ValueError(f"Unexpected segment frame range: {name}")

        video_key = register_video(
            "chimpbehave", stem, source, "zip", CHIMPBEHAVE,
            member=f"chimpbehave/original/{name}",
            archive=archive,
        )

        for frame_index, annotation in enumerate(annotations):
            if annotation["frame_id"] != frame_index:
                raise ValueError(f"Unexpected bbox frame order: {name}")

            targets = [
                box for box in annotation["track_bboxes"][0]
                if box[0] == 0
            ]
            if len(targets) != 1:
                raise ValueError(f"Expected one annotated target: {name}")

            add_sample(
                f"chimpbehave:{stem}:frame:{frame_index}",
                video_key, frame_index, 0, targets[0][1:5],
                [label], bbox_member,
                f"frame={frame_index};native_class_id={label_id}",
            )

        if number % 200 == 0:
            print(f"ChimpBehave: {number}/{len(labels)} segments")


# ---------- PanAf500 chimp-only subset ----------
with zipfile.ZipFile(PANAF, "r") as archive:
    annotation_members = sorted(
        name for name in archive.namelist()
        if name.startswith("PanAf500_chimp/annotations/")
        and name.endswith(".json")
    )
    assert len(annotation_members) == 359

    for number, member in enumerate(annotation_members, start=1):
        document = read_json_member(archive, member)
        video_id = document["video"]
        original_split = member.split("/")[2]

        video_key = register_video(
            "panaf500_chimp", video_id, video_id, "zip", PANAF,
            member=f"PanAf500_chimp/videos/{video_id}.mp4",
            original_split=original_split,
            archive=archive,
        )

        for frame in document["annotations"]:
            frame_index = int(frame["frame_id"]) - 1

            for index, detection in enumerate(frame["detections"]):
                if detection["species"].lower() != "chimpanzee":
                    raise ValueError("Non-chimp detection in approved subset.")

                native_label = detection["behaviour"]
                if not isinstance(native_label, str):
                    raise ValueError("Unexpected PanAf behavior format.")

                add_sample(
                    f"panaf500_chimp:{video_id}:"
                    f"frame:{frame_index}:detection:{index}",
                    video_key,
                    frame_index,
                    detection["ape_id"],
                    detection["bbox"],  # PanAf uses x1, y1, x2, y2
                    [native_label],
                    member,
                    f"frame_id={frame['frame_id']};detection={index}",
                )

        if number % 100 == 0:
            print(f"PanAf chimp subset: {number}/{len(annotation_members)} videos")


# Preserve repeated track/frame records, but flag them rather than
# silently collapsing boxes that might refer to different individuals.
db.execute("""
UPDATE samples
SET duplicate_track_frame = 1,
    eligible_for_shared_training = 0
WHERE (video_key, frame_index, native_track_id) IN (
    SELECT video_key, frame_index, native_track_id
    FROM samples
    GROUP BY video_key, frame_index, native_track_id
    HAVING COUNT(*) > 1
)
""")

db.executescript("""
CREATE INDEX sample_video_frame ON samples(video_key, frame_index);
CREATE INDEX sample_eligible ON samples(eligible_for_shared_training);
""")
db.commit()

counts = {
    row["dataset"]: row["n"]
    for row in db.execute("""
        SELECT v.dataset, COUNT(*) AS n
        FROM samples s JOIN videos v USING(video_key)
        GROUP BY v.dataset
    """)
}

assert counts == {
    "chimpact": 56324,
    "chimpbehave": 193372,
    "panaf500_chimp": 140629,
}, counts

print("\nAnnotation records retained:", counts)
print("Total:", sum(counts.values()))

# %% Notebook cell 5
parent = {record["source_group"]: record["source_group"]
          for record in video_records.values()}


def find(group):
    while parent[group] != group:
        parent[group] = parent[parent[group]]
        group = parent[group]
    return group


def union(left, right):
    left, right = find(left), find(right)
    if left != right:
        smaller, larger = sorted((left, right))
        parent[larger] = smaller


# Join source groups containing byte-identical video files.
hash_groups = defaultdict(list)
for record in video_records.values():
    hash_groups[record["sha256"]].append(record["source_group"])

for groups in hash_groups.values():
    for group in groups[1:]:
        union(groups[0], group)

components = defaultdict(list)
for group in sorted(parent):
    components[find(group)].append(group)

group_to_unit = {}
units = {}

for members in components.values():
    members = sorted(members)
    unit_id = sha256_text(canonical_json(members))
    datasets = tuple(sorted({group.split(":", 1)[0] for group in members}))
    units[unit_id] = {"members": members, "datasets": datasets}

    for group in members:
        group_to_unit[group] = unit_id


# Split within source-dataset strata. A cross-dataset exact duplicate
# forms one shared stratum/unit and is never split apart.
strata = defaultdict(list)
for unit_id, record in units.items():
    strata[record["datasets"]].append(unit_id)

unit_splits = {}

for stratum, unit_ids in sorted(strata.items()):
    ordered = sorted(
        unit_ids,
        key=lambda unit_id: (
            sha256_text(f"{SEED}:{unit_id}"),
            unit_id,
        ),
    )
    n = len(ordered)

    if n < 3:
        # Very small cross-dataset duplicate strata stay in training.
        assignments = ["train"] * n
    else:
        n_validation = max(1, round(n * SPLIT_RATIOS["validation"]))
        n_test = max(1, round(n * SPLIT_RATIOS["test"]))
        n_train = n - n_validation - n_test

        if n_train < 1:
            raise ValueError(f"Too few groups in stratum: {stratum}")

        assignments = (
            ["train"] * n_train
            + ["validation"] * n_validation
            + ["test"] * n_test
        )

    for unit_id, split in zip(ordered, assignments):
        unit_splits[unit_id] = split

for record in video_records.values():
    unit_id = group_to_unit[record["source_group"]]
    record["split_unit"] = unit_id
    record["split"] = unit_splits[unit_id]

    db.execute(
        "UPDATE videos SET split=?, split_unit=? WHERE video_key=?",
        (record["split"], unit_id, record["video_key"]),
    )

db.commit()

checks = {
    "source_groups_crossing_splits": db.execute("""
        SELECT COUNT(*) FROM (
            SELECT source_group FROM videos
            GROUP BY source_group HAVING COUNT(DISTINCT split) > 1
        )
    """).fetchone()[0],
    "identical_video_files_crossing_splits": db.execute("""
        SELECT COUNT(*) FROM (
            SELECT sha256 FROM videos
            GROUP BY sha256 HAVING COUNT(DISTINCT split) > 1
        )
    """).fetchone()[0],
    "samples_without_video": db.execute("""
        SELECT COUNT(*) FROM samples s
        LEFT JOIN videos v USING(video_key)
        WHERE v.video_key IS NULL
    """).fetchone()[0],
}

assert all(value == 0 for value in checks.values()), checks

split_summary = [
    dict(row) for row in db.execute("""
        SELECT v.dataset, v.split,
               COUNT(DISTINCT v.source_group) AS source_groups,
               COUNT(DISTINCT v.video_key) AS videos,
               COUNT(*) AS annotation_records,
               SUM(s.eligible_for_shared_training) AS eligible_records
        FROM samples s JOIN videos v USING(video_key)
        GROUP BY v.dataset, v.split
        ORDER BY v.dataset, v.split
    """)
]

for row in split_summary:
    print(row)

# Report positive-label coverage. Missing classes are reported honestly;
# the seed is not repeatedly changed to obtain favorable evaluation data.
coverage = {
    split: Counter()
    for split in ("train", "validation", "test")
}

for row in db.execute("""
    SELECT v.split, s.shared_positive_labels_json
    FROM samples s JOIN videos v USING(video_key)
    WHERE s.eligible_for_shared_training = 1
"""):
    coverage[row["split"]].update(
        json.loads(row["shared_positive_labels_json"])
    )

missing_classes = {
    split: [name for name in LABEL_NAMES if coverage[split][name] == 0]
    for split in coverage
}

print("\nClasses without eligible positive examples:")
for split, labels in missing_classes.items():
    print(split, labels)

print("\nSplit checks:", checks)

# %% Notebook cell 6
# Cell 6 — Rebuild and save the merged dataset in the same output folder.

import os
import shutil
import tempfile
from contextlib import closing


# ----- Validate the output location -----

audit_root = (REPO / "audit_work").resolve()
output_root = OUTPUT.resolve()

if output_root == audit_root or not output_root.is_relative_to(audit_root):
    raise ValueError(
        "OUTPUT must be a dedicated folder inside the repository's audit_work."
    )

if output_root.exists() and not output_root.is_dir():
    raise ValueError("OUTPUT exists but is not a directory.")

generated_names = [
    "dataset.sqlite",
    "videos.csv",
    "train.csv",
    "validation.csv",
    "test.csv",
    "label_mapping.json",
    "mapping_review.csv",
    "build_record.json",
    "annotation_fingerprints.json",
    "output_checksums.json",
]

for name in generated_names:
    path = output_root / name
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symbolic link: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a regular output file: {path}")


# ----- Fingerprint the currently saved notebook code -----

notebook_document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
saved_code = [
    "".join(cell.get("source", []))
    for cell in notebook_document["cells"]
    if cell["cell_type"] == "code"
]
NOTEBOOK_CODE_SHA256 = sha256_text("\n\n".join(saved_code))


# ----- Summarize the current in-memory dataset -----

quality_summary = {
    "duplicate_track_frame_records": db.execute(
        "SELECT COUNT(*) FROM samples WHERE duplicate_track_frame=1"
    ).fetchone()[0],
    "out_of_bounds_box_records": db.execute(
        "SELECT COUNT(*) FROM samples WHERE box_outside_image=1"
    ).fetchone()[0],
    "unusable_box_records": db.execute(
        "SELECT COUNT(*) FROM samples WHERE box_usable=0"
    ).fetchone()[0],
    "mapping_review_records": db.execute(
        "SELECT COUNT(*) FROM samples "
        "WHERE mapping_status='needs_mapping_review'"
    ).fetchone()[0],
}

annotation_tree_hash = sha256_text(
    canonical_json(INPUT_ANNOTATION_HASHES)
)

video_tree_hash = sha256_text(canonical_json([
    (key, value["sha256"])
    for key, value in sorted(video_records.items())
]))


def table_fingerprint(table, order_column):
    """Compare logical contents independently of SQLite file layout."""
    digest = hashlib.sha256()
    cursor = db.execute(
        f"SELECT * FROM {table} ORDER BY {order_column}"
    )

    for row in cursor:
        digest.update(canonical_json(dict(row)).encode("utf-8"))
        digest.update(b"\n")

    return digest.hexdigest()


table_hashes = {
    "videos": table_fingerprint("videos", "video_key"),
    "samples": table_fingerprint("samples", "sample_id"),
}

build_record = {
    "schema_version": 1,
    "seed": SEED,
    "requested_source_group_ratios": SPLIT_RATIOS,
    "versions": VERSIONS,
    "input_paths": {
        "chimpact": str(CHIMPACT),
        "chimpbehave": str(CHIMPBEHAVE),
        "panaf500_chimp": str(PANAF),
    },
    "input_fingerprints": INPUT_FINGERPRINTS,
    "chimpact_annotation_tree_sha256": annotation_tree_hash,
    "video_content_tree_sha256": video_tree_hash,
    "notebook_code_sha256": NOTEBOOK_CODE_SHA256,
    "canonical_tables_sha256": table_hashes,
    "mapping": MAPPING_RECORD,
    "chimpact_unlisted_is_negative": CHIMPACT_UNLISTED_IS_NEGATIVE,
    "cleanlab_corrections_applied": False,
    "annotation_counts": counts,
    "split_summary": split_summary,
    "positive_class_coverage": {
        split: dict(values)
        for split, values in coverage.items()
    },
    "missing_positive_classes": missing_classes,
    "validation_checks": checks,
    "quality_summary": quality_summary,
    "limitations": [
        "Original labels are preserved, including known audit concerns.",
        "This creates a new split protocol, not official benchmark results.",
        "Near-duplicate leakage has not been ruled out.",
        "Chimp identities and locations may overlap between splits.",
        "PanAf recording relationships beyond video IDs are unavailable.",
        "ChimpBehave segment labels are inherited at frame level.",
        "Some source labels remain unmapped to the shared vocabulary.",
        "Unknown targets require a masked training loss.",
        "Out-of-bounds boxes are retained. The example reader clips "
        "coordinates only when preparing a crop.",
    ],
}

previous_record = None
previous_record_path = output_root / "build_record.json"

if previous_record_path.is_file():
    previous_record = json.loads(
        previous_record_path.read_text(encoding="utf-8")
    )

db.commit()

if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
    raise ValueError("The in-memory database failed its integrity check.")

if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
    raise ValueError("The database has an invalid video reference.")

if any(value != 0 for value in checks.values()):
    raise ValueError(f"Split validation failed: {checks}")


# ----- Prepare all replacement files before replacing anything -----

output_root.parent.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(
    prefix=".chimpwatch-build-",
    dir=output_root.parent,
) as temporary_directory:

    staging = Path(temporary_directory)
    staged_database = staging / "dataset.sqlite"

    with closing(sqlite3.connect(staged_database)) as destination:
        db.backup(destination)

        if destination.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] != "ok":
            raise ValueError("The saved database failed verification.")

        saved_count = destination.execute(
            "SELECT COUNT(*) FROM samples"
        ).fetchone()[0]

        if saved_count != sum(counts.values()):
            raise ValueError("The saved annotation count does not match.")

    def write_json(filename, contents):
        (staging / filename).write_text(
            json.dumps(contents, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def export_query(filename, query, parameters=()):
        cursor = db.execute(query, parameters)
        fields = [column[0] for column in cursor.description]

        with (staging / filename).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(cursor)

    write_json("build_record.json", build_record)
    write_json("label_mapping.json", MAPPING_RECORD)
    write_json(
        "annotation_fingerprints.json",
        INPUT_ANNOTATION_HASHES,
    )

    export_query(
        "videos.csv",
        "SELECT * FROM videos ORDER BY video_key",
    )

    export_query(
        "mapping_review.csv",
        """
        SELECT s.sample_id, v.dataset, s.native_labels_json,
               s.source_annotation, s.source_record_key
        FROM samples s JOIN videos v USING(video_key)
        WHERE s.mapping_status='needs_mapping_review'
        ORDER BY s.sample_id
        """,
    )

    for split in ("train", "validation", "test"):
        export_query(
            f"{split}.csv",
            """
            SELECT s.sample_id, s.video_key, s.frame_index,
                   s.native_track_id, s.bbox_json,
                   s.native_labels_json, s.targets_json,
                   s.mapping_status, s.eligible_for_shared_training
            FROM samples s JOIN videos v USING(video_key)
            WHERE v.split=?
            ORDER BY s.sample_id
            """,
            parameters=(split,),
        )

    output_hashes = {
        name: sha256_file(staging / name)
        for name in generated_names
        if name != "output_checksums.json"
    }
    write_json("output_checksums.json", output_hashes)

    # Back up only the generated files that are about to be replaced.
    # Other files in the output directory are left in place.
    output_root.mkdir(parents=True, exist_ok=True)
    backup = staging / "previous"
    backup.mkdir()

    for name in generated_names:
        existing = output_root / name
        if existing.exists():
            shutil.copy2(existing, backup / name)

    replaced = []

    try:
        # Publish checksums last, after the data and metadata files.
        for name in generated_names:
            os.replace(staging / name, output_root / name)
            replaced.append(name)

        # Verify the published files before discarding the backups.
        for name, expected_hash in output_hashes.items():
            if sha256_file(output_root / name) != expected_hash:
                raise ValueError(f"Published file failed verification: {name}")

    except BaseException:
        restore_errors = []

        for name in reversed(replaced):
            old_file = backup / name
            current_file = output_root / name

            try:
                if old_file.exists():
                    os.replace(old_file, current_file)
                elif current_file.exists():
                    current_file.unlink()
            except OSError as error:
                restore_errors.append(f"{name}: {error}")

        if restore_errors:
            print("Some output files could not be restored:")
            for message in restore_errors:
                print(" ", message)
            print(
                "Close open output files and rerun this cell "
                "to recreate a consistent build."
            )

        raise


# ----- Report what was saved -----

database_path = output_root / "dataset.sqlite"

if previous_record is None:
    print("Created the merged dataset index.")
else:
    previous_hashes = previous_record.get("canonical_tables_sha256")

    if previous_hashes == table_hashes:
        print("Rebuilt successfully: dataset records and splits are identical.")
    elif previous_hashes is None:
        print(
            "Rebuilt successfully. Logical-content fingerprints have "
            "been added for comparison on subsequent runs."
        )
    else:
        print(
            "Rebuilt successfully. Dataset contents differ from the "
            "previous build; review build_record.json before training."
        )

    changed_fields = sorted(
        key
        for key in set(previous_record) | set(build_record)
        if previous_record.get(key) != build_record.get(key)
    )

    print("Changed build-record fields:", changed_fields or "none")

print("\nOutput folder:", output_root)
print("Annotation records:", sum(counts.values()))
print("Quality flags:", quality_summary)
print("Generated files verified:", len(output_hashes))
print("Original videos and annotations were not modified.")

# %% Notebook cell 7
def read_merged_example(sample_id, num_frames=16):
    import torch
    import torch.nn.functional as F

    row = db.execute("""
        SELECT s.*, v.storage, v.container_path, v.member,
               v.frame_count, v.dataset, v.split
        FROM samples s JOIN videos v USING(video_key)
        WHERE s.sample_id=?
    """, (sample_id,)).fetchone()

    if row is None:
        raise KeyError(sample_id)

    if not row["eligible_for_shared_training"]:
        raise ValueError("This record requires review before shared training.")

    center = row["frame_index"]
    count = row["frame_count"]

    start = max(0, min(center - num_frames // 2, count - num_frames))
    indices = [
        min(count - 1, start + offset)
        for offset in range(num_frames)
    ]
    required = set(indices)

    if row["storage"] == "file":
        video = av.open(row["container_path"])
    else:
        with zipfile.ZipFile(row["container_path"], "r") as archive:
            contents = archive.read(row["member"])
        video = av.open(io.BytesIO(contents))

    x1, y1, x2, y2 = json.loads(row["bbox_json"])
    decoded = {}

    with video:
        for index, frame in enumerate(video.decode(video=0)):
            if index > max(required):
                break
            if index not in required:
                continue

            image = frame.to_ndarray(format="rgb24")
            height, width = image.shape[:2]

            left = max(0, math.floor(x1))
            top = max(0, math.floor(y1))
            right = min(width, math.ceil(x2))
            bottom = min(height, math.ceil(y2))

            if right <= left or bottom <= top:
                raise ValueError("Empty target crop.")

            crop = image[top:bottom, left:right].copy()
            tensor = torch.from_numpy(crop).permute(2, 0, 1).float()
            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0] / 255.0

            decoded[index] = tensor

    if not required.issubset(decoded):
        raise ValueError("Could not decode all requested frames.")

    frames = torch.stack([decoded[index] for index in indices], dim=1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
    frames = (frames - mean) / std

    encoded_targets = torch.tensor(
        json.loads(row["targets_json"]), dtype=torch.float32
    )
    known_mask = encoded_targets >= 0
    targets = encoded_targets.clamp_min(0)

    return {
        "video": frames,          # C, T, H, W
        "targets": targets,       # 23 classes
        "known_mask": known_mask, # False means unknown
        "sample_id": sample_id,
        "dataset": row["dataset"],
        "split": row["split"],
    }


def masked_behavior_loss(logits, targets, known_mask):
    import torch.nn.functional as F

    if logits.shape != targets.shape or targets.shape != known_mask.shape:
        raise ValueError("Logits, targets and mask must have matching shapes.")

    if not known_mask.any().item():
        raise ValueError("Batch has no known targets.")

    losses = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    weights = known_mask.to(losses.dtype)

    return (losses * weights).sum() / weights.sum()


for dataset in ("chimpact", "chimpbehave", "panaf500_chimp"):
    sample = db.execute("""
        SELECT s.sample_id
        FROM samples s JOIN videos v USING(video_key)
        WHERE v.dataset=? AND v.split='train'
          AND s.eligible_for_shared_training=1
        ORDER BY s.sample_id
        LIMIT 1
    """, (dataset,)).fetchone()

    example = read_merged_example(sample["sample_id"])

    print(
        dataset,
        tuple(example["video"].shape),
        "known labels:",
        int(example["known_mask"].sum()),
    )
