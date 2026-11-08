"""Recording-safe 70/15/15 assignment, with frozen inputs and action16 coverage.

No model predictions or test scores enter the split search. Native partitions
are provenance only. All ordering, tie breaking and randomization are explicit.
"""
from __future__ import annotations
import collections
import csv
import json
import math
from pathlib import Path
import random

from merge_core import CA_TRAIN, SOURCE_DIRS, json_text, read_json, require, sha_file, sha_bytes

SPLITS = ("train", "validation", "test")


class Components:
    def __init__(self, names):
        self.parent = {n: n for n in sorted(names)}

    def find(self, n):
        require(n in self.parent, f"Unknown recording group: {n}")
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a


def apply_panaf_groups(specs, workspace):
    path = Path(workspace) / "inputs/panaf_recording_groups.csv"
    require(path.is_file(), "Provide the human-reviewed PanAf recording/block CSV before building v3")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    lookup = {r["video_id"]: r for r in records}
    selected = [s for s in specs if s["source"] == "panaf500_chimp"]
    require(len(lookup) == len(records) and set(lookup) == {s["video_id"] for s in selected},
            "PanAf grouping CSV must contain each native video exactly once")
    groups, blocks = collections.defaultdict(list), collections.defaultdict(list)
    for spec in specs:
        spec["split_eligible"] = True
        spec["split_block"] = spec["group"]
        spec["grouping_basis"] = "native_parent_recording"
        if spec["source"] != "panaf500_chimp":
            continue
        row = lookup[spec["video_id"]]
        eligible = row["split_eligibility"] == "ELIGIBLE"
        require(eligible or row["split_eligibility"] == "HOLDOUT", "Unknown PanAf split eligibility")
        spec["split_eligible"] = eligible
        spec["viewpoint_group_id"] = row["viewpoint_group_id"] or None
        spec["grouping_basis"] = row["assignment_status"]
        spec["group_reference_video_id"] = row["reference_video_id"] or None
        if eligible:
            require(row["viewpoint_group_id"] and row["recommended_split_block_id"], "Eligible PanAf video lacks grouping")
            spec["group"] = "panaf500_chimp/" + row["viewpoint_group_id"]
            spec["split_block"] = "panaf500_chimp/" + row["recommended_split_block_id"]
            groups[row["viewpoint_group_id"]].append(row)
            blocks[row["recommended_split_block_id"]].append(row)
        else:
            require(not row["viewpoint_group_id"] and not row["recommended_split_block_id"], "Unresolved holdout has an assigned group")
            spec["group"] = "panaf500_chimp/UNRESOLVED-" + spec["video_id"]
            spec["split_block"] = spec["group"]
            spec["split_exclusion_reason"] = row.get("review_reason", "unresolved_viewpoint")
    for gid, rs in groups.items():
        require(all(int(r["group_size"]) == len(rs) for r in rs), f"Stale PanAf group_size: {gid}")
        refs = {r["reference_video_id"] for r in rs}
        require(len(refs) == 1 and next(iter(refs)) in {r["video_id"] for r in rs}, f"Bad PanAf reference: {gid}")
        require(len({r["recommended_split_block_id"] for r in rs}) == 1, f"PanAf group crosses blocks: {gid}")
    for bid, rs in blocks.items():
        require(all(int(r["recommended_split_block_size"]) == len(rs) for r in rs), f"Stale PanAf block_size: {bid}")
    return {"csv_sha256": sha_file(path), "videos": len(records), "recording_groups": len(groups),
            "split_blocks": len(blocks), "unresolved_holdout_videos": sorted(s["video_uid"] for s in selected if not s["split_eligible"])}


def load_conditions(specs, workspace, required=True):
    path = Path(workspace) / "inputs/video_conditions.csv"
    if not path.exists():
        require(not required, "Generate inputs/video_conditions.csv with derive_conditions.py before the real build")
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    lookup = {r["video_uid"]: r for r in records}
    require(len(lookup) == len(records) and set(lookup) == {s["video_uid"] for s in specs}, "Video-condition inventory differs from native inputs")
    provenance = read_json(Path(workspace) / "inputs/video_conditions_provenance.json")
    require(provenance["csv_sha256"] == sha_file(path), "Condition CSV differs from its decoded provenance")
    for name, expected in provenance["preview_assets"].items():
        asset = Path(workspace) / "inputs/review_assets" / name
        require(Path(name).name == name and asset.is_file() and sha_file(asset) == expected,
                "Missing or changed representative preview asset")
    for spec in specs:
        row = lookup[spec["video_uid"]]
        if "video_sha256" in spec:
            require(row["video_sha256"] == spec["video_sha256"], f"Stale decoded-condition input: {spec['video_uid']}")
        require(row["appearance_proxy"] in ("color", "monochrome", "mixed"), "Invalid appearance proxy")
        require(row["brightness_proxy"] in ("dark", "mid", "bright"), "Invalid brightness proxy")
        spec["condition_proxies"] = row
    return lookup


def component_inventory(specs, related):
    groups = sorted({s["group"] for s in specs})
    components = Components(groups)
    by_video = {s["video_uid"]: s for s in specs}
    buckets = collections.defaultdict(list)
    for s in specs:
        buckets[("block", s["split_block"])].append(s["group"])
        buckets[("hash", s["video_sha256"])].append(s["group"])
    for gs in buckets.values():
        for g in gs[1:]:
            components.union(gs[0], g)
    for link in related["links"]:
        require(link.get("reason") and link.get("reviewer"), "Related links require reason and reviewer")
        videos = link["videos"]
        require(len(videos) >= 2 and all(v in by_video for v in videos), "Invalid related-video link")
        for v in videos[1:]:
            components.union(by_video[videos[0]]["group"], by_video[v]["group"])
    members = collections.defaultdict(list)
    for g in groups:
        members[components.find(g)].append(g)
    holdouts = {components.find(s["group"]) for s in specs if not s["split_eligible"]}
    return components, dict(sorted(members.items())), holdouts


def collect_metrics(db, specs, components, holdouts, required_classes):
    metrics = collections.defaultdict(collections.Counter)
    def add(group, metric, value):
        c = components.find(group)
        if c not in holdouts:
            metrics[c][metric] += value
    for row in db.execute("SELECT source_group,COUNT(*),SUM(duration_seconds),SUM(frame_count) FROM videos GROUP BY source_group ORDER BY source_group"):
        group, videos, seconds, frames = row
        add(group, "volume/videos", videos)
        add(group, "volume/duration", seconds)
        add(group, "volume/video_frames", frames)
    for group, frames, empties, crowded in db.execute("""
      SELECT source_group,COUNT(*),SUM(explicit_empty),SUM(animals>=2) FROM (
        SELECT v.source_group,f.frame_uid,f.explicit_empty,COUNT(i.instance_uid) AS animals
        FROM frames f JOIN videos v USING(video_uid)
        LEFT JOIN instances i ON i.frame_uid=f.frame_uid AND i.deleted=0 AND i.bbox_valid=1
        WHERE f.detector_eligible=1 GROUP BY f.frame_uid)
      GROUP BY source_group ORDER BY source_group"""):
        add(group, "volume/detector_frames", frames)
        add(group, "conditions/verified_empty_candidate_frames", empties)
        add(group, "conditions/multi_annotated_animal_frames", crowded)
    for group, supported, native in db.execute("""
      SELECT v.source_group,SUM(w.geometry_eligible),SUM(w.native_eligible)
      FROM windows w JOIN videos v USING(video_uid) GROUP BY v.source_group ORDER BY v.source_group"""):
        add(group, "volume/supported_windows", supported)
        add(group, "volume/native_windows", native)
    for group, width, height, boxes in db.execute("""
      SELECT v.source_group,v.width,v.height,i.bbox_xyxy_json FROM instances i
      JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
      WHERE i.deleted=0 AND i.bbox_valid=1 AND f.detector_eligible=1 ORDER BY i.instance_uid"""):
        box = json.loads(boxes)
        if (box[2]-box[0])*(box[3]-box[1])/(width*height) < .01:
            add(group, "conditions/small_annotated_animals", 1)
    positive_groups = collections.defaultdict(set)
    for group, labels in db.execute("""
      SELECT v.source_group,i.native_labels_json FROM windows w JOIN videos v USING(video_uid)
      JOIN instances i USING(instance_uid) WHERE v.source_id='chimpact' AND w.native_eligible=1
      ORDER BY w.window_uid"""):
        for label in json.loads(labels):
            if label in required_classes:
                add(group, "action/" + label, 1)
                positive_groups[label].add(group)
    for label, groups in positive_groups.items():
        for group in sorted(groups):
            add(group, "action_recordings/" + label, 1)
    for s in specs:
        add(s["group"], "conditions/resolution_" + ("high" if video_pixels(s) >= 1280*720 else "low"), 1)
        p = s.get("condition_proxies")
        if p:
            add(s["group"], "conditions/appearance_" + p["appearance_proxy"], 1)
            add(s["group"], "conditions/brightness_" + p["brightness_proxy"], 1)
    return metrics


def video_pixels(spec):
    # The native adapter's dimensions are also copied to each spec for scoring.
    return spec.get("width", 0) * spec.get("height", 0)


def target_counts(n, ratios):
    require(n >= 3, "Each included source needs at least three independent split components")
    counts = {s: math.floor(n * ratios[s]) for s in SPLITS}
    order = sorted(SPLITS, key=lambda s: (-(n * ratios[s] - counts[s]), -SPLITS.index(s)))
    for s in order[:n-sum(counts.values())]:
        counts[s] += 1
    for empty in SPLITS:
        if counts[empty] == 0:
            donor=max((s for s in SPLITS if counts[s]>1), key=lambda s:(counts[s]-n*ratios[s], counts[s], -SPLITS.index(s)))
            counts[donor]-=1;counts[empty]+=1
    return counts


def solve_source(source, names, forced, metrics, config, seed_offset=0):
    names = sorted(names)
    counts = target_counts(len(names), config["split_ratios"])
    fixed = collections.Counter(forced[c] for c in names if c in forced)
    require(all(fixed[s] <= counts[s] for s in SPLITS), f"Cross-source components exceed target group counts for {source}")
    available = [c for c in names if c not in forced]
    keys = sorted({k for c in names for k in metrics[c] if metrics[c][k] > 0})
    totals = {k: sum(metrics[c][k] for c in names) for k in keys}
    class_keys = ["action/" + label for label in config["required_action_classes"]] if source == "chimpact" else []
    for k in class_keys:
        require(sum(metrics[c][k] > 0 for c in names) >= 3,
                f"Cannot cover {k} in three recording-disjoint partitions; annotate additional independent recordings or change the declared evaluation scope")
    category_keys = collections.Counter(k.split("/", 1)[0] for k in keys)
    weights = config["split_objective_weights"]
    values = {c: [metrics[c][k] / totals[k] for k in keys] for c in names}
    kw = [weights[k.split("/",1)[0]]/category_keys[k.split("/",1)[0]] for k in keys]
    required_ix = [keys.index(k) for k in class_keys]
    rng = random.Random(config["seed"] + seed_offset + {"chimpact":0,"chimpbehave":1000,"panaf500_chimp":2000}[source])
    best = None
    for attempt in range(config["split_search_candidates"]):
        order = available.copy();rng.shuffle(order)
        assignment = {c: forced[c] for c in names if c in forced}
        offset = 0
        for split in SPLITS:
            take = counts[split] - fixed[split]
            assignment.update((c, split) for c in order[offset:offset+take]);offset += take
        sums = [[0.0]*len(keys) for _ in SPLITS]
        for c in names:
            si = SPLITS.index(assignment[c]);v=values[c]
            for j in range(len(keys)):sums[si][j] += v[j]
        if any(sums[si][j] <= 0 for si in range(3) for j in required_ix):
            continue
        score = round(sum(kw[j]*abs(sums[si][j]-config["split_ratios"][split])
                          for si,split in enumerate(SPLITS) for j in range(len(keys))),12)
        tie = tuple(assignment[c] for c in names)
        candidate = (score, tie, assignment)
        if best is None or candidate[:2] < best[:2]:best=candidate
    require(best is not None, f"No group-disjoint {source} assignment satisfies the requested action coverage; constraints were not relaxed")
    return best[2], {"score":best[0],"independent_components":len(names),"target_component_counts":counts,
                    "objective_metrics":keys,"candidate_partitions":config["split_search_candidates"]}


def freeze_splits(db, workspace, specs, related, config):
    components, members, holdouts = component_inventory(specs, related)
    by_component = collections.defaultdict(set)
    for spec in specs:
        by_component[components.find(spec["group"])].add(spec["source"])
    grouping_signature = sha_bytes(json_text({s["video_uid"]:{k:s[k] for k in ("group","split_block","split_eligible")}
                                            for s in specs}).encode())
    lock_path = Path(workspace)/"inputs/split_manifest.json"
    if lock_path.exists():
        lock=read_json(lock_path)
        require(lock["protocol_name"]==config["protocol_name"], "Frozen split protocol changed; create a new explicitly named protocol")
        require(lock["grouping_signature"]==grouping_signature, "Recording/block inventory changed relative to frozen split")
        require(lock["requested_ratios"]==config["split_ratios"], "Frozen split ratio differs from configuration")
        require(lock["seed"] == config["seed"] and lock["required_action_classes"] == config["required_action_classes"],
                "Frozen seed/action coverage configuration changed")
        assignments=lock["assignments"]
        require(set(assignments)=={s["group"] for s in specs}, "Frozen recording inventory changed")
        for c,gs in members.items():
            values={assignments[g] for g in gs}
            require(len(values)==1, f"Related component crosses frozen splits: {c}")
            require(values=={"holdout"} if c in holdouts else values<=set(SPLITS), "Holdout/partition eligibility changed")
    else:
        metrics=collect_metrics(db,specs,components,holdouts,config["required_action_classes"])
        assigned={c:"holdout" for c in holdouts};search={}
        # CA is first because it is the source with the requested action16 coverage.
        for source in ("chimpact","chimpbehave","panaf500_chimp"):
            names=[c for c in members if c not in holdouts and source in by_component[c]]
            chosen,info=solve_source(source,names,assigned,metrics,config)
            assigned.update(chosen);search[source]=info
        assignments={g:assigned[c] for c,gs in members.items() for g in gs}
        lock={"schema_version":3,"protocol_name":config["protocol_name"],"seed":config["seed"],
              "assignment_basis":"New whole-parent-recording / reviewed-PanAf-block partition; original source splits are provenance only",
              "requested_ratios":config["split_ratios"],"required_action_classes":config["required_action_classes"],
              "grouping_signature":grouping_signature,"search":search,"assignments":dict(sorted(assignments.items())),
              "component_assignments":dict(sorted(assigned.items())),
              "excluded_components":sorted(holdouts)}
        # The builder writes this only after all coverage checks pass.
    for group,split in sorted(assignments.items()):
        basis="unresolved_or_linked_holdout" if split=="holdout" else "reviewed_panaf_block" if group.startswith("panaf500_chimp/") else "parent_recording"
        db.execute("INSERT INTO split_assignments VALUES(?,?,?,?)",(group,components.find(group),split,basis))
        db.execute("UPDATE videos SET split=? WHERE source_group=?",(split,group))
    return lock


def validate_action_coverage(db, config):
    support=collections.Counter();groups=collections.defaultdict(set)
    for split,component,labels in db.execute("""
      SELECT v.split,s.component_uid,i.native_labels_json FROM windows w
      JOIN videos v USING(video_uid) JOIN instances i USING(instance_uid)
      JOIN split_assignments s ON s.source_group=v.source_group
      WHERE v.source_id='chimpact' AND w.native_eligible=1 ORDER BY w.window_uid"""):
        for label in json.loads(labels):
            if label in config["required_action_classes"]:
                support[split,label]+=1;groups[split,label].add(component)
    rows=[]
    for label in config["required_action_classes"]:
        for split in SPLITS:
            require(support[split,label]>0, f"Frozen split has no supported action16 windows: {split}/{label}; never silently reshuffle")
            rows.append({"class":label,"split":split,"positive_windows":support[split,label],
                         "independent_positive_components":len(groups[split,label])})
    return rows


LOADED_CODE_SHA256 = sha_file(Path(__file__))
