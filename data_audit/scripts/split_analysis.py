"""Report session overlap, clip boundaries and split-related technical cues."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from common import AUDIT, SPLITS, write_csv


def analyse_splits(videos):
    sessions = defaultdict(list)
    for row in videos:
        sessions[row["recording_session"]].append(row)
    session_rows, range_rows = [], []
    for session, group in sorted(sessions.items()):
        counts = Counter(r["split"] for r in group)
        splits = [split for split in SPLITS if counts[split]]
        session_rows.append({"recording_session":session,"splits":"|".join(splits),"split_count":len(splits),"videos":len(group),**{f"{split}_videos":counts[split] for split in SPLITS},"video_ids":[r["video_id"] for r in group]})
        for a,b in combinations(group,2):
            if any(r["clip_start"] is None or r["clip_end"] is None for r in (a,b)):
                continue
            overlap = min(a["clip_end"],b["clip_end"])-max(a["clip_start"],b["clip_start"])
            relation = "overlap" if overlap>0 else "adjacent" if overlap==0 else "separated"
            if relation == "separated":
                continue
            range_rows.append({"recording_session":session,"video_a":a["video_id"],"video_b":b["video_id"],"split_a":a["split"],"split_b":b["split"],"cross_split":a["split"]!=b["split"],"start_a":a["clip_start"],"end_a":a["clip_end"],"start_b":b["clip_start"],"end_b":b["clip_end"],"relation":relation,"overlapping_source_frame_units":max(0,overlap),"assumption":"Ranges interpreted as half-open source-frame intervals from filenames; visual evidence needed"})
    write_csv(AUDIT/"split_reports/recording_session_overlap.csv",session_rows)
    write_csv(AUDIT/"split_reports/clip_range_relationships.csv",range_rows,["recording_session","video_a","video_b","split_a","split_b","cross_split","start_a","end_a","start_b","end_b","relation","overlapping_source_frame_units","assumption"])
    combinations_count=Counter(row["splits"] for row in session_rows)
    write_csv(AUDIT/"split_reports/session_split_categories.csv",[{"splits":key,"sessions":combinations_count[key]} for key in ("train","val","test","train|val","train|test","val|test","train|val|test")])
    technical=[]
    for field in ("resolution","fps","codec","container_brand","creation_time","encoder"):
        for split in SPLITS:
            counts=Counter(str(r[field]) if r.get(field) is not None else "unknown" for r in videos if r["split"]==split)
            for value,n in sorted(counts.items()):
                technical.append({"property":field,"value":value,"split":split,"videos":n,"percentage_of_split":100*n/sum(counts.values())})
    write_csv(AUDIT/"split_reports/technical_properties_by_split.csv",technical)
    numeric=[]
    for field in ("duration","fps","frame_count","file_size","width","height"):
        values_all=np.array([r[field] for r in videos if r.get(field) is not None],dtype=float)
        grand_mean=float(values_all.mean()) if len(values_all) else 0
        total_ss=float(((values_all-grand_mean)**2).sum())
        between=0
        for split in SPLITS:
            values=np.array([r[field] for r in videos if r["split"]==split and r.get(field) is not None],dtype=float)
            if not len(values):
                continue
            between+=len(values)*(float(values.mean())-grand_mean)**2
            numeric.append({"property":field,"split":split,"n":len(values),"mean":float(values.mean()),"median":float(np.median(values)),"min":float(values.min()),"max":float(values.max()),"std":float(values.std())})
        numeric.append({"property":field,"split":"all_split_association","eta_squared":between/total_ss if total_ss else 0,"interpretation":"Descriptive proportion of between-split variance; no inference of causal shortcut"})
    write_csv(AUDIT/"split_reports/technical_numeric_summary.csv",numeric)
    return {"sessions":len(sessions),"shared_sessions":sum(row["split_count"]>1 for row in session_rows),"session_rows":session_rows,"categories":dict(combinations_count),"range_rows":range_rows,"cross_split_overlaps":sum(row["cross_split"] and row["relation"]=="overlap" for row in range_rows),"cross_split_adjacent":sum(row["cross_split"] and row["relation"]=="adjacent" for row in range_rows),"technical":technical,"technical_numeric":numeric}
