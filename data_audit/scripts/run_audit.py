"""Detect, measure and report ChimpACT data issues, without modifying inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from annotation_audit import check_mapping, distributions, load_annotations
from common import AUDIT, ROOT, file_hash, parse_actions, relative, write_csv, write_json
from discovery import discover
from duplicate_audit import find_duplicates, followup_pairs, save_duplicates
from report import write_report
from split_analysis import analyse_splits
from video_audit import inspection_grids, inventory_videos, sample_frames


def fingerprint(paths):
    result=[]
    for path in sorted(set(paths)):
        stat=path.stat()
        result.append({"path":relative(path),"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,"sha256":file_hash(path)})
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=ROOT/"data/ChimpACT_release_v1")
    parser.add_argument("--phash-threshold",type=int,default=6)
    parser.add_argument("--dense-frames-per-video",type=int,default=30)
    args=parser.parse_args(argv)
    if not 0<=args.phash_threshold<=64 or args.dense_frames_per_video<11:
        parser.error("Use a pHash threshold from 0 to 64 and at least 11 dense frames.")
    for directory in ("manifests","split_reports","label_reports","duplicate_reports","sampled_frames"):
        (AUDIT/directory).mkdir(parents=True,exist_ok=True)
    inputs=discover(args.dataset.resolve())
    print(f"Inventory verified: {len(inputs['videos'])} videos / {len(inputs['labels'])} annotations; all split candidates agree.",flush=True)
    try:
        commit=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    except (OSError,subprocess.SubprocessError):
        commit=None
    config={"run_timestamp":datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),"python":platform.python_version(),"packages":{name:importlib.metadata.version(name) for name in ("opencv-python","numpy","pandas","Pillow")},"repository_commit":commit,"input_paths":{"dataset":str(args.dataset.resolve()),"videos":str((args.dataset/'videos_full').resolve()),"labels":str((args.dataset/'labels').resolve()),"action_list":str(inputs['action_path'].resolve()),"processed_csvs":{k:str(v.resolve()) for k,v in inputs['csv_paths'].items()},"manifests":[str(p.resolve()) for p in inputs['manifest_paths']]},"split_source":inputs['inventory']['split_source'],"primary_frames_per_video":10,"sampling":"equally spaced interior frame indices, endpoints avoided","dense_frames_per_video":args.dense_frames_per_video,"phash_threshold":args.phash_threshold,"phash_algorithm":"64-bit 8x8 low-frequency DCT from 32x32 grayscale, DC ignored","exact_hash":"SHA-256 of RGB dimensions and pixel bytes","annotation_frame_multiplier":10,"ffprobe_available":bool(shutil.which('ffprobe')),"new_dependencies":[],"limitations":["Duplicate analysis is sampled, not exhaustive.","Track IDs are not verified biological identities.","Metadata scope is limited without ffprobe.","No watermarks or causal shortcut learning are automatically detected.","Filename clip ranges are interpreted as half-open source-frame intervals."]}
    write_json(AUDIT/"manifests/run_config.json",config)
    config['audit_script_sha256']={relative(path):file_hash(path) for path in sorted((AUDIT/'scripts').glob('*.py'))}
    write_json(AUDIT/"manifests/run_config.json",config)
    input_paths=list(inputs['videos'].values())+list(inputs['labels'].values())+[inputs['action_path'],inputs['fusion_path']]+list(inputs['csv_paths'].values())+inputs['manifest_paths']
    print("Fingerprinting original inputs...",flush=True)
    before=fingerprint(input_paths)
    write_csv(AUDIT/"manifests/input_fingerprints.csv",before)
    videos,video_issues=inventory_videos(inputs)
    split_stats=analyse_splits(videos)
    samples,read_issues=sample_frames(videos)
    video_issues+=read_issues
    write_csv(AUDIT/"manifests/sampled_frame_manifest.csv",samples)
    exact,near=find_duplicates(samples,threshold=args.phash_threshold)
    pairs=followup_pairs(videos,near,split_stats['range_rows'])
    selected={v for pair in pairs for v in pair}
    print(f"Primary duplicate screen: {len(exact)} exact pairs, {len(near)} near pairs; dense follow-up for {len(pairs)} video pairs / {len(selected)} videos.",flush=True)
    dense,read_issues=sample_frames(videos,count=args.dense_frames_per_video,phase="dense",selected_videos=selected,existing=samples)
    video_issues+=read_issues
    write_csv(AUDIT/"manifests/dense_sampled_frame_manifest.csv",dense)
    # Include primary frames as well, so a denser follow-up retains its triggers.
    combined={r['image_filename']:r for r in samples+dense}
    dense_exact,dense_near=find_duplicates(list(combined.values()),threshold=args.phash_threshold,phase="dense",eligible_video_pairs=pairs)
    exact,near=save_duplicates(exact+dense_exact,near+dense_near)
    write_csv(AUDIT/"manifests/video_read_anomalies.csv",video_issues,["video_id","frame","issue","details","actual_position"])
    print("Auditing all raw annotations and processed action mappings...",flush=True)
    actions=parse_actions(inputs['action_path'])
    samples_labels,issues=load_annotations(inputs,videos)
    mapping=check_mapping(inputs,samples_labels,actions)
    label_stats=distributions(samples_labels,actions,mapping)
    inspection_grids(list(combined.values()),split_stats['session_rows'],near)
    print("Verifying source input hashes after the audit...",flush=True)
    after=fingerprint(input_paths)
    previous={r['path']:r for r in before}
    integrity=[{"path":r['path'],"unchanged":r==previous.get(r['path']),"sha256_before":previous.get(r['path'],{}).get('sha256'),"sha256_after":r['sha256']} for r in after]
    preserved=all(r['unchanged'] for r in integrity)
    write_csv(AUDIT/"manifests/input_integrity_verification.csv",integrity)
    write_report(inputs,videos,split_stats,label_stats,mapping,issues,video_issues,samples,dense,exact,near,config,preserved)
    summary={"videos_found":len(videos),"annotation_files_found":len(inputs['labels']),"unmatched_videos":0,"unmatched_annotations":0,"split_counts":inputs['inventory']['split_counts'],"recording_sessions":split_stats['sessions'],"sessions_shared_across_splits":split_stats['shared_sessions'],"action_classes":len(actions),"bbox_id_ori_values":label_stats['original_ids'],"biological_identity_count":"not verified","exact_cross_split_sampled_image_pairs":sum(r['cross_split'] for r in exact),"near_duplicate_cross_split_candidates_excluding_exact":sum(r['cross_split'] and not r['exact_pixels'] for r in near),"raw_annotation_schema_flags":len(issues),"processed_annotation_flags":mapping['processed_anomalies'],"video_read_flags":len(video_issues),"source_inputs_unchanged":preserved,"report":relative(AUDIT/'REPORT.md')}
    write_json(AUDIT/"manifests/audit_summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    if not preserved:
        raise RuntimeError("Source input fingerprints changed during the audit; inspect integrity report.")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
