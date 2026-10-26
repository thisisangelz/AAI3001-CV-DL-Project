"""Write an evidence-qualified report from independently saved audit tables."""

from collections import Counter

from common import AUDIT


def table(headers, rows):
    def safe(v):
        return str(v).replace("|","/").replace("\n"," ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + ["| " + " | ".join(safe(v) for v in row) + " |" for row in rows])


def write_report(inputs, videos, split_stats, label_stats, mapping, issues, video_issues, samples, dense_samples, exact, near, config, preserved):
    counts = inputs["inventory"]["split_counts"]
    cross_exact=[r for r in exact if r["cross_split"]]
    cross_near=[r for r in near if r["cross_split"] and not r["exact_pixels"]]
    issue_counts=Counter(row["issue"] for row in issues)
    frame_count= len({r["image_filename"] for r in samples+dense_samples})
    matching_checks=[r for r in mapping["checks"] if r["check"].startswith("manifest_mapping:")]
    distribution=label_stats["distribution"]
    unsupported=[r["behaviour"] for r in distribution if r["train_count"]==0]
    rare=[r["behaviour"] for r in distribution if 0<r["train_count"]<100]
    resolution_rows=[r for r in split_stats['technical'] if r['property']=='resolution']
    fps_rows=[r for r in split_stats['technical'] if r['property']=='fps']
    metadata_uniform=[]
    for field in ('codec','container_brand','encoder','creation_time'):
        observed={str(row.get(field)) if row.get(field) not in ('', None) else 'unknown / absent' for row in videos}
        metadata_uniform.append([field,', '.join(sorted(observed))])
    top_concentration=sorted(label_stats['session_concentration'],key=lambda r:(-r['top_session_share'],-r['positive_samples']))[:10]
    confirmed=[
        f"All {len(videos)} local videos have matching JSON files; split candidates agree for every video.",
        f"Raw/processed label comparison: audit offset = {mapping['offset']}; agreement {mapping['agreement_rate']:.4%} on {mapping['matched_samples']:,} matched video/frame/local-ID sample groups. Multiple rows sharing a key are compared as label sets; schema flags record those collisions. See `label_reports/action_mapping_checks.csv` and matching exceptions ({mapping['exceptions']} unmatched or inconsistent groups).",
        f"There are {len(issues):,} raw annotation/schema flags and {mapping['processed_anomalies']:,} processed CSV flags. Flags are individual rule hits, not a count of corrupt files or verified labelling mistakes.",
    ]
    dimension_flags=[r for r in issues if r['issue']=='image_video_dimension_mismatch']
    if dimension_flags:
        confirmed.append(f"{len(dimension_flags):,} annotation image records across {len({r['video_id'] for r in dimension_flags})} videos declare dimensions differing from the decoded video dimensions. This is a measured coordinate-system mismatch; whether scaling or another source transform is appropriate requires review. The audit does not rescale annotations or images.")
    for row in matching_checks:
        confirmed.append(f"{row['check']}: {row.get('matched_samples',0):,} matching samples; {row.get('equals_unshifted_raw_nonzero',0):,} follow raw nonzero IDs unchanged; {row.get('equals_supported_processed_mapping',0):,} agree with the supported raw-to-processed interpretation. The manifest has {row.get('manifest_empty_label_samples',0):,} empty label samples versus {row.get('raw_empty_label_samples',0):,} actually empty raw samples. This audits saved manifest labels, not a correction to training outputs.")
    if mapping["offset"] == 1:
        confirmed.append("The processed CSVs support raw zero-based behaviour IDs mapped to action-list IDs by +1. Raw ID 0 therefore corresponds to action-list ID 1 under this measured mapping, rather than an automatically assumed background class. Existing parser assumptions and saved manifests require review. No labels, preprocessing code, checkpoints or predictions were changed.")
    if cross_exact:
        confirmed.append(f"{len(cross_exact)} cross-split sampled image pairs have identical dimensions and decoded pixel bytes. These are confirmed repeated sampled images, not automatically evidence that an entire clip is duplicated.")
    else:
        confirmed.append("No pixel-identical cross-split image pairs were found in the sampled comparison scope. This does not rule out unsampled repeats.")
    text = [
        "# ChimpACT data audit", "",
        f"Run: {config['run_timestamp']} (Asia/Singapore). Read-only inputs; generated outputs exclusively under `data_audit/`.",
        "", "## Scope and split provenance", "",
        f"Dataset: `{inputs['inventory']['dataset']}`. Processed labels: `{inputs['inventory']['processed_dir']}`. Downstream split assignments come from the processed CSVs **after agreement** with project split constants and every available saved classifier manifest. No split was created or changed. `split_reports/split_source_comparison.csv` records all candidate assignments.",
        "", table(["Split","Videos","Raw chimp/frame annotations"],[[s,counts[s],label_stats['samples_by_split'].get(s,0)] for s in ('train','val','test')]),
        "", "## Confirmed issues and measured facts", "",
        *[f"- {s}" for s in confirmed],
        "", "## Possible risks", "",
        f"- {split_stats['shared_sessions']} of {split_stats['sessions']} recording sessions occur across multiple splits. Similar backgrounds, cameras, individuals and adjacent time windows can make generalisation easier than on new sessions. Shared sessions alone do not prove leakage.",
        f"- Filename ranges contain {split_stats['cross_split_overlaps']} overlapping and {split_stats['cross_split_adjacent']} adjacent cross-split clip pairs. This is a filename-based screen, not verification of every source frame.",
        f"- {len(cross_near)} non-exact cross-split pHash candidate pairs were found at Hamming distance <= {config['phash_threshold']}. Static backgrounds, still chimps and low-information images can match without representing repeated footage.",
        "- The resolution distribution differs across splits (see the technical tables). This is a measured source/camera association with split, not proof that a trained classifier exploits image dimensions or source cues.",
        f"- {label_stats['identity_association_candidates']} identity/behaviour and {label_stats['session_association_candidates']} session/behaviour associations meet the audit screening rule (at least 20 positives, plus >=80% within-entity prevalence or >=50% of class positives). These measure correlations only, with temporally correlated annotation rows.",
        f"- Classes with no training positives: {', '.join(unsupported) or 'none'}. Classes with 1-99 training positives: {', '.join(rare) or 'none'}. Unseen/rare actions cannot be assumed learnable from the current training split.",
        "", "## Probably acceptable characteristics", "",
        "- Every raw video is paired with one annotation file; split sources agree. These checks address inventory and provenance only.",
        "- Multi-label behaviours and repeated nearby frames within a single split can be valid. Their prevalence should be reported rather than automatically cleaned.",
        "- Ground-truth boxes/keypoints outside the image can reflect occlusion/truncation conventions. Audit flags require context before being called errors.",
        "", "## Identity overlap and ID scope", "",
        f"There are {label_stats['original_ids']} distinct raw `bbox_id_ori` values and {label_stats['local_ids']} numeric `bbox_id` values. {label_stats['original_ids_shared']} original-ID strings span splits; {label_stats['original_ids_unique_to_split']} occur in one split only. There are {label_stats['local_mapping_conflicts']} video/local-ID mappings associated with multiple original-ID strings.",
        "These fields are treated as annotation identity/track namespaces, not verified animal names. Absence of shared UUID strings cannot establish that the same biological chimp is absent across clips. Local numeric ID reuse is reported separately in `split_reports/local_bbox_id_scope.csv`.",
        "", "## Recording sessions", "",
        table(["Split membership","Sessions"],[[key,split_stats['categories'].get(key,0)] for key in ('train','val','test','train|val','train|test','val|test','train|val|test')]),
        "", "See `recording_session_overlap.csv` and `clip_range_relationships.csv` under `split_reports/` for per-session and boundary evidence.",
        "", "## Behaviour distribution and indexing", "",
        "The raw-ID namespace is preserved in all count tables. Names below use the audit-only mapping supported by raw/processed sample matching; this does not rewrite the dataset. Percentages use chimp/frame annotation samples, not videos. Multi-label percentages may sum above 100%.",
        "", table(["Raw ID","Action-list ID","Behaviour","Train","Val","Test"],[[r['raw_behavior_id'],r['audit_action_list_id'],r['behaviour'],r['train_count'],r['val_count'],r['test_count']] for r in distribution]),
        "", "## Multi-label statistics", "",
        table(["Split","Number of labels","Samples","Percentage"],[[r['split'],r['label_count'],r['samples'],f"{r['percentage']:.2f}%"] for r in label_stats['multilabel']]),
        "", "Zero here means an actually empty raw behaviour list, not the numeric raw behaviour ID 0. Pairwise co-occurrences are in `label_reports/behaviour_cooccurrences.csv`.",
        "", "## Session and identity behaviour concentration", "",
        table(["Behaviour","Positive samples","Sessions","Top session share","Top three share"],[[r['behaviour'],r['positive_samples'],r['sessions_with_positives'],f"{r['top_session_share']:.1%}",f"{r['top_three_session_share']:.1%}"] for r in top_concentration]),
        "", "Complete raw and normalized matrices are saved separately for identities and sessions. A high within-identity proportion may reflect a real, sustained action or a very short track; sample-count thresholds reduce but do not eliminate this ambiguity. Cross-split track UUIDs are not assumed to establish biological identity separation.",
        "", "## Duplicate findings and sampling limits", "",
        f"Primary pass: {len(samples)} unchanged, original-resolution PNGs, targeting 10 evenly spaced interior frames per video. Dense follow-up: {len(dense_samples)} sample records from implicated videos only, targeting {config['dense_frames_per_video']} frames per video; previously sampled pixels may be reused. There are {frame_count} unique sampled images in total.",
        f"Exact comparisons use SHA-256 over decoded RGB pixel bytes plus dimensions. Near comparisons use a 64-bit DCT pHash at distance <= {config['phash_threshold']}, with dHash distance and low-information flags as supporting diagnostics. Hash algorithms reduce copies internally; the stored source PNGs are not resized. {len(exact)} unique exact pairs and {len(near)} unique perceptual candidate pairs were found, including within-split/same-video pairs. Dense comparisons are restricted to explicitly flagged video pairs; `dense_followup_video_pairs.csv` records why each pair was selected.",
        "This is not an all-frame or temporal-clip duplicate search. Frame similarity alone does not establish identical action windows, identity leakage or causation. Cross-split counts count image PAIRS, not unique frames or videos.",
        "", "## Technical and container metadata", "",
        f"OpenCV metadata covers all {len(videos)} files. Resolution, FPS, codec, duration and byte-size distributions are saved in `split_reports/technical_properties_by_split.csv` and `technical_numeric_summary.csv`. Numeric eta-squared values describe between-split variation and are not proof of shortcut learning.",
        "", table(["Split","Resolution","Videos","Percentage of split"],[[r['split'],r['value'],r['videos'],f"{r['percentage_of_split']:.1f}%"] for r in resolution_rows]),
        "", table(["Split","FPS","Videos","Percentage of split"],[[r['split'],r['value'],r['videos'],f"{r['percentage_of_split']:.1f}%"] for r in fps_rows]),
        "", table(["Metadata field","Observed values"],metadata_uniform),
        f"ffprobe available: {config['ffprobe_available']}. The fallback reads MP4 brand, movie-header creation/modification timestamps and selected encoder/date tags where present. Missing tags remain unknown. Container timestamps may be export times; they are not asserted to be recording dates. Metadata does not guarantee source provenance.",
        "", "## Annotation and schema flags", "",
        table(["Flag","Occurrences"],issue_counts.most_common()) if issue_counts else "No raw-schema flags were detected by the implemented rules.",
        "", f"Video/sample read flags: {len(video_issues)}. Raw flags are in `label_reports/annotation_anomalies.csv`; processed flags and raw/processed exceptions are separate reports. Successfully decoded sampled frames do not certify every frame in every file.",
        "", "## Manual-review items and visual inspection", "",
        "- Inspect split contact sheets, shared-session sheets and near-duplicate pairs in `sampled_frames/inspection_grids/`. Contact sheets contain resized thumbnails and labels for review; their source PNGs remain unchanged.",
        "- Watermarks, timestamps, logos, borders and overlays are not automatically detected or removed. Visual notes recorded after manual inspection must state which sheets were actually reviewed; no absence claim is made for unreviewed frames.",
        "- Verify action-index evidence and saved classifier manifest assumptions before interpreting named per-class metrics. No re-extraction, retraining or relabelling is performed by this audit.",
        "- Review high-concentration actions and invalid/out-of-frame coordinates in original annotation context before planning any remediation.",
        "", "## Reproducibility and input preservation", "",
        f"Source file hashes and stat fingerprints were checked before and after the run. Inputs unchanged: **{preserved}**. See `manifests/input_fingerprints.csv` and `input_integrity_verification.csv`. Run parameters, package versions, Git commit, paths and limitations are recorded in `manifests/run_config.json`.",
        "", "Rerun: `python -B data_audit/scripts/run_audit.py`. No source files, split definitions, annotations, predictions, weights or existing model-output folders are written by this pipeline.", "",
    ]
    visual_notes=AUDIT/'sampled_frames/inspection_grids/VISUAL_NOTES.md'
    if visual_notes.is_file():
        text.extend(['## Recorded visual review','',visual_notes.read_text(encoding='utf-8'),''])
    (AUDIT/"REPORT.md").write_text("\n".join(text),encoding="utf-8")
