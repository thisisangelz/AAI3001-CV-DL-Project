"""Pairwise first-pass perceptual hashing and targeted, denser follow-up."""

from collections import defaultdict
from itertools import combinations

from common import AUDIT, write_csv

PAIR_COLUMNS = ["frame_a", "frame_b", "split_a", "split_b", "video_a", "video_b", "session_a", "session_b", "frame_index_a", "frame_index_b", "cross_split", "phash_distance", "dhash_distance", "similarity", "threshold", "exact_pixels", "low_information", "phase"]


def pair_record(a, b, distance, threshold, phase):
    return {"frame_a": a["image_filename"], "frame_b": b["image_filename"], "split_a": a["split"], "split_b": b["split"], "video_a": a["video_id"], "video_b": b["video_id"], "session_a": a["recording_session"], "session_b": b["recording_session"], "frame_index_a": a["frame_index"], "frame_index_b": b["frame_index"], "cross_split": a["split"] != b["split"], "phash_distance": distance, "dhash_distance": (int(a["dhash64"], 16) ^ int(b["dhash64"], 16)).bit_count(), "similarity": 1 - distance / 64, "threshold": threshold, "exact_pixels": a["pixel_sha256"] == b["pixel_sha256"], "low_information": min(a["pixel_standard_deviation"], b["pixel_standard_deviation"]) < 5, "phase": phase}


def find_duplicates(samples, *, threshold=6, phase="primary", eligible_video_pairs=None):
    """All sampled pairs in phase 1; only suspicious cross-video pairs in phase 2."""
    hashes = [int(r["phash64"], 16) for r in samples]
    near, exact = [], []
    for i, a in enumerate(samples):
        for j in range(i + 1, len(samples)):
            b = samples[j]
            if eligible_video_pairs is not None and tuple(sorted((a["video_id"], b["video_id"]))) not in eligible_video_pairs:
                continue
            distance = (hashes[i] ^ hashes[j]).bit_count()
            identical = a["pixel_sha256"] == b["pixel_sha256"]
            if distance <= threshold or identical:
                row = pair_record(a, b, distance, threshold, phase)
                if identical:
                    exact.append(row)
                if distance <= threshold:
                    near.append(row)
    return exact, near


def followup_pairs(videos, near_pairs, clip_range_pairs):
    """Select video pairs from cross-split sessions, boundaries or initial hits."""
    pairs = defaultdict(set)
    for a, b in combinations(videos, 2):
        if a["split"] != b["split"] and a["recording_session"] == b["recording_session"]:
            pairs[tuple(sorted((a["video_id"], b["video_id"])))].add("shared_recording_session_cross_split")
    for row in clip_range_pairs:
        if row["cross_split"] and row["relation"] in {"overlap", "adjacent"}:
            pairs[tuple(sorted((row["video_a"], row["video_b"])))].add(row["relation"])
    for row in near_pairs:
        if row["video_a"] != row["video_b"]:
            pairs[tuple(sorted((row["video_a"], row["video_b"])))].add("primary_near_duplicate")
    write_csv(AUDIT / "duplicate_reports/dense_followup_video_pairs.csv", [{"video_a": a, "video_b": b, "reasons": sorted(reasons)} for (a, b), reasons in sorted(pairs.items())], ["video_a", "video_b", "reasons"])
    return set(pairs)


def save_duplicates(exact, near):
    def unique(rows):
        seen, result = set(), []
        for row in rows:
            key = tuple(sorted((row["frame_a"], row["frame_b"])))
            if key not in seen:
                seen.add(key)
                result.append(row)
        return result
    exact, near = unique(exact), unique(near)
    write_csv(AUDIT / "duplicate_reports/exact_duplicates.csv", exact, PAIR_COLUMNS)
    write_csv(AUDIT / "duplicate_reports/near_duplicates.csv", near, PAIR_COLUMNS)
    return exact, near
