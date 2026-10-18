"""A deliberately small IoU tracker and simplified ChimpACT metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .detection import greedy_iou_match


@dataclass
class _Track:
    box: np.ndarray
    missed: int = 0
    observations: int = 1


class IoUTracker:
    """Connect boxes across frames using only one-to-one IoU matching."""

    def __init__(self, *, min_iou: float = 0.3, max_missed: int = 2) -> None:
        if not 0.0 <= min_iou <= 1.0:
            raise ValueError("min_iou must be between zero and one.")
        if (
            isinstance(max_missed, bool)
            or not isinstance(max_missed, (int, np.integer))
            or max_missed < 0
        ):
            raise ValueError("max_missed must be a non-negative integer.")
        self.min_iou = float(min_iou)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    @property
    def active_tracks(self) -> dict[int, dict[str, object]]:
        return {
            track_id: {
                "box": track.box.copy(),
                "missed": track.missed,
                "observations": track.observations,
            }
            for track_id, track in self._tracks.items()
        }

    def update(self, boxes: Sequence[Sequence[float]]) -> list[int]:
        """Update state and return a track ID aligned with every input box."""

        current = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        track_ids = list(self._tracks)
        previous = [self._tracks[track_id].box for track_id in track_ids]
        matches, unmatched_boxes, unmatched_tracks = greedy_iou_match(
            current, previous, min_iou=self.min_iou
        )

        assigned = [-1] * len(current)
        for box_index, previous_index, _iou in matches:
            track_id = track_ids[previous_index]
            track = self._tracks[track_id]
            track.box = current[box_index].copy()
            track.missed = 0
            track.observations += 1
            assigned[box_index] = track_id

        for previous_index in unmatched_tracks:
            track_id = track_ids[previous_index]
            self._tracks[track_id].missed += 1
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed > self.max_missed
        ]
        for track_id in expired:
            del self._tracks[track_id]

        for box_index in unmatched_boxes:
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _Track(box=current[box_index].copy())
            assigned[box_index] = track_id
        return assigned


def summarize_tracking(
    ground_truth_assignments: pd.DataFrame,
    predicted_observations: pd.DataFrame,
) -> dict[str, float | int]:
    """Summarize switches, fragmentation, coverage, and predicted track use.

    ``ground_truth_assignments`` has one row per ground-truth observation with
    columns ``video_id``, ``frame``, ``gt_chimp_id``, and nullable
    ``pred_track_id``. ``predicted_observations`` contains every tracker output
    with ``video_id``, ``frame``, and ``pred_track_id``.
    """

    required_gt = {"video_id", "frame", "gt_chimp_id", "pred_track_id"}
    required_pred = {"video_id", "frame", "pred_track_id"}
    if required_gt - set(ground_truth_assignments.columns):
        raise ValueError("ground_truth_assignments is missing required columns.")
    if required_pred - set(predicted_observations.columns):
        raise ValueError("predicted_observations is missing required columns.")

    assignments = ground_truth_assignments.sort_values(["video_id", "gt_chimp_id", "frame"])
    switches = 0
    fragmentation = 0
    for _key, group in assignments.groupby(["video_id", "gt_chimp_id"], sort=False):
        observed_ids = group["pred_track_id"].dropna().astype(int).tolist()
        switches += sum(left != right for left, right in zip(observed_ids, observed_ids[1:]))
        fragmentation += max(0, len(set(observed_ids)) - 1)

    gt_track_count = assignments[["video_id", "gt_chimp_id"]].drop_duplicates().shape[0]
    matched = assignments.dropna(subset=["pred_track_id"])
    predictions = predicted_observations.dropna(subset=["pred_track_id"]).copy()
    predicted_track_count = predictions[["video_id", "pred_track_id"]].drop_duplicates().shape[0]
    matched_tracks = set(
        map(tuple, matched[["video_id", "pred_track_id"]].drop_duplicates().to_numpy())
    )
    all_tracks = set(
        map(tuple, predictions[["video_id", "pred_track_id"]].drop_duplicates().to_numpy())
    )
    lengths = predictions.groupby(["video_id", "pred_track_id"]).size()
    identity_merges = 0
    identity_consistent_matches = 0
    identity_assignment_matches = 0
    if len(matched):
        association_counts = (
            matched.groupby(["video_id", "pred_track_id", "gt_chimp_id"])
            .size()
            .rename("observations")
            .reset_index()
        )
        for _key, group in association_counts.groupby(
            ["video_id", "pred_track_id"], sort=False
        ):
            identity_merges += max(0, len(group) - 1)
            identity_consistent_matches += int(group["observations"].max())

        # A one-to-one, maximum-weight identity assignment penalises both
        # directions of failure: one predicted track absorbing several real
        # chimps and one real chimp being fragmented across predicted tracks.
        for _video_id, group in matched.groupby("video_id", sort=False):
            association = pd.crosstab(group["gt_chimp_id"], group["pred_track_id"])
            if association.size:
                rows, columns = linear_sum_assignment(-association.to_numpy())
                identity_assignment_matches += int(
                    association.to_numpy()[rows, columns].sum()
                )

    total_ground_truth_observations = len(assignments)
    matched_ground_truth_observations = len(matched)
    return {
        "ground_truth_tracks": int(gt_track_count),
        "predicted_tracks": int(predicted_track_count),
        "id_switches": int(switches),
        "fragmentation": int(fragmentation),
        "identity_merges": int(identity_merges),
        "identity_purity": (
            float(identity_consistent_matches / matched_ground_truth_observations)
            if matched_ground_truth_observations else 0.0
        ),
        "identity_consistent_coverage": (
            float(identity_consistent_matches / total_ground_truth_observations)
            if total_ground_truth_observations else 0.0
        ),
        "identity_assignment_coverage": (
            float(identity_assignment_matches / total_ground_truth_observations)
            if total_ground_truth_observations else 0.0
        ),
        "average_predicted_track_length": float(lengths.mean()) if len(lengths) else 0.0,
        "track_coverage": (
            float(matched_ground_truth_observations / total_ground_truth_observations)
            if total_ground_truth_observations else 0.0
        ),
        "missed_ground_truth_observations": int(
            total_ground_truth_observations - matched_ground_truth_observations
        ),
        "unmatched_detector_tracks": int(len(all_tracks - matched_tracks)),
    }
