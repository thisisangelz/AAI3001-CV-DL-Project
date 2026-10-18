"""A deliberately small IoU tracker and simplified ChimpACT metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .detection import box_iou_matrix, greedy_iou_match


@dataclass
class _Track:
    box: np.ndarray
    missed: int = 0
    observations: int = 1


@dataclass
class _MotionTrack:
    box: np.ndarray
    velocity: np.ndarray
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


class MotionIoUTracker:
    """Track boxes using constant-velocity prediction plus spatial matching.

    IoU remains the strongest association signal. A normalized centre-distance
    fallback allows a track to survive fast motion or a short occlusion when
    the new box no longer overlaps its last observed location.
    """

    def __init__(
        self,
        *,
        min_iou: float = 0.3,
        max_missed: int = 2,
        max_center_distance: float = 0.5,
        velocity_momentum: float = 0.5,
        max_area_ratio: float = 4.0,
    ) -> None:
        if not 0.0 <= min_iou <= 1.0:
            raise ValueError("min_iou must be between zero and one.")
        if max_missed < 0:
            raise ValueError("max_missed must be non-negative.")
        if max_center_distance <= 0.0:
            raise ValueError("max_center_distance must be positive.")
        if not 0.0 <= velocity_momentum < 1.0:
            raise ValueError("velocity_momentum must be in [0, 1).")
        if max_area_ratio < 1.0:
            raise ValueError("max_area_ratio must be at least one.")
        self.min_iou = float(min_iou)
        self.max_missed = int(max_missed)
        self.max_center_distance = float(max_center_distance)
        self.velocity_momentum = float(velocity_momentum)
        self.max_area_ratio = float(max_area_ratio)
        self._next_id = 1
        self._tracks: dict[int, _MotionTrack] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    @property
    def active_tracks(self) -> dict[int, dict[str, object]]:
        return {
            track_id: {
                "box": track.box.copy(),
                "velocity": track.velocity.copy(),
                "missed": track.missed,
                "observations": track.observations,
            }
            for track_id, track in self._tracks.items()
        }

    @staticmethod
    def _centres(boxes: np.ndarray) -> np.ndarray:
        return (boxes[:, :2] + boxes[:, 2:]) / 2.0

    @staticmethod
    def _areas(boxes: np.ndarray) -> np.ndarray:
        sizes = np.clip(boxes[:, 2:] - boxes[:, :2], 1.0, None)
        return sizes[:, 0] * sizes[:, 1]

    def update(self, boxes: Sequence[Sequence[float]]) -> list[int]:
        current = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        track_ids = list(self._tracks)
        predicted = np.asarray(
            [
                self._tracks[track_id].box
                + self._tracks[track_id].velocity
                * float(self._tracks[track_id].missed + 1)
                for track_id in track_ids
            ],
            dtype=np.float32,
        ).reshape(-1, 4)

        ious = box_iou_matrix(current, predicted)
        if len(current) and len(predicted):
            current_centres = self._centres(current)
            predicted_centres = self._centres(predicted)
            predicted_sizes = np.clip(predicted[:, 2:] - predicted[:, :2], 1.0, None)
            normalisers = np.linalg.norm(predicted_sizes, axis=1).clip(min=1.0)
            distances = np.linalg.norm(
                current_centres[:, None, :] - predicted_centres[None, :, :], axis=2
            ) / normalisers[None, :]
            current_areas = self._areas(current)
            predicted_areas = self._areas(predicted)
            area_ratios = np.maximum(
                current_areas[:, None] / predicted_areas[None, :],
                predicted_areas[None, :] / current_areas[:, None],
            )
        else:
            distances = np.zeros((len(current), len(predicted)), dtype=np.float32)
            area_ratios = np.zeros_like(distances)

        candidates: list[tuple[float, int, int]] = []
        for box_index in range(len(current)):
            for track_index in range(len(predicted)):
                overlap = float(ious[box_index, track_index])
                distance = float(distances[box_index, track_index])
                if area_ratios[box_index, track_index] > self.max_area_ratio:
                    continue
                if overlap < self.min_iou and distance > self.max_center_distance:
                    continue
                # IoU dominates; centre distance resolves plausible non-overlap
                # matches and ties between spatially close tracks.
                score = overlap - 0.25 * distance
                candidates.append((score, box_index, track_index))

        assigned = [-1] * len(current)
        used_boxes: set[int] = set()
        used_tracks: set[int] = set()
        for _score, box_index, track_index in sorted(candidates, reverse=True):
            if box_index in used_boxes or track_index in used_tracks:
                continue
            used_boxes.add(box_index)
            used_tracks.add(track_index)
            track_id = track_ids[track_index]
            track = self._tracks[track_id]
            elapsed = float(track.missed + 1)
            measured_velocity = (current[box_index] - track.box) / elapsed
            track.velocity = (
                self.velocity_momentum * track.velocity
                + (1.0 - self.velocity_momentum) * measured_velocity
            )
            track.box = current[box_index].copy()
            track.missed = 0
            track.observations += 1
            assigned[box_index] = track_id

        for track_index, track_id in enumerate(track_ids):
            if track_index not in used_tracks:
                self._tracks[track_id].missed += 1
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed > self.max_missed
        ]
        for track_id in expired:
            del self._tracks[track_id]

        for box_index in range(len(current)):
            if box_index in used_boxes:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _MotionTrack(
                box=current[box_index].copy(),
                velocity=np.zeros(4, dtype=np.float32),
            )
            assigned[box_index] = track_id
        return assigned


class ConfidenceIoUTracker:
    """Two-stage IoU association inspired by ByteTrack's confidence strategy.

    High-confidence detections may start new tracks. Lower-confidence
    detections may only extend an existing unmatched track, preventing them
    from creating large numbers of short false-positive tracks.
    """

    def __init__(
        self,
        *,
        high_score_threshold: float = 0.9,
        min_iou: float = 0.3,
        low_min_iou: float = 0.1,
        max_missed: int = 2,
    ) -> None:
        for name, value in (
            ("high_score_threshold", high_score_threshold),
            ("min_iou", min_iou),
            ("low_min_iou", low_min_iou),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one.")
        if max_missed < 0:
            raise ValueError("max_missed must be non-negative.")
        self.high_score_threshold = float(high_score_threshold)
        self.min_iou = float(min_iou)
        self.low_min_iou = float(low_min_iou)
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

    def update(
        self,
        boxes: Sequence[Sequence[float]],
        scores: Sequence[float],
    ) -> list[int]:
        """Return aligned IDs; ``-1`` means an unassociated low-score box."""

        current = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        confidence = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(current) != len(confidence):
            raise ValueError("boxes and scores must have the same length.")

        high_indices = np.flatnonzero(confidence >= self.high_score_threshold).tolist()
        low_indices = np.flatnonzero(confidence < self.high_score_threshold).tolist()
        track_ids = list(self._tracks)
        previous = [self._tracks[track_id].box for track_id in track_ids]
        assigned = [-1] * len(current)
        used_track_indices: set[int] = set()

        high_boxes = current[high_indices] if high_indices else np.empty((0, 4))
        high_matches, unmatched_high_local, unmatched_track_indices = greedy_iou_match(
            high_boxes, previous, min_iou=self.min_iou
        )
        for high_local, track_index, _overlap in high_matches:
            box_index = high_indices[high_local]
            track_id = track_ids[track_index]
            track = self._tracks[track_id]
            track.box = current[box_index].copy()
            track.missed = 0
            track.observations += 1
            assigned[box_index] = track_id
            used_track_indices.add(track_index)

        remaining_track_indices = list(unmatched_track_indices)
        low_boxes = current[low_indices] if low_indices else np.empty((0, 4))
        remaining_boxes = [previous[index] for index in remaining_track_indices]
        low_matches, _unmatched_low, unmatched_remaining_local = greedy_iou_match(
            low_boxes, remaining_boxes, min_iou=self.low_min_iou
        )
        for low_local, remaining_local, _overlap in low_matches:
            box_index = low_indices[low_local]
            track_index = remaining_track_indices[remaining_local]
            track_id = track_ids[track_index]
            track = self._tracks[track_id]
            track.box = current[box_index].copy()
            track.missed = 0
            track.observations += 1
            assigned[box_index] = track_id
            used_track_indices.add(track_index)

        still_unmatched_tracks = {
            remaining_track_indices[index] for index in unmatched_remaining_local
        }
        for track_index in still_unmatched_tracks:
            self._tracks[track_ids[track_index]].missed += 1
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if track.missed > self.max_missed
        ]
        for track_id in expired:
            del self._tracks[track_id]

        for high_local in unmatched_high_local:
            box_index = high_indices[high_local]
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
    total_predicted_observations = len(predictions)
    identity_denominator = total_ground_truth_observations + total_predicted_observations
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
        "identity_f1": (
            float(2 * identity_assignment_matches / identity_denominator)
            if identity_denominator else 0.0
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
        "predicted_observations": int(total_predicted_observations),
    }
