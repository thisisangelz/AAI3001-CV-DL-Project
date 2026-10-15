"""Reusable, CPU-only video and ChimpACT data-preparation helpers."""

from .chimpact import (
    ChimpACTAnnotationError,
    ChimpACTManifestResult,
    ManifestValidationError,
    PerChimpManifestResult,
    build_chimpact_manifest,
    build_per_chimp_manifest,
    extract_chimpact_actions,
    parse_chimpact_action_list,
    validate_video_manifest,
)
from .checkpoint import prepare_privi_checkpoint
from .video import (
    VideoDecodeError,
    VideoPreprocessingError,
    crop_rgb_frames,
    expand_and_clip_bbox_xyxy,
    prepare_video_for_privi,
    preprocess_frames_for_privi,
    read_video_centered,
    read_video_uniform,
    sample_centered_frame_indices,
    sample_frame_indices,
)

__all__ = [
    "ChimpACTManifestResult",
    "ChimpACTAnnotationError",
    "ManifestValidationError",
    "PerChimpManifestResult",
    "VideoDecodeError",
    "VideoPreprocessingError",
    "build_chimpact_manifest",
    "build_per_chimp_manifest",
    "extract_chimpact_actions",
    "crop_rgb_frames",
    "expand_and_clip_bbox_xyxy",
    "parse_chimpact_action_list",
    "prepare_privi_checkpoint",
    "prepare_video_for_privi",
    "preprocess_frames_for_privi",
    "read_video_centered",
    "read_video_uniform",
    "sample_centered_frame_indices",
    "sample_frame_indices",
    "validate_video_manifest",
]
