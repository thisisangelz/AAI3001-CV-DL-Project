"""Copy the small classifier v3 result tables from the team Drive into docs/classifier_review/evidence/.

    python tools/collect_classifier_evidence.py [--drive PATH]

``--drive`` is the ``ChimpACT_release_v1/classifier_v3_phase_a/full`` folder (or set CLASSIFIER_V3_DRIVE).
Each file is copied unchanged under a section-prefixed name (c02 = validation split, c03 = cross-validation,
c04 = heads and frame order, c05 = fine-tuning and combination, c06 = final models, c07 = final test), and
``source_manifest.json`` records where every file came from and its SHA-256. The README quotes these tables.
Smoothing results are already in the repository (notebooks/work/v3_temporal_smoothing, v3_final_test_smoothed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "classifier_review" / "evidence"
DEFAULT_DRIVE = "G:/.shortcut-targets-by-id/1Qm9dJOVccftFInVpIylO_t8O-o1ab7z_/ChimpACT_release_v1/classifier_v3_phase_a/full"

FILES = {
    # validation split (3 recordings), heads notebooks set 1 + 2; set 2's tables include set 1's backbones
    "c02_validation_backbones.csv": "heads_set2/backbone_comparison.csv",
    "c02_validation_results.csv": "heads_set2/validation_results.csv",
    "c02_validation_chosen_on_test.csv": "heads_set2/test_results.csv",
    "c02_head_comparison.csv": "heads_set2/head_comparison.csv",
    "c02_pooling_comparison.csv": "heads_set2/pooling_comparison.csv",
    "c02_mutual_grooming_comparison.csv": "heads_set2/mutual_grooming_comparison.csv",
    "c02_class_support.csv": "heads_set2/class_support.csv",
    "c02_timing_set1.json": "timing.json",
    "c02_timing_set2.json": "timing_set2.json",
    # cross-validation over recordings
    "c03_cv_config.json": "cv_recordings/cv_config.json",
    "c03_cv_partitions.csv": "cv_recordings/cv_partitions.csv",
    "c03_cv_results.csv": "cv_recordings/cv_results.csv",
    "c03_cv_fold_scores.csv": "cv_recordings/cv_fold_scores.csv",
    "c03_cv_pairs.csv": "cv_recordings/cv_pairs.csv",
    "c03_cv_shortlist.csv": "cv_recordings/cv_shortlist.csv",
    "c03_cv_vs_single_split.csv": "cv_recordings/cv_vs_single_split.csv",
    "c03_cv_per_class_f1.csv": "cv_recordings/cv_per_class_f1.csv",
    # heads and frame order
    "c04_mlp_vs_logreg.csv": "cv_recordings/cv_mlp_vs_logreg.csv",
    "c04_temporal_heads.csv": "temporal_heads/temporal_results.csv",
    # fine-tuning and combination (CV partition 1, pooled held-out folds)
    "c05_finetune_summary.csv": "finetune/finetune_summary.csv",
    "c05_combination_results.csv": "finetune/combination_results.csv",
    "c05_combination_comparisons.csv": "finetune/combination_comparisons.csv",
    "c05_combination_per_fold.csv": "finetune/combination_per_fold.csv",
    "c05_combination_per_class_f1.csv": "finetune/combination_per_class_f1.csv",
    "c05_fold_models_on_test.csv": "finetune/test_results.csv",
    # final models (refitted on all 19 recordings) and the final test
    "c06_final_models_index.csv": "final_models/index.csv",
    "c07_final_test_results.csv": "final_test/final_test_results.csv",
    "c07_final_test_per_class.csv": "final_test/final_test_per_class.csv",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive", default=os.environ.get("CLASSIFIER_V3_DRIVE", DEFAULT_DRIVE))
    drive = Path(parser.parse_args(argv).drive)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, source in FILES.items():
        src = drive / source
        shutil.copyfile(src, OUT / name)
        manifest[name] = {"source": f"ChimpACT_release_v1/classifier_v3_phase_a/full/{source}", "sha256": sha256(OUT / name)}
        print("copied", name)
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
