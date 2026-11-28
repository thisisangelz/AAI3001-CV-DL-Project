"""Prepare/review or infer/report the frozen augmentation difficulty panels."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"notebooks"))
from video_pipeline import mobilenet_augmentation_comparison as comparison
from video_pipeline import mobilenet_augmentation_stress as experiment


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["prepare","infer"])
    args=parser.parse_args()
    context=comparison.load(ROOT,settings={"photometry_enabled":True})
    stress=experiment.prepare(context)
    print("STRESS_REPORT",stress["directory"],flush=True)
    experiment.write(ROOT/"notebooks/work2/aug_test/LATEST.json",dict(directory=str(stress["directory"]),identity=stress["identity"]))
    if args.phase=="prepare":
        for p in experiment.real_contact_sheets(stress):print("REAL_REVIEW",p,flush=True)
        for p in experiment.synthetic_contact_sheets(stress):print("SYNTHETIC_REVIEW",p,flush=True)
        print("Review and freeze image-only labels/acceptance before inference.",flush=True)
    else:
        environment=experiment.augmentation.environment(stress["directory"])
        experiment.write(stress["directory"]/"environment.json",environment)
        predictions=experiment.predict(stress)
        from video_pipeline import mobilenet_augmentation_stress_visuals
        full,table=mobilenet_augmentation_stress_visuals.finalize_quality_report(stress,predictions)
        print(table.to_string(index=False),flush=True)


if __name__=="__main__":main()
