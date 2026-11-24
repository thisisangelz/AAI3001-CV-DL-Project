"""Run the read-only sampling postmortem with the cvdl environment."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline.mobilenet_sampling_postmortem import main

if __name__=="__main__":main()
