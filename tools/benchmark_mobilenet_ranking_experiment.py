"""Measure safe runtime profiles on disposable models; never start the experiment."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"notebooks"))


def main():
    from video_pipeline import mobilenet_ranking_experiment as ranking
    suite=ROOT/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1"
    context=ranking.prepare(ROOT,suite,suite/"continuations/mobile_gpu_v1/models/fasterrcnn_mobile",
        ROOT/"notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1")
    print("BENCHMARK_ONLY",context["run_dir"],flush=True)
    print(ranking.benchmark(context).to_string(index=False),flush=True)
    print("VERIFIED_DEFAULT",ranking.verified_runtime(context["output"]),flush=True)


if __name__=="__main__":main()
