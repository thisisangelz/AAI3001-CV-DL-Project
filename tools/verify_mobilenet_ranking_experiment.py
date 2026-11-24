"""Execute safe notebook defaults and isolated real-GPU recovery/report checks."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"notebooks"))


def main():
    import pandas as pd
    import torch
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from video_pipeline import mobilenet_ranking_experiment as ranking

    notebook=json.loads((ROOT/"notebooks/mobilenet_experiment_rankingloss.ipynb").read_text(encoding="utf-8"))
    shell=InteractiveShell.instance();shell.colors="NoColor";passed=[]
    for i,cell in enumerate(notebook["cells"]):
        if cell["cell_type"]!="code":continue
        with capture_output() as output:
            result=shell.run_cell("".join(cell["source"]),store_history=False)
        if result.error_before_exec or result.error_in_exec:
            print(output.stdout[-5000:]);print(output.stderr[-1500:])
            raise RuntimeError("Default notebook cell failed: "+str(i))
        passed.append(i);print("PASS safe default cell",i,flush=True)
    context=shell.user_ns["CONTEXT"]
    bench=ranking.bench;lean=ranking.lean
    assert not (context["run_dir"]/"models/ranking/last.pt").exists(), "Do not verify while real training is running"
    control_sha=bench.rf.file_hash(context["control"]/"best.pt")
    initial=torch.load(context["run_dir"]/"initialisation/epoch_0000.pt",map_location="cpu",weights_only=True)
    assert lean.state_hash(initial["model"])==ranking.EXPECTED_INITIAL
    preflight=ranking.preflight(context,frames_per_source=16,include_trained_control_probe=True)
    assert preflight["passed"] and preflight["training_updates"]==0
    print("PASS real preflight",preflight,flush=True)

    # A separate tiny task exercises active ranking, without touching the main run.
    train=pd.concat([g.head(2) for _,g in context["train"].groupby("source_id")])
    empty=context["train"].loc[context["train"].num_chimps.eq(0)].head(1)
    train=pd.concat([train,empty]).drop_duplicates("sample_id").reset_index(drop=True)
    val=pd.concat([g.head(2) for _,g in context["val"].groupby("source_id")]).reset_index(drop=True)
    tiny={**context,"config":{**context["config"],"draws_per_epoch":32,"max_epochs":1},
        "ranking":{**context["ranking"],"warmup_epochs":0,"ramp_epochs":0},
        "runtime":{**context["runtime"],"checkpoint_updates":1},
        "train":train,"val":val,"rows":pd.concat([train,val],ignore_index=True)}
    identity=deepcopy(context["identity"])
    identity.update(verification_only=True,config=tiny["config"],ranking=tiny["ranking"],runtime=tiny["runtime"],
        pool_sha256=ranking.compat.pool_fingerprint(tiny["rows"]),
        train_sha256=ranking.compat.pool_fingerprint(train),val_sha256=ranking.compat.pool_fingerprint(val))
    tiny["identity"]=identity
    tiny["run_dir"]=context["run_dir"]/"_verification"/bench.rf.digest(identity)[:12]
    bench.rf.guard_config(tiny["run_dir"]/"identity.json",identity)
    child_initial={**initial,"run":bench.rf.digest(identity)}
    ranking.atomic_save(child_initial,tiny["run_dir"]/"initialisation/epoch_0000.pt")
    first=ranking.train(tiny,to_epoch=1,stop_after_updates=1)
    if not first["finished"]:
        assert first["next_draw"]==16
        pending=ranking.train(tiny,to_epoch=1,max_new_validation_shards=0)
        assert pending["pending_epoch"]==1 and pending["next_draw"]==32
    final=ranking.train(tiny,to_epoch=1)
    assert final["finished"] and final["completed_epochs"]==1
    history=pd.read_csv(tiny["run_dir"]/"models/ranking/history.csv")
    assert len(history)==1 and history.rank_weight.iloc[0]>0
    assert history.eligible_pairs.iloc[0]>0, "Tiny task must exercise natural ranking pairs"
    saved=torch.load(tiny["run_dir"]/"models/ranking/last.pt",map_location="cpu",weights_only=False)
    assert saved["progress"]["batches"]==0 and saved["progress"]["next_draw"]==0
    print("PASS actual GPU mid-epoch / pending-val recovery; ranking pairs",int(history.eligible_pairs.iloc[0]),flush=True)

    # Reuse real historical predictions, restricted solely to this marked tiny task.
    original=ranking.historical_predictions(context)
    subset=[r for r in original if r["sample_id"] in set(val.sample_id)]
    assert len(subset)==len(val)
    with patch.object(ranking,"historical_predictions",return_value=subset):
        comparison=ranking.report(tiny,run=True)
        assert len(comparison)==6 and set(comparison.method)=={"historical_control","ranking"}
        gap=ranking.generalisation_check(tiny,run=True)
        assert len(gap)==4
        view=ranking.viewer(tiny);view.close()
    exported=ranking.export(tiny,run=True)
    bundle=torch.load(exported,map_location="cpu",weights_only=False)
    adapter=ranking.build_adapter(tiny,bundle["model"],objective=False)
    dataset=lean.VerifiedFrames(val.iloc[:2].reset_index(drop=True),512,tiny["ledger"])
    images,_,_=bench.collate([dataset[i] for i in range(2)])
    output=adapter.predict(images)
    assert len(output)==2
    assert not isinstance(adapter.model.roi_heads,ranking.RankingRoIHeads), "Export must load as an ordinary native model"
    assert bench.rf.file_hash(context["control"]/"best.pt")==control_sha
    assert not (context["run_dir"]/"models/ranking/last.pt").exists()
    ranking.atomic_json(dict(default_code_cells=passed,preflight=preflight,
        verified_runtime=context["runtime"],tiny_recovery_status=final,
        tiny_task_directory=str(tiny["run_dir"]),tiny_task_eligible_pairs=int(history.eligible_pairs.iloc[0]),
        cached_historical_validation_frames=len(original),full_report_and_gap_and_viewer_pass=True,
        native_export_reload_pass=True,historical_control_unchanged=True,
        production_training_started=False,note="Tiny verification task and scores are not experiment results"),
        context["run_dir"]/"notebook_verification.json")
    print("VERIFIED",context["run_dir"],flush=True)


if __name__=="__main__":main()
