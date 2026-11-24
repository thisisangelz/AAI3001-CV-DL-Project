"""Publish the completed, read-only postmortem in section 12 of the notebook."""
from pathlib import Path
import ast
import base64
import json
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"notebooks"))
from video_pipeline import mobilenet_sampling_postmortem as analysis
from video_pipeline import mobilenet_sampling_experiment as sampling


def main():
    root=Path(__file__).resolve().parents[1];context=analysis.prepare(root);out=context["directory"]
    notebook_path=root/"notebooks/mobilenet_experiment_sampling.ipynb"
    notebook=json.loads(notebook_path.read_text(encoding="utf-8"))
    # Idempotent: replace this generated section only; retain all experiment cells/results.
    notebook["cells"]=[c for c in notebook["cells"] if not c.get("id","").startswith("sampling-postmortem-")]
    for cell in notebook["cells"]:
        if cell["cell_type"]=="markdown":
            text="".join(cell["source"])
            text=text.replace("**AP50:75 is the primary report metric** (mean AP at six IoU thresholds .50-.75).",
                "**AP50:95 is the primary report metric** (standard COCO AP over IoU .50-.95).\nAP50:75 remains a secondary result.")
            cell["source"]=text.splitlines(keepends=True)
    cells=[]

    def md(text):
        cells.append(dict(cell_type="markdown",id=f"sampling-postmortem-{len(cells):02d}",metadata={},
                          source=(text.strip()+"\n").splitlines(keepends=True)))

    def code(text,tables=(),figures=()):
        text=text.strip()+"\n";ast.parse(text);outputs=[]
        for table in tables:
            outputs.append(dict(output_type="display_data",metadata={},
                data={"text/plain":[table.to_string(index=False)],"text/html":[table.to_html(index=False)]}))
        for figure in figures:
            outputs.append(dict(output_type="display_data",metadata={},data={
                "image/png":base64.b64encode((out/"figures"/figure).read_bytes()).decode("ascii"),
                "text/plain":[str(out/"figures"/figure)]}))
        cells.append(dict(cell_type="code",id=f"sampling-postmortem-{len(cells):02d}",metadata={},
            source=text.splitlines(keepends=True),execution_count=None,outputs=outputs))

    md("""## 12. Completed sampling postmortem: what failed, and where?

**The strongest measured regression is score-based selection of accurate boxes
on held-out ChimpACT.** Recording balancing did not remove the existing ranking
problem; it made final tight-box retention worse in this sample. Some individual
animals also lose localisation before selection. The data show a failure
mechanism, not a uniquely proven historical cause for the learned weights.

**AP50:95 is the main metric.** At fixed epoch 12 it fell 45.242% -> 42.067%
across sources: ChimpACT 38.360% -> 31.446%, PanAf 52.124% -> 52.688%.
The original checkpoint reproduced its logged metrics. The separate recording-
balanced gap increased on ChimpACT (38.12 -> 46.09 pp) and PanAf (15.88 -> 16.79 pp).

This section is already populated. Rerunning its cells reads saved CSVs/images
only: no training, decoding, inference or checkpoint changes. All original
experiment cells/results remain above. Detailed machine-readable results live
under the run's `sampling_postmortem` directory.

### 12A. Scope and the location of the loss

Cached predictions cover all 22,044 validation frames for original epoch 12,
balanced epoch 12, and balanced epoch 6. New native inference traces cover a
predeclared sample: 96 ChimpACT validation frames (32 per component), 52 PanAf
validation frames (2 per component), and 32 ChimpACT training frames (2 per
component). Four extra illustration frames are kept out of aggregate estimates.
There are 467 native forward traces in total. Both RPN and final-output parity
are checked against the unchanged normal detector forward pass.

The following is **one-to-one geometric recall at IoU >= .75**, weighted back
to each source's frame population. It measures whether usable boxes exist;
it is not AP, a confidence interval, or a forecast of achievable AP.

| ChimpACT validation stage | Original epoch 12 | Balanced epoch 12 |
|---|---:|---:|
| RPN proposals | 62.99% | 69.41% |
| Refined candidates | 70.23% | 70.46% |
| Before final NMS | 69.96% | 70.46% |
| After final NMS, native score floor | 44.33% | 39.55% |
| After display confidence >= .50 | 38.69% | 32.95% |

Candidate availability is similar before final NMS, but more tight boxes are
lost afterward. The same NMS algorithm and threshold are used. What changed is
the learned boxes and scores supplied to it. On the training sample, tight-box
retention stays much higher (96.34% original versus 92.38% balanced at the native
floor); these training-frame measurements use inference mode, not past
training-mode proposals or optimiser logs.
""")
    pointer=out.parent/"LATEST.json"
    sampling.atomic_json(dict(directory=str(out),identity=sampling.bench.rf.digest(context["identity"])),pointer)
    code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image as ReportImage

_report_here = Path.cwd().resolve()
_report_root = next(p for p in (_report_here, *_report_here.parents)
    if (p / "notebooks/video_pipeline/mobilenet_sampling_postmortem.py").is_file())
_pilot = _report_root / "notebooks/work/mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot"
_run = Path(json.loads((_pilot / "LATEST.json").read_text(encoding="utf-8"))["directory"])
POSTMORTEM_DIRECTORY = Path(json.loads((_run / "sampling_postmortem/LATEST.json").read_text(encoding="utf-8"))["directory"])
print("Read-only completed report:", POSTMORTEM_DIRECTORY)
display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures/pipeline_summary.png")))
""",figures=["pipeline_summary.png"])

    md("""### 12B. A direct score-ranking failure: R3, Natascha recording

This case was selected for a large final tight-box regression in its component,
so it illustrates the mechanism rather than estimating its population frequency.

Gold dashed is the annotation. Cyan is the highest-IoU candidate for that animal;
pink is the competing score or the actual NMS suppressor.

- Original: a refined box at IoU **.898** scores **.877**. It loses to a nearly
  equally accurate box (IoU **.892**, score **.998**), so localisation stays good.
- Balanced: a refined box at IoU **.880** exists, but scores only **.199**. A much
  looser box (IoU **.556**, score **.960**) suppresses it. Best final IoU is **.556**.

The model can locate this chimp accurately before final selection. Its score
ordering chooses the poorer box. Lowering the viewer's .50 cutoff cannot restore
a candidate already removed by NMS. AP50:95 is affected at stricter IoUs even
though the loose box can still pass IoU .50.
""")
    code('display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures/R3_pipeline.png")))',figures=["R3_pipeline.png"])
    md("""### 12C. Not every failure is NMS: R2, G0

For this animal the original model has an RPN proposal at IoU **.792**, a refined
candidate at **.827**, and a final box at **.762** (low score **.048**). The balanced
model has an even better starting proposal (**.852**), but its best raw refined
box reaches only **.669** and scores below the native .001 floor. Among candidates
passing the score/size filter, best IoU is only **.109**. This individual failure
therefore includes localisation and foreground-scoring losses before final NMS.
The original low confidence is shown explicitly: it is not a high-confidence
success, despite its usable box geometry.

The other focus animal in R2 (G4) shows a mixture: reduced refinement quality and
the best refined candidate (.753) losing to a looser .707 candidate. R1 is another
ranking regression. P1 supplies a PanAf improvement, and C1 a stable success.
These counterexamples are retained so the report does not imply every frame
or every stage became worse.
""")
    code('display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures/R2_G0_pipeline.png")))',figures=["R2_G0_pipeline.png"])

    md("""### 12D. Controlled diagnostic: change the ordering, keep the candidate boxes

I reran NMS on the saved candidates with their **true best GT IoU** replacing
the classification score. Boxes, NMS threshold and detection cap stay fixed.
For ChimpACT validation, tight-box geometric recall becomes **69.96% original
versus 70.19% balanced**, compared with native **44.33% versus 39.55%**.

That largely removes the selection difference and supports score ordering as a
major bottleneck in this sample. This oracle uses annotations and cannot be
deployed. It is not a measured AP improvement or an expectation that a learned
quality predictor would reach the same result. The native .001 score floor has
already filtered candidates before this diagnostic.

Among comparable GT animals with >=2 same-assigned-GT candidates at IoU >= .50,
weighted ranking reversals rise **51.97% -> 65.47%**. The denominator is this
comparable subset, not all animals. These are current inference candidates,
not records of historical training targets.

### 12E. How sampling actually changed the training problem

The source mixture and total draw counts are identical: 92,138 ChimpACT and
91,030 PanAf draws over 12 epochs in either policy. Reconstructed sequences are
checked against each run's recorded draw hashes. Uniform components redistributes
substantial exposure within each source:

- The 2,200-frame ChimpACT component `2017_06_22_c` falls from 17,798 to 5,688
  draws (**x0.32**); the 268-frame `2018_08_06_a` rises from 2,138 to 5,764
  (**x2.70**). Equal recording groups are not necessarily equal visual conditions,
  animal diversity or annotation difficulty.
- Expected ChimpACT crowded exposure decreases **65.07% -> 61.18%**, but overlapping
  exposure **increases 41.59% -> 45.14%**. The simple explanation that it saw fewer
  difficult/overlapping frames is therefore insufficient.
- Expected exposure to 50-fps ChimpACT clips decreases **22.88% -> 12.50%**; temporal
  spacing itself is unchanged. This is another correlated recording characteristic,
  not evidence that 50-fps clips are intrinsically necessary.
- After 12 epochs, 11,216/11,362 ChimpACT frames were drawn versus 11,359 under the
  original policy. Nearly all frames were still seen; this is mainly a redistribution
  of repetitions rather than exclusion of a large part of ChimpACT. PanAf coverage
  decreases more (8,568/8,964 versus all 8,964), despite its small mAP improvement.

These changes are plausible contributors to what the network learns. They do
not uniquely prove why the scores generalised worse; targeted ablations would
be required for that. Ordinary and crowded ChimpACT frames both regress, and
all three full ChimpACT validation components lose AP50:95. Natascha is largest:
**32.06% -> 18.51%**, with AP50 **64.21% -> 65.57%** but AP75 **27.05% -> 3.89%**.
""")
    exposure=pd.read_csv(out/"exposure_summary.csv")
    cols=["arm","source","expected_crowded_pct","expected_overlapping_pct","unique_frames_12_epochs"]
    code('display(pd.read_csv(POSTMORTEM_DIRECTORY / "exposure_summary.csv").round(3))\n'
         'display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures/training_exposure_examples.png")))',
         tables=[exposure[cols].round(3)],figures=["training_exposure_examples.png"])
    md("""### 12F. Interpretation alongside the earlier MobileNet runs

The strongest supported conclusion is: **this hard component-balancing policy
changed exposure without correcting quality-aware score ordering, and its
held-out ChimpACT selection performance deteriorated.** The inference mechanism
is directly observed; the particular exposure changes responsible remain
uncertain. One seed, three ChimpACT validation components, historical-versus-
current execution/GPU differences and a 12-epoch budget limit causal claims.

Earlier 12F audits already found accurate candidates lost during final selection.
The new comparison uses matched epoch-12 checkpoints and a new declared sample;
its numeric recall values should not be directly compared with the old epoch-20
sample. The earlier replacement quality-CE loss also did not improve full-val
AP50:95 (46.106% -> 45.927%). That rejects that replacement, not every possible
quality-ranking objective. Original hard CE labels foreground proposals as chimp
without explicitly ordering their refined localisation quality, as your earlier
training-target probes showed.

Given these findings, the better-supported next experiment is **original sampling
and native hard CE plus a small, targeted same-chimp quality-ranking auxiliary
term**, with other settings fixed. This is a hypothesis about improving held-out
score ordering, not a guaranteed solution to every source of overfitting. First
verify useful training pairs exist and that the auxiliary gradients favour the
tighter box. Keep appearance augmentation as a separate hypothesis if the goal
is robustness to recording appearance; it has less direct support from this
particular failure mechanism.

A secondary buffer-only probe found that replacing balanced epoch-12 BatchNorm
statistics with original epoch-12 statistics improved the ChimpACT subset but
hurt PanAf more, reducing subset source-macro AP50:95 (39.47% -> 38.29%). Reusing
epoch-6 statistics collapsed performance. Cross-checkpoint statistics can be
incompatible with learned features, so these swaps neither establish nor rule
out a normalization cause, and do not support a ready-made fix. They used
temporary models, no optimizer or original-file changes.

### 12G. Browse the annotated cases

Change `POSTMORTEM_CASE` below to R1, R2, R3, P1 or C1. P1 and C1 are deliberately
retained improvement/success comparisons. Full-scene panels show at most ten
predictions at score >= .50, but AP and native-floor measurements use the full
saved outputs. Colours indicate overlap, not one-to-one correctness or duplicates.
""")
    code('POSTMORTEM_CASE = "R3"\n'
         'display(pd.read_csv(POSTMORTEM_DIRECTORY / "case_pipeline_measurements.csv").query("case_id == @POSTMORTEM_CASE").round(4))\n'
         'display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures" / f"{POSTMORTEM_CASE}_comparison.png")))\n'
         'display(ReportImage(filename=str(POSTMORTEM_DIRECTORY / "figures" / f"{POSTMORTEM_CASE}_pipeline.png")))')
    notebook["cells"].extend(cells)
    for cell in notebook["cells"]:
        if cell["cell_type"]=="code":ast.parse("".join(cell["source"]))
    notebook_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print("Published section 12 with saved annotated figures; no report rerun needed:",notebook_path)


if __name__=="__main__":main()
