"""Append the completed frozen real/synthetic comparison; preserve prior outputs."""
import json
from hashlib import sha256
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/"notebooks/mobilenet_augmentation_comparison.ipynb"
MARKER="## 15. Frozen real and synthetic difficulty evaluation"


def cell(kind,source):
    source=source.strip()+"\n"
    value=dict(cell_type=kind,id="stress-"+sha256(source.encode()).hexdigest()[:12],metadata={},source=source.splitlines(keepends=True))
    if kind=="code":value.update(execution_count=None,outputs=[])
    return value


def md(text):return cell("markdown",text)
def code(text):return cell("code",text)


CELLS=[
md('''
## 15. Frozen real and synthetic difficulty evaluation

**Question:** Did each trained augmentation model improve detection of genuinely
difficult real animals, and did it learn the artificial transformation? All
**four selected models** were run on all three real and synthetic condition sets
with the same FP32 architecture, device, 512-square RGB preprocessing and native
post-processing. No optimiser updates, retraining, model-specific thresholds or
checkpoint reselection occur.

This expands the previous tiny reviewed-target set. The 31 earlier illustrations
and the 26 fixed prediction-blind panel candidates were visually inspected using
GT-only images and enlarged originals. Labels identify **affected chimps**, not
all overlapping boxes. Conditions can coexist. Uncertain/incomplete annotations
are omitted from the labelled condition groups. Labels are assistant visual
inspection, not independent expert adjudication; mixed cases and correlated
frames remain explicit in `real_reviews.json` and `review_policy.json`.

Synthetic bases were selected without predictions from held-out validation:
24 candidates per source, one native target, interior box and the original
augmentation's size eligibility. Full frames and transformed host crops were
inspected **before new inference**. Seven ambiguous/incompletely annotated bases,
one obstruction falling mostly on grass, and two pastes falling mainly in the
leg gap were excluded before inference. The accepted primary sets contain **40
obstruction, 41 lighting and 39 overlap frames**. A subsequent figure audit raised
uncertainty about an unboxed animal-like background form in S029; neighbouring
frames do not certify that it is an annotation error. The original frozen panel
and released annotations remain the **primary result**. A common exclusion of
S029 and all its variants is reported separately under `quality_sensitivity/`
(39/40/38 frames), with the uncertainty explicit in `quality_exclusions_v2.json`.
The conclusions are unchanged. Natural base-frame difficulties can remain.

Training transform strengths and safety rules were retained; application was
forced because this panel tests the inserted difficulty. Copy-paste uses the
same eight **TRAIN donor cutouts** already seen by the overlap model. That tests
familiar-donor synthetic robustness, not generalisation to new chimp identities.

The real frame groups contain 18 obstruction, 11 lighting and 17 overlap frames.
All three groups span seven recording components, with repeated/correlated views.
The reviewed real lighting group is **PanAf only**. This selected diagnostic panel
does not replace full-validation AP or establish performance across arbitrary zoos.
'''),
code('''
from pathlib import Path
import sys, importlib
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image as DisplayImage

_stress_here=Path.cwd().resolve()
STRESS_PROJECT=next(p for p in (_stress_here,*_stress_here.parents)
    if (p/"notebooks/video_pipeline/mobilenet_augmentation_stress.py").is_file())
if str(STRESS_PROJECT/"notebooks") not in sys.path:
    sys.path.insert(0,str(STRESS_PROJECT/"notebooks"))
from video_pipeline import mobilenet_augmentation_comparison as stress_comparison
from video_pipeline import mobilenet_augmentation_stress as stress_experiment
from video_pipeline import mobilenet_augmentation_stress_visuals as stress_visuals
stress_visuals=importlib.reload(stress_visuals)
STRESS_CONTEXT=CONTEXT if "CONTEXT" in globals() else stress_comparison.load(
    STRESS_PROJECT,settings={"photometry_enabled":True})

RUN_STRESS_INFERENCE=False  # Completed predictions already exist; normal Run All only reads them.
if RUN_STRESS_INFERENCE:
    _stress=stress_experiment.prepare(STRESS_CONTEXT)
    stress_experiment.augmentation.environment(_stress["directory"])
    _outputs=stress_experiment.predict(_stress,device="cuda")
    stress_visuals.finalize_quality_report(_stress,_outputs)

DIFFICULTY_REPORT=stress_visuals.open_report(STRESS_CONTEXT)
print("Frozen difficulty report:",DIFFICULTY_REPORT["directory"])
_support=DIFFICULTY_REPORT["metrics"].query("domain == 'real_reviewed' and method == 'original_control'")
display(_support[["condition","frames","recordings","GT_affected"]])
display(DIFFICULTY_REPORT["by_source"].query("domain == 'real_reviewed' and method == 'original_control'")
    [["condition","source","frames","recordings","GT_affected"]])
print("Default: read completed results. No detector inference or training runs in these cells.")
'''),
md('''
## 16. Requested four-column performance table

Every entry is **historical control -> corresponding augmentation-trained model**.
Counts concern the explicitly affected original chimp, using confidence >= .5,
IoU >= .5 and one-to-one matching against **all GT first**. A detection of a pasted
foreground cannot count as a detection of the original host.

AP50:95 is **pooled frame-group COCO AP on every GT in those frames**, including
ordinary animals and pasted foregrounds. It is not AP restricted to affected
targets, and not the equal-source full-validation summary from section 4.
The parenthetical change is in AP percentage points. Real and synthetic absolute
APs concern different image/GT distributions; compare models within each column.

The real results are more relevant to transfer. Synthetic gains show learning
of the training recipe and may exploit familiar cutouts/artificial textures.
One run and these selected small panels support descriptive findings, not a
population significance or equivalence claim.
'''),
code('''
DIFFICULTY_TABLE=stress_visuals.requested_table(DIFFICULTY_REPORT)
display(DIFFICULTY_TABLE)
fig=stress_visuals.overview(DIFFICULTY_REPORT)
display(fig);plt.close(fig)
print("Raw numeric table:",DIFFICULTY_REPORT["directory"]/"requested_table.csv")
print("Presentation table:",DIFFICULTY_REPORT["directory"]/"presentation_table.csv")
'''),
md('''
## 17. All four models, paired gains/losses, matched bases and pasted donors

The requested table compares each intervention on its intended condition. The
matrix below also evaluates **every other model on the same groups**, so we do
not hide cross-condition benefits or regressions.

Gained/lost counts concern the same affected GT across models. For example, a net
increase of two detections can contain three gains and one loss. These are not
independent Bernoulli trials; no per-chimp significance test is reported.

The matched-base table uses the exact original images underlying each accepted
synthetic set. For overlap, adding a donor also adds a GT, so the entire AP change
cannot be interpreted as a change in original-host localisation alone. Inspect
original-host recall and pasted-foreground recall separately. Familiar donor
detection can produce a large frame AP gain without a comparable real-overlap gain.
'''),
code('''
_m=DIFFICULTY_REPORT["metrics"]
display(_m.loc[_m.domain.isin(["real_reviewed","synthetic_affected_original"])]
    .pivot(index=["domain","condition"],columns="method",values="AP50_95")
    .reindex(columns=stress_comparison.METHODS).round(3))
_pair=DIFFICULTY_REPORT["paired"]
display(_pair.loc[(_pair.IoU==.5)&(_pair.condition==_pair.method)]
    .groupby(["condition","domain"])[["gained","lost"]].sum())
print("Original two severe external-occlusion examples, still illustrative rather than a population estimate:")
_severe=_pair.loc[(_pair.domain=="real_reviewed")&(_pair.condition=="obstruction")&(_pair.IoU==.5)&
    (((_pair.sample_id=="R005_real")&(_pair.GT_index==4))|
     ((_pair.sample_id=="R015_real")&(_pair.GT_index==2)))]
display(_severe.groupby("method").agg(targets=("GT_index","size"),
    control_detected=("control_detected","sum"),model_detected=("model_detected","sum")))
display(_m.loc[_m.domain.isin(["matched_unaugmented_bases","synthetic_affected_original"]),
    ["condition","domain","method","frames","GT_affected","detected50","detected75","AP50_95"]].round(3))
print("Pasted foreground only: a separate count, not the main affected-host count")
display(_m.loc[_m.domain=="synthetic_pasted_foreground",
    ["method","frames","GT_affected","detected50","detected75","recall50"]].round(3))
print("Full-validation overall changes remain -0.492 / +0.034 / +0.073 points for obstruction / lighting / overlap+appearance.")
_sensitivity_path=DIFFICULTY_REPORT["directory"]/"quality_sensitivity/requested_table.csv"
if _sensitivity_path.exists():
    print("Sensitivity only: excluding the ambiguous S029 frame uniformly; primary table retains the frozen panel.")
    display(pd.read_csv(_sensitivity_path)[["augmentation","augmented_targets","augmented_delta_AP50_95"]].round(3))
'''),
md('''
## 18. Annotated real and synthetic examples

The same evaluation image is shown for all four models. Orange GT marks affected
original animals; yellow GT marks a pasted foreground; cyan marks other original
GT. Green predictions match at IoU .50 and score >= .5; magenta are unmatched.
Inputs are displayed at their actual network geometry (512-square).

The fixed examples below illustrate real obstruction, a real low-light case,
synthetic obstruction and synthetic overlap. They explain behaviour; aggregate
tables above establish the frequency within the selected panels. Replace an ID
with another `sample_id` from the cached records to inspect more cases.

**Practical interpretation:** obstruction learns the synthetic masks strongly but
shows a much smaller real-frame AP gain; lighting shows the clearest real-panel
AP gain, on PanAf examples; overlap improves original-host counts slightly, while
much stronger recognition of familiar pasted foregrounds accompanies its large
synthetic frame AP increase. Full-validation trade-offs still matter.
'''),
code('''
STRESS_EXAMPLES=[("R005_real","obstruction"),("R009_real","lighting"),
                 ("S001_obstruction","obstruction"),("S001_chimp_overlap","chimp_overlap")]
for example_id,condition in STRESS_EXAMPLES:
    path=stress_visuals.render_example(DIFFICULTY_REPORT,example_id,condition)
    display(DisplayImage(filename=str(path)))
print("All selected model weights and training artifacts remain unchanged.")
'''),
]


def append():
    notebook=json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    start=next((i for i,c in enumerate(notebook["cells"]) if MARKER in "".join(c.get("source",[]))),len(notebook["cells"]))
    if start<len(notebook["cells"]):
        if all(notebook["cells"][start+i]["source"]==c["source"] for i,c in enumerate(CELLS)):
            print("Stress cells already present; existing outputs preserved.");return
        raise RuntimeError("Existing stress cells differ; preserve user edits and reconcile explicitly.")
    preserved=notebook["cells"][:]
    notebook["cells"].extend(CELLS)
    assert notebook["cells"][:start]==preserved
    temporary=NOTEBOOK.with_suffix(".ipynb.stress.tmp")
    temporary.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
    for attempt in range(10):
        try:temporary.replace(NOTEBOOK);break
        except PermissionError:
            if attempt==9:raise
            time.sleep(min(.2*(attempt+1),1.5))
    print(f"Appended {len(CELLS)} cells; preserved {start} previous cells and outputs.")


if __name__=="__main__":append()
