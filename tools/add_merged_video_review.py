"""Add the independent merged-video browser after section 12 of the comparison."""
import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CODE='''from pathlib import Path
import sys
import importlib
from IPython.display import display

PROJECT_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / "notebooks/video_pipeline/merged_video_review.py").is_file())
if str(PROJECT_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))
if "merged_review" in globals():
    merged_review.close()
from video_pipeline import viewer as video_viewer_api
from video_pipeline import merged_video_review as merged_video_module
importlib.reload(video_viewer_api)
importlib.reload(merged_video_module)
MergedVideoReview = merged_video_module.MergedVideoReview

MERGED_ROOT = "data/chimp_merge_v3"  # CURRENT.json selects the release.
ALLOW_TEST = False                 # Or enable test using the browser checkbox.
PREDICTION_FILES = None            # Auto-discover existing comparison caches.
# To supply other caches (original-pixel xyxy, exact source frame indices):
# PREDICTION_FILES = {"My detector": PROJECT_ROOT / "path/to/predictions.json"}

if "merged_review" in globals():
    merged_review.close()
merged_review = MergedVideoReview(
    PROJECT_ROOT, merged_root=MERGED_ROOT, prediction_files=PREDICTION_FILES,
    allow_test=ALLOW_TEST, display_width=1200)
display(merged_review.ui)
display(merged_video_module.add_navigation(merged_review))
'''

NAV_CODE='''# Run after the three-panel viewer cell. Works with an already-open viewer.
import importlib
from video_pipeline import merged_video_review
importlib.reload(merged_video_review)
display(merged_video_review.add_navigation(merged_review))
'''

if __name__=='__main__':
    ast.parse(CODE)
    path=ROOT/'notebooks/detector_model_comparison.ipynb'
    nb=json.loads(path.read_text('utf-8'))
    owner='merged_video_review_v1'
    nb['cells']=[c for c in nb['cells'] if c.get('metadata',{}).get('owner')!=owner]
    index=next(i for i,c in enumerate(nb['cells']) if ''.join(c.get('source',[])).startswith('## 13.'))
    markdown='''## 12B. Browse any merged video — three synchronized panels
Choose a split, search by filename/source/recording, then select a video. Each panel
can show GT, raw video or a saved detector's outputs. The exact source-frame slider
and playback are shared; confidence thresholds are independent per panel.
Playback previews at most eight updates per second and can skip intermediate
frames. Exact frame steps/jumps remain available. A dedicated Pause button stops
playback; model/confidence changes pause before applying. Panels share decoded pixels.

This reads all videos from the selected merged release, including ChimpBehave's
focal-only annotations. Missing GT is unavailable, not verified empty. GT scope is
shown prominently. No actions/identities are invented and no interpolation occurs.
The comparison's saved predictions generally cover validation only; other videos
still open with GT and explicit missing-prediction messages. No inference is run.

Test is hidden by default. Enable it explicitly for final inspection/reporting;
using test examples to choose or tune models compromises an untouched evaluation.
Automatic prediction discovery is restricted to the exact v3 release used by the
comparison. For a different build, provide compatible caches explicitly or view GT.
Custom caches need `video_id`, `centre_frame` (or `frame`), `pred_boxes` and `scores`;
use namespaced merged video IDs and original-pixel xyxy boxes. Absent frames remain
unprocessed, while an explicit empty prediction row means processed with no boxes.
Large caches load when a model/video is selected and may take a few seconds.

The optional next cell adds Next labelled / Next FP / Next FN controls. Choose the
model panel whose errors to search, using its current confidence threshold and the
chosen match IoU (default 0.50). Labelled-frame jumps require a GT box by default;
uncheck that option to include explicitly annotated empty frames. Error searches
skip missing predictions, missing GT, focal-only labels and quarantined coverage.
'''
    cells=[dict(cell_type='markdown',id='merged-review-description',metadata={'owner':owner},source=markdown.splitlines(keepends=True)),
           dict(cell_type='code',id='merged-review-launch',metadata={'owner':owner},source=CODE.splitlines(keepends=True),execution_count=None,outputs=[]),
           dict(cell_type='code',id='merged-review-navigation',metadata={'owner':owner},source=NAV_CODE.splitlines(keepends=True),execution_count=None,outputs=[])]
    nb['cells'][index:index]=cells
    payload=(json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode('utf-8')
    tmp=path.with_suffix('.review.tmp');tmp.write_bytes(payload);tmp.replace(path)
    print('Added section 12B.')
