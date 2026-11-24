"""Check the saved report and actual-video viewer without running a detector."""
from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'notebooks'))
from video_pipeline import detector_difficult_cases as hard


def main():
    directory = (PROJECT / 'notebooks/work/detector_model_comparison_artifacts/'
                 'seven_models_512_v1/compatible_analysis_v1/78fe7681766b/difficult_video_cases_v2')
    report = hard.load_report(directory)
    assert len(report['cases']) == report['cases'].video_id.nunique() == 12
    assert report['cases'].groupby('difficulty').size().eq(2).all()
    assert len(report['metrics']) == 96 and len(report['mobile']) == 12
    assert len(report['whole_metrics']) == 96
    assert report['cases'].groupby('difficulty').component_uid.nunique().eq(2).all()
    output = directory / 'verification'
    output.mkdir(exist_ok=True)
    review = hard.DifficultVideoReview(report, video_case='CR01', full_context=True)
    results = []
    try:
        for case in report['cases'].to_dict('records'):
            old = review.viewer
            review.select_case(case['case_id'])
            viewer = review.viewer
            if old is not viewer:
                assert old._closed and old._cap is None
            assert viewer.frame == case['recommended_frame']
            assert len(viewer.dataset.selection[case['video_id']]) == case['source_frames']
            assert len(viewer.dataset.ground_truth.frames) == case['scored_frames']
            assert viewer.controls['confidence'].disabled
            assert viewer.controls['confidence'].value == 0
            assert viewer.controls['confidence'].layout.display == 'none'
            scored = report['frames'].loc[report['frames'].video_id.eq(case['video_id'])]
            assert len(scored) == case['scored_frames']
            assert hard.case_frame_mask(scored.to_dict('records'),case['difficulty']).all()
            row = scored.loc[scored.centre_frame.eq(viewer.frame)].iloc[0].to_dict()
            payload = hard.compat.read(directory / report['provenance']['prediction_files']
                                       ['fasterrcnn_mobile'][case['case_id']])
            record = next(r for r in payload['records'] if r['sample_id'] == row['sample_id'])
            threshold = report['provenance']['config']['confidence']['fasterrcnn_mobile']
            expected = hard.frame_counts(row, record, threshold)
            diagnostic = viewer.diagnostics(review.source_names['fasterrcnn_mobile'])
            assert diagnostic['available']
            assert all(diagnostic[k] == expected[k] for k in ('TP', 'FP', 'FN'))
            for source in viewer.sources.values():
                assert all(b.identity is None and not b.actions
                           for boxes in source.frames.values() for b in boxes)
            rgb = cv2.cvtColor(viewer._image, cv2.COLOR_BGR2RGB)
            with Image.open(row['image_path']) as image:
                frozen = np.asarray(image.convert('RGB'))
            assert rgb.shape == frozen.shape
            mae = float(np.abs(rgb.astype(float) - frozen.astype(float)).mean())
            assert mae < 10, (case['case_id'], 'Inspect source/JPEG frame alignment', mae)
            if case['case_id'] in {'SM01','SM02','CR01','CR02','OV01','LL01','BG01'}:
                screenshot = output / (case['case_id'] + '_gt_vs_mobile.png')
                if not screenshot.exists():
                    viewer.screenshot(screenshot)
            if case['scored_frames'] < case['source_frames']:
                unscored = next(f for f in range(case['source_frames'])
                                if (case['video_id'], f) not in viewer.dataset.ground_truth.frames)
                viewer.seek(unscored)
                assert not viewer.diagnostics(review.source_names['fasterrcnn_mobile'])['available']
                viewer.seek(case['recommended_frame'])
            results.append(dict(case_id=case['case_id'], frame=viewer.frame,
                                source_vs_frozen_JPEG_MAE=mae,
                                **{k: diagnostic[k] for k in ('TP', 'FP', 'FN')}))
            print('Verified', case['case_id'], f'frame {viewer.frame}, JPEG MAE {mae:.3f}', flush=True)
        review.select_case('CR01')
        review.compare_models('fasterrcnn_mobile', 'rfdetr_small')
        assert review.viewer.controls['left'].value == review.source_names['fasterrcnn_mobile']
        assert review.viewer.controls['right'].value == review.source_names['rfdetr_small']
        review.mode.value = 'common'
        assert review.viewer.controls['confidence'].value == .5
        assert not review.viewer.controls['confidence'].disabled
        review.mode.value = 'selected'
        review.show_model('fasterrcnn_mobile')
        review.context.value = False
        case = report['cases'].set_index('case_id').loc['CR01']
        assert len(review.viewer.dataset.selection[review.viewer.video_id]) == int(case.scored_frames)
        review.context.value = True
        assert len(review.viewer.dataset.selection[review.viewer.video_id]) == int(case.source_frames)
    finally:
        review.close()
        assert review.viewer._closed and review.viewer._cap is None

    notebook = json.loads((PROJECT / 'notebooks/detector_model_comparison.ipynb').read_text('utf-8'))
    owned = [c for c in notebook['cells']
             if c.get('metadata', {}).get('owner') == 'detector_difficult_cases_v1']
    assert len(owned) == 9
    assert len({c['id'] for c in notebook['cells']}) == len(notebook['cells'])
    for cell in owned:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    # Exercise the exact notebook cells in an independent namespace, including
    # the default subset-only viewer. Avoid dumping rich tables into CLI logs.
    code_cells = [c for c in owned if c['cell_type'] == 'code']
    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(''.join(code_cells[0]['source']),namespace)
        namespace['display'] = lambda value: None
        try:
            for cell in code_cells[1:4]:
                exec(''.join(cell['source']),namespace)
            notebook_review = namespace['hard_case_review']
            assert not notebook_review.context.value
            assert len(notebook_review.viewer.dataset.selection[notebook_review.viewer.video_id]) == 53
            assert notebook_review.viewer.frame == 600
        finally:
            if 'hard_case_review' in namespace:
                namespace['hard_case_review'].close()
    result = dict(cases=results, checks=[
        '12 source videos decoded at the recommended exact source frames',
        'Source images compared with frozen scored-frame JPEGs',
        'Viewer TP/FP/FN agree with report matching at each recommended frame',
        'Sparse GT/prediction coverage preserved; no invented IDs/actions',
        'Per-model thresholds, common mode, model panels and context toggle checked',
        'Previous decoders closed; notebook cells parse and IDs are unique',
        'Exact notebook setup, load, statistics and viewer cells execute independently'])
    (output / 'viewer_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Actual-video and notebook verification passed.', flush=True)


if __name__ == '__main__':
    main()
