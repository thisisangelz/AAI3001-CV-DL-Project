"""CPU-only confidence extensions; preserve the frozen detector training helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detector_benchmark as bench


BASE_THRESHOLDS = tuple(i / 20 for i in range(1, 20))
EXTRA_THRESHOLDS = (.96, .97, .98, .99, .995, .999, .9999, 1.)


def extend_sweep(analysis_root, key, records, *, prediction_cache_path, checkpoint_sha256):
    """Extend a freshly scored base sweep using its validated prediction records.

    The caller supplies records from the given cache, checked by detector_compat.
    Cache bytes, checkpoint and metric implementation identify the extra counts.
    Reopening reuses those counts; no model construction or inference is needed.
    """
    directory = Path(analysis_root) / 'models' / key
    sweep_path = directory / 'confidence_sweep.csv'
    base = pd.read_csv(sweep_path)
    base = base.loc[base.threshold.round(10).isin(BASE_THRESHOLDS)].copy()
    bench.require(len(base) == len(BASE_THRESHOLDS), 'Incomplete original confidence grid')
    identity = dict(schema=1, checkpoint_sha256=checkpoint_sha256,
        prediction_cache_sha256=bench.rf.file_hash(prediction_cache_path),
        sample_ids_sha256=bench.rf.digest([r['sample_id'] for r in records]),
        thresholds=list(EXTRA_THRESHOLDS), helper_sha256=bench.rf.file_hash(__file__),
        metric_sha256={name: bench.rf.file_hash(Path(__file__).with_name(name + '.py'))
                       for name in ('comparison', 'detection')})
    extension_path = directory / 'confidence_sweep_extension.json'
    saved = json.loads(extension_path.read_text(encoding='utf-8')) if extension_path.is_file() else None
    if saved is None or saved['identity'] != identity:
        sources = {s: [r for r in records if r['source_id'] == s]
                   for s in sorted({r['source_id'] for r in records})}
        rows, source_rows = [], []
        for threshold in EXTRA_THRESHOLDS:
            per = [dict(source=source, **bench.detection_counts(group, threshold))
                   for source, group in sources.items()]
            source_rows.extend(per)
            rows.append(dict(threshold=threshold,
                macro_recall=float(np.mean([r['recall50'] for r in per])),
                macro_F1=float(np.mean([r['F1_50'] for r in per])),
                macro_FP_per_frame=float(np.mean([r['FP_per_frame'] for r in per]))))
        saved = dict(identity=identity, rows=rows, per_source=source_rows,
                     protocol='Original 0.05:0.05:0.95 grid plus common high-confidence extension; IoU>=0.5')
        bench.atomic_json(saved, extension_path)
    result = pd.concat([base, pd.DataFrame(saved['rows'])], ignore_index=True).sort_values('threshold')
    bench.require(not result.threshold.duplicated().any(), 'Duplicate confidence threshold')
    result.to_csv(sweep_path, index=False)
    return result


def operating_points(analysis_root, keys, *, fp_budget=.2):
    """Display the actual FP/frame beside the selected recall and threshold."""
    rows = []
    for key in keys:
        frame = pd.read_csv(Path(analysis_root) / 'models' / key / 'confidence_sweep.csv')
        allowed = frame.loc[frame.macro_FP_per_frame <= fp_budget]
        selected = allowed.sort_values(['macro_recall', 'threshold'], ascending=[False, True])
        row = dict(model=key, FP_budget=fp_budget, selected_threshold=np.nan,
                   macro_recall_percent=np.nan, actual_macro_FP_per_frame=np.nan)
        if len(selected):
            best = selected.iloc[0]
            row.update(selected_threshold=float(best.threshold),
                       macro_recall_percent=float(best.macro_recall) * 100,
                       actual_macro_FP_per_frame=float(best.macro_FP_per_frame))
        rows.append(row)
    return pd.DataFrame(rows)
