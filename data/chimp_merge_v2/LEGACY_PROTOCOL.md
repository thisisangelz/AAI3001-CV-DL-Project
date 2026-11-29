# Chimp Merge v2

> **Scope:** Historical v2 builder protocol, retained for old run provenance. New project work uses chimp_merge_v3; do not substitute v2 assignments for a pinned v3 experiment. [Project overview](../../README.md).

Open **build_merged_dataset.ipynb** and run its cells in order. The canonical
builder uses Python's standard library; optional decoded review uses PyAV and
Pillow. No cell installs packages or downloads data automatically.

The notebook records the design decisions, editable configuration, annotation
correction workflow, build, integrity checks, frozen splits, class support,
temporal crops, optional visual review and independent byte-rebuild check.

Implementation is kept in readable Python modules beside the notebook:

- `merge_core.py`: native adapters, original/corrected annotations, label masks,
  presentation-time sampling and supported track-union crops.
- `merge_build.py`: read-only discovery/fingerprints, SQLite master index,
  constrained recording splits, deterministic exports and saved-release checks.
- `review_tools.py`: optional decoded box overlays, crop contact sheets and
  perceptual candidate screening. Reviews never automatically change labels.
- `test_merge_builder.py`: structural regression checks, including a complete
  synthetic rebuild, frozen annotation revisions and source protection.

All generated files stay here. The three source directories are read-only.
The builder does not read the former merged dataset or notebooks. Existing ZIP
metadata is copied selectively under `references/`; media is never duplicated.

The first build freezes `inputs/split_manifest.json`. Commit/retain it alongside
`inputs/corrections.json`, `inputs/reviews.json` and `inputs/related_videos.json`.
Do not delete the split manifest to rebalance classes after inspecting results.
Annotation changes reuse existing assignments. Group inventory/relationship
changes require an explicitly reviewed protocol change.

Canonical releases live at `builds/<build_id>/`; `CURRENT.json` points to the
selected one. Each release has a SQLite master, CSV tables/views, task metadata,
reports, source/code/config fingerprints and checksums. A full fresh rebuild is
compared byte for byte before an existing release is reused. No build timestamps,
machine-specific absolute paths or mtimes are included. SQLite byte identity also
requires the recorded SQLite implementation version; CSV/JSON are the portable
canonical exports.

Structural eligibility is distinct from human approval. Initial review inputs
are false: candidate manifests preserve `training_approved`, and the example
consumer respects it by default. Decode/review representative footage and crops
before approving source alignment/full-scene use. PanAf event independence is
still provisional without recording relationships/adequate screening.

From this directory, run structural checks with your Python interpreter:

```sh
python -m unittest -v test_merge_builder.py
```

The tests use tiny sample-table fixtures, not real decoded footage; passing them
does not certify video alignment or annotation completeness.

`run_notebook.py` additionally executes all code cells in a fresh namespace when
Jupyter is unavailable, saving their outputs and formatting captured tables.
The supplied notebook has been run this way, including two independent native
builds with byte-identical results; see `VALIDATION.md`.

Every admitted detector box represents the single category **chimpanzee**;
a detector adapter should assign category index 0 to these boxes. Behavior IDs
must never be reused as detector category IDs. Recording weights are calculated
over candidate task manifests; renormalize after any review/subset filtering.
The full source frames remain available for a later social-context view if the
initial target-union crop removes an interaction partner.
