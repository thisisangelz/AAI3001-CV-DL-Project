# Validation of the supplied notebook

The notebook's 17 code cells were executed top to bottom in a fresh Python
namespace with the standard-library runner. Optional decoded-media/perceptual
cells were left disabled; this was not a Jupyter UI or pixel-alignment test.

Two independent full builds of the actual extracted sources produced build ID
`778e6970fef65acc798c577791daf3608fd1daaf29a23978c146dcce4df8dca6`.
All 28 payload files, including SQLite, CSV and JSON, matched byte for byte.
The checksum manifest also matched. All source input fingerprints were identical
between the builds, and the builder writes no files into the source directories.

| Item | Count |
|---|---:|
| Videos | 1,543 |
| Explicit native annotation frames | 338,627 |
| Preserved active box annotations | 390,325 |
| Appearance tracklets | 2,483 |
| Time-sampled candidate windows | 84,156 |
| Geometry-supported windows | 78,356 |
| Native-behavior eligible windows | 78,352 |
| Common-motion eligible windows | 53,120 |

The provided ChimpACT partitions remain 120/18/25 videos. PanAf remains
301/25/33. The new ChimpBehave assignment has 40/5/5 parent recordings containing
851/80/90 segments. All seven ChimpBehave classes retain supported windows in
each partition. Known recording/exact-duplicate/verified-related components have
zero cross-split overlap. Unknown PanAf event relationships remain unresolved.

All 1,543 timing tables were checked. Six PanAf videos contain initial empty
edits; they are handled without adding fake annotation frames. Actual decoded
alignment still needs the optional review step. ChimpACT numeric-ID collisions
remain preserved as separate UUID tracks rather than deleted boxes.

There are native behavior windows in all 163 ChimpACT videos, 877 of 1,021
ChimpBehave segments and 357 of 359 PanAf videos. Excluded windows do not remove
the original boxes/labels from the master. Reports include per-class candidate,
excluded and supported window counts, not just whole-video durations.

Some fine behavior classes still have very limited independent held-out support.
For example, ChimpBehave running has six validation and three test windows, each
in one recording; climbing down has three in each held-out split. Positive class
coverage must not be confused with a statistically strong benchmark. The eleven
supported ChimpACT core classes remain present after window construction.

Nine regression tests pass, covering native/motion masks, the FPS/target-slot
convention, B-frame presentation order and empty lead-ins, track boundaries and
gaps, clipping, deleted-box coverage quarantine, complete synthetic rebuild byte
identity, frozen correction revisions, source protection, stale corrections and
failure of known related events crossing protected splits.

Initial alignment/full-scene approvals remain false. No training or model test
inference was performed. Before training, inspect decoded overlays/crop strips,
record justified approvals, and rebuild. PanAf event/site claims require further
metadata/screening. See the notebook and `inputs/ANNOTATION_INPUTS.md`.
