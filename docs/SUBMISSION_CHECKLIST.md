# README consolidation and submission checks

[README](../README.md) · [Reproduction](REPRODUCIBILITY.md) · [Evidence](PROJECT_EVIDENCE.md)

This is the draft's unresolved-work list, not a claim that all checks are complete.

## Team confirmation

- [x] Cloud URL and read-only homepage/health/model-list access checked: https://yanggss-cvdl.hf.space/.
- [ ] Record a current real upload-to-export example; the documentation check did not start inference.
- [ ] Record deployed commit, registry and immutable asset revision/hashes. Live names differ from checked-in entries. The team confirms MobileNet 2 is appearance-plus-overlap and Grounding DINO is not deployed. Retain E04 as the report baseline; record exact Fast/RF-DETR checkpoint mappings and binary hashes.
- [ ] `TODO_VERIFY_ASSET_DOWNLOAD_LOCATION`: provide authorised weights, configs and example input, without embedding credentials.
- [ ] `TODO_VERIFY_LOCAL_INFERENCE_HELPER`: restore/update missing `notebooks/predict_privi_raw_video.py` and supporting imports, preserving provenance. Cloud staging uses a pinned historical source separately.
- [ ] `TODO_VERIFY_WITH_TEAM`: fill names/responsibilities; joint feasibility remains joint. Contributions are deliverables, not commit/line percentages.
- [ ] Confirm bibliography, data/weight terms and project licence.

## After organisation

- [ ] Update relative links, repository map, registries and notebook run constants.
- [ ] Recover LFS objects for five early pointer notebooks and review moved-path attributes.
- [ ] Prioritise directly linked notebooks: scope, label/schema status, dataset/population, thresholds, matching control, completed outputs and honest conclusions. Do not rerun every exploratory file for cosmetic consistency.
- [ ] Retain compact evidence instead of all caches/archives; review media rights and private paths.
- [ ] Run a value-redacting credential scan on staged text/notebook outputs. Remove real embedded credentials without printing them. Working-tree cleanup does not erase Git history; rotate anything previously exposed.
- [ ] Recheck current guides. Archive notices distinguish old commands/features from current setup.

## Final verification

- [ ] Clean local install and asset placement.
- [ ] Startup, upload/playback, real inference for each advertised profile, timeline, persistence and CSV export.
- [ ] Confirm cadence, caps, crops and smoothing in a new run; old saved runs retain old settings.
- [ ] Verify cloud health/config plus real inference with asset hashes; Docker or health alone is insufficient.
- [ ] Keep annotated-crop component scores separate from full predicted-track evaluation.
- [ ] Review smoothing's trade-off: reduced flicker but worse main-model test macro-F1. Any new policy should be evaluated on development data, not tuned repeatedly on the displayed test.

The [verification record](readme_support/verification.json) records checks performed during README work and should be refreshed after final integration.
