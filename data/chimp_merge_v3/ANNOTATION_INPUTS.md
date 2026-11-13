# Versioned build inputs

In v3, the reviewed PanAf CSV and the decoded condition measurements/previews are
additional immutable, fingerprinted inputs. Their scope and regeneration method
are described in the main README. Background-group approvals are already included;
they do not set the separate alignment/full-scene approvals below. Four empty
ChimpACT action lists remain unknown and do not block split creation.

Keep these small inputs with the notebook. They are read afresh on every build.
Do not edit generated tables as a substitute for these inputs.

## Corrections

`corrections.json` contains `schema_version: 1` and an ordered `patches` list.
Every patch requires a unique `patch_id`, `video_uid`, `status: "approved"`,
`author`, `reason`, and `base_annotation_sha256` from the videos table.

- `update_instance`: supply `instance_uid`, `expected` old field values and
  `changes`. Every changed field needs its expected value. Allowed fields are
  `bbox_xyxy`, `native_labels`, `track_local_id`, `native_identity`, `keypoints`
  and `visibility`.
- `add_instance`: supply a stable `instance_key`, zero-based `frame_index`,
  `bbox_xyxy`, `native_labels`, and a justified `track_local_id` or null. A new
  frame initially has unknown coverage until explicitly reviewed.
- `delete_instance`: supply `instance_uid` and nonempty `expected` old fields.
  Its original information remains as a tombstone. The frame is quarantined
  unless `frame_complete_after_edit: true` is explicitly justified.
- `set_frame_coverage`: supply `frame_index`, `expected_scope`, and `scope`
  (`full_scene_reviewed`, `focal_only` or `unknown`). Optional `explicit_empty`
  must agree with the remaining active boxes.

Correction `bbox_xyxy` values refer to effective **unclipped** coordinates;
read `effective_unclipped_bbox_json` from the instances table for expected old
values. Native `raw_bbox_json` and `raw_bbox_format` are retained independently;
`bbox_xyxy_json` is the clipped canonical box. Native label lists follow the
source vocabulary, not model-output indices. ChimpACT appearance track IDs are
UUIDs; numeric biological identity is a separate field. Do not assign one track
ID to two chimp boxes in the same frame.

The notebook displays a real record's label-edit template without applying it.
Stale base hashes or old values fail rather than silently editing another row.
Do not place unreviewed draft patches in the active file.

## Reviews

`reviews.json` has `sources`, `videos` and `frames` dictionaries. The latter two
are keyed by canonical video_uid/frame_uid. Allowed boolean approvals are
`alignment_approved` and `full_scene_approved`; specific entries override broad
ones. Initially every source approval is false.

Approve alignment after decoded overlays/crop sequences validate the adapter's
regime. Approve full-scene use only where relevant animals are comprehensively
boxed. ChimpBehave focal frames additionally require an explicit reviewed
full-scene coverage correction; a global approval cannot change focal scope.
Reviewing one example does not establish exhaustive label correctness.

## Related videos and frozen splits

`related_videos.json` contains `schema_version: 1`, `links: []` and an explicit
`panaf_event_screening_complete` flag. A verified link has `videos: [video_uid,
...]`, `reason` and `reviewer`. It joins whole source recording groups. Thumbnail
similarity is a candidate, not sufficient evidence to insert an automatic link.

The first build creates `split_manifest.json`. Retain it unchanged for normal
annotation revisions. New groups or cross-split related components fail for an
explicit protocol decision. Never delete/recreate it to improve test scores or
manufacture support for rare classes.
