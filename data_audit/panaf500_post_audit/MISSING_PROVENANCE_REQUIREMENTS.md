# Missing recording provenance — HIGH / UNASSESSABLE

No verified camera/site/deployment/event mapping or capture start/end timestamps were established by the native metadata or this targeted investigation. Source-video IDs are the only verified recording-file keys. Track IDs remain video-local, not biological identities. The following information must be requested from the dataset owners; this table is a requirement, not a claim it is present locally.

| Needed field | Question it would help answer |
|---|---|
| Stable camera ID, including replacements/reset history | Whether training and evaluation share a physical camera; unseen-camera generalisation |
| Site/location and station mapping | Whether backgrounds/locations cross split roles; unseen-location generalisation |
| Deployment ID and start/end intervals | Whether the same camera deployment/context crosses splits |
| Original recording/event ID and segment-parent ID | Whether clips are overlapping cuts of one source recording or the same animal event |
| Verified capture start/end timestamps, timezone, precision and clock calibration | Overlapping/adjacent recordings, temporal distance, and source-clock reliability |
| Sequence relationships and clip start/end offsets in the parent recording | Whether neighboring clips are repeated/adjacent views of one sequence |
| Native split assignment rationale/version | What independence the original train/validation/test protocol was intended to provide |

Bushnell branding is not unique camera identity. Burned-in clocks may be inaccurate, reset, unsynchronized or shared by different devices; timezone and date correctness are unknown. pHash and matching scenery support manual investigation only. Do not build camera-, site-, event-, clock- or pHash-derived groups/splits from them. Continue using the unchanged native train/validation/test roles with camera/site/event independence explicitly UNKNOWN. Source-video-grouped cross-validation, if separately approved later, is a weaker OOF fallback and not proof of unseen-camera evaluation. No new split or grouping table was created.
