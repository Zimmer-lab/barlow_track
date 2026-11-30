---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a2135d-5a8c-7c29-b048-0bd33b6ee486
status: done
priority: normal
dateCreated: 2026-11-25T16:40:14+01:00
dateModified: 2026-11-25T16:40:14+01:00
confidence: high
completedDate: 2026-11-25
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

The median error in an assigned trial 59 click is 0.6145 µm from the reference mask surface, at the 11th percentile of all assigned clicks. Median depth for correct clicks is 1.4258 µm. Excluding the closest 0.1%, 1%, 5% or 10% (113, 1,130, 5,650 or 11,300 additional clicks) removes 46, 549, 2,106 or 3,181 errors. All-kept accuracy goes from 92.04% to 92.07%, 92.44%, 93.54% or 94.22%. A second mask lies within 0.3226 µm of 5,244 assigned clicks, including 2,016 errors and 3,228 correct assignments. Dropping this set gives 93.49%.

Among 115,507 retained clicks, 106,307 score correctly, 2,511 have no reference detection, 895 have a reference detection but no matched prediction, and 5,794 have a different predicted mask. For 243 mismatches the predicted mask was assigned to another annotated neuron. For 5,551 it had no strict reference assignment in that frame.

## Method

Runs r261125-5.2 and r261125-4.4. Leifer A2 NWB, StarDist masks, sd_strict_status.npz, shared trial 59 replicate 1 tracks_v2 pred_matched. Physical Euclidean distances from fractional manual clicks to the nearest voxel box outside the reference mask and the nearest box of a second nonzero mask. Z, x, y spacing 1.5, 0.3226, 0.3226 µm. Quantiles over the 112,996 assigned clicks. Distances cap at 4 µm. Fixed neuron matching for exclusion sensitivity, keep every segmentation miss.

## Caveats

One replicate, one recording. The subvoxel distances describe the stored click and digital mask geometry. The prevalence of genuinely ambiguous or wrong-identity clicks still requires manual assessment.
