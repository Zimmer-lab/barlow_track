---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a216fe-f32f-7e24-b9ae-928b8d2f1d4e
status: done
priority: normal
dateCreated: 2026-11-26T09:35:36+01:00
dateModified: 2026-11-26T09:35:36+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

Released NeRVE tracks 93,305/115,507 (80.78%) of the same worm 1 clicks as BarlowTrack at baseline and 89,481/109,055 (82.05%) after removing 6,452 clicks at or above 40% of the centroid line. BarlowTrack trial 59 replicate 1 goes from 92.04% to 93.87%. On its native denominator NeRVE goes from 94,371/118,215 (79.83%) to 90,547/111,763 (81.02%). The native NeRVE reference retains the 2,708 shared-StarDist-mask clicks. Treating all 2,708 as failures for BarlowTrack gives 89.93% before the cutoff and 91.60% after.

## Method

r261126-4.2 scored the released NeRVE track IDs, the same BarlowTrack base model with each native segmentation, fDNC on StarDist, and trial 59 on StarDist. r261126-5 measured 3D inter-click spacing. In frames 1324 to 1326, neurons 002 and 046 hit StarDist IDs 27/71, 42/42 and 19/18. NeRVE assigns both separately throughout. At frame 1325 another StarDist mask (47) still covers the neighboring peak. For 390/2,708 excluded shared-mask clicks the nearest partner occupies a different original detection, for 1,129 both occupy the same released detection, and for 1,189 one or both fall outside a released detection.

## Caveats

The cause of a shared assignment cannot be adjudicated from the mask labels alone. The 40% threshold and counting all shared masks as failures are sensitivity analyses. The supplement is a standalone draft, barlow_track@29017c8:docs/paper/leifer_supplement.pdf. The manuscript and reviewer-response insertions recorded on November 25 were undone on November 26.
