---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a217f3-7131-7ae3-9c8c-b8b551350482
status: done
priority: normal
dateCreated: 2026-11-26T14:02:39+01:00
dateModified: 2026-11-26T14:02:39+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

In worm 1, 96,879 clicks with matched volumes across 78 manual identities give Spearman rho 0.0063 between the StarDist centroid-line score and within-identity standardized original NeRVE mask volume. Relative to the average of both adjacent frames, 410/7,203 clicks at or above 30% and 2,099/69,135 below 30% show an increase of at least two temporal standard deviations (5.69% and 3.04%). Median changes are −0.031 and 0.000 SD, respectively. Identity 002 in frames 1314–1316 has volumes of 21.7, 63.2 and 18.1 cubic micrometers.

## Method

r261126-4.15 and r261126-3.3. Use the original NeRVE label at the click voxel, compute its full 3D mask volume, and standardize within each manual identity across all its frames with valid original masks. Pair this with the existing signed, physically scaled StarDist projection after the 1 micrometer coincidence exclusion. Neighbor differences require both immediately adjacent frames of the same identity. All samples are from one recording.

## Caveats

18,824 panel-D clicks have no containing original NeRVE mask. One additional click has no estimable within-identity variance. Repeated clicks are observations within trajectories. The displayed near-threshold examples illustrate the geometry and do not estimate the error rate.
