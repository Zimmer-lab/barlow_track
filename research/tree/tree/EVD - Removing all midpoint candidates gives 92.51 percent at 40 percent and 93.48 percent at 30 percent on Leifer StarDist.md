---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a2176b-6c99-76e4-a90b-620454123749
status: done
priority: normal
dateCreated: 2026-11-26T11:34:05+01:00
dateModified: 2026-11-26T11:34:05+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

After removing 804 coincidences, the primary 40 percent rule excludes 7,086 additional clicks and BarlowTrack scores 102,803/111,129 on StarDist (92.51 percent, ceiling 96.39). The alternative 30 percent rule excludes 13,040 and yields 98,313/105,175 (93.48 percent, ceiling 96.71).

## Method

r261126-5.10 and r261126-4.11 use the same pooled cohort for every mask-based method, recompute StarDist occupancy after exclusions and check scores and ceilings against the integer denominators. At 40 percent, 107,112 clicks occupy unique StarDist masks, 1,506 share a mask, and 2,511 fall outside masks. At 30 percent the counts are 101,718, 946 and 2,511.

## Caveats

The 40 percent rule operationally excludes geometrically ambiguous assignments. The four selected images illustrate the category and do not estimate its annotation-error rate. Off-mask clicks have no centroid projection and count as segmentation misses.
