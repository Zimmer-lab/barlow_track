---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a2177b-f1ad-76cf-be63-8f2dd050528a
status: done
priority: normal
dateCreated: 2026-11-26T11:52:08+01:00
dateModified: 2026-11-26T11:52:08+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

In frames 1314 and 1316 the click for identity 002 lies on the upper peak. In the intervening frame 1315 it lies between two peaks within a single original NeRVE mask. Its StarDist centroid projection changes from 1.5 to 44.2 to 3.7 percent. Only the middle click meets the 30 percent exclusion.

## Method

r261126-10 and r261126-5.11 verify the three frame IDs against the saved per-click table and the raw mask labels under the click. Each crop is centered on the midpoint of the two mask centroids. The proposed starred result is 98,313/105,175 for BarlowTrack on StarDist.

## Caveats

This deliberately selected example illustrates a reassignment ambiguity. The positive tail is asymmetric, and the four-component crossover provides model-dependent support for rounding to 30 percent. Neither estimates the fraction of truly incorrect identities.
