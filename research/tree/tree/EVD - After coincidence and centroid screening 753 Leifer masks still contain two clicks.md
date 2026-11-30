---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a21735-f550-7223-8f2a-e002ed428374
status: done
priority: normal
dateCreated: 2026-11-26T10:35:41+01:00
dateModified: 2026-11-26T10:35:41+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

All 119,019 clicks include 3,484 in shared StarDist masks. After removing the 804 clicks within 1 µm of another identity and four image-reviewed midpoint clicks, 2,702 clicks remain in 1,347 shared masks. The broad alternative removes all 7,086 noncoincident on-mask clicks with signed centroid projection ≥40% and leaves 1,506 clicks in 753 shared masks. Among the previous 2,708 shared clicks, 634 pass the projection criterion and 568 become sole claimants. A 2 µm spacing threshold would remove 1,292 additional clicks from that previous group; the histogram offers no validation for it.

## Method

r261126-5.2 and r261126-3 compute the two cohorts, fixed identity matches, and a spatial transfer of released NeRVE tracking identities onto StarDist by nearest contained detection centroid. All-click and reviewed accuracies using identical denominators are 79.41% and 79.83% (NeRVE native), 79.57% and 80.10% (transferred), and 89.29% and 89.89% (BarlowTrack base on StarDist). r261126-5.3 evaluates two spatially distinct 3D maxima in one StarDist mask, each in the separate original detections hit by the clicks. Of 753 residual masks, 35 contain the two original centers, three of the 35 have two local maxima, and their relative dips are 3–12%. Before the broad screen, 5/98 candidate masks meet a descriptive 20% dip criterion. r261126-5.5 verifies the portrait figure at the paper text width with the caption.

## Caveats

Two peaks or two original detections do not establish two neuronal identities. This candidate search misses merges lacking two original detections and optically unresolved peaks; rates are not prevalence. Only four image-reviewed midpoint cases were excluded for the primary comparison. The broad centroid cutoff also screens out image-supported candidate merges. The NeRVE transfer never re-estimates tracks from new detections. The MATLAB runtime is unavailable here.
