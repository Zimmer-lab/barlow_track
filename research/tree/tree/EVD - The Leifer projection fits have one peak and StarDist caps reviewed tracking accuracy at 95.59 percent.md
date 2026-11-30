---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a21760-8732-7f82-a3ec-a788ca66da34
status: done
priority: normal
dateCreated: 2026-11-26T11:22:11+01:00
dateModified: 2026-11-26T11:22:11+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

All two- through four-component fits have one density maximum among 115,704 noncoincident on-mask clicks. Equal posterior membership of the highest-mean component occurs at 12.70, 23.69 and 29.42 percent respectively. Thresholds of 12.70, 25 and 40 percent would remove another 30,301, 16,634 and 7,086 clicks after the 804 coincidences. BarlowTrack on StarDist would score 94.28, 93.79 and 92.51 percent. The reviewed evaluation removes just four additional clicks and scores 106,259/118,211 (89.89 percent), with a uniquely assignable ceiling of 95.59 percent. The native-mask ceiling is 90.13 percent after review and 89.90 percent on all clicks. Under all-click scoring, native NeRVE and fDNC score 88.33 and 80.39 percent of the uniquely assignable subset.

## Method

r261126-5.8 fit Gaussian mixtures with three initializations each. Four chronological blocks gave two-component crossovers from 12.43 to 13.29 percent. r261126-4.9 recomputed mask occupancy and scores for each threshold holding tracker outputs fixed. r261126-3.2, r261126-5.9 and r261126-4.10 rendered the figure and final proof.

## Caveats

Only four selected midpoint examples have verified exclusion decisions. The mixture models use geometry alone and cannot establish annotation error rates. The five local template-pair reconstructions bracket the published values for both methods. The original reference volume was not established and the local release contains fewer test volumes.
