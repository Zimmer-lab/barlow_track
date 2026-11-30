---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a2174b-7e7a-7f76-b5d3-9c3e10bbdee9
status: done
priority: normal
dateCreated: 2026-11-26T10:59:13+01:00
dateModified: 2026-11-26T10:59:13+01:00
confidence: high
completedDate: 2026-11-26
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

In the 1 µm coincidence exclusion, 774/804 clicks share their nearest click's StarDist mask. In the 1–1.5 µm band 549/741 share and 138/741 are distinctly masked. At spacing cutoffs of 0.5, 1, and 1.5 µm, with four visually reviewed midpoint clicks excluded, BarlowTrack base on StarDist scores 89.48%, 89.89%, and 90.33%. With 1 µm fixed, automatically excluding all midpoint projections ≥40% yields 92.51%. At ≥25% it yields 93.79% and excludes 9,548 additional clicks. At 25%, reflecting each click offset around the assigned centroid and selecting the closest competitor anew still produces 5,136 candidates. Symmetry alone does not identify unreliable annotations.

The 115,704 noncoincident on-mask clicks are eligible for projection and 2,511 off-mask clicks remain in the evaluation. F uses all 119,019 or 118,211 reviewed clicks. Within the reviewed cohort 112,998 are uniquely assigned, 2,702 are shared-mask misses, and 2,511 off-mask misses. Restricting the reviewed denominator to assignable clicks moves native NeRVE from 79.83% to 88.57%, and fDNC on StarDist from 78.48% to 82.10%, holding the predictions and numerator fixed.

## Method

r261126-7.2, r261126-5.6 and r261126-4.8. Yu et al. (2021) Figure 3C used 1,513 test-template pairs, with accuracy averaged over pairs using manual ground-truth matches common to test and template. In our local archive there are 1,372 test clouds. We checked all other 1,371 volumes for each of five evenly spaced templates with Yu's normalized points and checkpoint, their Hungarian assignment with five outlier columns and full NeRVE trackIdx. Mean pair accuracy varied from 76.27% to 85.82% for NeRVE and from 67.90% to 82.90% for fDNC. These ranges bracket 82.9% and 79.1%, respectively. r261126-5.7 and its proof revision produced the portrait figure.

## Caveats

The original template was not verified and the archived frame set differs from the paper. No exact score reproduction or unique causal decomposition is claimed. The four image examples were selected for review. They do not estimate the fraction of incorrect annotations in any threshold bin. Remaining shared assignments are conservatively scored as misses.
