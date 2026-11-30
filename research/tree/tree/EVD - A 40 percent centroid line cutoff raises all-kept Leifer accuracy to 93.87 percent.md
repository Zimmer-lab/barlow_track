---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a21381-fbb7-7cb5-a6a6-f9dd874b4c46
status: done
priority: normal
dateCreated: 2026-11-25T17:20:15+01:00
dateModified: 2026-11-25T17:20:15+01:00
confidence: high
completedDate: 2026-11-25
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

With trial 59 replicate 1 on worm 1, excluding all assigned clicks projecting at least 40% along the centroid line removes 6,452 clicks, including 2,518 errors. The all-kept score rises from 106,307/115,507 (92.04%) to 102,373/109,055 (93.87%). Restricting exclusion to the 40–60% band gives 93.51%. Applying the ≥40% cutoff to the intensity-peak line in just the 187 image-search candidates gives 92.11%.

## Method

r261125-4.5. Fixed track identities; validate geometry against sd_strict_status.npz and retain all 2,511 off-mask clicks in the denominator. Also tested centroid-line cutoffs of 20%, 25%, 30%, 35%, 45% and 50%. r261125-4.6 assembled the draft with verified coincidence, shared StarDist mask and off-mask examples and the four reviewed boundary cases. r261125-4.7 inspected additional shared-mask candidates during figure development. Figure S3 is inserted in the local paper source and referenced from Methods and the R3.W5 response.

## Caveats

The accuracy curve is a sensitivity analysis on one training replicate. No automatic cutoff has been adopted. The two line histograms describe different populations, and tracker agreement was not used for exclusion.
