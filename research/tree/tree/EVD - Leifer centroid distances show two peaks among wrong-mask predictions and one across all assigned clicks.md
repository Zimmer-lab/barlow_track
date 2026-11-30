---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a2136e-ddf2-71a8-ba43-c5a8825e9a09
status: done
priority: normal
dateCreated: 2026-11-25T16:59:22+01:00
dateModified: 2026-11-25T16:59:22+01:00
confidence: high
completedDate: 2026-11-25
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

All 112,996 strict assigned clicks have a single dominant click-to-assigned-centroid distance peak near 0.35 µm. The 5,794 trial 59 wrong-mask predictions show peaks near 0.46 and 1.59 µm under 0.1 µm smoothing, with substantial overlap. The pooled distribution of the nearer/farther centroid distance ratio has a high-ratio tail without a separate near-equal-distance peak. No population-wide natural midpoint exclusion threshold emerged.

## Method

Runs r261125-5.3, r261125-3.3 and r261125-3.4. Original A2 manual click coordinates and strict StarDist assignments. Nearest competing centroid among all other detections. Diagnostics on the chosen wrong mask use its own centroid. Histogram modes checked at Gaussian widths 0.055, 0.1, 0.15 and 0.2 µm. No tracking outcome enters candidate selection. Median distance to the nearest other mask surface across assigned clicks is 1.64 µm and 20.70% are within 1 µm. Among 3,910 wrong-mask cases within 1 µm of the chosen mask, only 553 have distances to the assigned and chosen centroids within 10% by ratio, 1,388 are within 0.5 µm of their midpoint, and 429 satisfy both.

Three-dimensional geometry identifies 623 review candidates at ratio ≥0.9, midpoint distance ≤0.5 µm, and any different mask within one lateral voxel (0.3226 µm). Excluding those would remove 318 scored errors and 305 correct points, raising all-kept accuracy from 92.04% to 92.27%. Store this as a review list only. Separately inspected examples from a broader image search include neuron_023 frames 1036 and 1289, neuron_002 frame 1315, and neuron_051 frame 1179. Two red peaks on the same optical slice, one per StarDist mask, lie inside one connected component of an original NeRVE detection. Clicks lie 50–52% along the line between peaks. Record those four in the image-reviewed exclusion CSV. Three scored correct and one scored wrong. All four fall outside the tighter geometric shortlist.

## Caveats

One recording and replicate. The figures intentionally select visually clear examples, with no prevalence inference. The component containing both peaks does not establish which nucleus the annotator intended. Distinct centroids and intensity maxima can be offset. The reviewed exclusions are a separate table from the scored reference.
