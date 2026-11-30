---
nodeTypeId: node_ygg_evidence
nodeInstanceId: 01a21374-fa28-73c7-8ec0-bf4a23eea830
status: done
priority: normal
dateCreated: 2026-11-25T17:06:03+01:00
dateModified: 2026-11-25T17:06:03+01:00
confidence: high
completedDate: 2026-11-25
outcome: succeeded
projects:
  - "[[barlowtrack]]"
---

## Conclusion

The median of all 112,996 assigned clicks falls 3.73% along the 3D axis from the assigned centroid to the competing StarDist centroid nearest the click. The histogram has a main peak near 0% and a thinning tail through 50%. The 45–55% band contains 2,815 clicks (2.49%). The four reviewed examples project to 44.2–53.3% on this axis and 49.8–52.3% on the two red intensity peaks' axis in the click plane.

## Method

Run r261125-3.5. The metric equals 100 times (click minus assigned centroid) dotted with (rival minus assigned centroid) divided by the squared centroid separation, in physical 3D units. Verified against a direct calculation using NWB click coordinates and the segmentation metadata for all assigned clicks. The figure also shows the 2D peak-line histogram for the 187 candidates in the earlier image search and marks the four reviewed examples. Updated supplement draft docs/paper/leifer_midpoint_audit.pdf, plotting change in barlow_track/scripts/project_reanalysis/plot_click_midpoints.py in this worktree.

## Caveats

The centroid projection measures axial position only. A projected midpoint can be off the line. The 187 peak pairs were preselected for geometry, two detectable peaks, and a shared NeRVE mask. One recording.
