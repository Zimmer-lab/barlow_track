---
nodeTypeId: node_ygg_source
nodeInstanceId: 01a2174b-7dc2-7df7-923d-097afdc6b518
status: open
priority: normal
dateCreated: 2026-11-26T10:59:13+01:00
dateModified: 2026-11-26T10:59:13+01:00
run: barlow_track@5e482fc:barlow_track/scripts/project_reanalysis/leifer_cutoff_diagnostics.py
figures:
  - barlow_track@5e482fc:docs/paper/leifer_supplement_page.pdf
projects:
  - "[[barlowtrack]]"
---

The cutoff sensitivity tables and published protocol check are in docs/paper at the same commit. leifer_pairwise_check.py reads the local Yu data and uses their released pretrained model, point clouds, and NeRVE trackIdx. Yu et al. (2021), Figure 3C and Table 3, doi:10.7554/eLife.66410.
