---
nodeTypeId: node_ygg_source
nodeInstanceId: 01a216fe-b3c1-7734-a462-d8b778f7cf2f
status: open
priority: normal
dateCreated: 2026-11-26T09:35:20+01:00
dateModified: 2026-11-26T09:35:20+01:00
run: barlow_track@29017c8:barlow_track/scripts/project_reanalysis/score_leifer_methods.py
figures:
  - barlow_track@29017c8:docs/paper/leifer_supplement.pdf
projects:
  - "[[barlowtrack]]"
---

Score the released detection tracks, fDNC and fixed BarlowTrack tracks on both their native and common retained clicks. The matching is computed on each full reference and held fixed under exclusions. The released NeRVE detection tracker uses pointStatsNew identities. The separate row with consensus-only points is an alternative. Exact numerators and denominators are in barlow_track@29017c8:docs/paper/leifer_method_thresholds.csv.
