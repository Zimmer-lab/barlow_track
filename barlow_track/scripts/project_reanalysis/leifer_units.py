"""Leifer worm 1 voxel size: the single definition for every Leifer click, ground-truth and diagnostic script.

Nguyen et al. 2016 give 4000 px/mm for the high-magnification camera (arXiv 1501.03463, Table 1), i.e. 0.25 um per
pixel, and z planes 1.5-1.6 um apart (PNAS); the NWB re-export does not resample, so a voxel is one camera pixel by
one plane. Until 2026-12-11 the scripts used the Zimmer xy size (0.3226 um) that had been copied into the Leifer NWB
metadata; LEIFER_XY_UM_BEFORE_2026_12_11 keeps that value only for reproducing earlier tables.

Scope: click rules, ground truth and their diagnostics. The tracker's own Leifer settings (the ViSNet z_scale of
4.65 in the trained configs, the project's physical_units) are untouched: changing them would mean retraining.

    from barlow_track.scripts.project_reanalysis.leifer_units import LEIFER_ZXY_UM, LEIFER_XYZ_UM, LEIFER_XY_UM
"""
import numpy as np

LEIFER_XY_UM = 0.25
LEIFER_Z_UM = 1.5
LEIFER_ZXY_UM = np.array([LEIFER_Z_UM, LEIFER_XY_UM, LEIFER_XY_UM])  # z, x, y (wbfm volumes, StarDist masks)
LEIFER_XYZ_UM = np.array([LEIFER_XY_UM, LEIFER_XY_UM, LEIFER_Z_UM])  # x, y, z (NWB image layout)

LEIFER_XY_UM_BEFORE_2026_12_11 = 0.3226
