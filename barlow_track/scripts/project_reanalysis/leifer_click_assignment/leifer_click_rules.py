"""The paper's ground-truth rules for the Leifer worm 1 manual clicks, in one place.

Every manual click of the NWB gets one exclusion reason or none, in this order of precedence:
  corrupted_volume  volumes 78, 405, 945, 1516: no worm signal, one z plane filled with a saturated stripe
                    artifact; the only volumes of the recording with saturated voxels and the only ones without
                    StarDist objects (checked 2026-11-30)
  coincident        another identity's click within 1 um (both clicks; shared_mask_spacing.py nearest_click_um)
  position_screen   at or beyond 30% of the way from the click's StarDist centroid to that centroid's nearest
                    StarDist neighbour (`position`, a click-independent axis; leifer_ambiguity_rules.click_geometry).
                    30% is supported by the image test of leifer_merge_signatures.py (half-way boundary 30.0% at 0.25 um; 32.5% at the old 0.3226 um)
Kept clicks are then scored on StarDist: alone in a mask (assigned), sharing a mask with another kept click
(miss), or outside every mask (miss). Occupancy is recomputed after the exclusions.

The rules depend only on the clicks, the images and the StarDist segmentation, never on tracker output.
leifer_click_cohorts.py imports them for the supplement's cohorts; the command line below writes the rules'
two products from that script's clicks.csv.gz and the base strict status file:

  1. a per-click fate table (docs/paper/leifer_click_fates.csv.gz): t, neuron, reason, fate, and the measures
     the rules use;
  2. <variants>/sd_paper_status.npz (+ _provenance.json) in gt_tracks_from_clicks.py's format, with two more
     codes (excluded_position_screen, excluded_corrupted_volume). Assigned = kept clicks alone in a mask, with
     their StarDist label; shared and off-mask clicks keep the miss codes excluded_merge / missed_no_mask.

Then the GT project <stardist project>_papergt for the benchmark label leifer_stardist_paper
(run_trials_on_all_ground_truth.py DATASETS):
    python barlow_track/scripts/project_reanalysis/leifer_gt/tracks_to_project.py --tracks GT \
        --source_project <stardist project_config.yaml> --status <variants>/sd_paper_status.npz \
        --suffix _papergt --out_name 3-tracking/manual_annotation/gt_sd_paper.h5 --write
Screened clicks are NaN in that GT, so it is scored with --gt_matching gt_valid (the label fixes this; nandist
counts tracking a screened click as an error). eval_accuracy then gives accuracy over assigned clicks, ~0.4 pt
above the supplement's convention (identities matched on the full strict GT, score_saved_tracks.py); the
all-kept accuracy (misses counted) is accuracy over assigned clicks times all_kept_factor in the provenance.

    python .../leifer_click_rules.py --clicks <cohorts>/clicks.csv.gz --base <variants>/sd_strict_status.npz \
        --fates docs/paper/leifer_click_fates.csv.gz --out <variants>/sd_paper_status.npz
"""
import argparse
import datetime
import json
import os
import subprocess

import numpy as np
import pandas as pd

CORRUPTED_VOLUMES = (78, 405, 945, 1516)
COINCIDENT_UM = 1.0
POSITION_CUTOFF = 30.0
UNIQUE, SHARED, OFFMASK, EXCLUDED = 'Unique mask', 'Shared-mask miss', 'Off-mask miss', 'Excluded'
NEW_CODES = dict(excluded_position_screen=6, excluded_corrupted_volume=7)


def exclusion_reason(clicks, cutoff=POSITION_CUTOFF):
    """One reason per click ('' = kept), precedence corrupted_volume > coincident > position_screen."""
    reason = np.full(len(clicks), '', dtype=object)
    reason[(clicks.position >= cutoff).to_numpy()] = 'position_screen'
    reason[(clicks.nearest_click_um < COINCIDENT_UM).to_numpy()] = 'coincident'
    reason[clicks.t.isin(CORRUPTED_VOLUMES).to_numpy()] = 'corrupted_volume'
    return pd.Series(reason, index=clicks.index)


def cohort_fates(clicks, keep):
    """Kept rows with a 'fate' column: alone in a StarDist mask, sharing one with another kept click, or off-mask."""
    kept = clicks.loc[keep].copy()
    hit = kept.sd_label.gt(0)
    shared = hit & kept.duplicated(['t', 'sd_label'], keep=False)
    kept['fate'] = np.select([~hit, shared], [OFFMASK, SHARED], default=UNIQUE)
    return kept


def fate_table(clicks, cutoff=POSITION_CUTOFF):
    reason = exclusion_reason(clicks, cutoff)
    fate = cohort_fates(clicks, reason.eq('')).fate.reindex(clicks.index).fillna(EXCLUDED)
    cols = ['t', 'neuron', 'j', 'sd_label', 'nerve_label', 'nearest_click_um', 'position', 'projection']
    return clicks[cols].assign(reason=reason, fate=fate)


def paper_status(status, label, codes, fates):
    """Status / label arrays of the paper GT from the base strict status file and the fate table."""
    codes = {**codes, **NEW_CODES}
    assert len(set(codes.values())) == len(codes), codes
    t, j = fates.t.to_numpy(), fates.j.to_numpy()
    if len(fates) != int((status != codes['no_click']).sum()) or (status[t, j] == codes['no_click']).any():
        raise ValueError('the fate table and the base status file do not hold the same clicks')
    code = np.select([fates.reason.eq('corrupted_volume'), fates.reason.eq('coincident'),
                      fates.reason.eq('position_screen'), fates.fate.eq(UNIQUE), fates.fate.eq(SHARED),
                      fates.fate.eq(OFFMASK)],
                     [codes['excluded_corrupted_volume'], codes['excluded_coincident'],
                      codes['excluded_position_screen'], codes['assigned'], codes['excluded_merge'],
                      codes['missed_no_mask']], default=-99)
    assert (code != -99).all()
    # The strict GT already applies the same 1 um rule.
    assert ((status[t, j] == codes['excluded_coincident']) == fates.nearest_click_um.lt(COINCIDENT_UM).to_numpy()).all()
    new_status = status.copy()
    new_status[t, j] = code
    new_label = np.full(label.shape, np.nan)
    unique = fates.fate.eq(UNIQUE).to_numpy()
    new_label[t[unique], j[unique]] = fates.sd_label.to_numpy()[unique]
    both = unique & (status[t, j] == codes['assigned'])
    if not (label[t[both], j[both]] == new_label[t[both], j[both]]).all():
        raise ValueError('base label and StarDist label disagree on clicks assigned in both')
    return new_status, new_label, codes


def _git_rev():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.check_output(['git', '-C', here, 'rev-parse', '--short', 'HEAD'], text=True).strip()
        dirty = subprocess.call(['git', '-C', here, 'diff', '--quiet', 'HEAD', '--', os.path.abspath(__file__)])
        return rev + (' (script modified)' if dirty else '')
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clicks', required=True, help='leifer_click_cohorts.py clicks.csv.gz')
    ap.add_argument('--base', required=True, help='sd_strict_status.npz')
    ap.add_argument('--fates', required=True, help='output per-click fate table (.csv.gz)')
    ap.add_argument('--out', required=True, help='output sd_paper_status.npz')
    a = ap.parse_args()
    clicks = pd.read_csv(a.clicks)
    fates = fate_table(clicks)
    paper = f'After {POSITION_CUTOFF:g}% screen'
    if paper in clicks:  # the supplement's cohort column must agree with the rules exactly
        assert clicks[paper].equals(fates.fate), 'leifer_click_cohorts.py cohort and rules disagree'
    with np.load(a.base, allow_pickle=True) as f:
        base = {k: f[k] for k in f.files}
    status, label, codes = paper_status(base['status'], base['label'], json.loads(str(base['codes'])), fates)
    fates.to_csv(a.fates, index=False, float_format='%.6g')
    np.savez(a.out, status=status, label=label, names=base['names'], codes=np.array(json.dumps(codes)))
    counts = {k: int((status == v).sum()) for k, v in codes.items()}
    kept = int(fates.reason.eq('').sum())
    summary = dict(clicks=len(fates), excluded=fates.reason[fates.reason.ne('')].value_counts().to_dict(),
                   kept=kept, fates=fates.fate[fates.reason.eq('')].value_counts().to_dict(),
                   all_kept_factor=round(counts['assigned'] / kept, 6), status_counts=counts)
    prov = dict(created=datetime.datetime.now().isoformat(timespec='seconds'),
                script='barlow_track/scripts/project_reanalysis/leifer_click_assignment/leifer_click_rules.py',
                barlow_track_git=_git_rev(), clicks=os.path.abspath(os.path.expanduser(a.clicks)),
                base=os.path.abspath(a.base), rules=dict(corrupted_volumes=list(CORRUPTED_VOLUMES),
                                                         coincident_um=COINCIDENT_UM, position_cutoff=POSITION_CUTOFF),
                summary=summary, codes=codes)
    with open(a.out.replace('_status.npz', '') + '_provenance.json', 'w') as f:
        json.dump(prov, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
