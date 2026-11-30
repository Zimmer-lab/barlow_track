"""Score saved StarDist-project Leifer tracks on the supplement's click cohorts.

Uses the per-click cohort fates of leifer_click_cohorts.py (clicks.csv.gz) and the same identity matching
and scoring as its StarDist columns: a click counts as correct only if it is alone in its mask and the
tracker's matched identity owns that mask; shared and off-mask clicks are misses. For comparing
networks on identical denominators, not for choosing one (see NOTEBOOK 2026-11-10).

    python .../score_saved_tracks.py --root <barlow_track_revisions> --cohorts <cohorts dir> \
        --tracks name=path.h5 ... --out scores.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_leifer_methods import load_reference, match_native_tracks

SD = 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
COHORTS = ['After coincidence', 'After 40% screen', 'After 30% screen', 'After 25% screen']


def score(clicks, pred, cohorts=COHORTS):
    rows = []
    for cohort in cohorts:
        kept = clicks[clicks[cohort] != 'Excluded']
        hit = pred[kept.t.to_numpy(), kept.j.to_numpy()] == kept.sd_label.to_numpy()
        correct = int((kept[cohort].eq('Unique mask').to_numpy() & hit).sum())
        rows.append(dict(cohort=cohort, correct=correct, kept=len(kept), accuracy=correct / len(kept)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--cohorts', type=Path, required=True)
    p.add_argument('--tracks', nargs='+', required=True, help='name=path.h5 (pred_all on the StarDist project)')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    clicks = pd.read_csv(a.cohorts / 'clicks.csv.gz')
    names, _, gt = load_reference(a.root / SD, 'sd_strict')
    rows = []
    for spec in a.tracks:
        name, path = spec.split('=', 1)
        pred = match_native_tracks(path, gt, names)
        rows += [dict(network=name, **r) for r in score(clicks, pred)]
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print((100 * out.pivot(index='network', columns='cohort', values='accuracy')[COHORTS]).round(2).to_string())


if __name__ == '__main__':
    main()
