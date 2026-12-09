"""Untrained vs trained network x label propagation vs HDBSCAN, per recording (how much of the accuracy is the tracker).

Untrained: round_sens_untrained_<label> (the trial 59 recipe at epochs 0, 5 initialisations; untrained_clustering.sh),
scored in the job with label propagation v2 (exp_results.jsonl) and rescored from the cached embeddings with HDBSCAN
(rescore_round --cluster global / global_excl at the defaults: exp_results_global[_excl]_mcs0.5_ms0.02.jsonl).
Trained: trial 59 and its replicates (held-out recordings only) in round_shared_v1 (exp_results_v2.jsonl and the T3 HDBSCAN files, the same
variants and settings).

Prints per recording the mean (sample SD, n) of each cell and writes the table as tsv.

    python barlow_track/scripts/scratch/round_sens_src/untrained_clustering_report.py [--out table.tsv]
"""
import argparse
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from barlow_track.scripts.paper_scripts.revision.t3_report import DEFAULT, latest, load

B = '/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files'
TUNING = ['zimmer_1210', 'zimmer_1123', 'flavell_2022033002', 'flavell_2022032402', 'samuel_137', 'samuel_184']
# held-out benchmark recordings: trial 59 has 5 trained seeds here (rep 0 + r1-r4), the tuning ones only rep 0
HELDOUT = ['zimmer_1128', 'flavell', 'flavell_2022031603', 'flavell_2022033001', 'samuel', 'leifer_stardist_paper']
LABELS = TUNING + HELDOUT
# column -> (records file in an untrained round, records file name in round_shared_v1)
CELLS = {'labelprop': ('exp_results.jsonl', 'v2'),
         'hdbscan': (f'exp_results_global{DEFAULT}.jsonl', f'global{DEFAULT}'),
         'hdbscan_excl': (f'exp_results_global_excl{DEFAULT}.jsonl', f'global_excl{DEFAULT}')}


def untrained_accuracies(round_dir, records_file, label):
    """Accuracies of the round's trials on its own label (one per initialisation)."""
    out = []
    for tag, r in latest(os.path.join(round_dir, records_file)).items():
        if r.get('lab') == label and r.get('accuracy') is not None and re.search(r'_trial\d+_', tag):
            out.append(r['accuracy'])
    return out


def trained_accuracies(shared_round, name, label):
    return [r['accuracy'] for r in load(shared_round, name, False).values() if r.get('lab') == label]


def summarize(values):
    v = np.asarray(values, dtype=float) * 100
    if not len(v):
        return dict(mean=np.nan, sd=np.nan, n=0)
    return dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v))


def table(base, labels):
    rows = defaultdict(dict)
    for label in labels:
        for col, (untrained_file, trained_name) in CELLS.items():
            for net, vals in (('untrained', untrained_accuracies(os.path.join(base, f'round_sens_untrained_{label}'),
                                                                 untrained_file, label)),
                              ('trained', trained_accuracies(os.path.join(base, 'round_shared_v1'), trained_name,
                                                             label))):
                for k, v in summarize(vals).items():
                    rows[label][f'{net}_{col}_{k}'] = v
    return pd.DataFrame.from_dict(rows, orient='index')


def fmt(t):
    def cell(r, p):
        if not r[f'{p}_n']:
            return '-'
        sd = '' if np.isnan(r[f'{p}_sd']) else f' ±{r[f"{p}_sd"]:.1f}'
        return f"{r[f'{p}_mean']:.1f}{sd} ({r[f'{p}_n']:.0f})"
    cols = [f'{net}_{c}' for net in ('untrained', 'trained') for c in CELLS]
    return pd.DataFrame({c: [cell(r, c) for _, r in t.iterrows()] for c in cols}, index=t.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=B)
    ap.add_argument('--labels', nargs='+', default=LABELS)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t = table(a.base, a.labels)
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print('accuracy %, mean ±sample SD (n networks); HDBSCAN at min_cluster_size 0.5, min_samples 0.02')
        print(fmt(t))
    if a.out:
        t.to_csv(a.out, sep='\t')


if __name__ == '__main__':
    main()
