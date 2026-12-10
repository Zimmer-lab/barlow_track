"""Leifer accuracy in full points (all-kept, the paper's Leifer number) from saved tracks.

The benchmark label leifer_stardist_paper scores identities on the 104,235 uniquely assigned clicks (its jsonl
accuracy, ~96% for trial 59). The paper reports the supplement convention instead: identities matched on the full
strict GT (score_leifer_methods.match_native_tracks, gt_valid), and a click is correct only if it is alone in its
StarDist mask and the matched identity owns that mask; shared-mask and off-mask clicks count as errors. Denominator:
all 108,392 clicks kept by the paper rules (docs/paper/leifer_click_fates.csv.gz, fate != Excluded). Trial 59
(5-replicate mean) is 92.2 this way. Never quote the label's jsonl number as the Leifer accuracy.

This is score_saved_tracks.py's 'After 30% screen' column, reading the committed fate table instead of the scratch
cohort file (they agree click for click). Scores are cached in docs/paper/leifer_full_points.csv, one row per track
file (round / tracks folder / file); figure scripts call full_points(tag, variant) and fail loudly if it is missing.

A record is scored from its OWN track file (<round>/tracks_<name>/<tag>.h5, tag on the paper label), so every value
of a cell (accuracy, consistency, coverage) comes from one propagation run. Strict-label files are scored too, for
reproducing the supplement (it used them: trial 59 r0 100,157 correct vs 100,152 for the paper-label re-run of the
same network), but lookups never return them.

    python -m barlow_track.scripts.paper_scripts.revision.leifer_full_points            # score every saved track
    python -m barlow_track.scripts.paper_scripts.revision.leifer_full_points --rounds R  # only these rounds
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROUNDS = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files')
SD = ROUNDS.parent / 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
FATES = REPO / 'docs/paper/leifer_click_fates.csv.gz'
TABLE = REPO / 'docs/paper/leifer_full_points.csv'
LABEL, STRICT = 'leifer_stardist_paper', 'leifer_stardist_strict'
KEPT = 108392
COLUMNS = ['key', 'round', 'variant', 'tag', 'path', 'size', 'mtime_ns', 'correct', 'kept', 'full_points']


def _scorer():
    sys.path.insert(0, str(REPO / 'barlow_track/scripts/project_reanalysis/leifer_click_assignment'))
    from score_leifer_methods import load_reference, match_native_tracks
    names, _, gt = load_reference(SD, 'sd_strict')
    fates = pd.read_csv(FATES)
    kept = fates[fates.fate != 'Excluded']
    if len(kept) != KEPT:
        raise ValueError(f'{FATES}: {len(kept)} kept clicks, expected {KEPT}')
    t, j, label = kept.t.to_numpy(), kept.j.to_numpy(), kept.sd_label.to_numpy()
    if not (names[j] == kept.neuron.to_numpy()).all():
        raise ValueError('fate table neuron order differs from the strict reference')
    unique = kept.fate.eq('Unique mask').to_numpy()

    def score(path, per_identity=False, per_frame=False):
        pred = match_native_tracks(path, gt, names)
        hit = unique & (pred[t, j] == label)
        if per_frame:
            return pd.DataFrame({'frame': t, 'correct': hit, 'kept': 1}).groupby('frame').sum()
        if per_identity:
            # per GT identity: correct, kept clicks, and coverage = % of volumes with a matched prediction (the same
            # strict-GT matching the accuracy uses)
            d = pd.DataFrame({'correct': hit, 'kept': 1, 'neuron': names[j]}).groupby('neuron').sum()
            d['coverage'] = pd.Series(100 * (pred == pred).mean(axis=0), index=names).reindex(d.index)
            return d
        return int(hit.sum()), len(kept)
    return score


def track_path(tag, variant, round_dir):
    """A record's own track file."""
    if not tag.endswith(LABEL):
        raise ValueError(f'{tag}: Leifer figures use the paper label only')
    path = ROUNDS / round_dir / variant / f'{tag}.h5'
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def per_identity_file(path):
    """Per GT identity of a track file: correct, kept, coverage (%), full_points (%)."""
    d = _scorer()(str(path), per_identity=True)
    d['full_points'] = 100 * d.correct / d.kept
    return d


def per_identity(tag, variant, round_dir):
    """per_identity_file() of a record's own track file."""
    return per_identity_file(track_path(tag, variant, round_dir))


def track_files(rounds=None):
    """{round/variant/stem: path} of every saved Leifer track (both labels) under the round directories."""
    out = {}
    for rd in sorted(ROUNDS.glob('round_*')) if rounds is None else [ROUNDS / r for r in rounds]:
        for d in sorted(rd.glob('tracks_*')):
            for lab in (LABEL, STRICT):
                for f in sorted(d.glob(f'*_{lab}.h5')):
                    out[f'{rd.name}/{d.name}/{f.stem}'] = str(f)
    return out


def load_table():
    if not TABLE.exists():
        return pd.DataFrame(columns=COLUMNS)
    t = pd.read_csv(TABLE, dtype={'size': 'int64', 'mtime_ns': 'int64', 'correct': 'int64', 'kept': 'int64'})
    return t[COLUMNS]


def update(rounds=None, refresh=False):
    if not ROUNDS.is_dir():
        raise FileNotFoundError(f'{ROUNDS} is not mounted; refusing to treat every track file as deleted')
    table = load_table().set_index('key')
    files = track_files(rounds)
    gone = [k for k in table.index if (rounds is None or k.split('/')[0] in rounds) and k not in files]
    table = table.drop(gone)  # deleted or renamed track files
    score = None
    for key, path in files.items():
        st = os.stat(path)
        if not refresh and key in table.index and int(table.at[key, 'size']) == st.st_size \
                and int(table.at[key, 'mtime_ns']) == st.st_mtime_ns:
            continue
        score = score or _scorer()
        correct, kept = score(path)
        rnd, variant, tag = key.split('/')
        row = pd.DataFrame([[rnd, variant, tag, path, st.st_size, st.st_mtime_ns, correct, kept,
                             100 * correct / kept]], columns=COLUMNS[1:], index=[key])
        table = pd.concat([table.drop(index=key, errors='ignore'), row])  # keeps the int64 columns exact
        print(f'{key}: {100 * correct / kept:.2f}', flush=True)
    table = table.rename_axis('key').reset_index().sort_values('key')[COLUMNS]
    for c in ('size', 'mtime_ns', 'correct', 'kept'):
        table[c] = table[c].astype('int64')
    table.to_csv(TABLE, index=False, float_format='%.6f')
    return table


def lookup(variant='tracks_v2', table=None):
    """{paper-label tag: full points %} of one tracks_<name> folder (all rounds; tags carry their round)."""
    t = load_table() if table is None else table
    t = t[(t.variant == variant) & t.tag.str.endswith(LABEL)]
    if t.tag.duplicated().any():
        raise ValueError(f'{variant}: tags in several rounds {sorted(t.tag[t.tag.duplicated()])}')
    return dict(zip(t.tag, t.full_points.astype(float)))


def full_points(tag, variant='tracks_v2', table=None):
    """Full-points accuracy (%) of a Leifer record (paper-label tag) from its own track file in tracks_<name>/."""
    if not tag.endswith(LABEL):
        raise ValueError(f'{tag}: Leifer figures use the paper label only')
    v = lookup(variant, table)
    if tag not in v:
        raise KeyError(f'no full-points score for {variant}/{tag}; save its tracks and run leifer_full_points.py')
    return v[tag]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rounds', nargs='+', default=None, help='round directory names (default: all)')
    ap.add_argument('--refresh', action='store_true', help='rescore even if the track file is unchanged')
    a = ap.parse_args()
    t = update(a.rounds, a.refresh)
    print(f'{len(t)} Leifer track files scored -> {TABLE}')


if __name__ == '__main__':
    main()
