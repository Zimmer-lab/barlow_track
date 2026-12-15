"""Leifer accuracy in full points (all-kept, the paper's Leifer number) from saved tracks.

The benchmark label leifer_stardist_paper scores identities on the uniquely assigned clicks (104,235 before 2026-12-11; its jsonl
accuracy, ~96% for trial 59). The paper reports the supplement convention instead: identities matched on the full
strict GT (score_leifer_methods.match_native_tracks, gt_valid), and a click is correct only if it is alone in its
StarDist mask and the matched identity owns that mask; shared-mask and off-mask clicks count as errors. Denominator:
all clicks kept by the paper rules (docs/paper/leifer_click_fates.csv.gz, fate != Excluded; 108,392 before the
2026-12-11 voxel-size fix, counted from the table, never hardcoded). Trial 59 (5-replicate mean) was 92.2 this way.
Never quote the label's jsonl number as the Leifer accuracy.

This is score_saved_tracks.py's 'After 30% screen' column, reading the committed fate table instead of the scratch
cohort file (they agree click for click). Scores are cached in docs/paper/leifer_full_points.csv, one row per track
file (round / tracks folder / file); figure scripts call full_points(tag, variant) and fail loudly if it is missing.
A row is reused only while its track file (size, mtime) AND its scoring inputs (column inputs_sha1: sha1 of the fate
table and of the strict status npz) are unchanged; lookups raise on rows scored with other inputs, so a regenerated GT
can never be read through old scores. After a GT change, rescore everything (rows with stale inputs are rescored
anyway; --refresh also rescores rows whose inputs and track file are unchanged).

A record is scored from its OWN track file (<round>/tracks_<name>/<tag>.h5, tag on the paper label), so every value
of a cell (accuracy, consistency, coverage) comes from one propagation run. Strict-label files are scored too, for
reproducing the supplement (it used them: trial 59 r0 100,157 correct vs 100,152 for the paper-label re-run of the
same network), but lookups never return them.

    python -m barlow_track.scripts.paper_scripts.revision.leifer_full_points            # score every saved track
    python -m barlow_track.scripts.paper_scripts.revision.leifer_full_points --rounds R  # only these rounds
    python -m barlow_track.scripts.paper_scripts.revision.leifer_full_points --refresh   # rescore every row
"""
import argparse
import functools
import hashlib
import os
import sys
from pathlib import Path

import json
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
ROUNDS = Path('/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files')
SD = ROUNDS.parent / 'wbfm_tracker_baseline/leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist'
STRICT_STATUS = SD / '3-tracking/manual_annotation/variants/sd_strict_status.npz'  # full strict GT (identity matching)
# The paper label's GT (uniquely assigned clicks), which eval_accuracy embeds as 'gt' in saved track files.
PAPER_GT = SD.with_name(SD.name + '_papergt') / '3-tracking/manual_annotation/gt_sd_paper.h5'
FATES = REPO / 'docs/paper/leifer_click_fates.csv.gz'
TABLE = REPO / 'docs/paper/leifer_full_points.csv'
LABEL, STRICT = 'leifer_stardist_paper', 'leifer_stardist_strict'
COLUMNS = ['key', 'round', 'variant', 'tag', 'path', 'size', 'mtime_ns', 'inputs_sha1', 'correct', 'kept',
           'full_points']


@functools.lru_cache()
def inputs_sha1():
    """Fingerprint of the scoring inputs (fate table + strict status npz): the cache key besides the track file."""
    h = hashlib.sha1()
    for path in (FATES, STRICT_STATUS):
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def kept_clicks(fates=None):
    """Clicks kept by the paper rules; len() is the full-points denominator (was 108,392 before 2026-12-11)."""
    fates = pd.read_csv(FATES) if fates is None else fates
    kept = fates[fates.fate != 'Excluded']
    # the denominator is derived, so check the table's two encodings of 'kept' instead of a hardcoded count
    if not fates.reason.isna().equals(fates.fate != 'Excluded'):
        raise ValueError(f'{FATES}: fate != Excluded and an empty reason disagree on which clicks are kept')
    return kept


def check_fates_match_strict(fates, status, label, codes, strict_status=STRICT_STATUS):
    """The fate table and the strict status npz must come from the same GT build (same voxel size and click rules).

    Both encode the 1 um coincidence rule, which moves with the voxel size (804 -> ~1,033 clicks at 0.25 um), and both
    give the click's StarDist mask. A fate table from one build next to a strict status from another (e.g. after the
    cluster rebuild but before docs/paper is updated) raises here instead of being scored and cached. Not checked:
    'Unique mask' vs 'assigned', which legitimately differ (a kept click whose mask also holds a screened click).
    """
    t, j = fates.t.to_numpy(), fates.j.to_numpy()
    st, lab = status[t, j], label[t, j]
    coincident_status = st == codes['excluded_coincident']
    coincident_fate = fates.reason.eq('coincident').to_numpy()
    allowed = coincident_fate | fates.reason.eq('corrupted_volume').to_numpy()  # precedence: corrupted volume first
    if (coincident_fate & ~coincident_status).any() or (coincident_status & ~allowed).any():
        raise ValueError(f'{FATES} and {strict_status} disagree on coincident clicks '
                         f'({int(coincident_fate.sum())} vs {int(coincident_status.sum())}): different GT builds')
    both = fates.fate.eq('Unique mask').to_numpy() & (st == codes['assigned'])
    if not (lab[both] == fates.sd_label.to_numpy()[both]).all():
        raise ValueError(f'{FATES} and {strict_status} assign different masks to the same clicks: different GT builds')


def score_leifer_methods():
    sys.path.insert(0, str(REPO / 'barlow_track/scripts/project_reanalysis/leifer_click_assignment'))
    import score_leifer_methods
    return score_leifer_methods


def strict_status_for_reference(reference_gt):
    """Pair a frozen benchmark matrix with its own strict GT across the voxel-size rebuild."""
    for suffix in ('', '.xy0p3226'):
        paper = STRICT_STATUS.with_name(f'sd_paper_status{suffix}.npz')
        if not paper.is_file():
            continue
        with np.load(paper, allow_pickle=True) as npz:
            if (np.array_equal(reference_gt.index, np.arange(len(reference_gt)))
                    and np.array_equal(reference_gt.columns, npz['names'].astype(str))
                    and np.array_equal(reference_gt.to_numpy(), npz['label'], equal_nan=True)):
                return STRICT_STATUS.with_name(f'sd_strict_status{suffix}.npz')
    raise ValueError('Leifer reference GT matches neither the current nor the archived paper mask matrix')


def _scorer(strict_status=None):
    match_native_tracks = score_leifer_methods().match_native_tracks
    strict_status = STRICT_STATUS if strict_status is None else strict_status
    with np.load(strict_status, allow_pickle=True) as npz:
        names, status, gt = npz['names'].astype(str), npz['status'], npz['label']
        codes = json.loads(str(npz['codes']))
    fates = pd.read_csv(FATES)
    check_fates_match_strict(fates, status, gt, codes, strict_status)
    kept = kept_clicks(fates)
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
    t = pd.read_csv(TABLE, dtype={'size': 'int64', 'mtime_ns': 'int64', 'correct': 'int64', 'kept': 'int64',
                                  'inputs_sha1': str})
    if 'inputs_sha1' not in t:
        t['inputs_sha1'] = ''  # rows written before the fingerprint existed count as stale
    return t[COLUMNS]


def update(rounds=None, refresh=False):
    if not ROUNDS.is_dir():
        raise FileNotFoundError(f'{ROUNDS} is not mounted; refusing to treat every track file as deleted')
    table = load_table().set_index('key')
    files = track_files(rounds)
    gone = [k for k in table.index if (rounds is None or k.split('/')[0] in rounds) and k not in files]
    table = table.drop(gone)  # deleted or renamed track files
    score, sha = None, inputs_sha1()
    for key, path in files.items():
        st = os.stat(path)
        if not refresh and key in table.index and int(table.at[key, 'size']) == st.st_size \
                and int(table.at[key, 'mtime_ns']) == st.st_mtime_ns and table.at[key, 'inputs_sha1'] == sha:
            continue
        score = score or _scorer()
        correct, kept = score(path)
        rnd, variant, tag = key.split('/')
        row = pd.DataFrame([[rnd, variant, tag, path, st.st_size, st.st_mtime_ns, sha, correct, kept,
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
    stale = t.tag[t.inputs_sha1 != inputs_sha1()]
    if len(stale):
        raise ValueError(f'{variant}: {len(stale)} full-points rows were scored with another fate table or strict GT '
                         f'(e.g. {stale.iloc[0]}); rerun leifer_full_points.py')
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
    ap.add_argument('--refresh', action='store_true', help='rescore every row, even if its track file and scoring inputs are unchanged')
    a = ap.parse_args()
    t = update(a.rounds, a.refresh)
    print(f'{len(t)} Leifer track files scored -> {TABLE}')


if __name__ == '__main__':
    main()
