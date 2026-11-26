"""Move manual neuron IDs from an original project to its re-tracked copy.

Both projects share one segmentation, so a track is a set of (volume, raw_segmentation_id) pairs in either. For each
ID'ed original track, count the volumes where a new track holds the same mask; assign IDs one-to-one (Hungarian on the
overlap). `agreement` = shared volumes / volumes the original track is present. IDs with agreement below
--min_agreement are reported but not written. The original ID table (as wbfm loads it, newest file wins) is saved
next to the new one for provenance.

Outputs in <new project>/3-tracking/manual_annotation/:
    manual_annotation.xlsx       new IDs, wbfm format (Neuron ID = new track name)
    original_project_ids.xlsx    the original table, unchanged (old track names)
    id_transfer_report.csv       one row per original ID: old/new track, agreement, runner-up
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ID_COLUMNS = ['Neuron ID', 'Finished?', 'ID1', 'ID2', 'Certainty', 'does_activity_match_ID', 'paired_neuron',
              'Interesting_not_IDd', 'Notes']


def seg_ids(final_tracks):
    """(T, N) raw_segmentation_id per track; NaN where the track is absent."""
    return final_tracks.xs('raw_segmentation_id', axis=1, level=1)


def named_rows(df_ids):
    """Rows of a wbfm manual-annotation table that carry a real ID."""
    id1 = df_ids['ID1'].astype(str).str.strip()
    keep = ~id1.isin(['', 'nan', 'None']) & (id1 != df_ids['Neuron ID'].astype(str))
    return df_ids[keep]


def overlap_table(old_seg, new_seg, old_names):
    """Overlap counts (old name x new name) on shared (volume, mask) pairs."""
    stacked = new_seg.stack().dropna()
    key = pd.MultiIndex.from_arrays([stacked.index.get_level_values(0), stacked.values.astype(np.int64)])
    lookup = pd.Series(stacked.index.get_level_values(1), index=key)
    lookup = lookup[~lookup.index.duplicated(keep='first')]
    counts = {}
    for name in old_names:
        s = old_seg[name].dropna()
        k = pd.MultiIndex.from_arrays([s.index, s.values.astype(np.int64)])
        counts[name] = lookup.reindex(k).dropna().value_counts()
    return pd.DataFrame(counts).T.fillna(0).astype(int)


def transfer(old_tracks, new_tracks, df_ids_old, min_agreement=0.5):
    """Return (new manual-annotation table, report). Pure function on dataframes."""
    old_seg, new_seg = seg_ids(old_tracks), seg_ids(new_tracks)
    named = named_rows(df_ids_old)
    named = named[named['Neuron ID'].isin(old_seg.columns)]
    ov = overlap_table(old_seg, new_seg, list(named['Neuron ID']))
    n_old = old_seg[ov.index].notna().sum()
    n_new = new_seg.notna().sum()

    rows, assigned = [], {}
    if ov.shape[1] > 0:
        r, c = linear_sum_assignment(-ov.values)
        assigned = {ov.index[i]: ov.columns[j] for i, j in zip(r, c) if ov.values[i, j] > 0}
    for _, row in named.iterrows():
        old = row['Neuron ID']
        new = assigned.get(old)
        o = ov.loc[old] if old in ov.index else pd.Series(dtype=int)
        shared = int(o.get(new, 0)) if new else 0
        others = o.drop(new) if new in o.index else o
        rows.append(dict(
            id=row['ID1'], old_name=old, new_name=new, old_volumes=int(n_old.get(old, 0)), shared_volumes=shared,
            agreement=shared / max(int(n_old.get(old, 0)), 1),
            new_track_purity=shared / int(n_new[new]) if new else np.nan,
            runner_up=others.idxmax() if len(others) and others.max() > 0 else None,
            runner_up_volumes=int(others.max()) if len(others) else 0,
            written=bool(new) and shared / max(int(n_old.get(old, 0)), 1) >= min_agreement,
        ))
    report = pd.DataFrame(rows).sort_values('agreement')

    df_new = pd.DataFrame({'Neuron ID': list(new_seg.columns)})
    for col in ID_COLUMNS[1:]:
        df_new[col] = np.nan
    df_new['Certainty'] = 0
    df_new = df_new.set_index('Neuron ID', drop=False)
    old_by_name = named.set_index('Neuron ID')
    for r in report[report['written']].itertuples():
        src = old_by_name.loc[r.old_name]
        for col in ID_COLUMNS[1:]:
            if col in src.index and col != 'Notes':
                df_new.at[r.new_name, col] = src[col]
        df_new.at[r.new_name, 'Notes'] = (f'ID transferred from {r.old_name} of the original project '
                                          f'({r.agreement:.1%} of its volumes agree)')
    return df_new.reset_index(drop=True)[ID_COLUMNS], report


def transfer_project(original_config, new_config, min_agreement=0.5):
    from wbfm.utils.projects.finished_project_data import ProjectData
    old = ProjectData.load_final_project_data(original_config, verbose=0)
    new = ProjectData.load_final_project_data(new_config, verbose=0)
    df_ids_old = old.df_manual_tracking
    if df_ids_old is None or len(df_ids_old) == 0:
        raise FileNotFoundError(f'No manual IDs in {original_config}')
    df_new, report = transfer(old.final_tracks, new.final_tracks, df_ids_old, min_agreement)

    out = Path(new.get_default_manual_annotation_fname())
    out.parent.mkdir(parents=True, exist_ok=True)
    df_ids_old.to_excel(out.with_name('original_project_ids.xlsx'), index=False)
    report.to_csv(out.with_name('id_transfer_report.csv'), index=False)
    df_new.to_excel(out, index=False)
    return report


def summarize(report):
    w = report['written']
    return (f"{w.sum()}/{len(report)} IDs written; agreement median {report['agreement'].median():.3f}, "
            f"<0.9: {(report['agreement'] < 0.9).sum()}, <0.5: {(report['agreement'] < 0.5).sum()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--original', required=True, help='original project_config.yaml')
    ap.add_argument('--new', required=True, help='re-tracked project_config.yaml')
    ap.add_argument('--min_agreement', type=float, default=0.5)
    a = ap.parse_args()
    report = transfer_project(a.original, a.new, a.min_agreement)
    print(summarize(report))
    print(report.head(20).to_string())


if __name__ == '__main__':
    main()
