"""Cache the panel data of Fig. 4 / S2 from the re-tracked projects (and the GT baseline), so that make_figures.py
only reads small files. Same computations as the preprint notebook (notebooks/paper/fig_more_datasets.ipynb):

    heatmap.h5          calc_paper_traces(dr_over_r_20, interpolate_nan) -> rows clustered at plot time
    stacked.h5          calc_default_traces with manual IDs (RID, BAG, RMEV/D, AVA), no interpolation
    behavior_spans.csv  reversal spans in the traces' time units, harvested from wbfm's own shading
    coverage.csv        calculate_track_metrics_no_gt: percent of volumes each track is present
    distances.npz       inter-volume displacement and nearest-neighbour distance (voxels) per track and volume
    meta.json           counts for the caption

Output: <output_dir>/cache/<source>/<condition>/, source 'new' (re-tracked) or 'original' (preprint projects, for a
before/after comparison). Run from the barlow_track repo root:

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.figure_data [--source original] [--force]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import load_conditions, select

NEURONS = ['RID', 'BAGR', 'BAGL', 'RMEV', 'RMED', 'AVAR', 'AVAL']


def behavior_spans(project, use_manual_annotation=False):
    """Reversal spans exactly as wbfm shades them, read back from a throwaway matplotlib axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    fig, ax = plt.subplots()
    project.shade_axis_using_behavior(ax=ax, use_manual_annotation=use_manual_annotation)
    spans = []
    for p in ax.patches:
        if isinstance(p, Rectangle):
            spans.append((p.get_x(), p.get_x() + p.get_width()))
        elif isinstance(p, Polygon):
            x = np.asarray(p.get_xy())[:, 0]
            spans.append((x.min(), x.max()))
    plt.close(fig)
    return pd.DataFrame(spans, columns=['start', 'end']).sort_values('start')


def distances(final_tracks):
    from barlow_track.utils.utils_paper import calculate_distance_diff, calculate_nearest_neighbor_distance
    disp = calculate_distance_diff(final_tracks)[0]
    nn = calculate_nearest_neighbor_distance(final_tracks, return_all=True)
    disp_norm = disp / np.nanmedian(nn, axis=0)  # per track: displacement in units of its median NN distance
    return dict(displacement=disp.astype(np.float32), displacement_nn=disp_norm.astype(np.float32),
                nn=nn.astype(np.float32))


def cache_one(c, out, source='new', force=False):
    from wbfm.utils.projects.finished_project_data import ProjectData
    from barlow_track.utils.utils_paper import calculate_track_metrics_no_gt

    d = Path(out) / 'cache' / source / c['key']
    if (d / 'meta.json').exists() and not force:
        print(f"[{c['key']}] cached ({d})")
        return
    d.mkdir(parents=True, exist_ok=True)
    project_path = c['new'] if (c['retrack'] and source == 'new') else c['original']
    p = ProjectData.load_final_project_data(project_path, verbose=0)
    print(f"[{c['key']}] {project_path}", flush=True)

    meta = dict(condition=c['key'], label=c['label'], source=source, project=project_path,
                num_frames=int(p.num_frames))
    np.savez_compressed(d / 'distances.npz', **distances(p.final_tracks))

    if c['retrack']:
        heat = p.calc_paper_traces(interpolate_nan=True, channel_mode='dr_over_r_20')
        heat.to_hdf(d / 'heatmap.h5', key='df')

        opt = dict(interpolate_nan=False, min_nonnan=0, rename_neurons_using_manual_ids=True,
                   manual_id_confidence_threshold=0)
        traces = p.calc_default_traces(**opt)
        present = [n for n in NEURONS if n in traces.columns]
        traces[present].to_hdf(d / 'stacked.h5', key='df')
        behavior_spans(p, c.get('use_manual_behavior_annotation', False)).to_csv(d / 'behavior_spans.csv',
                                                                                    index=False)
        cov = calculate_track_metrics_no_gt(p)
        cov.to_csv(d / 'coverage.csv')

        report = Path(c['new_dir']) / '3-tracking' / 'manual_annotation' / 'id_transfer_report.csv'
        if source == 'new' and report.exists():
            rep = pd.read_csv(report)
            rep = rep[rep['id'].isin(NEURONS)]
            meta['example_ids'] = {r.id: dict(old=r.old_name, new=r.new_name, agreement=round(r.agreement, 4),
                                              written=bool(r.written)) for r in rep.itertuples()}
        pct = cov['Percent tracked']
        meta.update(neurons_plotted=present, missing_neurons=[n for n in NEURONS if n not in present],
                    num_tracks=int(len(cov)), heatmap_rows=int(heat.shape[1]),
                    heatmap_seconds=float(heat.index.max() - heat.index.min()),
                    tracks_ge_90=int((pct >= 90).sum()), tracks_ge_95=int((pct >= 95).sum()),
                    coverage_median=float(pct.median()),
                    frames_minus_failures=int(p.num_frames_minus_tracking_failures()))
    (d / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != 'example_ids'}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', nargs='*')
    ap.add_argument('--source', choices=['new', 'original'], default='new',
                    help='re-tracked projects (default) or the preprint projects, for comparison')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    cfg = load_conditions()
    for c in select(cfg, a.conditions):
        cache_one(c, cfg['output_dir'], source=a.source, force=a.force)


if __name__ == '__main__':
    main()
