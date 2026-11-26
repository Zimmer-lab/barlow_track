"""Recompute the paper traces of projects whose PPCA outlier removal failed.

wbfm's paper traces NaN outlier positions found by PPCA on pairwise neuron distances
(PaperDataCache.calc_indices_to_remove_using_ppca, cached as .cache/invalid_indices.npy). Before the fix in
dlc_for_wbfm wbfm/utils/tracklets/postprocess_tracking.py (calc_outlier_indices_using_ppca), the PPCA raised whenever
two tracks were never present together, and wbfm cached an EMPTY array, i.e. no outlier removal for that project.
This finds projects with an empty invalid_indices.npy, deletes it and the paper-trace caches that used it (.cache and
4-traces), and recomputes them with the current wbfm.

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.refresh_paper_traces [--conditions ...] [--dry]
"""
import argparse
from pathlib import Path

import numpy as np

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import load_conditions, select


def needs_refresh(project_dir):
    f = Path(project_dir) / '.cache' / 'invalid_indices.npy'
    return f.exists() and np.load(f).size == 0


def refresh(c, dry=False):
    d = Path(c['new_dir'])
    if not needs_refresh(d):
        print(f"[{c['key']}] PPCA outlier mask present (or traces not made yet); nothing to do")
        return False
    stale = [d / '.cache' / 'invalid_indices.npy'] + sorted((d / '.cache').glob('paper_traces*.h5')) + \
        sorted((d / '4-traces').glob('paper_traces*.h5'))
    print(f"[{c['key']}] empty PPCA mask; removing {len(stale)} cached files and recomputing")
    if dry:
        return True
    for f in stale:
        f.unlink()
    from wbfm.utils.projects.finished_project_data import ProjectData
    p = ProjectData.load_final_project_data(c['new'], verbose=0)
    p.calc_all_paper_traces()
    p.copy_paper_traces_to_main_folder()
    mask = np.load(d / '.cache' / 'invalid_indices.npy')
    print(f"[{c['key']}] outlier mask {mask.shape}, {int(mask.sum()) if mask.size else 0} positions removed")
    if mask.size == 0:
        raise RuntimeError(f"[{c['key']}] PPCA still failed; is dlc_for_wbfm at the fixed version?")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', nargs='*')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    cfg = load_conditions()
    for c in select(cfg, a.conditions, retrack_only=True):
        refresh(c, dry=a.dry)


if __name__ == '__main__':
    main()
