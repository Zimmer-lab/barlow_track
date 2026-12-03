"""GT-free cross-network check of the novel-condition tracks (TEST_PLAN T8, TODO 6: Fig. 4 / S2 text).

The figures track each condition with ONE network (conditions.yaml `network`: trial 59 trained on Zimmer 2022-11-28).
Its four replicates (round_shared_v1/trial_59/zimmer_1128_rep1..4: same recipe and recording, other training seeds)
track the same projects here, each into its own subfolder (3-tracking/barlow_tracker_rep<k>), with the figure's
tracking settings. The project's final_3d_tracks_df keeps pointing at the figure's tracks
(protect_final_3d_tracks_df is set while tracking and restored afterwards). Then cross_network_proxy.py compares the
five networks object by object per condition: pairwise agreement and the rank-one accuracy estimate, an upper bound
(errors every network shares are invisible; +0.8 pt mean, up to +4.7 pt, over the benchmark recordings).

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.cross_network            # all conditions
    python -m ...cross_network --conditions larval --reps 1 2 --skip_proxy
    python -m ...cross_network --proxy_only

Outputs in <output_dir>/cross_network/: tracks/<tag>.h5 (key pred_all: volumes x tracks, raw segmentation ids),
cross_network_proxy.jsonl and proxy.log. Tags novel_trial59[r<k>]_<condition>, so the proxy groups by condition.
Resumable: a replicate whose pred_all exists is skipped.
"""
import argparse
import contextlib
import os
import subprocess
import sys

import pandas as pd

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import load_conditions

FIGURE_SUBFOLDER = '3-tracking/barlow_tracker'


def replicate_network(network, k):
    """round_shared_v1/trial_59/zimmer_1128/resnet50.pth -> .../zimmer_1128_rep<k>/resnet50.pth (k = 0: itself)."""
    if k == 0:
        return network
    d = os.path.dirname(network)
    out = os.path.join(os.path.dirname(d), f'{os.path.basename(d)}_rep{k}', os.path.basename(network))
    if not os.path.exists(out):
        raise FileNotFoundError(out)
    return out


def tag(condition, k):
    return f"novel_trial59{'' if k == 0 else f'r{k}'}_{condition}"


def to_pred_all(df_tracks):
    """wbfm track dataframe (track, field) -> volumes x tracks of raw segmentation ids (NaN = none)."""
    return df_tracks.xs('raw_segmentation_id', level=1, axis=1).astype(float)


@contextlib.contextmanager
def without_final_tracks():
    """Load projects as if they had no final tracks, as when retrack.py made the figure's tracks.

    Since then final_3d_tracks_df points at those tracks and transfer_ids.py named some of them, so embedding would
    name objects after the figure's tracks (data_loading) while build_embedding_metadata only knows the finished
    ones: AssertionError 'Found neuron in object named ...'. The figure run saw every object as untracked
    (linear_ind_to_gt_ind all -1); this keeps the replicates' embedding and propagation identical in setup.
    """
    from unittest import mock
    from wbfm.utils.projects.finished_project_data import ProjectData
    with mock.patch.object(ProjectData, 'final_tracks', property(lambda self: None, lambda self, value: None)):
        yield


def track_replicate(project_config_path, network, subfolder):
    import torch
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from barlow_track.utils.track_using_barlow import track_using_barlow_from_config

    cfg = ModularProjectConfig(project_config_path).get_tracking_config()
    had, before = 'protect_final_3d_tracks_df' in cfg.config, cfg.config.get('protect_final_3d_tracks_df')
    final_before = cfg.config.get('final_3d_tracks_df')
    cfg.config['protect_final_3d_tracks_df'] = True
    cfg.update_self_on_disk()
    try:
        with without_final_tracks():
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            try:
                track_using_barlow_from_config(ModularProjectConfig(project_config_path), model_fname=network,
                                               results_subfolder=subfolder, clusterer_opt=dict(device=device))
            except torch.cuda.OutOfMemoryError:
                print('CUDA OOM in label propagation; retrying on CPU from the saved embedding', flush=True)
                torch.cuda.empty_cache()
                track_using_barlow_from_config(ModularProjectConfig(project_config_path), model_fname=network,
                                               results_subfolder=subfolder, clusterer_opt=dict(device='cpu'))
    finally:
        cfg = ModularProjectConfig(project_config_path).get_tracking_config()
        if had:
            cfg.config['protect_final_3d_tracks_df'] = before
        else:
            cfg.config.pop('protect_final_3d_tracks_df', None)
        cfg.update_self_on_disk()
    after = ModularProjectConfig(project_config_path).get_tracking_config().config.get('final_3d_tracks_df')
    if after != final_before:
        raise RuntimeError(f'{project_config_path}: final_3d_tracks_df changed {final_before} -> {after}')
    return os.path.join(os.path.dirname(project_config_path), subfolder, 'df_barlow_tracks.h5')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', nargs='*', help='condition keys (default: every re-tracked condition)')
    ap.add_argument('--reps', nargs='*', type=int, default=[1, 2, 3, 4], help='replicate networks to track with')
    ap.add_argument('--skip_proxy', action='store_true')
    ap.add_argument('--proxy_only', action='store_true')
    a = ap.parse_args()
    cfg = load_conditions()
    conditions = cfg['conditions']
    out = os.path.join(cfg['output_dir'], 'cross_network')
    tracks_dir = os.path.join(out, 'tracks')
    os.makedirs(tracks_dir, exist_ok=True)
    keys = a.conditions or [k for k, c in conditions.items() if c['retrack']]
    n_fail = 0
    for key in ([] if a.proxy_only else keys):
        c = conditions[key]
        for k in [0] + [r for r in a.reps if r != 0]:
            dst = os.path.join(tracks_dir, f'{tag(key, k)}.h5')
            if os.path.exists(dst):
                print(f'{key} rep{k}: done', flush=True)
                continue
            try:
                if k == 0:  # the figure's own tracks
                    src = os.path.join(os.path.dirname(c['new']), FIGURE_SUBFOLDER, 'df_barlow_tracks.h5')
                else:
                    print(f'{key} rep{k}: tracking with {replicate_network(cfg["network"], k)}', flush=True)
                    src = track_replicate(c['new'], replicate_network(cfg['network'], k),
                                          f'{FIGURE_SUBFOLDER}_rep{k}')
                pred = to_pred_all(pd.read_hdf(src))
                pred.to_hdf(dst + '.tmp', key='pred_all', mode='w')
                os.replace(dst + '.tmp', dst)
                print(f'{key} rep{k}: {pred.shape[1]} tracks over {pred.shape[0]} volumes -> {dst}', flush=True)
            except Exception as e:
                n_fail += 1
                print(f'{key} rep{k}: FAILED {e!r}', flush=True)
                import traceback
                traceback.print_exc()
    if not a.skip_proxy:
        proxy = os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 3, 'scratch', 'gt_free_proxy',
                             'cross_network_proxy.py')
        with open(os.path.join(out, 'proxy.log'), 'w') as log:
            subprocess.run([sys.executable, '-u', os.path.normpath(proxy), '--tracks_dir', tracks_dir,
                            '--out', os.path.join(out, 'cross_network_proxy.jsonl')], stdout=log, stderr=subprocess.STDOUT,
                           check=False)
        print(open(os.path.join(out, 'proxy.log')).read()[-3000:], flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
