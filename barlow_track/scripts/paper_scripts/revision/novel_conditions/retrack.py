"""Re-track the novel-condition projects (made by make_projects.py), move the manual IDs over, and extract traces.

Per condition, in order, each step skipped when its output exists (--force STEP to redo):
    track   embed with the revision network + label propagation  -> 3-tracking/barlow_tracker/df_barlow_tracks.h5
    ids     transfer_ids.py                                        -> 3-tracking/manual_annotation/manual_annotation.xlsx
    traces  wbfm step 4                                            -> 4-traces/green_traces.h5 (and red, etc.)

Conditions run one after another (one GPU). Embedding and label propagation use the GPU if there is one; a CUDA OOM
in label propagation retries on CPU from the saved embedding. Each finished step appends a record to
<output_dir>/status.jsonl. Run from the barlow_track repo root (see run_local.sh):

    python -m barlow_track.scripts.paper_scripts.revision.novel_conditions.retrack [--conditions larval ...]
"""
import argparse
import datetime
import json
import time
import traceback
from pathlib import Path

from barlow_track.scripts.paper_scripts.revision.novel_conditions.common import git_commit, load_conditions, select

STEPS = ['track', 'ids', 'traces']
REPO = Path(__file__).resolve().parents[5]


def outputs(c):
    d = Path(c['new_dir'])
    return dict(track=d / '3-tracking' / 'barlow_tracker' / 'df_barlow_tracks.h5',
                ids=d / '3-tracking' / 'manual_annotation' / 'id_transfer_report.csv',
                traces=d / '4-traces' / 'green_traces.h5')


def step_track(c, cfg):
    import torch
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from barlow_track.utils.track_using_barlow import track_using_barlow_from_config

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    project_cfg = ModularProjectConfig(c['new'])
    try:
        track_using_barlow_from_config(project_cfg, model_fname=cfg['network'], clusterer_opt=dict(device=device))
    except torch.cuda.OutOfMemoryError:
        print('CUDA OOM in label propagation; retrying on CPU from the saved embedding', flush=True)
        torch.cuda.empty_cache()
        track_using_barlow_from_config(ModularProjectConfig(c['new']), model_fname=cfg['network'],
                                       clusterer_opt=dict(device='cpu'))


def step_ids(c, cfg):
    from barlow_track.scripts.paper_scripts.revision.novel_conditions.transfer_ids import summarize, transfer_project
    report = transfer_project(c['original'], c['new'])
    print(summarize(report), flush=True)
    return dict(ids=summarize(report))


def step_traces(c, cfg):
    from wbfm.pipeline.traces import full_step_4_make_traces_from_config
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    full_step_4_make_traces_from_config(ModularProjectConfig(c['new']))
    # An empty PPCA outlier mask means wbfm skipped outlier removal in the paper traces (see refresh_paper_traces.py)
    from barlow_track.scripts.paper_scripts.revision.novel_conditions.refresh_paper_traces import refresh
    if refresh(c):
        return dict(paper_traces='recomputed after an empty PPCA outlier mask')


def run(c, cfg, force=(), only=None):
    out = outputs(c)
    if not Path(c['new']).exists():
        raise FileNotFoundError(f"{c['new']} missing; run make_projects.py first")
    status = Path(cfg['output_dir']) / 'status.jsonl'
    status.parent.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        if only and step not in only:
            continue
        if out[step].exists() and step not in force:
            print(f"[{c['key']}] {step}: done ({out[step]})", flush=True)
            continue
        print(f"[{c['key']}] {step}: running", flush=True)
        t0 = time.time()
        extra = globals()[f'step_{step}'](c, cfg) or {}
        rec = dict(condition=c['key'], step=step, seconds=round(time.time() - t0), output=str(out[step]),
                   finished=datetime.datetime.now().isoformat(timespec='seconds'), network=cfg['network'],
                   commit=git_commit(REPO), **extra)
        with open(status, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(f"[{c['key']}] {step}: finished in {rec['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', nargs='*', help='condition keys (default: all re-tracked conditions)')
    ap.add_argument('--steps', nargs='*', choices=STEPS, help='only these steps')
    ap.add_argument('--force', nargs='*', default=[], choices=STEPS, help='redo these steps even if done')
    ap.add_argument('--keep_going', action='store_true', help='continue with the next condition after a failure')
    a = ap.parse_args()
    cfg = load_conditions()
    failed = []
    for c in select(cfg, a.conditions, retrack_only=True):
        try:
            run(c, cfg, force=a.force, only=a.steps)
        except Exception:
            traceback.print_exc()
            failed.append(c['key'])
            if not a.keep_going:
                raise
    if failed:
        raise SystemExit(f'Failed: {failed}')


if __name__ == '__main__':
    main()
