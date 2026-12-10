"""Re-track the scored cells of a round from their cached embeddings with another tracker setting, saving tracks.

Every cell (latest record per tag) of <round_dir>/exp_results.jsonl is scored again with its recorded
evaluation settings, except the label propagation recipe / clustering given here. Nothing is trained and,
as long as <round_dir>/emb_cache holds the cell's embedding, nothing is embedded. Records go to a SEPARATE
jsonl (default <round_dir>/exp_results_<name>.jsonl, name = v2 | legacy | global), so the round's own
records and its resume logic are untouched; the predicted tracks go to <round_dir>/tracks_<name>/<tag>.h5
(keys gt, pred_matched, pred_all: eval_accuracy --save_tracks), the input of cross_network_proxy.py.

Slurm goes through the sweeps' own machinery: --slurm N makes this script a dispatcher (run it with
sbatch_dispatcher.sbatch and BARLOW_DISPATCHER, as optimize_hyperparameters.py / optimize_shared_config.py are)
that submits N shard jobs with submitit, using optimize_hyperparameters' job parameters (train_job_params:
one GPU; cpu_eval_job_params with --track_device cpu), waits for them and, with --then_proxy, runs
cross_network_proxy.py on the saved tracks.

    BARLOW_DISPATCHER=barlow_track/scripts/scratch/gt_free_proxy/rescore_round.py sbatch --output=<log> \
        barlow_track/scripts/sbatch_dispatcher.sbatch --round_dir <round> --labelprop v2 --slurm 8 --then_proxy
    ... --cluster global --trials 59 --track_device cpu --slurm 1   # HDBSCAN on trial 59's networks only
    python .../rescore_round.py --round_dir <round> --list          # print the cells and exit
    python .../rescore_round.py --round_dir <round> --shard 0 --num_shards 8   # one shard, in this process
    ... --relabel leifer_stardist_strict=leifer_stardist_paper --slurm 4   # the same networks and embeddings, scored
                                                                          # against another benchmark label's GT
    ... --records exp_results_transfer_v2.jsonl --relabel ...   # cells recorded in another jsonl of the round

--relabel OLD=NEW rescores the cells of label OLD as label NEW (DATASETS[NEW]: same project, its own GT and
gt_matching): tag <prefix>OLD -> <prefix>NEW, the record's cached embedding is read as is (the cache key still
checks checkpoint and data), and a recorded visnet_z_scale override is passed on. NEW must crop from the same project.

Finished cells are skipped on a rerun.
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
import zlib

# settings of the recorded evaluation that are passed on unchanged
_KEEP = ('lab', 'source', 'seed', 'descriptor_stage', 'center_per_volume', 'l2_per_volume', 'crop_window',
         'svd', 'gt_matching')


def latest_records(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get('tag'):
                out[rec['tag']] = rec
    return out


def cell_kwargs(rec):
    """evaluate_trained_checkpoint keywords reproducing a record's evaluation (tracker settings excluded)."""
    kw = {k: rec[k] for k in _KEEP if rec.get(k) is not None}
    kw['round_crop_centers'] = rec.get('crop_center') == 'round'
    for k in ('nwb_objects', 'nwb_gt_mapping'):
        if rec.get(k) is not None:
            kw[k] = rec[k]
    return kw


def select_cells(records, trials=None, labs=None, no_replicates=False):
    cells = []
    for tag in sorted(records):
        rec = records[tag]
        if rec.get('accuracy') is None or rec.get('max_frames') or not rec.get('weights'):
            continue
        m = re.search(r'_trial(\d+)(r\d+)?_', tag)
        if trials and (m is None or int(m.group(1)) not in trials):
            continue
        if no_replicates and m is not None and m.group(2):
            continue
        if labs and rec.get('lab') not in labs:
            continue
        cells.append(rec)
    return cells


HDBSCAN_DEFAULTS = (0.5, 0.02)  # WormClusterTracker's min_cluster_size / min_samples (fractions of the frames)


def hdbscan_settings(a):
    return (a.hdbscan_min_cluster_size if a.hdbscan_min_cluster_size is not None else HDBSCAN_DEFAULTS[0],
            a.hdbscan_min_samples if a.hdbscan_min_samples is not None else HDBSCAN_DEFAULTS[1])


def variant_name(a):
    """Output name of a rescore setting: the recipe for labelprop; for global clustering the variant and its HDBSCAN
    setting, always spelled out (global_mcs0.5_ms0.02 at the defaults). These rescores keep the most confident object
    of a repeated (volume, cluster), so their records never join the older exp_results_global.jsonl (first object
    kept, no setting in the name)."""
    if a.cluster == 'labelprop':
        return a.labelprop
    mcs, ms = hdbscan_settings(a)
    return f'{a.cluster}_mcs{mcs}_ms{ms}'


def paths(a):
    rd = os.path.abspath(a.round_dir)
    name = variant_name(a)
    return (rd, name, a.out_jsonl or os.path.join(rd, f'exp_results_{name}.jsonl'),
            a.tracks_dir or os.path.join(rd, f'tracks_{name}'), a.emb_dir or os.path.join(rd, 'emb_cache'))


def relabel_cell(rec, old, new, datasets=None):
    """(new tag, evaluate_trained_checkpoint keywords) scoring a recorded cell of label `old` as label `new`."""
    if datasets is None:
        from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS as datasets
    ds = datasets[new]
    if rec.get('lab') != old or not rec['tag'].endswith(old):
        raise ValueError(f"{rec['tag']}: not a cell of {old}")
    if ds.get('source', 'project') != rec.get('source', 'project') or \
            os.path.realpath(os.path.join(ds['project'], 'project_config.yaml')) != os.path.realpath(rec['project']):
        raise ValueError(f"{new} does not crop from {rec['project']}: its embedding cannot be reused")
    kw = cell_kwargs(rec)
    kw.update(lab=new, gt=ds['gt'], gt_matching=ds.get('gt_matching', kw.get('gt_matching', 'nandist')),
              emb_file=rec.get('emb_path'))
    if rec.get('visnet_z_scale_override'):
        kw['visnet_z_scale'] = rec['visnet_z_scale']
    return rec['tag'][:len(rec['tag']) - len(old)] + new, kw


def same_label_kwargs(rec):
    """evaluate_trained_checkpoint keywords re-tracking a recorded cell on its own label: its GT, its cached embedding
    (emb_path may name another label's file, e.g. pooled cells share the strict-label embedding) and a recorded
    visnet_z_scale override (required for networks trained on several recordings, e.g. the pooled round)."""
    kw = dict(cell_kwargs(rec), gt=rec.get('gt'))
    if rec.get('emb_path') and os.path.exists(rec['emb_path']):
        kw['emb_file'] = rec['emb_path']
    if rec.get('visnet_z_scale_override'):
        kw['visnet_z_scale'] = rec['visnet_z_scale']
    return kw


def source_cells(a, rd):
    labs = a.labs
    if a.relabel:
        labs = [a.relabel[0]]
    return select_cells(latest_records(os.path.join(rd, a.records)), a.trials, labs, a.no_replicates)


def run_shard(a, shard):
    """Score the cells of one shard in this process; returns the number of failed cells."""
    rd, name, out_jsonl, tracks_dir, emb_dir = paths(a)
    cells = source_cells(a, rd)
    # by a hash of the tag, not the position in the list: shards start at different times and the round's
    # jsonl can grow meanwhile (held-out cells), which shifts positions and left cells in no shard
    mine = [c for c in cells if zlib.crc32(c['tag'].encode()) % a.num_shards == shard]
    print(f"{len(cells)} cells in {rd}; shard {shard}/{a.num_shards}: {len(mine)}; -> {out_jsonl}", flush=True)
    os.makedirs(tracks_dir, exist_ok=True)
    from barlow_track.scripts.eval_accuracy import evaluate_trained_checkpoint
    n_fail = 0
    for c in mine:
        tag, kw = relabel_cell(c, *a.relabel) if a.relabel else (c['tag'], same_label_kwargs(c))
        tracks = os.path.join(tracks_dir, f'{tag}.h5')
        done = latest_records(out_jsonl).get(tag)
        if done is not None and done.get('accuracy') is not None and os.path.exists(tracks):
            print(f"{tag}: done ({done['accuracy']:.4f})", flush=True)
            continue
        if not os.path.exists(c.get('emb_path') or ''):
            print(f"{tag}: WARNING no cached embedding at {c.get('emb_path')}; it will be embedded again", flush=True)
        t0 = time.time()
        try:
            rec = evaluate_trained_checkpoint(
                weights=c['weights'], project=c.get('project'), tag=tag,
                results_jsonl=out_jsonl, emb_dir=emb_dir, cluster=a.cluster, labelprop=a.labelprop,
                track_device=a.track_device, save_tracks=tracks,
                **(dict(zip(('hdbscan_min_cluster_size', 'hdbscan_min_samples'), hdbscan_settings(a)),
                        duplicate_rule='confidence') if a.cluster != 'labelprop' else {}),
                extra_record=dict(rescore_of=os.path.join(rd, a.records), rescore_tag=c['tag'],
                                  recorded_accuracy=c['accuracy'], recorded_labelprop=c.get('labelprop') or 'legacy',
                                  **(dict(relabel_of=a.relabel[0]) if a.relabel else {})),
                **kw)
            print(f"{tag}: {name} accuracy {rec.get('accuracy'):.4f} (recorded {c['accuracy']:.4f}) "
                  f"in {time.time() - t0:.0f}s", flush=True)
        except Exception:
            n_fail += 1
            print(f"{tag}: FAILED\n{traceback.format_exc()}", flush=True)
    print(f"shard {shard} finished, {n_fail} failed of {len(mine)}", flush=True)
    return n_fail


def dispatch(a):
    """Submit the shards as Slurm jobs through submitit with the sweeps' job parameters, and wait."""
    from submitit import AutoExecutor
    from barlow_track.scripts import optimize_hyperparameters as oh
    rd, name, out_jsonl, tracks_dir, _ = paths(a)
    a.num_shards = a.slurm
    executor = AutoExecutor(folder=os.path.join(rd, 'slurm'), cluster='slurm')
    job_name = f'rescore_{name}_{os.path.basename(rd)}'
    if a.track_device == 'cpu':
        executor.update_parameters(**oh.cpu_eval_job_params({}, a.minutes, job_name))
    else:
        executor.update_parameters(timeout_min=a.minutes + 60, **oh.train_job_params({}, job_name))
    for v in oh._DISPATCH_THREAD_VARS:
        os.environ.pop(v, None)
    jobs = {s: executor.submit(run_shard, a, s) for s in range(a.slurm)}
    for v in oh._DISPATCH_THREAD_VARS:
        os.environ[v] = '1'
    print(f"Submitted {len(jobs)} shard jobs ({oh.slurm_duration(a.minutes + 60)} each): "
          f"{[j.job_id for j in jobs.values()]}", flush=True)
    n_fail, t0 = 0, time.time()
    while jobs:
        for s, job in list(jobs.items()):
            if not job.done():
                continue
            try:
                n_fail += int(job.result())
            except Exception as e:
                n_fail += 1
                print(f"shard {s} (job {job.job_id}): job error {e}", flush=True)
            del jobs[s]
        if jobs:
            print(f"t={time.time() - t0:.0f}s: {len(jobs)} shards running, "
                  f"{len(latest_records(out_jsonl))} cells recorded", flush=True)
            time.sleep(600)
    print(f"all shards finished; {n_fail} failed cells or jobs; {len(latest_records(out_jsonl))} cells recorded",
          flush=True)
    if a.then_proxy:
        import subprocess
        proxy = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cross_network_proxy.py')
        subprocess.run([sys.executable, '-u', proxy, '--tracks_dir', tracks_dir, '--results', out_jsonl,
                        '--out', os.path.join(rd, f'cross_network_proxy_{name}.jsonl')], check=False)
    return n_fail


def main():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4)))  # repo root
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--round_dir', required=True)
    from barlow_track.utils.labelprop_recipes import LABELPROP_RECIPES
    ap.add_argument('--labelprop', choices=sorted(LABELPROP_RECIPES), default='v2',
                    help='label propagation recipe; v2_noE2 / v2_noE3 / v2_noexcl are the exclusivity ablations')
    from barlow_track.scripts.eval_accuracy import GLOBAL_CLUSTER
    ap.add_argument('--cluster', choices=['labelprop'] + sorted(GLOBAL_CLUSTER), default='labelprop',
                    help='global*: HDBSCAN variants of the exclusivity ablation (eval_accuracy --help); they keep '
                         'the most confident object of a repeated (volume, cluster)')
    ap.add_argument('--hdbscan_min_cluster_size', type=float, default=None,
                    help='global clustering: HDBSCAN min_cluster_size (fraction of frames if < 1); default 0.5')
    ap.add_argument('--hdbscan_min_samples', type=float, default=None,
                    help='global clustering: HDBSCAN min_samples (fraction of frames if < 1); default 0.02')
    ap.add_argument('--no_replicates', action='store_true',
                    help='skip replicate cells (tags _trial<N>r<k>_), e.g. for a parameter grid')
    ap.add_argument('--trials', nargs='+', type=int, default=None, help='only these trial numbers')
    ap.add_argument('--labs', nargs='+', default=None, help='only these recordings')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--slurm', type=int, default=0, help='dispatcher mode: submit this many shard jobs and wait')
    ap.add_argument('--minutes', type=int, default=1440, help='--slurm: walltime budget of a shard job')
    ap.add_argument('--then_proxy', action='store_true', help='--slurm: run cross_network_proxy.py afterwards')
    ap.add_argument('--track_device', default='cuda')
    ap.add_argument('--out_jsonl', default=None)
    ap.add_argument('--tracks_dir', default=None)
    ap.add_argument('--emb_dir', default=None)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--records', default='exp_results.jsonl',
                    help="the round's jsonl whose cells are rescored (e.g. exp_results_transfer_v2.jsonl)")
    ap.add_argument('--relabel', default=None, metavar='OLD=NEW',
                    help='rescore the cells of benchmark label OLD as label NEW (its GT and gt_matching)')
    a = ap.parse_args()
    if a.relabel:
        a.relabel = tuple(a.relabel.split('='))
        if len(a.relabel) != 2:
            ap.error('--relabel takes OLD=NEW')
    if a.list:
        # 'done' exactly as run_shard skips a cell: a recorded accuracy in the output jsonl and its tracks file
        rd, _, out_jsonl, tracks_dir, _ = paths(a)
        done = latest_records(out_jsonl)
        for c in source_cells(a, rd):
            tag = relabel_cell(c, *a.relabel)[0] if a.relabel else c['tag']
            d = done.get(tag)
            skip = d is not None and d.get('accuracy') is not None and os.path.exists(os.path.join(tracks_dir, f'{tag}.h5'))
            print(tag, c['lab'], f"{c['accuracy']:.4f}", 'done (skipped)' if skip else f'todo -> {out_jsonl}')
        return
    sys.exit(1 if (dispatch(a) if a.slurm else run_shard(a, a.shard)) else 0)


if __name__ == '__main__':
    main()
