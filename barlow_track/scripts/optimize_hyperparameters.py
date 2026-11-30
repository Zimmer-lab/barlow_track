# Use the Ax library to optimize hyperparameters
# See: https://ax.dev/tutorials/submitit.html
import argparse
import inspect
import logging
import os
import re
import copy
# This script only dispatches jobs; its own BLAS thread pools must stay tiny
# or imports (scipy via ax/botorch) can exhaust threads on login nodes
# ("pthread_create failed ... Resource temporarily unavailable").
# setdefault: an explicit export in the shell still wins (e.g. for workers).
# _DISPATCH_THREAD_VARS tracks the ones WE set, so submissions can strip them
# again -- trial workers must not inherit the dispatcher cap.
_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_DISPATCH_THREAD_VARS = [v for v in _THREAD_VARS if v not in os.environ]
for _v in _DISPATCH_THREAD_VARS:
    os.environ[_v] = "1"
import time
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from ax.service.ax_client import AxClient, ObjectiveProperties
from ax.service.utils.report_utils import exp_to_df
import yaml  # We are only using this for reading
from ruamel.yaml import YAML
from submitit import AutoExecutor, LocalJob, DebugJob
from submitit.core.utils import UncompletedJobError
from itertools import product
from barlow_track.scripts.train_barlow_clusterer import (CHECKPOINT_NAME, HEARTBEAT_NAME, resumable_epoch,
                                                         train_barlow_network)
from barlow_track.scripts.eval_accuracy import evaluate_trained_checkpoint, preflight_trained_eval
try:
    from barlow_track.utils.barlow import PretrainedArchitectureMismatchError
except ImportError as e:
    raise ImportError(
        "Installed barlow_track package is stale (no PretrainedArchitectureMismatchError); "
        "it shadows your checkout. Reinstall from your checkout, e.g.: "
        "pip install --no-deps -e <path-to-barlow_track-checkout>"
    ) from e
from barlow_track.utils.utils_ground_truth import (check_training_finished, discover_trials,
                                                   extract_val_from_json, read_results_by_tag,
                                                   record_tag)
from barlow_track.utils.utils_seeding import replicate_seed, search_trial_seed

# A failed trial is reported to Ax as a FAILURE (log_trial_failure), never as a
# score. Any finite stand-in value (e.g. -1e6 for an accuracy in [0, 1]) is an
# outlier that dominates the GP's outcome standardization and flattens every real
# score; a failed trial carries no information about its parameters anyway.
# Default number of failures in a row after which the sweep stops: a config
# error that breaks every trial must not burn the whole budget.
DEFAULT_MAX_CONSECUTIVE_FAILURES = 3


def objective_value(score):
    """Raw objective value for Ax, or None if the score is unusable (a failure).

    No sign flipping: the direction lives in the experiment's minimize flag, so
    the objective column stays the readable metric (a loss, or an accuracy).
    """
    try:
        if score is None or not np.isfinite(score):
            return None
    except TypeError:
        return None
    return float(score)


def trial_failed(result):
    """True if a trial's returned raw data carries no usable objective value."""
    return not isinstance(result, dict) or objective_value(result.get('result')) is None


def log_trial_failure(ax_client, trial_index):
    """Mark a trial FAILED in Ax, so it is excluded from the model fit.

    Ax only fails RUNNING trials; grid/one-at-a-time sweeps create theirs with
    experiment.new_trial(), which leaves them CANDIDATE, so run them first.
    """
    trial = ax_client.experiment.trials[trial_index]
    if trial.status.is_candidate:
        trial.mark_running(no_runner_required=True)
    ax_client.log_trial_failure(trial_index=trial_index)


class ConsecutiveFailureGuard:
    """Stops a sweep after `max_failures` failed trials in a row (0 disables).

    One success resets the count: isolated failures (an OOM, a bad node) are
    expected in a long sweep, a streak means every trial is broken the same way.
    """

    def __init__(self, max_failures=DEFAULT_MAX_CONSECUTIVE_FAILURES):
        # None: the template key is present but empty, i.e. keep the default
        self.max_failures = DEFAULT_MAX_CONSECUTIVE_FAILURES if max_failures is None else int(max_failures)
        self.streak = 0

    def record(self, failed):
        """Count one finished trial; True if the sweep should stop now."""
        self.streak = self.streak + 1 if failed else 0
        return 0 < self.max_failures <= self.streak


# Times the live dispatcher resubmits one trial whose training job ended unfinished (walltime,
# preemption, node failure) into its own folder, where training resumes from the checkpoint
DEFAULT_MAX_RESUMES = 3
# A relaunched dispatcher leaves out an unfinished trial whose folder changed this recently: its
# job (of a dispatcher that died) may still be running there
DEFAULT_RESUME_STALE_MINUTES = 60


def job_interrupted(job_died, result):
    """True if a trial's job ended without finishing on its own: the job produced no result
    (submitit raised: killed, node failure), or training reported submitit's walltime /
    preemption signal (evaluate's 'interrupted'). A crash inside training is not one: rerun
    from its checkpoint, a deterministic crash would only repeat."""
    return bool(job_died) or (isinstance(result, dict) and bool(result.get('interrupted')))


def trial_activity_age_minutes(trial_dir):
    """Minutes since a trial's training last showed activity (its heartbeat, checkpoint or log
    files), or None if there is none. Training touches the heartbeat about once a minute; runs
    of code without it still write the checkpoint each epoch and plots into log/."""
    paths = [os.path.join(trial_dir, HEARTBEAT_NAME), os.path.join(trial_dir, CHECKPOINT_NAME)]
    log_dir = os.path.join(trial_dir, 'log')
    if os.path.isdir(log_dir):
        paths += [os.path.join(log_dir, f) for f in os.listdir(log_dir)]
    mtimes = [os.path.getmtime(p) for p in paths if os.path.isfile(p)]
    return (time.time() - max(mtimes)) / 60 if mtimes else None


def job_budget_minutes(epochs, objective_minutes=0, train_hours=None):
    """Walltime of one trial's job: training, plus the objective eval if any.

    Training gets the same budget under both objectives (about 100 epochs per
    day, plus half a day of headroom), so an accuracy trial is never cut short
    in training where a loss trial would have finished. The eval budget is
    added on top, with an hour of headroom; objective_minutes=0 means the loss
    objective, which has no eval. train_hours (template key) replaces the
    training budget for rounds slower than ~100 epochs a day: the legacy
    per-crop transforms run ~45 min an epoch on the cluster, so 50 epochs hit
    the default 36 h (round_flavell_paper_ablation trials 2, 8, 9).
    """
    if train_hours:
        train_minutes = int(round(float(train_hours) * 60))
    else:
        num_days = int(epochs / 100) + 1
        train_minutes = num_days * 24 * 60 + 12 * 60
    eval_minutes = objective_minutes + 60 if objective_minutes else 0
    return train_minutes + eval_minutes


def train_job_params(hyperparameter_args, job_name=None):
    """Slurm parameters (but the walltime) of a sweep's training jobs.

    By default one GPU. `train_cpu_job: true` (off by default) asks for no GPU, with
    `train_cpu_job_cpus` / `train_cpu_job_mem`: for keypoints-only (position-only)
    networks, which load no volumes. Locally an h512 / 600-frame network trained ~12x
    slower on 16 CPU threads than on the GPU (1180 vs 94 s an epoch, under load), so
    such rounds need a train_hours of their own; CPU jobs are plentiful, GPU slots are not.
    """
    h = hyperparameter_args
    params = dict(slurm_job_name=job_name if job_name is not None else "barlow_hyperparameter_search",
                  slurm_additional_parameters={"no-requeue": True})  # bash equivalent (no-arg flag): #SBATCH --no-requeue
    if h.get('train_cpu_job', False):
        params.update(cpus_per_task=int(h.get('train_cpu_job_cpus', 16)),
                      slurm_mem=str(h.get('train_cpu_job_mem', '64G')))
    else:
        # train_gpu_job_cpus: training uses cpus - 2 DataLoader workers (train_barlow_clusterer
        # _auto_num_workers); the T4 nodes have 32-64 cores, the others 64-128
        params.update(cpus_per_task=int(h.get('train_gpu_job_cpus', 8)), slurm_mem="128G", slurm_gres="gpu:1",
                      slurm_constraint="l40s|a30|t4|l4")
    return params


def default_objective_track_device(hyperparameter_args):
    """'cuda' when the objective eval runs inside the trial's GPU job, else 'cpu'."""
    h = hyperparameter_args
    return 'cpu' if (h.get('objective_cpu_job', False) or h.get('train_cpu_job', False)) else 'cuda'


def cpu_eval_job_params(hyperparameter_args, objective_minutes, job_name=None):
    """Slurm parameters of the CPU-only eval jobs of an `objective_cpu_job: true` sweep.

    The trial's GPU job then only trains; embedding, label propagation and scoring run in a
    job of their own with no GPU. Opt-in only: since label propagation runs on the GPU
    (~2 min vs ~14 min on 16 CPUs for Leifer, and Leifer's CPU embedding ~14 min), scoring
    inside the trial's GPU job is faster end to end and needs no second job.
    """
    h = hyperparameter_args
    return dict(timeout_min=int(objective_minutes) + 60,
                cpus_per_task=int(h.get('objective_cpu_job_cpus', 16)),
                slurm_mem=str(h.get('objective_cpu_job_mem', '64G')),
                slurm_job_name=f"{job_name or 'barlow_hyperparameter_search'}_eval",
                slurm_additional_parameters={"no-requeue": True})


def slurm_duration(minutes):
    """Minutes -> a #SBATCH --time string (D-HH:MM:SS, or HH:MM:SS under a day)."""
    minutes = int(minutes)
    days, rem = divmod(minutes, 24 * 60)
    hours, rem = divmod(rem, 60)
    if days:
        return f"{days}-{hours:02d}:{rem:02d}:00"
    return f"{hours}:{rem:02d}:00"


def checkpoint_path(trial_dir, model_fname='resnet50.pth'):
    """Final checkpoint of a trial, or None if the trial never produced one."""
    path = os.path.join(trial_dir, model_fname)
    return path if os.path.isfile(path) else None


def trial_number(trial_dir):
    """The N of trial_N. Raises if the folder is not a trial folder."""
    num = trial_number_or_none(trial_dir)
    if num is None:
        raise ValueError(f"{trial_dir!r} is not a trial_N folder")
    return num


def trial_number_or_none(trial_dir):
    """The N of trial_N, or None if the folder is not a trial folder."""
    match = re.search(r"trial_(\d+)", os.path.basename(os.path.normpath(str(trial_dir))))
    return int(match.group(1)) if match else None


def _finite_or_none(value):
    """Plain float, or None for missing/NaN/inf values (JSON has no NaN)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def objective_mean(mean_and_variance):
    """The objective's mean out of whatever shape Ax returned.

    Ax versions disagree: some return ({'result': mean}, {'result': sem}),
    others a bare (mean, sem). The sweep has a single objective, so take the
    first value either way and refuse to guess beyond that.
    """
    mean = mean_and_variance[0] if mean_and_variance else None
    if isinstance(mean, dict):
        mean = next(iter(mean.values()), None)
    return _finite_or_none(mean)


def create_sweep_experiment(ax_client, parameters, accuracy_objective):
    """Create the Ax experiment with the objective's direction attached.

    Loss is minimized, accuracy is maximized. The direction lives here and
    nowhere else -- scores are reported unnegated, so the objective column in
    the sweep log stays the readable metric (a loss, or an accuracy in [0, 1]).
    """
    ax_client.create_experiment(
        name="my_experiment",
        # Deep-copy: create_experiment() mutates these dicts in place (e.g.
        # single-value choices become fixed parameters), which would corrupt
        # the direct/one-at-a-time sweep logic below that reads the originals.
        parameters=copy.deepcopy(parameters),
        objectives={"result": ObjectiveProperties(minimize=not accuracy_objective)},
    )


def _eval_num_seeds(hyperparameter_args):
    from barlow_track.utils.labelprop_recipes import eval_num_seeds
    n = hyperparameter_args.get('objective_num_seeds')
    return eval_num_seeds(hyperparameter_args.get('objective_labelprop', 'legacy'), None if n is None else int(n))


def resolve_objective(hyperparameter_args):
    """Read the template's objective settings (see the template header).

    Returns (objective, dataset_label, eval_kwargs). 'loss' keeps the historical
    behaviour exactly; 'accuracy' scores each trial by full-video tracking on
    the trial's own training project. Dataset labels and every knob of the eval
    are template keys, but the PROJECT is never one of them: it is always the
    trial's own project_path.
    """
    objective = (hyperparameter_args.get('objective') or 'loss').strip().lower()
    if objective not in ('loss', 'accuracy'):
        raise ValueError(f"Unknown objective {objective!r}; use 'loss' or 'accuracy'")
    accuracy_objective = objective == 'accuracy'
    # The label recorded for this cell. Set it to the benchmark dataset name
    # whose project IS this training project (e.g. zimmer_1128) so a later
    # cross-dataset benchmark recognizes the cell and skips re-embedding it.
    dataset_label = hyperparameter_args.get('objective_dataset') or None
    if accuracy_objective and dataset_label is None:
        dataset_label = 'train'
        logging.warning(
            "objective_dataset is not set in the template: recording these evaluations under "
            "label 'train'. That is not a benchmark dataset name, so the post-sweep benchmark "
            "will NOT skip this cell (it will re-embed). Set objective_dataset to the benchmark "
            "dataset whose project equals train_config.yaml project_path to make it skip.")
    eval_kwargs = dict(
        lab=dataset_label,
        source=hyperparameter_args.get('objective_source', 'project'),
        cluster=hyperparameter_args.get('objective_cluster', 'labelprop'),
        # label propagation recipe (utils/labelprop_recipes.py): 'legacy' (default, every round so far, so
        # their records and GT-free references stay comparable) or 'v2'; seed volumes default to the recipe's
        labelprop=hyperparameter_args.get('objective_labelprop', 'legacy'),
        num_seeds=_eval_num_seeds(hyperparameter_args),
        seed=int(hyperparameter_args.get('objective_seed', 0)),
        descriptor_stage=hyperparameter_args.get('objective_descriptor_stage', 'auto'),
        max_frames=hyperparameter_args.get('objective_max_frames'),
        center_per_volume=bool(hyperparameter_args.get('objective_center_per_volume', False)),
        l2_per_volume=bool(hyperparameter_args.get('objective_l2_per_volume', False)),
        svd=hyperparameter_args.get('objective_svd', 'scaled'),
        gt_matching=hyperparameter_args.get('objective_gt_matching', 'nandist'),
        # Embedding and label propagation run on the trial's own GPU: propagation there takes ~2 min for
        # a 1,536-volume Leifer video (190k objects) against ~14 min on 16 cluster CPUs, so a separate
        # CPU eval job no longer saves GPU time. A CUDA OOM redoes propagation on CPU
        # (utils_label_propagation.multi_seed_propagation); a CPU-only job (objective_cpu_job,
        # train_cpu_job) tracks on CPU.
        track_device=hyperparameter_args.get('objective_track_device', default_objective_track_device(hyperparameter_args)),
        # GPU crops slide inside the volume like training and the CPU crops (i261027-2); ignored on CPU
        crop_window=hyperparameter_args.get('objective_crop_window', 'slide'),
        # Ground truth to score against; None = the training project. Flavell's
        # project GT is the Flavell lab's tracker output, so its rounds point
        # this at the NWB file (with objective_source nwb, as the benchmark's
        # 'flavell' cell; or project, scoring the project segmentation).
        gt=hyperparameter_args.get('objective_gt') or None,
    )
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    fixed_matching = DATASETS.get(dataset_label, {}).get('gt_matching')
    if accuracy_objective and fixed_matching and eval_kwargs['gt_matching'] != fixed_matching:
        # e.g. leifer_stardist_paper: screened clicks are NaN in its GT, nandist would score them as errors
        raise ValueError(f"objective_dataset {dataset_label} is scored with gt_matching={fixed_matching}; "
                         f"set objective_gt_matching: {fixed_matching} in the template")
    if eval_kwargs['source'] == 'nwb':
        # 'all' tracks every detection of the NWB's raw_segmentation (Flavell, the Leifer
        # re-export), not only the GT objects; 'gt' (default) keeps recorded cells comparable
        eval_kwargs['nwb_objects'] = hyperparameter_args.get('objective_nwb_objects', 'gt')
        eval_kwargs['nwb_gt_mapping'] = hyperparameter_args.get('objective_nwb_gt_mapping', 'centroid')
    # objective_snapshots (default off): also score the trial's epoch_snapshots (train
    # config key) after the final checkpoint, each under <tag>_epNNN; the objective stays
    # the final checkpoint's accuracy
    eval_kwargs['snapshots'] = bool(hyperparameter_args.get('objective_snapshots', False))
    if eval_kwargs['max_frames'] is not None:
        eval_kwargs['max_frames'] = int(eval_kwargs['max_frames'])
        logging.warning(f"objective_max_frames={eval_kwargs['max_frames']}: the objective is "
                        f"measured on that many frames only. Fine for smoke tests, NOT comparable "
                        f"to a full-video evaluation.")
    return objective, dataset_label, eval_kwargs


def check_pooled_baseline(baseline_params, accuracy_objective, hyperparameter_args=None):
    """Validate a pooled (multi-recording, `project_paths`) baseline before any job is submitted.

    The entries are checked as each trial's training will check them (resolve_recordings), so a
    malformed list fails here once instead of in every trial. Pooled rounds run under
    objective: loss and are scored afterwards on every benchmark recording
    (scratch/transfer/score_pooled_round.py): the accuracy objective scores a trial on ITS OWN
    training project, which a pooled network does not have. Returns the resolved recordings
    ([] for a single-project baseline).
    """
    from barlow_track.scripts.train_barlow_clusterer import is_pooled, resolve_recordings
    cfg = SimpleNamespace(**baseline_params)
    if not is_pooled(cfg):
        return []
    if accuracy_objective:
        raise ValueError("train_config.yaml sets project_paths (pooled training on several recordings), which "
                         "objective: accuracy does not support: that objective scores each trial on its own single "
                         "training project. Use objective: loss and score the trials afterwards with "
                         "barlow_track/scripts/scratch/transfer/score_pooled_round.py.")
    recordings = resolve_recordings(cfg, int(baseline_params.get('seed', 43)))
    print(f"Pooled training on {len(recordings)} recordings: "
          + ", ".join(f"{r['label']} (z_scale {r['visnet_z_scale']})" for r in recordings), flush=True)
    if not (hyperparameter_args or {}).get('train_hours'):
        logging.warning(f"Pooled training over {len(recordings)} recordings: an epoch takes about the sum of the "
                        f"recordings' single-project epochs, but the default walltime assumes one recording. "
                        f"Set train_hours in the template.")
    return recordings


def objective_record_settings(eval_kwargs, baseline_params):
    """RECORD_SETTINGS of the records this sweep's objective writes (see utils_ground_truth).

    measure_tracking_accuracy scores against the trial's own project unless the template
    sets objective_gt.
    """
    return dict(source=eval_kwargs['source'], gt=eval_kwargs.get('gt') or baseline_params.get('project_path'),
                descriptor_stage=eval_kwargs['descriptor_stage'], cluster=eval_kwargs['cluster'],
                num_seeds=eval_kwargs['num_seeds'], seed=eval_kwargs['seed'],
                center_per_volume=eval_kwargs['center_per_volume'],
                l2_per_volume=eval_kwargs['l2_per_volume'], max_frames=eval_kwargs['max_frames'],
                nwb_objects=eval_kwargs.get('nwb_objects'),
                nwb_gt_mapping=(eval_kwargs.get('nwb_gt_mapping', 'centroid')
                                if eval_kwargs.get('nwb_objects') == 'all' else None),
                svd=eval_kwargs.get('svd', 'scaled'), gt_matching=eval_kwargs.get('gt_matching', 'nandist'),
                labelprop=eval_kwargs.get('labelprop', 'legacy'))


def measure_tracking_accuracy(args, test_losses, parent_folder, dataset_label, objective,
                              results_jsonl, emb_dir, eval_kwargs):
    """Full-video tracking accuracy of one trial's checkpoint, on its own project.

    This is the whole `objective: accuracy` body, at module level so it can be
    exercised without a GPU or a dataset. `args` is the trial's training args
    namespace; only project_dir, project_path and the losses are read.
    """
    ckpt = checkpoint_path(args.project_dir)
    if ckpt is None:
        # train_barlow_network deliberately saves no checkpoint when a trial
        # crashes, so this is a failed trial: no accuracy, and no point
        # spending an hour tracking a checkpoint that does not exist.
        raise FileNotFoundError(
            f"No checkpoint in {args.project_dir}; refusing to measure tracking accuracy "
            f"for a trial that did not finish training")
    tag = record_tag(parent_folder, trial_number(args.project_dir), dataset_label)
    # Keep the losses as per-trial diagnostics next to the accuracy: they
    # remain in log/stats.json, and go into the record so one jsonl answers
    # "which checkpoint both trains well and tracks well".
    extra = dict(objective=objective, trial_dir=os.path.abspath(args.project_dir))
    if isinstance(test_losses, dict):
        extra['test_loss'] = _finite_or_none(test_losses.get('test_loss'))
        extra['test_loss_original'] = _finite_or_none(test_losses.get('test_loss_original'))
        extra['test_loss_transpose'] = _finite_or_none(test_losses.get('test_loss_transpose'))
    extra['val_loss'] = _finite_or_none(extract_val_from_json(args.project_dir, key='val_loss'))
    # The trained model is a local of train_barlow_network and is gone by now;
    # release its GPU memory before the eval loads the checkpoint back.
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception as e:
        logging.warning(f"Could not release GPU memory before the objective eval: {e}")
    print(f"[{os.path.basename(str(args.project_dir))}] scoring tracking accuracy of {ckpt} "
          f"on its own training project (this takes tens of minutes)", flush=True)
    kwargs = {k: v for k, v in eval_kwargs.items() if k not in ('gt', 'snapshots')}
    record = evaluate_trained_checkpoint(
        weights=ckpt,
        # Same recording as training: the trial must be scored on the data it was
        # trained on and on nothing else. objective_gt only swaps in another GT file
        # of that recording (Flavell's NWB); with objective_source nwb the frames are
        # embedded from that NWB too, exactly as the benchmark's cell does.
        project=args.project_path, gt=eval_kwargs.get('gt') or args.project_path,
        tag=tag, results_jsonl=results_jsonl, emb_dir=emb_dir,
        extra_record=extra, **kwargs)
    print(f"[{os.path.basename(str(args.project_dir))}] tracking accuracy "
          f"{record['accuracy']:.4f} ({record['n_frames']} frames, {record['total']} GT "
          f"detections, {record['minutes']:.1f} min); losses kept as diagnostics", flush=True)
    if eval_kwargs.get('snapshots'):
        score_epoch_snapshots(args, tag, results_jsonl, emb_dir, eval_kwargs, extra)
    return record['accuracy']


def score_epoch_snapshots(args, tag, results_jsonl, emb_dir, eval_kwargs, extra):
    """Score each epoch snapshot of a trial (train_barlow_clusterer epoch_snapshots) as the
    objective scores its final checkpoint, under <tag>_epNNN. Snapshots already recorded with
    these settings are skipped (resume); a failure is logged and never fails the trial."""
    import glob
    snaps = sorted(glob.glob(os.path.join(args.project_dir, 'epoch_snapshots', 'epoch_*', 'resnet50.pth')))
    settings = objective_record_settings(eval_kwargs, {'project_path': args.project_path})
    done = read_results_by_tag(results_jsonl, settings=settings) if snaps else {}
    kwargs = {k: v for k, v in eval_kwargs.items() if k not in ('gt', 'snapshots')}
    for weights in snaps:
        epoch = int(os.path.basename(os.path.dirname(weights)).split('_')[-1])
        snap_tag = f"{tag}_ep{epoch:03d}"
        if snap_tag in done:
            continue
        try:
            rec = evaluate_trained_checkpoint(
                weights=weights, project=args.project_path, gt=eval_kwargs.get('gt') or args.project_path,
                tag=snap_tag, results_jsonl=results_jsonl, emb_dir=emb_dir,
                extra_record={**extra, 'snapshot_epoch': epoch}, **kwargs)
            print(f"[{os.path.basename(str(args.project_dir))}] epoch {epoch} snapshot: tracking "
                  f"accuracy {rec['accuracy']:.4f} ({rec['minutes']:.1f} min)", flush=True)
        except Exception as e:
            logging.warning(f"Epoch {epoch} snapshot of {args.project_dir} not scored: {e!r}")


def _to_yaml_safe(obj):
    """Recursively convert numpy types (and tuples) to plain python types for ruamel.yaml."""
    if isinstance(obj, dict):
        return {k: _to_yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_yaml_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_yaml_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _ax_params(ax_client, full_params):
    # keep only parameters Ax knows about; a dotted name reads the nested
    # config a trial's train_config.yaml holds (see expand_dotted_params)
    out = {}
    for name in ax_client.experiment.search_space.parameters:
        try:
            out[name] = _lookup_dotted(full_params, name)
        except KeyError:
            pass
    return out


def _attach_trial(ax_client, full_params):
    """Register a trial Ax knows nothing about yet, and stash its full config.

    Used for both trials that already have a score (completed earlier) and
    trials that only need their accuracy evaluation finished (their training
    survived a kill, their checkpoint is on disk). run_metadata keeps the whole
    train_config, so the trial shows what actually ran.

    Ax 0.3 changed two things this has to absorb: attach_trial returns
    (parameterization, index) instead of a bare index, and run_metadata became
    a read-only property fed by a `run_metadata=` kwarg (older versions needed
    an attribute assignment). Both shapes are handled here so the call sites
    only see an integer index.
    """
    ax_params = _ax_params(ax_client, full_params)
    supports_metadata = 'run_metadata' in inspect.signature(ax_client.attach_trial).parameters
    attached = ax_client.attach_trial(
        parameters=ax_params, run_metadata=dict(full_params) if supports_metadata else None)
    trial_index = attached[1] if isinstance(attached, tuple) else attached
    if not supports_metadata:
        ax_client.experiment.trials[trial_index].update_run_metadata(dict(full_params))
    return trial_index


def attach_prior_trial_to_ax_client(ax_client, full_params, result):
    # BoTorch GP cannot fit NaN/inf/None; fail loudly here so callers can skip
    mean = result[0] if isinstance(result, tuple) else result
    try:
        is_finite = bool(np.isfinite(mean))
    except TypeError:
        is_finite = False
    if not is_finite:
        raise ValueError(f"Non-finite prior trial result {mean!r}; skipping")
    trial_index = _attach_trial(ax_client, full_params)
    # No SEM: fresh trials complete with {"result": mean} (unknown variance),
    # and mixing known-variance with unknown-variance arms makes the BoTorch
    # fit fail with "Mix of known and unknown variances". A resumed prior must
    # use the identical shape.
    ax_client.complete_trial(trial_index, raw_data={"result": float(mean)})
    return trial_index



def _has_same(config, key, value):
    try:
        return _same_value(_lookup_dotted(config, key), value)
    except KeyError:
        return False


def _same_value(a, b):
    """yaml round trips turn tuples into lists and may turn 1.0 into 1."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    return a == b


def expand_dotted_params(params):
    """A swept 'a.b' sets key b of the nested dict a (copied, not mutated).

    Lets a grid or Ax sweep reach nested config such as
    global_augment.apply_to_volume; the trial's train_config.yaml then holds
    the nested form only.
    """
    out = dict(params)
    for key in [k for k in out if isinstance(k, str) and '.' in k]:
        value = out.pop(key)
        *parents, leaf = key.split('.')
        node = out
        for name in parents:
            child = node.get(name)
            node[name] = dict(child) if isinstance(child, dict) else {}
            node = node[name]
        node[leaf] = value
    return out


def _lookup_dotted(config, key):
    """config[key], walking 'a.b' into nested dicts; KeyError when absent."""
    if key in config:
        return config[key]
    node = config
    for name in key.split('.'):
        if not isinstance(node, dict) or name not in node:
            raise KeyError(key)
        node = node[name]
    return node


def match_grid_jobs(planned, planned_seeds, prior_configs, base_seed):
    """{planned job index: index into prior_configs} of the jobs a prior trial ran.

    A job matches a prior trial with the same value for every swept parameter and
    the same seed (a prior without a seed ran with base_seed). Each prior matches
    at most one job, earlier priors first.
    """
    unused = list(range(len(prior_configs)))
    matched = {}
    for i, (params, seed) in enumerate(zip(planned, planned_seeds)):
        want = dict(params)
        want.setdefault('seed', seed)
        for pos, j in enumerate(unused):
            have = dict(prior_configs[j])
            have.setdefault('seed', base_seed)
            if all(_has_same(have, k, v) for k, v in want.items()):
                matched[i] = j
                del unused[pos]
                break
    return matched


def completed_grid_jobs(planned, planned_seeds, prior_configs, base_seed):
    """Indices of planned grid jobs that a finished prior trial already ran.

    See match_grid_jobs. Each prior covers at most one job, so a grid with
    --repetitions keeps the replicates the folder does not have yet.
    """
    return set(match_grid_jobs(planned, planned_seeds, prior_configs, base_seed))


def unfinished_grid_resumes(planned, planned_seeds, unfinished_priors, base_seed,
                            stale_minutes=DEFAULT_RESUME_STALE_MINUTES):
    """Which planned grid jobs a relaunched dispatcher reruns in an unfinished prior trial's folder.

    unfinished_priors: (trial_dir, config) of trials whose training did not finish. Returns
    (resumes, busy): resumes maps a job index to (trial_dir, config, resumable epoch or None),
    busy maps a job index to (trial_dir, minutes since its last activity) for folders that
    changed within stale_minutes, whose job (of an earlier dispatcher) may still be running;
    those are left out rather than written to twice. Among several unfinished folders of one
    job the furthest trained one is used.
    """
    epochs = [resumable_epoch(d, c.get('epochs')) for d, c in unfinished_priors]
    order = sorted(range(len(unfinished_priors)), key=lambda j: -1 if epochs[j] is None else -epochs[j])
    matched = match_grid_jobs(planned, planned_seeds, [unfinished_priors[j][1] for j in order], base_seed)
    resumes, busy = {}, {}
    for i, k in matched.items():
        j = order[k]
        trial_dir, config = unfinished_priors[j]
        age = trial_activity_age_minutes(trial_dir)
        if age is not None and age < float(stale_minutes):
            busy[i] = (trial_dir, age)
        else:
            resumes[i] = (trial_dir, config, epochs[j])
    return resumes, busy


def optimize_hyperparameters(hyperparameter_path, run_locally=False, num_parallel_jobs=None,
                             direct_parameter_sweep=False, one_at_a_time_sweep=False, repetitions=1,
                             job_name=None, DEBUG=False, total_budget=None, skip_completed_grid_jobs=False):
    """
    Parameters
    ---------------------
    hyperparameter_path - Path to the yaml file, usually named hyperparameter_search_template.yaml
    run_locally - Instead of the cluster, via slurm
    num_parallel_jobs
    direct_parameter_sweep - Generate runs as all combinations of parameters instead of optimizing (e.g. for grid search)
    one_at_a_time_sweep - Generate runs by using only one of the hyperparameter changes at a time; the rest are defaults (e.g. for ablations)
    job_name - SLURM job name
    total_budget - Number of trials in a Bayesian sweep (default 30, or 5 in DEBUG).
                   Grid/one-at-a-time sweeps ignore it: their size is the grid's size.

    """
    if DEBUG:
        run_locally = True
    if hyperparameter_path is None:
        raise ValueError("Please provide a hyperparameter template path")
    if os.path.isdir(hyperparameter_path):
        # Convenience: point at a sweep folder and pick up its template.
        hyperparameter_path = os.path.join(hyperparameter_path, 'hyperparameter_search_template.yaml')
    with open(hyperparameter_path, 'r') as f:
        hyperparameter_args = yaml.safe_load(f)

    # Full training script

    # Set up baseline parameters; load from template yaml file
    fname = hyperparameter_args['baseline_params_path']
    if fname is None:
        # Then assume there is a template in the same folder as the hyperparameter_path
        fname = os.path.join(os.path.dirname(hyperparameter_path), 'train_config.yaml')
    logging.info(f"Loading baseline parameters from {fname}")
    with open(fname, 'r') as f:
        baseline_params = yaml.safe_load(f)
    if DEBUG:
        experiment_parent_folder = '/lisc/data/scratch/neurobiology/zimmer/wbfm/TrainedBarlow/hyperparameter_search_debug'
        baseline_params['wandb_name'] = 'barlow-hyperparameter-search-debug'
        baseline_params['num_frames'] = 20
        baseline_params['epochs'] = 2
        baseline_params['print_freq'] = 10
    else:
        experiment_parent_folder = Path(hyperparameter_path).parent
        if run_locally and baseline_params['wandb_name'] is None:
            baseline_params['wandb_name'] = 'barlow-hyperparameter-search-local'

    # Seed policy for the search (see barlow_track/utils/utils_seeding.py): the
    # baseline train_config.yaml carries one `seed`, and each trial gets a seed
    # derived from it (see the submission loop). The derived value is written
    # into the trial's own train_config.yaml, so any single trial reproduces.
    base_seed = int(baseline_params.get('seed', 43))

    # ---- Objective -------------------------------------------------------
    # 'loss' (default, unchanged): Ax minimizes the trial's test loss.
    # 'accuracy': Ax MAXIMIZES full-video tracking accuracy, measured on the
    # trial's own training project inside the same Slurm job that trained it.
    # The dataset is never a choice here -- it is always args.project_path, the
    # exact project the trial trained on, so train and objective cannot drift
    # (objective_gt can only name another GT file of that same recording).
    objective, dataset_label, objective_kwargs = resolve_objective(hyperparameter_args)
    accuracy_objective = objective == 'accuracy'
    check_pooled_baseline(baseline_params, accuracy_objective, hyperparameter_args)
    if accuracy_objective and not baseline_params.get('project_path'):
        raise ValueError("objective: accuracy needs the trial's project_path: the objective is "
                         "tracking accuracy on the trial's own training project "
                         "(train_config.yaml project_path is empty)")
    if accuracy_objective:
        # Fail now, not after every trial has trained for hours: a project
        # without ground truth (or a wrong path) breaks each trial's eval alike.
        summary = preflight_trained_eval(baseline_params['project_path'], gt=objective_kwargs.get('gt'),
                                         source=objective_kwargs['source'])
        print(f"Objective preflight OK: {summary}", flush=True)
    # Records/embeddings land where the standard benchmark runner looks for
    # them, with the tag scheme it deduplicates on (utils_ground_truth.record_tag).
    results_jsonl = os.path.join(str(experiment_parent_folder), 'exp_results.jsonl')
    emb_dir = os.path.join(str(experiment_parent_folder), 'emb_cache')

    def evaluate(parameters, train=True, score=True):
        """Train one trial and score it. Runs inside the trial's own Slurm job.

        With objective: accuracy the score comes from full-video tracking on
        args.project_path -- the same project the trial trained on -- using the
        checkpoint this job just wrote. train=False re-runs only that scoring
        step (used when a kill lost the evaluation but not the training).
        score=False only trains (objective_cpu_job: the dispatcher then scores the
        checkpoint in a CPU-only job) and reports whether a checkpoint was written.
        """
        # Add the baseline parameters
        args = SimpleNamespace(**parameters)
        try:
            test_losses = train_barlow_network(args) if train else None
            if accuracy_objective and not score:
                return {"result": None, "needs_eval": checkpoint_path(args.project_dir) is not None}
            if accuracy_objective:
                score = measure_tracking_accuracy(
                    args, test_losses, experiment_parent_folder, dataset_label, objective,
                    results_jsonl, emb_dir, objective_kwargs)
            else:
                score = test_losses['test_loss'] if isinstance(test_losses, dict) else None
        except PretrainedArchitectureMismatchError:
            # Systematic config error affecting every trial; fail fast instead of
            # failing every trial in turn.
            raise
        except UncompletedJobError as e:
            # submitit raises this inside the job on its walltime / preemption signal. Reported
            # as such, so the dispatcher can resubmit the trial to resume from its checkpoint
            # (a crash, below, is not resubmitted).
            logging.warning(f"Trial job interrupted: {e}")
            return {"result": None, "interrupted": str(e)}
        except Exception as e:
            logging.exception(f"Encountered error with trial; quitting gracefully: {e}")
            score = None
        return {"result": objective_value(score)}

    # Set up the Ax client
    ax_client = AxClient(enforce_sequential_optimization=DEBUG)
    # Read parameters from yaml file
    parameters = list(hyperparameter_args['hyperparameters'])
    for param in parameters:
        # Silence Ax UserWarning: `is_ordered` defaulting for ChoiceParameter.
        # Explicitly preserve Ax's default (True for int) so existing searches are unaffected.
        # NOTE: do not pass `sort_values` here; this Ax version's parameter_from_json
        # rejects it (ValueError: Unexpected keys). Template values are pre-sorted,
        # so the default is fine.
        if param.get('type') == 'choice':
            if 'sort_values' in param:
                # Rejected by this Ax version (parameter_from_json); drop it.
                logging.warning("Ignoring unsupported 'sort_values' for parameter "
                                f"{param.get('name')!r}; remove it from the yaml")
                param.pop('sort_values')
            if param.get('value_type') == 'int':
                param.setdefault('is_ordered', True)
            else:
                param.setdefault('is_ordered', False)
    create_sweep_experiment(ax_client, parameters, accuracy_objective)

    # See if there are any previously run trials, and load them
    prior_trials = discover_trials(experiment_parent_folder)
    # Trials that finished training but have no accuracy record yet: their
    # checkpoint survives, so only the tracking eval has to run again (the
    # embedding cache in emb_cache makes that cheap). Keyed by Ax trial index.
    pending_evals = {}
    # Trials to (re)submit as training jobs into their existing folder, where training resumes
    # from the checkpoint: a job that ended unfinished while this dispatcher runs (at most
    # max_resumes times per trial), or, on a relaunched grid, an unfinished prior trial.
    # Keyed by Ax trial index; the value is the trial's full config.
    pending_resumes = {}
    resume_counts = {}  # trial index -> resubmissions so far (live ones only)
    max_resumes = hyperparameter_args.get('max_resumes')
    max_resumes = DEFAULT_MAX_RESUMES if max_resumes is None else int(max_resumes)
    resume_stale_minutes = hyperparameter_args.get('resume_stale_minutes')
    resume_stale_minutes = DEFAULT_RESUME_STALE_MINUTES if resume_stale_minutes is None else float(resume_stale_minutes)
    # Configs of prior trials whose training finished (scored or not); a
    # resumed grid sweep uses them to leave out the jobs that already ran.
    finished_prior_configs = []
    # (trial folder, config) of prior trials whose training did not finish; a grid relaunched
    # with --skip_completed_grid_jobs reruns their jobs in these folders (resuming training)
    unfinished_priors = []
    if len(prior_trials) > 0:
        logging.info(f"Discovered {len(prior_trials)} prior trials, loading...")
        # Only records measured as this sweep measures (its project GT, settings, full
        # video) resume a trial; a benchmark record under the same tag is another cell.
        accuracy_by_tag = read_results_by_tag(
            results_jsonl, settings=objective_record_settings(objective_kwargs, baseline_params)
        ) if accuracy_objective else {}
        for trial_num in prior_trials:
            trial_name = f"trial_{trial_num}"
            trial_path = os.path.join(experiment_parent_folder, trial_name)
            network_config_path = os.path.join(trial_path, "train_config.yaml")

            try:
                with open(network_config_path, "r") as f:
                    config = yaml.safe_load(f)

                if not check_training_finished(trial_path, int(config['epochs']) - 1):
                    print(f"Prior trial {trial_name}: training was not finished; skipping")
                    unfinished_priors.append((trial_path, config))
                    continue
                finished_prior_configs.append(config)
                if accuracy_objective:
                    tag = record_tag(experiment_parent_folder, trial_num, dataset_label)
                    record = accuracy_by_tag.get(tag)
                    if record is not None:
                        try:
                            attach_prior_trial_to_ax_client(ax_client, config, record['accuracy'])
                            continue
                        except (ValueError, KeyError) as e:
                            print(f"Prior trial {trial_name}: unusable accuracy record; skipping ({e})",
                                  flush=True)
                            continue
                    if checkpoint_path(trial_path) is None:
                        print(f"Prior trial {trial_name}: trained but no checkpoint, and no "
                              f"accuracy record; skipping", flush=True)
                        continue
                    # Trained, scored nothing yet: attach the trial and re-run
                    # only the eval (its embeddings are already cached).
                    pending_evals[_attach_trial(ax_client, config)] = config
                    print(f"Prior trial {trial_name}: training finished but no {tag} record; "
                          f"will re-run only the tracking accuracy eval", flush=True)
                    continue
                loss = extract_val_from_json(trial_path, key="test_loss")
                if loss is None:
                    print(f"Prior trial {trial_name}: no test_loss found; skipping")
                    continue
                try:
                    attach_prior_trial_to_ax_client(ax_client, config, loss)
                except ValueError as e:
                    print(f"Prior trial {trial_name}: skipping ({e})")
                    continue

            except FileNotFoundError:
                print(f"{trial_name}: train_config.yaml not found.")
                continue

    # Set up SubmitIt
    # Log folder and cluster. Specify cluster='local' or cluster='debug' to run the jobs locally during development.
    # When we're are ready for deployment, switch to cluster='slurm'
    if run_locally:
        executor = AutoExecutor(folder="/tmp/submitit_runs", cluster='debug')
    else:
        # Can't use /tmp/submitit_runs because the cluster can't access it
        # https://github.com/facebookincubator/submitit/blob/main/docs/tips.md
        executor = AutoExecutor(folder=experiment_parent_folder, cluster='slurm')
        logging.info(f"Running experiments in folder: {experiment_parent_folder}")

    # A trial with objective: accuracy also has to track the whole video, which
    # costs tens of minutes to hours of mostly-CPU work AFTER training. Size the
    # job for train + eval and keep headroom, or long trials get killed mid-eval
    # (and lose the tracking work, though the checkpoint and embedding cache survive).
    objective_minutes = int(hyperparameter_args.get('objective_minutes') or 0) if accuracy_objective else 0
    if accuracy_objective and not objective_minutes:
        objective_minutes = 240
        logging.warning("objective_minutes not set in the template; assuming 240 min for the "
                        "full-video tracking eval. Measure one trial and set it explicitly "
                        "(leifer-scale videos need hours, not minutes).")
    # objective_cpu_job: the GPU jobs only train; each eval is a CPU-only job of its own
    # (embedding, label propagation, scoring), so no GPU idles through label propagation
    cpu_eval_job = accuracy_objective and bool(hyperparameter_args.get('objective_cpu_job', False))
    job_minutes = job_budget_minutes(baseline_params['epochs'], 0 if cpu_eval_job else objective_minutes,
                                     train_hours=hyperparameter_args.get('train_hours'))
    print(f"Each job's walltime: {slurm_duration(job_minutes)}")
    # timeout_min (an int) is also what slurm's --time comes from. A string
    # slurm_time, as passed before, reached submitit's timeout handler, which
    # crashed multiplying it ("can't multiply sequence by non-int of type
    # 'float'") instead of exiting cleanly at the walltime.
    executor.update_parameters(timeout_min=job_minutes)
    if not run_locally:
        executor.update_parameters(**train_job_params(hyperparameter_args, job_name))
        if hyperparameter_args.get('train_cpu_job', False):
            print(f"train_cpu_job: trainings run in CPU-only jobs (no GPU); set train_hours for "
                  f"CPU speed (~12x slower than a GPU for position-only networks)", flush=True)
    eval_executor = executor
    if cpu_eval_job:
        if not run_locally:
            eval_executor = AutoExecutor(folder=experiment_parent_folder, cluster='slurm')
            eval_executor.update_parameters(**cpu_eval_job_params(hyperparameter_args, objective_minutes, job_name))
        print(f"objective_cpu_job: GPU jobs only train (walltime {slurm_duration(job_minutes)}); each "
              f"eval runs in a CPU-only job (walltime {slurm_duration(objective_minutes + 60)})", flush=True)

    if direct_parameter_sweep:
        # Manually define all the trials as all combinations
        all_param_lists = []
        for param in parameters:
            if param['type'] == 'choice':
                assert 'values' in param, "For direct parameter sweep, the parameter must have a list of values"
                # List of lists, which will be combined into a grid
                all_param_lists.append(param['values'])
            else:
                raise ValueError(f"For direct parameter sweep, all parameters must be of type 'choice'; got {param['type']} for parameter {param['name']}")

        # Make a grid of all combinations as a dict of parameter name to value
        all_combinations = list(product(*all_param_lists))
        all_combinations = [{parameters[i]['name']: v for i, v in enumerate(comb)} for comb in all_combinations]
        print(f"Running a direct parameter sweep with {len(all_combinations)} combinations")
    elif one_at_a_time_sweep:
        # Define all trials as a sweep of one parameter at a time
        all_combinations = []
        for i, param in enumerate(parameters):
            if param['type'] == 'choice': 
                assert 'values' in param, "For one-at-a-time parameter sweep, the parameter must have a list of values or a single value"
                for v in param['values']:
                    all_combinations.append({param['name']: v})
            elif param['type'] == 'fixed':  # fixed is just a choice with one value
                # If it has been auto-converted to fixed, it won't have 'values', but just 'value'
                assert 'value' in param, "For one-at-a-time parameter sweep, the parameter must have a list of values or a single value"
                all_combinations.append({param['name']: param['value']})
            else:
                raise ValueError(f"For one-at-a-time parameter sweep, all parameters must be of type 'choice'; got {param['type']} for parameter {param['name']}")
        print(f"Running a one-at-a-time parameter sweep with {len(all_combinations)} combinations")
    else:
        # Ax owns the proposal logic and the budget; --total_budget only caps
        # how many trials a single invocation is allowed to run.
        total_budget = (5 if DEBUG else 30) if total_budget is None else int(total_budget)
        if total_budget <= 0:
            raise ValueError(f"total_budget must be positive, got {total_budget}")

    if direct_parameter_sweep or one_at_a_time_sweep:
        # Directly duplicate planned jobs. Remember how many configs there are
        # before duplicating: job i is replicate i // n_unique_configs of config
        # i % n_unique_configs, and the replicate index drives the seed policy.
        n_unique_configs = len(all_combinations)
        all_combinations = all_combinations * repetitions
        # Grid/ablation sweeps: every config shares the base seed, so the
        # differences between configs stay attributable to the
        # hyperparameter. Only a *replicate* of a config (the
        # --repetitions duplicates) gets a fresh seed; before this, N
        # repetitions were literally the same job, which made Ax see
        # zero variance where there should be measurement noise.
        job_seeds = [replicate_seed(base_seed, i // n_unique_configs) for i in range(len(all_combinations))]
        covered = completed_grid_jobs(all_combinations, job_seeds, finished_prior_configs, base_seed)
        if covered and skip_completed_grid_jobs:
            print(f"Resuming: {len(covered)} of {len(all_combinations)} grid jobs already ran in "
                  f"{experiment_parent_folder}; leaving them out", flush=True)
            all_combinations = [c for i, c in enumerate(all_combinations) if i not in covered]
            job_seeds = [s for i, s in enumerate(job_seeds) if i not in covered]
        if skip_completed_grid_jobs and unfinished_priors:
            # A grid job whose trial folder holds an unfinished training runs again IN that folder,
            # where training continues from its checkpoint (or restarts, if it has none usable),
            # instead of as a new trial next to it
            resumes, busy = unfinished_grid_resumes(all_combinations, job_seeds, unfinished_priors, base_seed,
                                                    resume_stale_minutes)
            for i, (trial_dir, age) in sorted(busy.items()):
                logging.warning(f"Grid job {all_combinations[i]} has an unfinished trial in {trial_dir} whose "
                                f"files changed {age:.0f} min ago: its job may still be running, so it is left "
                                f"out of this run. Relaunch once it has ended (resume_stale_minutes="
                                f"{resume_stale_minutes}).")
            for i, (trial_dir, config, epoch) in sorted(resumes.items()):
                trial_index = ax_client.experiment.new_trial().index
                pending_resumes[trial_index] = {**config, 'project_dir': trial_dir}
                how = (f"resumes training at epoch {epoch} of {config.get('epochs')}" if epoch is not None
                       else "has no resumable checkpoint, so training restarts there from scratch")
                print(f"Grid job {all_combinations[i]}: unfinished trial {trial_dir} {how}", flush=True)
            gone = set(resumes) | set(busy)
            all_combinations = [c for i, c in enumerate(all_combinations) if i not in gone]
            job_seeds = [s for i, s in enumerate(job_seeds) if i not in gone]
        if covered and not skip_completed_grid_jobs:
            logging.warning(f"{len(covered)} of {len(all_combinations)} grid jobs match a finished prior "
                            f"trial (same parameters and seed) and will be trained again into new "
                            f"folders. Pass --skip_completed_grid_jobs to resume the grid instead.")
        total_budget = len(all_combinations)
        # Audit trail: the exact grid being run (names AND values). Miswired
        # name/value pairings here have silently mistargeted sweeps before.
        print(f"Direct sweep plan ({total_budget} jobs):", flush=True)
        for _i, _c in enumerate(all_combinations):
            print(f"  job {_i}: " + ", ".join(f"{k}={v!r}" for k, v in _c.items()), flush=True)

    if num_parallel_jobs is None:
        num_parallel_jobs = 1 if (DEBUG or run_locally) else 10
    else:
        num_parallel_jobs = int(num_parallel_jobs)
    # CPU eval jobs have their own cap (objective_cpu_job); GPU slots count training only.
    # CPU jobs are plentiful on the cluster (GPU slots are the budget), so by default every
    # trained checkpoint is scored at once
    cpu_parallel_jobs = int(hyperparameter_args.get('objective_cpu_parallel') or 1000)

    if accuracy_objective:
        print(f"Objective: {objective} (Ax MAXIMIZES it) on each trial's own training project "
              f"({baseline_params['project_path']}), label '{dataset_label}'.", flush=True)
        print(f"Each trial = training + a full-video tracking eval of {objective_minutes} min budget; "
              f"results in {results_jsonl}, embeddings cached in {emb_dir}.", flush=True)
        print(f"Tracking is CPU-bound: {num_parallel_jobs} parallel trials means that many "
              f"CPU-saturating tracking stages at once. Lower --num_parallel_jobs (and/or "
              f"cpus_per_task) if the node is oversubscribed.", flush=True)

    jobs = []  # (job, trial index, kind): 'train' (and score, unless objective_cpu_job), 'eval', 'cpu_eval'
    trial_params = {}  # trial index -> the parameters it was submitted with
    submitted_jobs = 0
    trial_offset = 0
    start_time = time.time()
    failure_guard = ConsecutiveFailureGuard(
        hyperparameter_args.get('max_consecutive_failures', DEFAULT_MAX_CONSECUTIVE_FAILURES))
    stop_reason = None

    # Run until all the jobs have finished and our budget is used up.
    while submitted_jobs < total_budget or jobs or pending_evals or pending_resumes:
        for job, trial_index, kind in jobs[:]:
            # Poll if any jobs completed
            # Local and debug jobs don't run until .result() is called.
            if job.done() or type(job) in [LocalJob, DebugJob]:
                # The log file isn't being produced, so print the stdout instead
                if type(job) in [LocalJob, DebugJob]:
                    print(f"Running trial {trial_index} inline ({type(job).__name__})...", flush=True)
                # Whether the TRIAL failed is decided by its job alone; Ax
                # bookkeeping errors below (expected for grid sweeps) are not
                # trial failures and must not trip the failure guard.
                job_died = False
                try:
                    result = job.result()
                except RuntimeError as e:
                    # submitit's FailedJobError/UncompletedJobError: the job
                    # crashed or was killed (e.g. walltime) without a result.
                    print(f"Encountered Error, trial {trial_index} may need to be rerun: {e}")
                    result = None
                    job_died = True
                if kind == 'train' and job_interrupted(job_died, result):
                    # Walltime / preemption / node failure: resubmit the trial into its own folder,
                    # where training continues from its last epoch checkpoint
                    params = trial_params[trial_index]
                    epoch = resumable_epoch(params['project_dir'], params.get('epochs'))
                    n_resumed = resume_counts.get(trial_index, 0)
                    if epoch is not None and n_resumed < max_resumes:
                        resume_counts[trial_index] = n_resumed + 1
                        jobs.remove((job, trial_index, kind))
                        pending_resumes[trial_index] = params
                        print(f"Trial {trial_index}: its job ended before training finished; the checkpoint in "
                              f"{params['project_dir']} is at epoch {epoch} of {params.get('epochs')}. "
                              f"Resubmitting it into the same folder to resume "
                              f"(resume {n_resumed + 1} of max_resumes={max_resumes})", flush=True)
                        continue
                    if epoch is not None:
                        print(f"Trial {trial_index}: its job ended before training finished again (epoch {epoch} "
                              f"of {params.get('epochs')}), but it was resubmitted {n_resumed} times already "
                              f"(max_resumes={max_resumes}); marking it FAILED. A relaunch with "
                              f"--skip_completed_grid_jobs resumes a grid trial in place.", flush=True)
                if cpu_eval_job and kind == 'train' and isinstance(result, dict) and result.get('needs_eval'):
                    # Trained: score it in a CPU-only job (scheduled below with the other evals)
                    jobs.remove((job, trial_index, kind))
                    pending_evals[trial_index] = trial_params[trial_index]
                    print(f"Trial {trial_index} trained; queued its CPU-only eval", flush=True)
                    continue
                failed = trial_failed(result)
                try:
                    if failed:
                        print(f"Trial {trial_index} failed (no usable objective value); "
                              f"marking it FAILED so Ax leaves it out of the fit", flush=True)
                        log_trial_failure(ax_client, trial_index)
                    else:
                        ax_client.complete_trial(trial_index=trial_index, raw_data=result)
                except ValueError as e:
                    if direct_parameter_sweep or one_at_a_time_sweep:
                        # We are manually managing the trials, so this is expected
                        print(f"Encountered error in finishing trial {trial_index}, this is expected but may be fixable; {e}")
                    else:
                        raise e

                jobs.remove((job, trial_index, kind))
                # Display the current and completed trials
                print(exp_to_df(ax_client.experiment))
                if failure_guard.record(failed):
                    stop_reason = (f"{failure_guard.streak} trials failed in a row; stopping the sweep. "
                                   f"This usually means a config error that breaks every trial: check "
                                   f"the trial logs in {experiment_parent_folder}. Set "
                                   f"max_consecutive_failures in the template (0 disables) to change this.")
                    break
        if stop_reason is not None:
            for job, trial_index, _ in jobs:
                try:
                    job.cancel()
                except Exception as e:
                    logging.warning(f"Could not cancel the job of trial {trial_index}: {e}")
            raise RuntimeError(stop_reason)

        # Schedule new jobs if there is availablity
        # Resumed evals go first: they are cheap (checkpoint + cached
        # embeddings already exist) and a fresh sweep must not start scoring
        # new trials while an older trial's score is still missing.
        # Then resumed trainings, which take training slots like new trials and come before them.
        if cpu_eval_job:
            n_gpu = sum(1 for _, _, k in jobs if k != 'cpu_eval')
            n_pending = min(len(pending_evals), max(0, cpu_parallel_jobs - (len(jobs) - n_gpu)))
            free_slots = max(0, num_parallel_jobs - n_gpu)
        else:
            n_pending = min(len(pending_evals), max(0, num_parallel_jobs - len(jobs)))
            free_slots = max(0, num_parallel_jobs - len(jobs)) - n_pending
        n_resume = min(len(pending_resumes), free_slots)
        free_slots -= n_resume
        trial_seeds = {}
        if direct_parameter_sweep or one_at_a_time_sweep:
            # Get a new trial manually, without using the AxClient's internal logic (it can't do a grid search)
            # Use the submitted_jobs index as the start point of the next batch of trials

            trial_index_to_param = {}
            for i in range(submitted_jobs, submitted_jobs + free_slots):
                if i >= total_budget:
                    break
                trial = ax_client.experiment.new_trial()
                parameters = all_combinations[i]
                trial_index_to_param[trial.index] = parameters
                trial_seeds[trial.index] = job_seeds[i]
        else:
            trial_index_to_param, _ = ax_client.get_next_trials(
                max_trials=min(free_slots, total_budget - submitted_jobs))
            # Bayesian search: one distinct seed per trial. A seed fixed across
            # trials makes each observation look noise-free, so the GP
            # over-trusts a config that drew a lucky init/volume selection.
            for trial_index in trial_index_to_param:
                trial_seeds[trial_index] = search_trial_seed(base_seed, trial_index)

        # Eval-only jobs first; their trial folders and configs already exist,
        # so they are submitted with the saved config verbatim and train=False.
        submissions = [(trial_index, params, 'eval')
                       for trial_index, params in list(pending_evals.items())[:n_pending]]
        submissions += [(trial_index, params, 'resume')
                        for trial_index, params in list(pending_resumes.items())[:n_resume]]
        for trial_index, _, mode in submissions:
            del (pending_evals if mode == 'eval' else pending_resumes)[trial_index]
        submissions += [(trial_index, params, 'new')
                        for trial_index, params in trial_index_to_param.items()]

        for trial_index, parameters, mode in submissions:
            eval_only = mode == 'eval'
            if mode == 'new':
                # Make a new folder in the parent folder
                # Find a unique folder name by incrementing trial_offset if needed
                while True:
                    this_folder = os.path.join(experiment_parent_folder, f"trial_{trial_index + trial_offset}")
                    if not os.path.exists(this_folder):
                        break
                    logging.warning(f"Found folder {this_folder}; assuming these are old trials with the same settings, and using an index offset")
                    trial_offset += 1
                
                logging.info(f"Making parameter files for trial {trial_index} in folder {this_folder} with index offset {trial_offset}")
                os.makedirs(this_folder, exist_ok=False)
                os.makedirs(os.path.join(this_folder, 'log'), exist_ok=False)
                os.makedirs(os.path.join(this_folder, 'checkpoints'), exist_ok=False)
                parameters['project_dir'] = this_folder
                # Add the baseline parameters, and save in this folder. The seed is
                # set BEFORE the dump: the saved train_config.yaml is the config
                # that actually ran, so a single trial can be re-run standalone with
                # train_barlow_clusterer.py -p <trial>/train_config.yaml. A sweep
                # that samples `seed` itself wins over the policy.
                sampled = parameters
                parameters = expand_dotted_params({**baseline_params, **sampled})
                if 'seed' not in sampled:
                    parameters['seed'] = trial_seeds.get(trial_index, base_seed)
                YAML().dump(parameters, open(os.path.join(this_folder, 'train_config.yaml'), 'w'))
            # Actually submit. Strip the dispatcher-only thread caps first: slurm
            # jobs capture this process's environment at submission, and trial
            # workers must choose their own threading (or the user's export).
            for _v in _DISPATCH_THREAD_VARS:
                os.environ.pop(_v, None)
            if eval_only:
                job = eval_executor.submit(evaluate, parameters, False, True)
                kind = 'cpu_eval' if cpu_eval_job else 'eval'
            else:
                job = executor.submit(evaluate, parameters, True, not cpu_eval_job)
                kind = 'train'
            for _v in _DISPATCH_THREAD_VARS:
                os.environ[_v] = "1"
            if mode == 'new':
                submitted_jobs += 1
            trial_params[trial_index] = parameters
            jobs.append((job, trial_index, kind))
            what = (("CPU-only " if cpu_eval_job else "") + "eval-only job") if eval_only \
                else f"training resumes in {parameters['project_dir']}" if mode == 'resume' \
                else f"{submitted_jobs}/{total_budget} submitted"
            print(f"Submitted trial {trial_index} ({type(job).__name__}): {what}", flush=True)
            time.sleep(1)

        # Report status BEFORE sleeping, so the log never looks stalled.
        # Local/debug jobs run inline, so poll fast; slurm jobs are slow.
        print(f"Time={time.time()-start_time}. Checking status of {len(jobs)} jobs; {submitted_jobs}/{total_budget} submitted",
              flush=True)
        time.sleep(10 if (DEBUG or run_locally) else 10*60)

    out = ax_client.get_best_parameters()
    if out is None:
        # No trial produced usable data (all failed or were cancelled).
        # The per-trial logs have the real errors; do not write a bogus file.
        print("No completed trials with data; cannot determine best parameters. "
              "Check the trial log files for errors.", flush=True)
        return
    if len(out) == 4:
        best_parameters, mean_and_variance, best_trial_index, best_trial_name = out
    elif len(out) == 2:
        # older versions of Ax return only two values
        best_parameters, mean_and_variance = out
        best_trial_index, best_trial_name = None, None
    else:
        best_parameters, mean_and_variance, best_trial_index, best_trial_name = None, None, None, None
        logging.warning(f"Could not unpack best parameters from AxClient.get_best_parameters(); got {out}")
    
    print(f'Best set of parameters: {best_parameters}')
    print(f'Mean objective value: {mean_and_variance}')
    best_accuracy = objective_mean(mean_and_variance) if accuracy_objective else None
    if accuracy_objective:
        print(f'Best tracking accuracy: {best_accuracy} (objective: maximize)')
    # The covariance is only meaningful when multiple objectives are present.
    # render(ax_client.get_contour_plot())

    # Copy the best parameters and index to a file
    best_params_path = os.path.join(experiment_parent_folder, 'best_parameters.yaml')
    with open(best_params_path, 'w') as f:
        best_parameters = _to_yaml_safe(best_parameters or {})
        best_parameters['best_trial_index'] = _to_yaml_safe(best_trial_index)
        best_parameters['best_trial_name'] = _to_yaml_safe(best_trial_name)
        best_parameters['mean_and_variance'] = _to_yaml_safe(mean_and_variance)
        best_parameters['objective'] = objective
        if accuracy_objective:
            # The objective column is a maximization, so the mean Ax reports IS
            # the accuracy; record it under its own name too.
            best_parameters['best_accuracy'] = best_accuracy
        YAML().dump(best_parameters, f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hyperparameter_template_path', '-p', default=None)
    parser.add_argument('--run_locally', action='store_true')
    parser.add_argument('--num_parallel_jobs', default=None)
    parser.add_argument('--total_budget', default=None,
                        help='number of trials to run in a Bayesian (Ax-driven) sweep '
                             '(default 30; ignored for direct/one-at-a-time sweeps, whose size '
                             'is the size of the grid). Lower it for a quick end-to-end check.')
    parser.add_argument('--direct_parameter_sweep', action='store_true')
    parser.add_argument('--one_at_a_time_sweep', action='store_true')
    parser.add_argument('--repetitions', default=1)
    parser.add_argument('--skip_completed_grid_jobs', action='store_true',
                        help='direct/one-at-a-time sweeps: leave out grid jobs that a finished trial '
                             'in the folder already ran (same parameters and seed), instead of '
                             'training them again')
    parser.add_argument('--job_name', default=None)
    parser.add_argument('--DEBUG', action='store_true')

    args = parser.parse_args()
    hyperparameter_template_path = args.hyperparameter_template_path
    run_locally = args.run_locally
    num_parallel_jobs = args.num_parallel_jobs
    direct_parameter_sweep = args.direct_parameter_sweep
    one_at_a_time_sweep = args.one_at_a_time_sweep
    job_name = args.job_name
    repetitions = int(args.repetitions)
    DEBUG = args.DEBUG
    total_budget = int(args.total_budget) if args.total_budget is not None else None

    optimize_hyperparameters(hyperparameter_template_path, run_locally, num_parallel_jobs, 
         direct_parameter_sweep, one_at_a_time_sweep, repetitions, job_name, DEBUG=DEBUG,
         total_budget=total_budget, skip_completed_grid_jobs=args.skip_completed_grid_jobs)
