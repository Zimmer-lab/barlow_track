"""Benchmark wbfm tracklets with SuperGlue (default) or the paper checkpoints (--barlow).

--barlow uses a separate output root, tags and results file. See README.md here for the launch and method.

No original or training project is ever written to. Per record label of run_trials_on_all_ground_truth.DATASETS:
  1. the project the tracker runs in:
     - NWB recordings with a tracker project of their own (flavell*, samuel 153): <out_root>/<label>/<project>/,
       built from the label's NWB with wbfm/scripts/0-create_new_project_from_nwb.py if missing
       (copy_nwb_file=True: False DELETES the source NWB); zero-brightness objects get their bbox centre as
       centroid (fix_nonfinite_centroids);
     - LINKED labels, whose wbfm project is a GT original or a training project (Zimmer GT projects, the Leifer
       StarDist project, the samuel_137/184/185 training projects): a new project
       <out_root>/tracker_copies/<label>/<project>/ made with wbfm make_project_like with only the segmentation
       linked to the source (read only: steps 2a-3b write nothing there). Everything wbfm writes to is the copy's
       own: the training_data and tracking folders and configs (reset to wbfm's defaults so no manual-annotation
       or previous-match setting of the original leaks in) and the preprocessing YAML (copied, data paths made
       absolute: 2a writes alpha_red / alpha_green into it). A non-finite centroid in a linked source is an error;
     a project is used only once set up completely ('<project>/.wbfm_tracker/created'); a copy staged before the
     markers is finished on first use, an incomplete project with tracker outputs is an error (remove it by hand);
  2. by default, the wbfm tracker's steps with default configs, as the snakemake rules up to combine_tracking_and_tracklets
     do (2a build_frame_objects, 2b match_adjacent_volumes (SuperGlue), 2c postprocess_matches_to_tracklets,
     3a track_time_independent (SuperGlue against a template), 3b
     match_tracklets_and_tracks_using_neuron_initialization). A step is done once it returned
     ('.wbfm_tracker/<step>.done'; an output file alone is not: 3b writes combined_3d_tracks.h5 before it
     finishes); re-running a step re-runs every later one. A complete run from before the markers (Samuel 153:
     all outputs plus 3b's global2tracklets_consolidated.pickle) counts as done. Before 3b,
     use_previous_matches is set false (a fresh project has no previous matches, so this is the default run; a
     re-run of 3b then never starts from an aborted run's matches). Before 3a, a configured template volume with
     too few detections for wbfm's own template filter is moved to the first later one that passes
     (valid_template_time; only Samuel 185). CUDA is used only if visible (SuperGlue 2b/3a or Barlow 2a);
  3. scoring on the revised benchmark: Leifer uses the live _papergt project and strict and paper statuses.
     For the other labels the GT matrix BarlowTrack was scored on is the 'gt' table of a
     BarlowTrack track file (reference_tracks: round_shared_v1 trial 59 rep 0, tracks_v2; Samuel 185:
     round_sens_recipe_reps_samuel_185 trial 0, tracks_v2), so reference identities, frames and denominators
     are the benchmark's (as fdnc_paired_table.py verifies for fDNC). Predictions are read in mask-label space
     (raw_segmentation_id of the tracks file 3b recorded as final_3d_tracks_df: combined_3d_tracks.h5, or
     combined_3d_tracks-<n>.h5 after a re-run), which is the benchmark's id
     space on every recording (project masks for Zimmer / Leifer; NWB mask labels, kept by the tracker
     projects, for Flavell / Samuel), matched with the label's gt_matching (DATASETS: nandist, Leifer gt_valid)
     and scored with calculate_accuracy. Leifer is also scored in full points (the paper's Leifer number,
     identity matching on the full strict GT followed by the paper status rules on all kept clicks).

Tracks: <out_root>/tracks/wbfm_tracker_<label>.h5 (gt, pred_matched, pred_all; eval_accuracy --save_tracks
layout). Records: one line per label in <out_root>/wbfm_tracker_results_v2.jsonl, tag wbfm_tracker_<label> (latest
wins); recorded labels are skipped unless --rerun or the Leifer GT has changed. A stale Leifer cell reuses
the saved pred_all without a tracking job. wbfm_tracker_results.jsonl keeps the first Samuel 153 score (GT
taken from the NWB, matched on raw_segmentation_id; the same tracks score the same on the reference GT) and is no
longer written.

Slurm, through the sweeps' machinery: --slurm makes this script a dispatcher (run it with sbatch_dispatcher.sbatch
and BARLOW_DISPATCHER) that submits one GPU job per label with submitit and optimize_hyperparameters'
train_job_params, and waits; labels whose five steps are done are only scored, in the dispatcher itself. A
submitted job's id is kept in <out_root>/slurm/locks/<label>.job until the dispatcher sees it finish; a label
whose job is still in squeue is skipped (a restarted dispatcher never races its earlier jobs). A label whose
reference GT file is missing is skipped (BLOCKED). The tracks file is written under a temporary name and renamed,
so an interrupted rescore leaves the recorded one intact.

    python run_wbfm_tracker.py --dataset all --list                 # status of every label; submits nothing
    python run_wbfm_tracker.py --dataset zimmer_1128 --out_root <fresh_root> --create_only
    python run_wbfm_tracker.py --dataset samuel --score_only        # score existing tracks, in this process
    BARLOW_DISPATCHER=barlow_track/scripts/scratch/wbfm_tracker_baseline/run_wbfm_tracker.py sbatch \\
        --output=<log> barlow_track/scripts/sbatch_dispatcher.sbatch --dataset all --out_root <fresh_root> --slurm
"""
import argparse
import glob
import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, REPO)

from barlow_track.scripts.scratch.wbfm_tracker_baseline import leifer_gt

OUT_ROOT = '/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/wbfm_tracker_baseline'
ROUNDS = '/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files'
RESULTS = 'wbfm_tracker_results_v2.jsonl'
BARLOW_ROOT = os.path.join(os.path.dirname(OUT_ROOT), 'barlow_tracklets')
BARLOW_RESULTS = 'barlow_tracklets_results_v2.jsonl'
TRACKING_SEED = 42
SUPERGLUE_ROOT = os.path.join(os.path.dirname(OUT_ROOT), 'wbfm_tracker_rerun')

# The 13 benchmark recordings (Leifer on the paper GT label)
ALL = ['zimmer_1123', 'zimmer_1128', 'zimmer_1210', 'leifer_stardist_paper',
       'flavell', 'flavell_2022031603', 'flavell_2022032402', 'flavell_2022033001', 'flavell_2022033002',
       'samuel', 'samuel_137', 'samuel_184', 'samuel_185']
# Run in a linked copy: the source is a GT original or a training project (make_per_recording_rounds.TRAIN_PROJECTS)
LINKED = ['zimmer_1123', 'zimmer_1128', 'zimmer_1210', 'leifer_stardist_paper', 'samuel_137', 'samuel_184',
          'samuel_185']

STEPS = [
    ('2a-build_frame_objects', '2-training_data/raw/frame_dat.pickle'),
    ('2b-match_adjacent_volumes', '2-training_data/raw/match_dat.pickle'),
    ('2c-postprocess_matches_to_tracklets', '2-training_data/all_tracklets.pickle'),
    ('3a-track_time_independent', '3-tracking/postprocessing/df_tracks_postprocessed.h5'),
    ('3b-match_tracklets_and_tracks_using_neuron_initialization',
     '3-tracking/postprocessing/combined_3d_tracks.h5'),
]
# 3b's last output (tracklet consolidation, after combined_3d_tracks.h5): only used to recognise runs made before
# the step markers existed (Samuel 153)
CONSOLIDATED = '3-tracking/postprocessing/global2tracklets_consolidated.pickle'
# Per-project state, written by this script only: 'created' once the project is set up, '<step>.done' once a step
# returned. A step's output file existing is NOT completion (3b writes combined_3d_tracks.h5 before it finishes)
STATE = '.wbfm_tracker'


def _state(project_dir, name):
    return os.path.join(project_dir, STATE, name)


def _mark(project_dir, name, provenance=None):
    os.makedirs(os.path.join(project_dir, STATE), exist_ok=True)
    path = _state(project_dir, name)
    finished = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(path + '.tmp', 'w') as f:
        f.write((json.dumps(dict(finished=finished, **provenance)) if provenance else finished) + '\n')
    os.replace(path + '.tmp', path)


def tracking_provenance(project_dir):
    """Recover the revisions that produced the tracks, including steps skipped on resume."""
    commits, paths, dirty = {}, set(), set()
    for name, _ in STEPS:
        try:
            with open(_state(project_dir, name + '.done')) as f:
                marker = json.load(f)
        except (FileNotFoundError, ValueError):
            marker = {}  # Earlier runs have timestamps or no markers. Never infer a revision from the scorer.
        commits[name] = marker.get('wbfm_commit')
        paths.add(marker.get('wbfm_path'))
        dirty.add(marker.get('wbfm_dirty'))
    revisions = set(commits.values())
    return dict(wbfm_step_commits=commits, wbfm_mixed=len(revisions - {None}) > 1,
                wbfm_commit=next(iter(revisions)) if len(revisions) == 1 else None,
                wbfm_dirty=True if True in dirty else (None if None in dirty else False),
                wbfm_path=next(iter(paths)) if len(paths) == 1 else None)


def _legacy_complete(project_dir):
    """A run from before the markers: no state folder, every step output and 3b's consolidation present."""
    return (not os.path.isdir(os.path.join(project_dir, STATE))
            and all(os.path.exists(os.path.join(project_dir, o)) for _, o in STEPS)
            and os.path.exists(os.path.join(project_dir, CONSOLIDATED)))


def _any_step_output(project_dir):
    return any(os.path.exists(os.path.join(project_dir, o)) for _, o in STEPS)


def paper_trial(label):
    """Same trial and replicate for the weights and reference matrix, fixed before scoring."""
    if label == 'samuel_185':
        return 'round_sens_recipe_reps_samuel_185', 0
    return 'round_shared_v1', 59


def reference_tracks(label):
    """The BarlowTrack track file whose 'gt' table is the benchmark's reference for this label."""
    r, trial = paper_trial(label)
    return os.path.join(ROUNDS, r, 'tracks_v2', f'{r}_trial{trial}_{label}.h5')


def paper_checkpoint(label):
    r, trial = paper_trial(label)
    folder = os.path.join(ROUNDS, r, f'trial_{trial}')
    if r == 'round_shared_v1':
        # The Leifer relabel changes only scoring. Unsuffixed subdirectories are replicate zero.
        folder = os.path.join(folder, 'leifer_stardist_strict' if label == 'leifer_stardist_paper' else label)
    return os.path.join(folder, 'resnet50.pth')


def tag_for(label, barlow):
    return ('barlow_tracklets_' if barlow else 'wbfm_tracker_') + label


def results_path(out_root, barlow):
    return os.path.join(out_root, BARLOW_RESULTS if barlow else RESULTS)


def check_inputs(label, barlow, create_only=False, saved=False):
    paths = []
    if not create_only:
        paths.extend(leifer_gt.inputs() if label == leifer_gt.LABEL else [reference_tracks(label)])
    if barlow and not saved:
        weights = paper_checkpoint(label)
        paths.extend([weights, os.path.join(os.path.dirname(weights), 'args.pickle')])
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label}: missing benchmark input {path}")


def source_project(label):
    from barlow_track.scripts.scratch.make_per_recording_rounds import TRAIN_PROJECTS
    return TRAIN_PROJECTS[label]


def check_tracking_checkouts():
    """Require unmodified tracked Python source in both imported packages; return the tracking revision."""
    import barlow_track
    import wbfm

    def git(package, *args):
        return subprocess.check_output(['git', '--no-optional-locks', '-C', package, *args],
                                       text=True, stderr=subprocess.PIPE).rstrip()

    changes = []
    for module in (barlow_track, wbfm):
        package = os.path.dirname(os.path.realpath(module.__file__))
        try:
            git(package, 'ls-files', '--error-unmatch', '__init__.py')  # exclude unrelated enclosing repositories
            # Tracked Python source only, file mode ignored: the shared cluster filesystem marks every file
            # executable, and logs, wandb/ runs and sbatch edits in the shared checkouts don't change the code
            status = git(package, '-c', 'core.filemode=false', 'status', '--porcelain', '--untracked-files=no',
                         '--', '*.py')
            if module is wbfm:
                provenance = dict(wbfm_path=package, wbfm_commit=git(package, 'rev-parse', 'HEAD'),
                                  wbfm_dirty=bool(status))
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f'Cannot verify {module.__name__} checkout at {package}: {exc}') from exc
        if status:
            changes.append(f'{module.__name__} at {package}\n{status}')
    if changes:
        raise RuntimeError('Refusing to track with dirty checkouts:\n' + '\n'.join(changes))
    return provenance


def check_wbfm_features(barlow):
    """Require the shared 2c and 3b behavior even after a merge or cherry-pick."""
    from wbfm.utils.projects.utils_consolidation import calc_split_dict_z_threshold
    from wbfm.utils.tracklets.utils_tracklets import build_tracklets_dfs

    chains = build_tracklets_dfs({(0, 1): [(0, 1, .9)], (1, 2): [(1, 2, .8), (0, 0, .7)]})
    if sorted(chains.slice_ind.tolist()) != [[0, 1, 2], [1, 2]]:
        raise RuntimeError('Update wbfm with wbfm-tracklet-dfs-fixes: 2c drops the final adjacent pair')
    gaps = pd.DataFrame({('n', 'z'): [np.nan, 2., 2., np.nan, 3., 9., np.nan]})
    if calc_split_dict_z_threshold(gaps, 'n', z_threshold=3)['n'] != [4, 5]:
        raise RuntimeError('Update wbfm with wbfm-tracklet-dfs-fixes: 3b creates empty assigned tracklets')
    if barlow:
        import inspect
        from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
        if 'target_sz' not in inspect.signature(ReferenceFrame.encode_neurons_using_3d_network).parameters:
            raise RuntimeError('Update wbfm with barlow-tracklets-check: 2a lacks whole-frame Barlow encoding')


def run_wbfm_script(name, config_updates):
    module = importlib.import_module(f"wbfm.scripts.{name}")
    module.ex.run(config_updates=config_updates)


def patch_wbfm_for_benchmark_data():
    """Two input cases the installed wbfm rejects, handled without changing its results on any other input.

    1. uint32 red data (Flavell 03-24-02, 03-30-01, 03-30-02 NWB exports): ReferenceFrame.get_uint8_data accepts
       only uint8 / uint16. uint32 is scaled exactly as its uint16 branch does, by alpha_red, which step 2a sets to
       254 / the recording's maximum, so the result is in 0..254 whatever the integer type.
    2. A volume with no detections as SuperGlueUnpackerWithTemplate's template (volume 0 is empty in Samuel 137 and
       185): the unpacker's __post_init__ builds a template from volume 0 and crashes on its missing features. Step
       2b never uses that template (adjacent pairs go through convert_frames_to_superglue_format, which skips
       pairs with an empty frame); 3a draws its templates from volumes with enough neurons. An empty frame now
       unpacks to empty tensors; a frame with detections unpacks exactly as before.
    """
    import torch
    from wbfm.utils.neuron_matching.class_reference_frame import ReferenceFrame
    from wbfm.utils.nn_utils.superglue import SuperGlueUnpackerWithTemplate
    if getattr(ReferenceFrame, '_benchmark_patched', False):
        return
    orig_uint8, orig_unpack = ReferenceFrame.get_uint8_data, SuperGlueUnpackerWithTemplate.unpack_frame

    def get_uint8_data(self):
        raw_dat = self.get_raw_data()
        if raw_dat.dtype == np.uint32:
            return (raw_dat * self.alpha_red).astype('uint8')
        return orig_uint8(self)

    def unpack_frame(self, f0):
        if f0.all_features is None or f0.neuron_locs is None or len(f0.neuron_locs) == 0:
            return torch.zeros((0, 0)).float(), torch.zeros((0, 3)).float(), torch.zeros((0, 1)).float()
        return orig_unpack(self, f0)

    ReferenceFrame.get_uint8_data = get_uint8_data
    SuperGlueUnpackerWithTemplate.unpack_frame = unpack_frame
    ReferenceFrame._benchmark_patched = True


def find_project(parent):
    found = sorted(glob.glob(os.path.join(parent, '*', 'project_config.yaml')))
    if len(found) > 1:
        raise RuntimeError(f"several projects under {parent}: {found}")
    if not found:
        return None
    # never a symlink (or symlinked folder) leading out of this script's own output folder, e.g. to an original
    real_parent = os.path.realpath(parent)
    if os.path.commonpath([os.path.realpath(found[0]), real_parent]) != real_parent:
        raise RuntimeError(f"{found[0]} resolves outside {real_parent}; refusing to run the tracker there")
    return found[0]


def project_parent(label, out_root):
    return os.path.join(out_root, 'tracker_copies', label) if label in LINKED else os.path.join(out_root, label)


def create_project(nwb, parent):
    os.makedirs(parent, exist_ok=True)
    # copy_nwb_file must stay True: build_project_structure_from_nwb_file removes the source otherwise
    run_wbfm_script('0-create_new_project_from_nwb',
                    dict(nwb_file=nwb, project_dir=parent, copy_nwb_file=True, unpack_nwb=True))
    cfg = find_project(parent)
    if cfg is None:
        raise RuntimeError(f"project creation left no project_config.yaml under {parent}")
    return cfg


def _yaml_rw(path, update):
    """Round-trip a YAML file through update(dict) (ruamel, comments kept), written via a temporary file."""
    from ruamel.yaml import YAML
    yaml = YAML()
    with open(path) as f:
        c = yaml.load(f) or {}
    update(c)
    with open(path + '.tmp', 'w') as f:
        yaml.dump(c, f)
    os.replace(path + '.tmp', path)


def configure_tracker(project_cfg, label, barlow):
    """Install the Barlow YAML before 2a. Never reuse another method's outputs or done markers."""
    from ruamel.yaml import YAML
    project_dir = os.path.dirname(project_cfg)
    path = os.path.join(project_dir, '2-training_data', 'training_data_config.yaml')
    with open(path) as f:
        current = YAML().load(f)
    params = current['tracker_params']
    if not barlow:
        if params.get('use_barlow_network'):
            raise ValueError(f"{project_cfg}: Barlow project, refusing to run as SuperGlue")
        return

    from wbfm.utils.general.utils_filenames import get_location_of_alternative_project_defaults
    template = os.path.join(get_location_of_alternative_project_defaults(), 'barlow_tracklets',
                            'training_data_config.yaml')
    with open(template) as f:
        config = YAML().load(f)
    config['tracker_params']['encoder_opt'].update(network_path=paper_checkpoint(label), use_projection_space=False)
    # As in utils_multiproject_analysis(use_tracklets=True), use only embedding candidates.
    config['pairwise_matching_params'].update(add_affine_to_candidates=False, use_superglue=False)
    marker = _state(project_dir, 'barlow')
    if os.path.exists(marker):
        # 2a/2b update external_detections. Check the actual settings used to produce the cached frames.
        if (not params.get('use_barlow_network') or params.get('encoder_opt') != config['tracker_params']['encoder_opt']
                or current['pairwise_matching_params'] != config['pairwise_matching_params']
                or current['postprocessing_params'] != config['postprocessing_params']):
            raise ValueError(f"{project_cfg}: Barlow settings changed, use a fresh output root")
        return
    if _any_step_output(project_dir) or len(missing_steps(project_cfg)) != len(STEPS):
        raise ValueError(f"{project_cfg}: existing tracker outputs, refusing to relabel as Barlow")
    with open(path + '.tmp', 'w') as f:
        YAML().dump(config, f)
    os.replace(path + '.tmp', path)
    _mark(project_dir, 'barlow')


def _own_preprocessing(new_dir, src_dir):
    """Give the copy its own preprocessing YAML. make_project_like links the source's by absolute path, and wbfm
    writes into it during the tracker steps (2a: alpha_red / alpha_green when unset, background file names), which
    would rewrite the source. A *_fname path of the source that names an existing file becomes absolute (source data,
    read only); others stay relative, so whatever wbfm computes for them lands in the copy."""
    rel = 'dat/preprocessing_config.yaml'
    proj = os.path.join(new_dir, 'project_config.yaml')
    from ruamel.yaml import YAML
    with open(proj) as f:
        linked = str((YAML().load(f)['subfolder_configs'] or {}).get('preprocessing') or '').strip()
    if not os.path.isabs(linked):
        return  # already the copy's own
    with open(linked) as f:
        c = YAML().load(f) or {}
    for key in list(c.keys()):
        v = c[key]
        if str(key).endswith('_fname') and v and not os.path.isabs(str(v)) \
                and os.path.exists(os.path.join(src_dir, str(v))):
            c[key] = os.path.join(src_dir, str(v))
    os.makedirs(os.path.join(new_dir, 'dat'), exist_ok=True)
    with open(os.path.join(new_dir, rel) + '.tmp', 'w') as f:
        YAML().dump(c, f)
    os.replace(os.path.join(new_dir, rel) + '.tmp', os.path.join(new_dir, rel))
    def own(pc):
        pc['subfolder_configs']['preprocessing'] = rel
    _yaml_rw(proj, own)


def _check_linked_copy(new_dir, src_cfg):
    """Raise unless only the segmentation is linked to the source, by absolute path."""
    from ruamel.yaml import YAML
    with open(os.path.join(new_dir, 'project_config.yaml')) as f:
        sub = YAML().load(f)['subfolder_configs']
    src_dir = os.path.dirname(src_cfg)
    for step, rel in sub.items():
        rel = str(rel).strip()
        if step == 'segmentation':
            if not os.path.isabs(rel) or \
                    os.path.realpath(os.path.dirname(os.path.dirname(rel))) != os.path.realpath(src_dir):
                raise RuntimeError(f"{new_dir}: segmentation config {rel} is not the linked source's")
        elif os.path.isabs(rel):
            raise RuntimeError(f"{new_dir}: {step} config {rel} is linked by absolute path; wbfm could write to it")


def setup_linked_copy(new_dir, src_cfg):
    """After make_project_like (idempotent; only before any tracker step ran): wbfm's default training_data /
    tracking configs, the copy's own preprocessing YAML, the NWB path, then the 'created' marker."""
    import shutil
    from wbfm.utils.general.utils_filenames import get_location_of_new_project_defaults
    if _any_step_output(new_dir):
        raise RuntimeError(f"{new_dir} has tracker outputs but no '{STATE}/created' marker: an interrupted or foreign "
                           f"run. Remove that project folder by hand and run again")
    src_dir = os.path.dirname(src_cfg)
    defaults = get_location_of_new_project_defaults()
    for rel in ('2-training_data/training_data_config.yaml', '3-tracking/tracking_config.yaml'):
        os.makedirs(os.path.dirname(os.path.join(new_dir, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(defaults, rel), os.path.join(new_dir, rel))
    _own_preprocessing(new_dir, src_dir)
    # A relative NWB path would name a file the copy does not have; point it at the source's
    nwb_cfg = os.path.join(new_dir, 'nwb', 'nwb_config.yaml')
    if os.path.exists(nwb_cfg):
        def fix(c):
            fn = c.get('nwb_filename')
            if fn and not os.path.isabs(str(fn)) and os.path.exists(os.path.join(src_dir, str(fn))):
                c['nwb_filename'] = os.path.join(src_dir, str(fn))
        _yaml_rw(nwb_cfg, fix)
    _check_linked_copy(new_dir, src_cfg)
    _mark(new_dir, 'created')


def make_linked_copy(src_cfg, parent):
    """A new project under parent with the source's segmentation linked (wbfm make_project_like, as
    project_reanalysis/leifer_gt/tracks_to_project.py); the rest is the copy's own (setup_linked_copy)."""
    from wbfm.utils.projects.project_config_classes import make_project_like
    os.makedirs(parent, exist_ok=True)
    new_dir = str(make_project_like(src_cfg, target_directory=parent, steps_to_keep=['preprocessing', 'segmentation']))
    setup_linked_copy(new_dir, src_cfg)
    cfg = find_project(parent)
    if cfg is None:
        raise RuntimeError(f"make_project_like left no project_config.yaml under {parent}")
    return cfg


def tracker_project(label, out_root):
    """project_config.yaml of the label's tracker project, None if not made yet (read only)."""
    return find_project(project_parent(label, out_root))


def is_set_up(project_cfg):
    """The project was completely created: 'created' marker, or a complete tracker run from before the markers."""
    d = os.path.dirname(project_cfg)
    return os.path.exists(_state(d, 'created')) or _legacy_complete(d)


def prepare_project(label, out_root):
    """Create the label's tracker project, or finish / adopt an existing one; returns its project_config.yaml."""
    parent = project_parent(label, out_root)
    cfg = find_project(parent)
    if cfg is not None and is_set_up(cfg):
        return cfg
    if label in LINKED:
        if cfg is None:
            return make_linked_copy(source_project(label), parent)
        # made by make_project_like but not finished (interrupted, or staged before the markers): finish it
        setup_linked_copy(os.path.dirname(cfg), source_project(label))
        return cfg
    if cfg is None:
        from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
        entry = DATASETS[label]
        if entry.get('source') != 'nwb' or not entry.get('nwb'):
            raise ValueError(f"{label} has no NWB source and is not a linked label")
        cfg = create_project(entry['nwb'], parent)
    elif _any_step_output(os.path.dirname(cfg)) or \
            not os.path.exists(os.path.join(os.path.dirname(cfg), '1-segmentation', 'metadata.pickle')):
        raise RuntimeError(f"{cfg}: no '{STATE}/created' marker and either partial tracker outputs or no segmentation "
                           f"metadata (interrupted creation?). Remove that project folder by hand and run again")
    _mark(os.path.dirname(cfg), 'created')
    return cfg


def _load_metadata(fname):
    """The segmentation metadata as wbfm reads it (a truncated metadata.pickle falls back to backup_metadata.pickle,
    utils_metadata.DetectedNeurons)."""
    try:  # pd.read_pickle: some are pickled by an older pandas
        return pd.read_pickle(fname)
    except EOFError:
        return pd.read_pickle(os.path.join(os.path.dirname(fname), 'backup_metadata.pickle'))


def count_nonfinite_centroids(metadata):
    n = 0
    for df in metadata.values():
        for c in df['centroids']:
            n += int(not np.all(np.isfinite(np.asarray(c, dtype=float))))
    return n


def fix_nonfinite_centroids(project_cfg):
    """Give zero-brightness objects their bbox centre as centroid (own tracker projects only).

    The recalculated metadata has brightness-weighted centroids, so an object whose voxels
    are all 0 in the red channel gets (nan, nan, nan) and 2a crashes on int(z) (Samuel 153:
    96 one-voxel objects of 120923). The original is kept as metadata_before_centroid_fix.pickle.
    """
    import pickle
    fname = os.path.join(os.path.dirname(project_cfg), '1-segmentation', 'metadata.pickle')
    backup = fname.replace('metadata.pickle', 'metadata_before_centroid_fix.pickle')
    metadata = _load_metadata(fname)
    n_fixed = 0
    for df in metadata.values():
        for i in df.index:
            if np.all(np.isfinite(np.asarray(df.at[i, 'centroids'], dtype=float))):
                continue
            bbox = df.at[i, 'bbox']  # (z0, x0, y0, z1, x1, y1), exclusive ends
            df.at[i, 'centroids'] = tuple((bbox[k] + bbox[k + 3] - 1) / 2 for k in range(3))
            n_fixed += 1
    if n_fixed:
        with open(fname + '.tmp', 'wb') as f:
            pickle.dump(metadata, f)
        if not os.path.exists(backup):
            os.rename(fname, backup)
        os.replace(fname + '.tmp', fname)
    print(f"centroid fix: {n_fixed} objects", flush=True)
    return n_fixed


def check_linked_centroids(label):
    """A linked source must have finite centroids: its metadata is never rewritten here."""
    src_dir = os.path.dirname(source_project(label))
    n = count_nonfinite_centroids(_load_metadata(os.path.join(src_dir, '1-segmentation', 'metadata.pickle')))
    if n:
        raise ValueError(f"{label}: {n} non-finite centroids in the linked source {src_dir}; step 2a would crash "
                         f"and a linked segmentation is never modified")
    return 0


def _tracking_yaml(project_cfg):
    from ruamel.yaml import YAML
    with open(project_cfg) as f:
        rel = str(YAML().load(f)['subfolder_configs']['tracking']).strip()
    return rel if os.path.isabs(rel) else os.path.join(os.path.dirname(project_cfg), rel)


def final_tracks_file(project_cfg):
    """The tracks file 3b recorded as final in the tracking config (final_3d_tracks_df). Not a fixed name: wbfm
    names a re-run's output combined_3d_tracks-1.h5 etc. when the first one exists."""
    from ruamel.yaml import YAML
    with open(_tracking_yaml(project_cfg)) as f:
        fn = YAML().load(f).get('final_3d_tracks_df')
    if not fn:
        raise FileNotFoundError(f"{project_cfg}: the tracking config names no final_3d_tracks_df (3b not finished)")
    return str(fn) if os.path.isabs(str(fn)) else os.path.join(os.path.dirname(project_cfg), str(fn))


def no_previous_matches(project_cfg):
    """Before 3b: final_3d_postprocessing.use_previous_matches false (only_use_previous_matches must be false).
    On a fresh project this is what the default (true) does anyway, since there are no previous matches; on a
    re-run of 3b it stops the new run from starting from an aborted run's global2tracklet.pickle."""
    def update(c):
        fp = c['final_3d_postprocessing']
        if fp.get('only_use_previous_matches'):
            raise RuntimeError(f"{project_cfg}: only_use_previous_matches is set; not a from-scratch tracker run")
        fp['use_previous_matches'] = False
    _yaml_rw(_tracking_yaml(project_cfg), update)


# wbfm track_using_using_config's min_neurons_for_template: its random 3a templates need more detections than this
MIN_TEMPLATE_NEURONS = 50


def valid_template_time(project_cfg):
    """Before 3a: final_3d_tracks.template_time_point names a volume with more than MIN_TEMPLATE_NEURONS detections.

    3a matches every volume against the configured template (default volume 10) before its random templates, which
    it filters by MIN_TEMPLATE_NEURONS; the configured one is not checked, and an empty one crashes SuperGlue (Samuel
    185: volumes 0-17 hold at most 1 detection). An invalid configured volume is replaced by the first later volume
    that passes wbfm's own threshold (no GT used); a valid one is kept, so every other recording runs unchanged.
    3b reads the same key. Returns (configured, used)."""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    seg = ModularProjectConfig(project_cfg).get_segmentation_config()
    metadata = _load_metadata(seg.resolve_relative_path_from_config('output_metadata'))
    counts = [len(metadata[t]) for t in sorted(metadata)]
    out = {}

    def update(c):
        t0 = int(c['final_3d_tracks']['template_time_point'])
        t = next((t for t in range(t0, len(counts)) if counts[t] > MIN_TEMPLATE_NEURONS), None)
        if t is None:
            raise RuntimeError(f"{project_cfg}: no volume from {t0} on has more than {MIN_TEMPLATE_NEURONS} detections")
        c['final_3d_tracks']['template_time_point'] = t
        out.update(configured=t0, used=t)
    _yaml_rw(_tracking_yaml(project_cfg), update)
    print(f"template_time_point: configured {out['configured']} "
          f"({counts[out['configured']]} detections), used {out['used']} ({counts[out['used']]})", flush=True)
    return out['configured'], out['used']


def check_manual_correction(project_cfg):
    """Use napari_trace_explorer_from_config's correction mode without opening Qt or saving edits."""
    from wbfm.utils.projects.finished_project_data import ProjectData
    data = ProjectData.load_final_project_data(
        project_cfg, verbose=0, to_load_tracklets=True, to_load_interactivity=True, to_load_frames=True,
        to_load_segmentation_metadata=True, allow_hybrid_loading=True,
        initialization_kwargs=dict(use_custom_padded_dataframe=False, force_tracklets_to_be_sparse=True,
                                   set_up_tracklet_interactivity=True))
    names = set(data.df_all_tracklets.columns.get_level_values(0))
    mapping = data.global2tracklet
    annotator = data.tracklet_annotator
    annotator.check_tracklets_are_not_multi_assigned()
    if not mapping or mapping != annotator.combined_global2tracklet_dict:
        raise ValueError(f"{project_cfg}: missing or inconsistent tracklet assignments")
    assigned = {t for ts in mapping.values() for t in ts}
    if not assigned or not assigned <= names:
        raise ValueError(f"{project_cfg}: empty assignments or unknown tracklets: {assigned - names}")
    clicks = annotator.df_tracklet_obj.segmentation_id_to_tracklet_name_database
    unclickable = assigned - {name for hits in clicks.values() for name in hits}
    if unclickable:
        raise ValueError(f"{project_cfg}: {len(unclickable)} assigned tracklets have no segmentation lookup")
    neuron = min(n for n, ts in mapping.items() if ts)
    attached, _, _ = data.calculate_tracklets(neuron)
    if set(attached) != set(mapping[neuron]) or any(t.empty for t in attached.values()):
        raise ValueError(f"{project_cfg}: could not retrieve assigned tracklets for {neuron}")
    # Follow the same reverse lookup as a click on a segmented neuron.
    tracklet = min(attached)
    times = attached[tracklet]['raw_segmentation_id'].dropna()
    if times.empty:
        raise ValueError(f"{project_cfg}: no segmentation for {tracklet}")
    t, mask = int(times.index[0]), int(times.iloc[0])
    if annotator.df_tracklet_obj.get_tracklet_from_segmentation_index(t, mask) != tracklet:
        raise ValueError(f"{project_cfg}: segmentation lookup failed for {tracklet}")
    return dict(n_tracklets=len(names), n_assigned=len(assigned),
                n_neurons_with_tracklets=sum(bool(ts) for ts in mapping.values()), example_neuron=neuron,
                example_tracklet=tracklet, frame=t, mask=mask)


def tracks_path(label, out_root, barlow=False):
    return os.path.join(out_root, 'tracks', tag_for(label, barlow) + '.h5')


def project_predictions(project_cfg):
    df_pred = pd.read_hdf(final_tracks_file(project_cfg))
    field = 'raw_segmentation_id'
    if field not in df_pred.columns.get_level_values(1):
        from wbfm.utils.projects.finished_project_data import ProjectData
        from wbfm.utils.projects.utils_redo_steps import add_metadata_to_df_raw_ind
        project = ProjectData.load_final_project_data(project_cfg, verbose=0)
        df_pred = add_metadata_to_df_raw_ind(df_pred, project.segmentation_metadata)
    pred_all = df_pred.loc[:, (slice(None), field)].droplevel(1, axis=1).astype(float)
    pred_all.columns = [f'pred_{c}' for c in pred_all.columns]  # never the name of a GT neuron
    pred_all.index = pred_all.index.astype(int)
    return pred_all


def score(project_cfg, label, out_root, barlow=False, saved=False):
    """Score 3b output or rematch the original prediction columns after a GT rebuild."""
    from barlow_track.scripts.multiproject_scripts.run_trials_on_all_ground_truth import DATASETS
    from barlow_track.utils.utils_ground_truth import calculate_accuracy, match_columns_to_gt
    field = 'raw_segmentation_id'
    out_h5 = tracks_path(label, out_root, barlow)
    fingerprints = dict(gt_sha=None)
    if label == leifer_gt.LABEL:
        leifer_gt.current_path(out_h5)
        fingerprints = leifer_gt.fingerprints()
        ref = str(leifer_gt.inputs()[0])
        gt = pd.read_hdf(ref).xs(field, level=1, axis=1)
    else:
        ref = reference_tracks(label)
        gt = pd.read_hdf(ref, 'gt')
    gt.columns = gt.columns.map(str)
    pred_all = pd.read_hdf(out_h5, 'pred_all') if saved else project_predictions(project_cfg)
    frames = np.asarray(gt.index, dtype=float)
    if not np.array_equal(frames, np.round(frames)):
        raise ValueError(f"{ref}: non-integer frame index")
    pred = pred_all.reindex(frames.astype(int))
    pred.index = gt.index
    gt_matching = DATASETS[label].get('gt_matching', 'nandist')
    df_gt, df_pr = gt.copy(), pred.copy()
    df_gt.columns = pd.MultiIndex.from_product([gt.columns, [field]])
    df_pr.columns = pd.MultiIndex.from_product([pred.columns, [field]])
    matched = match_columns_to_gt(df_gt, df_pr, field, gt_matching=gt_matching)
    if 'unmatched_neuron' in matched.columns.get_level_values(0):
        matched = matched.drop(columns='unmatched_neuron')
    col_pr = matched.xs(field, level=1, axis=1).reindex(columns=gt.columns)
    stats = calculate_accuracy(gt, col_pr)
    os.makedirs(os.path.dirname(out_h5), exist_ok=True)
    # written complete under another name, then renamed: an interrupted rescore never truncates a recorded file
    tmp_h5 = out_h5 + '.partial'
    for key, df in (('gt', gt), ('pred_matched', col_pr), ('pred_all', pred_all)):
        df.astype(float).to_hdf(tmp_h5, key=key, mode='w' if key == 'gt' else 'a')
    out = dict(reference_gt=ref, gt_matching=gt_matching, tracks=out_h5, n_frames=int(len(gt)),
               n_gt=int(gt.shape[1]), n_pred_columns=int(pred_all.shape[1]),
               n_pred_frames=int(len(pred_all)), accuracy=float(stats['accuracy']),
               total=int(stats['total_ground_truth']), misses=int(stats['total_misses']),
               mismatches=int(stats['total_mismatches']), **fingerprints)
    if label == leifer_gt.LABEL:
        out.update(leifer_gt.full_points(tmp_h5, gt))
        if fingerprints != leifer_gt.fingerprints():
            raise RuntimeError('Leifer GT changed while scoring')
    os.replace(tmp_h5, out_h5)
    return out


def missing_steps(project_cfg, label=None):
    """Steps without a '<step>.done' marker (none for a complete run from before the markers)."""
    if project_cfg is None:
        return [name for name, _ in STEPS]
    d = os.path.dirname(project_cfg)
    if label != leifer_gt.LABEL and _legacy_complete(d):
        return []
    return [name for name, _ in STEPS if not os.path.exists(_state(d, name + '.done'))]


def append_record(results_jsonl, rec):
    """One JSON line; a previous append cut off mid-line is terminated first, so it cannot swallow this one."""
    line = json.dumps(rec) + '\n'
    if os.path.exists(results_jsonl) and os.path.getsize(results_jsonl):
        with open(results_jsonl, 'rb') as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                line = '\n' + line
    with open(results_jsonl, 'a') as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def recorded(results_jsonl, labels=None, errors=None):
    """Latest scores for the requested labels. A bad Leifer build blocks only its own row."""
    out = {}
    selected = None if labels is None else {tag_for(label, mode) for label in labels for mode in (False, True)}
    if os.path.exists(results_jsonl):
        with open(results_jsonl) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(rec, dict) and rec.get('tag') and rec.get('accuracy') is not None
                        and (selected is None or rec['tag'] in selected)):
                    out[rec['tag']] = rec
    label = leifer_gt.LABEL
    tags = {tag_for(label, mode): mode for mode in (False, True) if tag_for(label, mode) in out}
    # Also validate a requested new Leifer run at preflight, before spending a GPU job on it.
    if tags or (errors is not None and labels is not None and label in labels):
        try:
            current = leifer_gt.fingerprints()
            for tag, barlow in tags.items():
                if (any(out[tag].get(k) != v for k, v in current.items())
                        or not leifer_predictions_ready(os.path.dirname(results_jsonl), barlow)):
                    del out[tag]
        except Exception as exc:  # corrupt HDF, invalid YAML and rejected paths are label-local too
            for tag in tags:
                out.pop(tag, None)
            if errors is not None:
                errors[label] = f'{type(exc).__name__}: {exc}'
    return out


def leifer_predictions_ready(out_root, barlow):
    """The exported HDF must belong to a fully marked run, including the latest 3b."""
    label = leifer_gt.LABEL
    cfg = tracker_project(label, out_root)
    if missing_steps(cfg, label):
        return False
    path = tracks_path(label, out_root, barlow)
    final = _state(os.path.dirname(cfg), STEPS[-1][0] + '.done')
    return os.path.isfile(path) and os.path.getmtime(path) >= os.path.getmtime(final)


def saved_leifer(label, out_root, barlow, done=None):
    """Only reuse pred_all to fill in a missing or stale score."""
    if label != leifer_gt.LABEL or not leifer_predictions_ready(out_root, barlow):
        return False
    if done is None:
        done = recorded(results_path(out_root, barlow), [label])
    return tag_for(label, barlow) not in done


def run_label(label, out_root, create_only=False, score_only=False, barlow=False):
    """Make the project, run the missing steps, score, append the record; returns the record."""
    rec = dict(tag=tag_for(label, barlow), dataset=label, cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
               step_seconds={}, seed=TRACKING_SEED)
    t0 = time.time()
    saved = not create_only and saved_leifer(label, out_root, barlow)
    check_inputs(label, barlow, create_only, saved=saved)
    if barlow:
        rec.update(checkpoint=paper_checkpoint(label), descriptor_stage='auto')
    project_cfg = tracker_project(label, out_root)
    steps = missing_steps(project_cfg, label)
    if score_only and steps:
        raise FileNotFoundError(f"{label}: no finished tracker run under {project_parent(label, out_root)}")
    score_only = score_only or saved or (not create_only and not steps and is_set_up(project_cfg))
    if saved:
        rec['rescored_from'] = 'pred_all'
    if not score_only:
        # Before project creation runs: something it imports loads pip's vendored typing_extensions,
        # after which importing pytorch_lightning (wbfm's superglue, steps 2a-3a) raises TypeError
        import pytorch_lightning  # noqa: F401
        if not create_only:
            check_tracking_checkouts()
            check_wbfm_features(barlow)
        project_cfg = prepare_project(label, out_root)
        patch_wbfm_for_benchmark_data()
    if not saved:
        configure_tracker(project_cfg, label, barlow)
    rec['project'] = project_cfg
    rec['linked_source'] = source_project(label) if label in LINKED and not saved else None
    print(f"{label}: scoring saved pred_all" if saved else f"{label}: project {project_cfg}", flush=True)
    if not score_only:
        project_dir = os.path.dirname(project_cfg)
        rec['n_centroids_fixed'] = check_linked_centroids(label) if label in LINKED else \
            fix_nonfinite_centroids(project_cfg)
        if create_only:
            return rec
        todo = set(missing_steps(project_cfg, label))
        rerun = False
        for k, (name, _) in enumerate(STEPS):
            if not rerun and name not in todo:
                print(f"{name}: done, skipping", flush=True)
                continue
            provenance = check_tracking_checkouts()
            rerun = True  # every later step reads this one's output: run them all again
            for later, _ in STEPS[k:]:
                if os.path.exists(_state(project_dir, later + '.done')):
                    os.remove(_state(project_dir, later + '.done'))
            if name.startswith('3a-'):
                rec['template_time_point'] = valid_template_time(project_cfg)
            if name.startswith('3b-'):
                no_previous_matches(project_cfg)
            t1 = time.time()
            print(f"== {name}", flush=True)
            updates = dict(project_path=project_cfg, seed=TRACKING_SEED)  # includes Sacred's template selection
            run_wbfm_script(name, updates)
            _mark(project_dir, name + '.done', provenance)
            rec['step_seconds'][name] = round(time.time() - t1)
            print(f"{name}: {rec['step_seconds'][name]} s", flush=True)
    rec.update(score(project_cfg, label, out_root, barlow, saved=saved))
    rec.update(tracking_provenance(os.path.dirname(project_cfg)))
    if barlow:
        try:
            rec['manual_correction'] = dict(status='pass', **check_manual_correction(project_cfg))
        except Exception as exc:
            rec['manual_correction'] = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
            print(f"{label}: correction check failed: {exc!r}", flush=True)
    rec['total_seconds'] = round(time.time() - t0)
    append_record(results_path(out_root, barlow), rec)
    print(json.dumps(rec, indent=1), flush=True)
    return rec


def _lock(label, out_root):
    return os.path.join(out_root, 'slurm', 'locks', f'{label}.job')


def live_job(label, out_root):
    """Slurm job id of a tracker job submitted for this label that is still queued or running, else None."""
    lock = _lock(label, out_root)
    if not os.path.exists(lock):
        return None
    with open(lock) as f:
        job_id = f.read().strip()
    if not job_id:  # another dispatcher holds the lock between creating it and submitting (or died there)
        return 'being submitted' if time.time() - os.path.getmtime(lock) < 600 else None
    try:
        out = subprocess.run(['squeue', '-h', '-j', job_id, '-o', '%T'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return f"{job_id} (squeue unavailable: assumed running)"
    if out.returncode != 0:
        # an id slurm no longer knows is an error too, so only trust a failure that names it
        if 'invalid job id' in (out.stderr or '').lower():
            return None
        return f"{job_id} (squeue failed: assumed running)"
    return job_id if out.stdout.strip() else None


def take_lock(label, out_root):
    """Create the label's lock exclusively (False if another dispatcher just did); a stale lock (job gone) is
    replaced."""
    lock = _lock(label, out_root)
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    if os.path.exists(lock) and live_job(label, out_root) is None:
        os.remove(lock)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    return True


def status(label, out_root, done, barlow=False, rerun=False, error=None):
    """(what would happen, run as a job?) for --list and the dispatcher."""
    tag = tag_for(label, barlow)
    if error:
        return f"BLOCKED: {error} (skipped)", None
    if not rerun and tag in done:
        r = done[tag]
        fp = f", full points {r['full_points']:.2f}" if r.get('full_points') is not None else ''
        return f"recorded {r['accuracy']:.4f}{fp} (skipped)", None
    job = live_job(label, out_root)
    if job:
        return f"job {job} still queued or running (skipped)", None
    try:
        saved = saved_leifer(label, out_root, barlow, done)
        check_inputs(label, barlow, saved=saved)
    except Exception as e:
        if label != leifer_gt.LABEL and not isinstance(e, FileNotFoundError):
            raise
        return f"BLOCKED: {e} (skipped)", None
    if saved:
        return "todo: score only from saved pred_all, in the dispatcher", False
    cfg = tracker_project(label, out_root)
    steps = missing_steps(cfg, label)
    if cfg is None:
        how = 'linked copy of ' + source_project(label) if label in LINKED else 'project from the NWB'
        return f"todo: {how}, then steps 2a-3b and score (GPU job)", True
    setup = '' if is_set_up(cfg) else 'finish project setup, '
    if steps or setup:
        return f"todo: {setup}steps {', '.join(s.split('-')[0] for s in steps)} in {os.path.dirname(cfg)}, " \
               f"score (GPU job)", True
    return f"todo: score only, in the dispatcher ({os.path.dirname(cfg)})", False


def dispatch(labels, a):
    from submitit import AutoExecutor
    from barlow_track.scripts import optimize_hyperparameters as oh
    results = results_path(a.out_root, a.barlow)
    errors = {}
    done = recorded(results, labels, errors)
    completed = set(done)
    executor = AutoExecutor(folder=os.path.join(a.out_root, 'slurm'), cluster='slurm')
    executor.update_parameters(timeout_min=a.minutes,
                               **oh.train_job_params({'train_gpu_job_cpus': a.cpus},
                                                     'barlow_tracklets' if a.barlow else 'wbfm_tracker'))
    jobs, n_fail, earlier = {}, 0, {}
    for label in labels:
        what, as_job = status(label, a.out_root, done, a.barlow, a.rerun, errors.get(label))
        print(f"{label}: {what}", flush=True)
        if as_job is None:
            if a.barlow and what.startswith('BLOCKED'):
                n_fail += 1
            job = live_job(label, a.out_root)
            if job:  # submitted by an earlier dispatcher: waited for below, its record decides success
                earlier[label] = job
            continue
        if not as_job:
            try:
                run_label(label, a.out_root, score_only=True, barlow=a.barlow)
                completed.add(tag_for(label, a.barlow))
            except Exception as e:
                n_fail += 1
                print(f"{label}: scoring FAILED: {e!r}", flush=True)
            continue
        if not take_lock(label, a.out_root):
            print(f"{label}: another dispatcher is submitting it, skipped", flush=True)
            continue
        for v in oh._DISPATCH_THREAD_VARS:
            os.environ.pop(v, None)
        try:
            job = executor.submit(run_label, label, a.out_root, barlow=a.barlow)
        except Exception as e:  # stop submitting, but still wait for (and count) the jobs already running
            n_fail += 1
            os.remove(_lock(label, a.out_root))
            print(f"{label}: SUBMISSION FAILED, submitting nothing more: {e!r}", flush=True)
            break
        finally:
            for v in oh._DISPATCH_THREAD_VARS:
                os.environ[v] = '1'
        jobs[label] = job
        with open(_lock(label, a.out_root), 'w') as f:
            f.write(str(job.job_id))
        print(f"{label}: submitted job {job.job_id} ({oh.slurm_duration(a.minutes)})", flush=True)
    t0 = time.time()
    while jobs or earlier:
        for label, job in list(jobs.items()):
            if not job.done():
                continue
            try:
                r = job.result()
                completed.add(tag_for(label, a.barlow))
                print(f"{label}: accuracy {r['accuracy']:.4f}", flush=True)
            except Exception as e:
                n_fail += 1
                print(f"{label} (job {job.job_id}): FAILED {e}", flush=True)
            if os.path.exists(_lock(label, a.out_root)):
                os.remove(_lock(label, a.out_root))
            del jobs[label]
        for label in list(earlier):
            if live_job(label, a.out_root):
                continue
            if tag_for(label, a.barlow) in recorded(results, [label]):
                completed.add(tag_for(label, a.barlow))
                print(f"{label}: earlier job {earlier[label]} recorded its result", flush=True)
            else:
                n_fail += 1
                print(f"{label}: earlier job {earlier[label]} ended without a record: FAILED", flush=True)
            del earlier[label]
        if jobs or earlier:
            print(f"t={time.time() - t0:.0f}s: {len(jobs)} tracker jobs running, {len(earlier)} from an earlier "
                  f"dispatcher", flush=True)
            time.sleep(600)
    print(f"all done; {n_fail} failed; {len(completed)} requested labels recorded in {results}", flush=True)
    return n_fail


def summary(labels, out_root, barlow):
    """Same columns for either tracker. Keep both denominators for Leifer."""
    errors = {}
    records = recorded(results_path(out_root, barlow), labels, errors)
    rows = []
    for label in labels:
        tag = tag_for(label, barlow)
        if label in errors:
            raise ValueError(f"{tag}: {errors[label]}")
        if tag not in records:
            raise ValueError(f"{tag}: no completed score")
        rec = records[tag]
        if not os.path.isfile(rec['tracks']):
            raise FileNotFoundError(rec['tracks'])
        row = {k: rec.get(k) for k in ('dataset', 'tag', 'n_frames', 'n_gt', 'n_pred_frames', 'n_pred_columns',
                                       'gt_matching', 'gt_sha', 'accuracy', 'total', 'misses', 'mismatches', 'full_points',
                                       'full_points_correct', 'full_points_kept', 'reference_gt', 'tracks', 'checkpoint',
                                       'wbfm_commit', 'wbfm_dirty', 'wbfm_path', 'wbfm_mixed', 'seed', 'status_sha')}
        row['paper_percent'] = rec['full_points'] if label == 'leifer_stardist_paper' else 100 * rec['accuracy']
        rows.append(row)
    return pd.DataFrame(rows)


def paired_summary(labels, barlow_root, superglue_root):
    """Pair the two paper percentages per recording, checking the comparison inputs."""
    if (os.path.realpath(superglue_root) + os.sep).startswith(os.path.realpath(OUT_ROOT) + os.sep):
        raise ValueError('The historical baseline is ineligible for the paired table. Use the SuperGlue rerun.')
    b = summary(labels, barlow_root, True)
    s = summary(labels, superglue_root, False)
    for table in (b, s):
        for row in table.itertuples():
            if pd.notna(row.wbfm_mixed) and row.wbfm_mixed:
                raise ValueError(f'{row.tag}: mixed wbfm commits across tracking steps')
            if pd.isna(row.wbfm_mixed) or not row.wbfm_commit:
                raise ValueError(f'{row.tag}: missing tracking-time wbfm revision')
    for key in ('dataset', 'n_frames', 'n_gt', 'gt_matching', 'gt_sha', 'status_sha', 'total',
                'full_points_kept', 'seed', 'wbfm_commit'):
        if not b[key].equals(s[key]):
            raise ValueError(f'Cannot pair tracker results with different {key}')
    if b[['seed', 'wbfm_commit']].isna().any().any():
        raise ValueError('Missing tracking seed or wbfm revision')
    return pd.DataFrame(dict(dataset=b.dataset, barlow_tracklets_percent=b.paper_percent,
                             superglue_percent=s.paper_percent, gt_matching=b.gt_matching,
                             scored_points=b.full_points_kept.fillna(b.total).astype(int),
                             seed=b.seed, wbfm_commit=b.wbfm_commit, barlow_dirty=b.wbfm_dirty,
                             superglue_dirty=s.wbfm_dirty))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', required=True, help=f"record labels, or 'all' ({' '.join(ALL)})")
    ap.add_argument('--barlow', action='store_true', help='use Barlow tracklets and their separate output root')
    ap.add_argument('--out_root', help=f'required for SuperGlue tracking, default {BARLOW_ROOT} for --barlow')
    ap.add_argument('--summary', action='store_true', help='print latest scores as CSV, requiring all requested labels')
    ap.add_argument('--superglue_root', help='with --barlow --summary, pair each row with this SuperGlue rerun')
    ap.add_argument('--create_only', action='store_true', help='make the project, run no tracker step')
    ap.add_argument('--score_only', action='store_true')
    ap.add_argument('--list', action='store_true', help='print what each label would do and exit')
    ap.add_argument('--rerun', action='store_true', help='also labels already recorded (scored again)')
    ap.add_argument('--slurm', action='store_true', help='dispatcher mode: one GPU job per label, then wait')
    ap.add_argument('--minutes', type=int, default=1440, help='--slurm: walltime of a tracker job')
    ap.add_argument('--cpus', type=int, default=16, help='--slurm: CPUs of a tracker job')
    a = ap.parse_args()
    tracking = not (a.list or a.summary or a.score_only or a.create_only)
    if tracking and not a.barlow and not a.out_root:
        ap.error("SuperGlue tracking requires --out_root for a fresh rerun")
    a.out_root = os.path.abspath(a.out_root or (BARLOW_ROOT if a.barlow else OUT_ROOT))
    root = os.path.realpath(a.out_root) + os.sep
    if (tracking or a.barlow) and root.startswith(os.path.realpath(OUT_ROOT) + os.sep):
        ap.error("refusing to track in the historical SuperGlue baseline")
    if root.startswith(os.path.realpath(SUPERGLUE_ROOT if a.barlow else BARLOW_ROOT) + os.sep):
        ap.error("refusing to mix methods in the same output root")
    labels = ALL if a.dataset == ['all'] else list(dict.fromkeys(a.dataset))  # a label twice would race itself
    unknown = [l for l in labels if l not in ALL]
    if unknown:
        ap.error(f"unknown labels {unknown}; known: {ALL}")
    if sum([a.slurm, a.create_only, a.score_only, a.summary, a.list]) > 1:
        ap.error("choose just one of --slurm, --create_only, --score_only, --summary, --list")
    if a.superglue_root and not (a.barlow and a.summary):
        ap.error("--superglue_root requires --barlow --summary")
    if a.summary:
        table = (paired_summary(labels, a.out_root, a.superglue_root) if a.superglue_root
                 else summary(labels, a.out_root, a.barlow))
        table.to_csv(sys.stdout, index=False)
        return
    results = results_path(a.out_root, a.barlow)
    if a.slurm:
        sys.exit(1 if dispatch(labels, a) else 0)
    errors = {}
    done = {} if a.create_only else recorded(results, labels, errors)
    if a.list:
        for label in labels:
            what, _ = status(label, a.out_root, done, a.barlow, a.rerun, errors.get(label))
            print(f"{tag_for(label, a.barlow)}: {what}", flush=True)
        return
    failed = []
    for label in labels:
        if label in errors:
            print(f"{label}: BLOCKED: {errors[label]}", flush=True)
            failed.append(label)
            continue
        if not a.rerun and tag_for(label, a.barlow) in done:
            print(f"{label}: recorded, skipping (--rerun to score again)", flush=True)
            continue
        if live_job(label, a.out_root):
            print(f"{label}: tracker job {live_job(label, a.out_root)} still queued or running, skipping", flush=True)
            continue
        try:
            run_label(label, a.out_root, create_only=a.create_only, score_only=a.score_only, barlow=a.barlow)
        except Exception as e:  # the other labels still run; nonzero exit at the end
            failed.append(label)
            print(f"{label}: FAILED: {e!r}", flush=True)
    if failed:
        print(f"failed labels: {failed}", flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
