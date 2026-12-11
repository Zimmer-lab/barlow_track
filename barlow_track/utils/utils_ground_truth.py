import argparse
import contextlib
import json
import logging
import os
import re
from typing import Union
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.neuron_matching.utils_candidate_matches import rename_columns_using_matching
import yaml


def pad_with_nan_rows(df: pd.DataFrame, target_length: int) -> pd.DataFrame:
    """
    Pads the given DataFrame with NaN rows until it reaches the specified target length.
    
    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame to pad.
    target_length : int
        The desired number of rows.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with NaN rows appended if it was shorter than target_length.
    """
    if len(df) < target_length:
        missing_rows = target_length - len(df)
        new_index = range(int(df.index.max()) + 1, int(df.index.max()) + 1 + missing_rows)
        nan_rows = pd.DataFrame(np.nan, index=new_index, columns=df.columns)
        return pd.concat([df, nan_rows])
    return df


def align_gt_pred_time_index(df_gt: pd.DataFrame, df_pred: pd.DataFrame):
    """Restrict GT and predictions to their shared time index.

    Quick eval runs (e.g. ``--max_frames N``) only embed/predict the first N
    frames, while GT spans the whole video. Padding predictions with NaN for
    all unevaluated frames would count every later GT detection as a miss,
    scaling reported accuracy by ~(N / total_frames). Intersecting on the
    time index ensures only actually-evaluated frames contribute.

    Returns (df_gt_sub, df_pred_sub) with identical, sorted, shared indices.
    """
    common = df_gt.index.intersection(df_pred.index)
    if len(common) == 0:
        # Disjoint time ranges: keep inputs unchanged (old behavior) rather
        # than producing empty frames that crash downstream matching.
        return df_gt, df_pred
    try:
        common = common.sort_values()
    except TypeError:
        pass
    return df_gt.loc[common], df_pred.loc[common]


def calculate_accuracy(df_gt: pd.DataFrame, df_pred: pd.DataFrame) -> dict:
    """
    Calculate overall, per-neuron, and per-timepoint accuracy,
    along with normalized misses and mismatches.

    Parameters
    ----------
    df_gt : pd.DataFrame
        Ground truth DataFrame (rows: timepoints, columns: neurons).
    df_pred : pd.DataFrame
        Prediction DataFrame (same shape and labeling as df_gt).

    Returns
    -------
    dict
        Dictionary with overall accuracy, and normalized error metrics.
    """
    # Align predicted DataFrame to all ground truth columns and index
    df_pred = df_pred.reindex(index=df_gt.index, columns=df_gt.columns)

    # Validity checks
    gt_valid = ~df_gt.isna()
    pred_nan = df_pred.isna()
    pred_valid = ~pred_nan
    correct = df_gt == df_pred
    gt_valid_and_correct = (gt_valid & correct)

    # Error types
    misses = gt_valid & pred_nan
    mismatches = gt_valid & pred_valid & (~correct)

    # Totals
    total_misses = misses.sum().sum()
    total_mismatches = mismatches.sum().sum()
    total_gt_detections = gt_valid.sum().sum()

    accuracy = 1 - (total_misses + total_mismatches) / total_gt_detections

    # Per-neuron (column-wise)
    gt_valid_per_neuron = gt_valid.sum(axis=0)
    correct_per_neuron = gt_valid_and_correct.sum(axis=0)
    accuracy_per_neuron = correct_per_neuron / gt_valid_per_neuron

    misses_per_neuron_norm = misses.sum(axis=0) / gt_valid_per_neuron
    mismatches_per_neuron_norm = mismatches.sum(axis=0) / gt_valid_per_neuron

    # Per-timepoint (row-wise)
    gt_valid_per_time = gt_valid.sum(axis=1)
    correct_per_time = gt_valid_and_correct.sum(axis=1)
    accuracy_per_timepoint = correct_per_time / gt_valid_per_time

    misses_per_timepoint_norm = misses.sum(axis=1) / gt_valid_per_time
    mismatches_per_timepoint_norm = mismatches.sum(axis=1) / gt_valid_per_time

    return {
        "total_misses": int(total_misses),
        "total_mismatches": int(total_mismatches),
        "total_ground_truth": int(total_gt_detections),
        "accuracy": accuracy,

        "accuracy_per_neuron": accuracy_per_neuron,
        "accuracy_per_timepoint": accuracy_per_timepoint,

        "misses_per_neuron_norm": misses_per_neuron_norm,
        "misses_per_timepoint_norm": misses_per_timepoint_norm,
        "mismatches_per_neuron_norm": mismatches_per_neuron_norm,
        "mismatches_per_timepoint_norm": mismatches_per_timepoint_norm,

        "misses_df": misses,
        "mismatches_df": mismatches,
        "gt_valid": gt_valid,
        "gt_valid_and_correct": gt_valid_and_correct
    }


def process_trial(trial: int, df_gt: pd.DataFrame, res_file: Union[str, pd.DataFrame], column_name='raw_segmentation_id') -> dict:
    """
    Process a single trial: load results, match columns, pad rows, and compute accuracy.

    Parameters
    ----------
    trial : int
        The trial number being processed.
    df_gt : pd.DataFrame
        Ground truth DataFrame.
    res_file : str
        Path to the trial's result configuration file.

    Returns
    -------
    dict
        Dictionary containing trial number and accuracy stats.
    """
    try:
        if isinstance(res_file, str):
            # Load result data
            project_data_res = ProjectData.load_final_project_data(res_file, verbose=0)
            df_res = project_data_res.final_tracks
        elif isinstance(res_file, pd.DataFrame):
            df_res = res_file
        else:
            raise TypeError(res_file)
        if df_res is None:
            print(f"{trial}: No final tracks found in {res_file}")
            return {"trial": trial, "error": "No final tracks found"}

        # Match lengths on the shared time index (a short prediction must
        # not be scored against unevaluated GT frames)
        df_gt, df_res = align_gt_pred_time_index(df_gt, df_res)
        max_len = max(len(df_res), len(df_gt))
        df_res = pad_with_nan_rows(df_res, max_len)
        df_gt_padded = pad_with_nan_rows(df_gt, max_len)

        # Match columns using neuron matching
        df_res_renamed, _, _, _ = rename_columns_using_matching(
            df_gt_padded, df_res, column=column_name, try_to_fix_inf=True
        )
        # Reduce both DataFrames to raw_segmentation_id level
        df_res_renamed = df_res_renamed.xs(column_name, axis=1, level=1)
        df_gt_padded = df_gt_padded.xs(column_name, axis=1, level=1)

        # Calculate accuracy
        stats = calculate_accuracy(df_gt_padded, df_res_renamed)
        stats["trial"] = trial
        return stats

    except KeyError as e:
        print(f"Trial {trial}: ERROR during processing -> {e}")
        return {"trial": trial, "error": str(e)}


def discover_trials(trial_parent_dir):
    """
    Discovers trial numbers from folders named 'trial_<number>' in the given directory.
    """
    trials = []
    for entry in os.listdir(trial_parent_dir):
        entry_path = os.path.join(trial_parent_dir, entry)
        if os.path.isdir(entry_path) and "trial_" in entry:
            match = re.search(r"trial_(\d+)", entry)
            if match:
                trials.append(int(match.group(1)))
    return sorted(trials)


def record_tag(trial_parent_dir, trial_num, dataset_label):
    """Tag identifying one (trial, dataset) result cell.

    Shared by the writers and the readers of a results jsonl, because they must
    agree exactly: workers append to one shared file and readers deduplicate by
    tag (latest wins), so a drifting tag silently turns a finished evaluation
    into a duplicate re-run. Two writers exist:
      * multiproject_scripts/run_trials_on_all_ground_truth.py (the cross-dataset
        benchmark), and
      * the in-sweep objective in scripts/optimize_hyperparameters.py, whose
        records are meant to be recognized (and skipped) by that benchmark.
    """
    parent = os.path.basename(os.path.normpath(str(trial_parent_dir)))
    return f"{parent}_trial{trial_num}_{dataset_label}"


# Record fields that change the number a cell reports. A tag names (round, trial,
# dataset) only, so two records under one tag can be different measurements: the
# in-sweep objective (source project, project GT) and the benchmark (NWB GT), a
# --max_frames smoke run and the full run, or two descriptor stages. Readers that
# decide "already done" or "latest wins" compare these as well as the tag.
RECORD_SETTINGS = ('source', 'gt', 'descriptor_stage', 'cluster', 'num_seeds', 'seed',
                   'center_per_volume', 'l2_per_volume', 'nwb_objects', 'max_frames',
                   'svd', 'gt_matching', 'nwb_gt_mapping', 'labelprop', 'gt_sha')
# What records written before a setting existed were measured with
_LEGACY_SETTINGS = dict(svd='scaled', gt_matching='nandist', labelprop='legacy')


def _setting_value(rec, key):
    """A record's (or a request's) value for one RECORD_SETTINGS key, normalized.

    Records written before a field existed get the value the code then implied:
    max_frames None (full video), nwb_objects 'gt' on the NWB source, nwb_gt_mapping
    'centroid' with nwb_objects 'all', and _LEGACY_SETTINGS.
    """
    if key == 'nwb_objects' and rec.get('nwb_objects') is None:
        return 'gt' if rec.get('source') == 'nwb' else None
    if key == 'nwb_gt_mapping' and rec.get('nwb_gt_mapping') is None:
        return 'centroid' if _setting_value(rec, 'nwb_objects') == 'all' else None
    v = rec.get(key, _LEGACY_SETTINGS.get(key))
    if key == 'gt' and isinstance(v, str):
        v = os.path.normpath(v)
        if os.path.basename(v) == 'project_config.yaml':
            v = os.path.dirname(v)
    if isinstance(v, bool):
        return bool(v)
    return v


def record_settings(rec):
    """Hashable tuple of a record's RECORD_SETTINGS values (see _setting_value)."""
    return tuple(_setting_value(rec, k) for k in RECORD_SETTINGS)


def settings_match(rec, settings):
    """True when rec agrees with every key given in settings (a dict of RECORD_SETTINGS).

    Records from before gt was recorded match any gt: their source still separates
    the in-sweep project-GT cells from the benchmark's NWB cells. gt_sha constrains only
    when the request gives one (datasets whose GT is regenerated in place, see
    gt_fingerprint); then a record without it, or with another, is a different GT.
    """
    return all(_setting_value(rec, k) == _setting_value(settings, k) for k in settings
               if not (k == 'gt' and rec.get('gt') is None)
               and not (k == 'gt_sha' and settings.get('gt_sha') is None))


def gt_fingerprint(gt_project):
    """sha1 of the GT track table a project-source evaluation scores against (its final_3d_tracks_df).

    Content-based (values, index and columns), so rewriting the same table does not change it. Recorded
    as gt_sha: a GT regenerated under the same path and label (Leifer at 0.25 um, 2026-12-11) then never
    counts old records as done. None when the project has no such table.
    """
    import hashlib
    import yaml
    root = os.path.dirname(gt_project) if str(gt_project).endswith('.yaml') else str(gt_project)
    cfg = os.path.join(root, '3-tracking', 'tracking_config.yaml')
    if not os.path.isfile(cfg):
        return None
    with open(cfg) as f:
        rel = (yaml.safe_load(f) or {}).get('final_3d_tracks_df')
    if not rel or not os.path.isfile(os.path.join(root, rel)):
        return None
    df = pd.read_hdf(os.path.join(root, rel))
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(df.to_numpy(dtype=float)).tobytes())
    h.update(repr(list(df.index)).encode())
    h.update(repr(list(df.columns)).encode())
    return h.hexdigest()


def _iter_records(results_jsonl):
    if not os.path.isfile(results_jsonl):
        return
    with open(results_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def match_columns_to_gt(df_gt, df_pred, column, gt_matching='nandist'):
    """Rename df_pred's columns to the GT neurons they track, as rename_columns_using_matching does.

    gt_matching 'nandist' (default, every recorded score): wbfm's cost, which also counts a
    prediction where the GT is NaN as a disagreement. 'gt_valid': maximize agreement on the
    frames where the GT is valid, the frames calculate_accuracy scores, so a track that
    follows its neuron through frames the GT dropped is not pushed to another column.
    Returns the renamed df_pred.
    """
    if gt_matching == 'nandist':
        return rename_columns_using_matching(df_gt, df_pred, column=column, try_to_fix_inf=True)[0]
    if gt_matching != 'gt_valid':
        raise ValueError(f"Unknown gt_matching '{gt_matching}'; use 'nandist' or 'gt_valid'")
    from scipy.optimize import linear_sum_assignment
    from wbfm.utils.general.high_performance_pandas import get_names_from_df
    names_gt, names_pr = get_names_from_df(df_gt), get_names_from_df(df_pred)
    gt = np.column_stack([df_gt[(n, column)].to_numpy(dtype=float) for n in names_gt])
    pr = np.column_stack([df_pred[(n, column)].to_numpy(dtype=float) for n in names_pr])
    # agree[i, j]: frames where prediction i carries GT neuron j's (valid) id; NaN never equals
    agree = np.zeros((len(names_pr), len(names_gt)))
    for t in range(gt.shape[0]):
        agree += pr[t][:, None] == gt[t][None, :]
    rows, cols = linear_sum_assignment(-agree)
    name_mapping = {n: 'unmatched_neuron' for n in names_pr}
    for i, j in zip(rows, cols):
        name_mapping[names_pr[i]] = names_gt[j]
    out = df_pred.rename(columns=name_mapping, inplace=False)
    if len(names_pr) > len(names_gt):
        out = out.drop(columns='unmatched_neuron')
    return out


def read_results_by_tag(results_jsonl, settings=None):
    """tag -> latest record, from a shared results jsonl ({} if there is none).

    The single reader for the files whose tags record_tag defines; both writers
    (see record_tag) resume from it, so they cannot disagree on which cells are
    done. Latest wins: a rerun overwrites a tag rather than accumulating
    duplicates. With settings (a dict of RECORD_SETTINGS keys), only records
    measured that way count, so a cell scored differently is not "done". Junk
    lines (a kill mid-write) are skipped instead of failing the whole resume --
    the safe direction, since a dropped cell is re-run, never misread.
    """
    latest = {}
    for rec in _iter_records(results_jsonl):
        tag = rec.get('tag')
        if tag is not None and (settings is None or settings_match(rec, settings)):
            latest[tag] = rec
    return latest


@contextlib.contextmanager
def locked_results(results_jsonl):
    """Exclusive lock on a results jsonl (a sidecar .lock file) for append or rewrite.

    In-sweep jobs append while a benchmark may rewrite the file to deduplicate it;
    without the lock a line appended between the rewrite's read and write is lost.
    """
    import fcntl
    os.makedirs(os.path.dirname(os.path.abspath(results_jsonl)), exist_ok=True)
    with open(f"{results_jsonl}.lock", 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def append_record(results_jsonl, rec):
    with locked_results(results_jsonl):
        with open(results_jsonl, 'a') as f:
            f.write(json.dumps(rec) + '\n')


def deduplicate_results(results_jsonl):
    """Collapse to the latest record per (tag, settings), in place; returns (before, after).

    Tagless lines are malformed and kept untouched. Records of one tag measured
    differently (record_settings) are different cells and are all kept.
    """
    with locked_results(results_jsonl):
        records = list(_iter_records(results_jsonl))
        latest, untagged = {}, []
        for rec in records:
            if rec.get('tag') is None:
                untagged.append(rec)
            else:
                latest[(rec['tag'], record_settings(rec))] = rec
        merged = list(latest.values()) + untagged
        if len(merged) != len(records):
            tmp = f"{results_jsonl}.tmp"
            with open(tmp, 'w') as f:
                for rec in merged:
                    f.write(json.dumps(rec) + '\n')
            os.replace(tmp, results_jsonl)
    return len(records), len(merged)


def extract_val_from_json(trial_path, key='val_loss'):
    stats_path = os.path.join(trial_path, "log", "stats.json")
    if not os.path.isfile(stats_path):
        print(f"No stats.json found at {stats_path}")
        return None

    try:
        with open(stats_path, "r") as f:
            stats = json.load(f)
        # Scan from the end: the requested key may live in the final entry
        # only (e.g. test_loss), not in stats[-2].
        for s in reversed(stats):
            if key in s and s[key] is not None:
                return s[key]
        print(f"{stats_path} too short or missing {key}")
        return None
    except Exception as e:
        print(f"Error reading {stats_path}: {e}")
        return None
    

def check_training_finished(trial_path, expected_num_epochs):
    stats_path = os.path.join(trial_path, "log", "stats.json")
    if not os.path.isfile(stats_path):
        print(f"No stats.json found at {stats_path}")
        return None

    try:
        with open(stats_path, "r") as f:
            stats = json.load(f)
        if "epoch" in stats[-1]:
            if int(stats[-1]["epoch"]) != int(expected_num_epochs):
                print(f"{stats_path} shows that training didn't finish (epochs reached: {stats[-1]['epoch']}; expected: {expected_num_epochs})")
                return False
            else:
                return True
        else:
            print(f"{stats_path} missing 'epoch' field")
            return False
    except Exception as e:
        print(f"Error reading {stats_path}: {e}; assuming training did not finish")
        return False


def build_accuracy_dict(gt_path, project_dir, trial_dir=None, check_if_training_finished=True, verbose=0):
    """
    Build a dictionary of accuracy metrics for all trials in the result directory.
    Assumes that each trial in the trial_dir is based on the same ground truth data.
    Further assumes that each project in the project_dir is named after its trial.
    """

    # Load GT once
    project_data_gt = ProjectData.load_final_project_data(gt_path, allow_hybrid_loading=True, verbose=verbose)
    df_gt, finished_neurons = project_data_gt.get_final_tracks_only_finished_neurons()
    if df_gt is None or df_gt.empty:
        logging.warning("No finished neurons found in ground truth data, assuming all neurons are ground truth.")
        df_gt = project_data_gt.final_tracks
    if df_gt is None:
        raise ValueError("No tracks found in the ground truth")

    result_dict = {
        "trial": [],
        "projector_final": [],
        "embedding_dim": [],
        "target_sz_z": [],
        "target_sz_xy": [],
        "p_RandomAffine_flip": [],
        "p_RandomAffine_base": [],
        "p_RandomAffine_both": [],
        "p_RandomAffine": [],
        "p_RandomElasticDeformation": [],
        "p_RandomBlur_base": [],
        "p_RandomNoise": [],
        "val_loss": [],
        "lr": [],
        "lambd_obj": [],
        "accuracy": [],
        "train_fraction": []
    }
    detailed_result_dict = {
        "per_neuron_accuracy": [],
        "per_timepoint_accuracy": [],
        "misses_per_neuron_norm": [],
        "misses_per_timepoint_norm": [],
        "mismatches_per_neuron_norm": [],
        "mismatches_per_timepoint_norm": [],
    }
    if trial_dir is not None:
        trials = discover_trials(trial_dir)
    else:
        trials = discover_trials(project_dir)
    # print(f"Found {len(trials)} trials")

    # Map trials to folder names within project_dir
    all_project_dirs = [d for d in os.listdir(project_dir) if os.path.isdir(os.path.join(project_dir, d))]
    if verbose >= 1:
        print(f"Found {len(all_project_dirs)} projects in {project_dir}")
    trial_to_project_map = {int(d.split("_")[-1]): d for d in all_project_dirs if "trial_" in d}

    for trial_num in tqdm(trials, leave=False):
        trial_name = f"trial_{trial_num}"
        trial_name_config = f"trial_{trial_num}"
        if trial_dir is not None:
            trial_path = os.path.join(trial_dir, trial_name_config)
            network_config_path = os.path.join(trial_path, "train_config.yaml")
        else:
            network_config_path = ""
        project_path = trial_to_project_map.get(trial_num, None)
        if project_path is None:
            print(f"{trial_name}: No matching project directory found in {project_dir} for trial {trial_num}; probably the traces have not yet been analyzed")
            continue
        project_path = os.path.join(project_dir, project_path, "project_config.yaml")

        # Build one complete per-trial record, then append exactly once per
        # key. Partial appends on exception paths used to create ragged,
        # misaligned columns (e.g. accuracy without trial).
        rec = {k: None for k in result_dict}
        det = {k: None for k in detailed_result_dict}
        rec["trial"] = trial_num

        try:
            with open(network_config_path, "r") as f:
                config = yaml.safe_load(f)

            if check_if_training_finished and not check_training_finished(trial_path, int(config['epochs']) - 1):
                print(f"{trial_name}: training was not finished; skipping")
                continue

            for k in result_dict.keys():
                if k in ["trial", "accuracy", "val_loss"]:
                    continue
                rec[k] = config.get(k)

            rec["val_loss"] = extract_val_from_json(trial_path)

        except FileNotFoundError:
            print(f"{trial_name}: train_config.yaml not found.")

        # The project may still exist even if the network can't be found
        try:
            if os.path.isfile(project_path):
                # print("Processing trials")
                stats = process_trial(trial_num, df_gt, project_path)
                # print(stats)
                rec["accuracy"] = stats.get("accuracy")

                det["per_neuron_accuracy"] = stats.get("accuracy_per_neuron")
                det["per_timepoint_accuracy"] = stats.get("accuracy_per_timepoint")
                det["misses_per_neuron_norm"] = stats.get("misses_per_neuron_norm")
                det["misses_per_timepoint_norm"] = stats.get("misses_per_timepoint_norm")
                det["mismatches_per_neuron_norm"] = stats.get("mismatches_per_neuron_norm")
                det["mismatches_per_timepoint_norm"] = stats.get("mismatches_per_timepoint_norm")
            else:
                print(f"{trial_name}: project_config.yaml not found.")

        except ValueError as e:
            print(f"{trial_name}: ERROR -> {e}")

        for k in result_dict:
            result_dict[k].append(rec[k])
        for k in detailed_result_dict:
            detailed_result_dict[k].append(det[k])

    return result_dict, detailed_result_dict


def main():
    parser = argparse.ArgumentParser(description="Evaluate tracking accuracy across multiple trials.")
    parser.add_argument("--ground_truth_path", required=True, help="Path to the ground truth NWB file")
    parser.add_argument("--res_path", required=True, help="Path to the directory containing trial runs")
    parser.add_argument("--trial_dir_prefix", default="", help="Optional prefix for trial directories (e.g. 2025_07_01)")
    parser.add_argument("--trials", required=True, help="Either a list of trial numbers [1,2,3] or a single integer for range 0..N-1")

    args = parser.parse_args()

    # Parse trials
    if args.trials.startswith("["):
        trials = eval(args.trials)
    else:
        trials = list(range(int(args.trials)))

    print(f"Loading ground truth from {args.ground_truth_path} ...")
    project_data_gt = ProjectData.load_final_project_data(args.ground_truth_path)
    df_gt = project_data_gt.final_tracks

    results = []
    for trial in trials:
        trial_dir = f"{args.trial_dir_prefix}trial_{trial}" if args.trial_dir_prefix else f"trial_{trial}"
        res_file = os.path.join(args.res_path, trial_dir, "project_config.yaml")

        if not os.path.exists(res_file):
            print(f"Trial {trial}: Skipping, result file not found at {res_file}")
            continue

        print(f"\nProcessing trial {trial} ...")
        stats = process_trial(trial, df_gt, res_file)
        results.append(stats)
        if "error" not in stats:
            print(f"Trial {trial}: {stats}")

    # Optionally print summary
    print("\nSummary:")
    for res in results:
        if "error" in res:
            print(f"Trial {res['trial']}: ERROR -> {res['error']}")
        else:
            print(f"Trial {res['trial']}: Accuracy {res['accuracy']:.4f} (Misses: {res['total_misses']}, Mismatches: {res['total_mismatches']})")


if __name__ == "__main__":
    main()
