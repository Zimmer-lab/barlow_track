"""Evaluate trained barlow trial(s) on all hardcoded ground truth datasets.

Lightweight alternative to the full snakemake analysis pipeline: for each
(trial, dataset) it runs barlow_track/scripts/eval_accuracy.py --mode trained,
which embeds all frames with the checkpoint's own heads, tracks with label
propagation, and appends an accuracy record (tagged per trial) to a JSONL file.

Run on a GPU node (embedding is ~10-50x faster than CPU):
    python run_trials_on_all_ground_truth.py --trial_parent_dir <dir> --trials 0 1 --device cuda

All trials in the folder with a model file on all datasets:
    python run_trials_on_all_ground_truth.py --trial_parent_dir <dir> --all --device cuda

Top-K sweep winners on all datasets (default set):
    python run_trials_on_all_ground_truth.py --trial_parent_dir <sweep_dir> --top_k 3 --device cuda

Same, but one Slurm job per evaluation (keeps the local-GPU flags for --debug preview):
    python run_trials_on_all_ground_truth.py --trial_parent_dir <sweep_dir> --top_k 3 --device cuda --slurm

Smoke test first (50 frames per dataset):
    python run_trials_on_all_ground_truth.py --trial_parent_dir <dir> --trials 0 1 --device cuda --max_frames 50

Split across nodes by passing a subset of datasets, e.g. --labs zimmer_1128 zimmer_1123 zimmer_1210
"""

import argparse
import functools
import json
import os
import re
import subprocess
import sys

# Tag scheme shared with the in-sweep objective (scripts/optimize_hyperparameters.py):
# both write into one results jsonl that both deduplicate by tag, so the two must
# agree exactly or a finished cell gets evaluated twice.
from barlow_track.utils.utils_ground_truth import deduplicate_results, read_results_by_tag, record_tag, settings_match

EVAL_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "eval_accuracy.py")

_PAPER_DATA = "/lisc/data/scratch/neurobiology/zimmer/fieseler/wbfm_projects/manually_annotated/paper_data"
_PAPER_OTHER = "/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_paper"
_LEIFER_SD = ("/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/wbfm_tracker_baseline/"
              "leifer_resegment/Leifer_NeRVE_Worm1_reexport_A2_stardist")

# Hardcoded ground truth datasets. zimmer_* use project-frame crops from the GT
# project itself; the rest crop around GT xyz straight from the GT NWB.
DATASETS = {
    "zimmer_1128": dict(source="project",
                        project=os.path.join(_PAPER_DATA, "ZIM2165_Gcamp7b_worm1-2022_11_28_updated_format"),
                        gt=os.path.join(_PAPER_DATA, "ZIM2165_Gcamp7b_worm1-2022_11_28_updated_format")),
    "zimmer_1123": dict(source="project",
                        project=os.path.join(_PAPER_DATA, "2022-11-23_worm11_updated_format"),
                        gt=os.path.join(_PAPER_DATA, "2022-11-23_worm11_updated_format")),
    "zimmer_1210": dict(source="project",
                        project=os.path.join(_PAPER_DATA, "ZIM2165_Gcamp7b_worm1-2022-12-10_updated_format"),
                        gt=os.path.join(_PAPER_DATA, "ZIM2165_Gcamp7b_worm1-2022-12-10_updated_format")),
    "flavell": dict(source="nwb",
                    nwb=os.path.join(_PAPER_OTHER, "flavell_data/images_for_charlie/flavell_data.nwb")),
    "leifer": dict(source="nwb",
                   nwb=os.path.join(_PAPER_OTHER, "leifer_data/Leifer_NeRVE_Worm1.nwb")),
    "samuel": dict(source="nwb",
                   nwb=os.path.join(_PAPER_OTHER, "samuel_data/153.nwb")),
    # Further GT recordings (not in DEFAULT_LABS). Flavell: the four forCharlie_2 NWBs
    # (1600 frames each, GT from the Flavell lab's own tracker like flavell_data.nwb);
    # Samuel: 137, and 184-004 from thresholded_segmentation (the top-level 184-004.nwb
    # holds only 10 image frames). thresholded_segmentation/185-005.nwb does not open (bad object header).
    **{f"flavell_{d.replace('-', '')}": dict(
        source="nwb", nwb=os.path.join(_PAPER_OTHER, f"flavell_data/forCharlie_2/{d}/flavell_data.nwb"))
       for d in ("2022-03-16-03", "2022-03-24-02", "2022-03-30-01", "2022-03-30-02")},
    "samuel_137": dict(source="nwb", nwb=os.path.join(_PAPER_OTHER, "samuel_data/137.nwb")),
    # samuel_184 stays on the Aug 2025 thresholded_segmentation export its results were scored on (grid_spacing
    # 0.3 um, corrected in make_per_recording_rounds; no masks for GT neurons whose click voxel is <= 3). The shared
    # final export is samuel_data/184-004.nwb (wbfm PR #1162 converter, 2026-12-02); not used for any result.
    "samuel_184": dict(source="nwb",
                       nwb=os.path.join(_PAPER_OTHER, "samuel_data/thresholded_segmentation/184-004.nwb")),
    # Held-out Samuel recording (TEST_PLAN T4; never used in any search): 185-005.h5 converted
    # 2026-12-02 with wbfm convert_harvard_data.py at ab5547ca plus the frame-copy fix of wbfm PR #1162
    # (GT-seeded watershed masks, grid_spacing 0.45/0.45/1.75 um; image data equal to the raw .h5). The
    # 2026-11-30 export wrote raised voxels at dim GT centroids into the image (superseded_2026-12-02/).
    "samuel_185": dict(source="nwb", nwb=os.path.join(_PAPER_OTHER, "samuel_data/185-005.nwb")),
    # The same Leifer recording re-exported from raw (scratch/leifer_export, A2): red and
    # green, NeRVE's masks of every detection plus capped watershed masks for GT clicks NeRVE
    # missed, the full manual GT as clicks. Score it with --nwb_objects all
    # --nwb_gt_mapping segmentation_id; GT-only scores of the old file stay on "leifer".
    "leifer_reexport": dict(source="nwb", nwb=(
        "/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/leifer_reexport/"
        "Leifer_NeRVE_Worm1_reexport_A2.nwb")),
    # The same recording segmented with StarDist (wbfm project, every detection tracked),
    # GT from the manual clicks by gt_tracks_from_clicks.py: leifer_stardist with the
    # centroid rule (click within 1.5 um of a centroid, 87% of clicks), leifer_stardist_maskgt
    # with the mask rule (click inside a mask or within 1 um of one, 95%; a _maskgt copy of the
    # project made with make_project_like, same segmentation). Both crop from the StarDist
    # project, so they share one embedding (emb_from) and differ only in the GT.
    "leifer_stardist": dict(source="project", project=_LEIFER_SD, gt=_LEIFER_SD),
    "leifer_stardist_maskgt": dict(source="project", project=_LEIFER_SD, gt=_LEIFER_SD + "_maskgt",
                                   emb_from="leifer_stardist"),
    # The strict click GT (the headline Leifer GT from 2026-11-05; gt_sd_strict.h5), same embedding
    "leifer_stardist_strict": dict(source="project", project=_LEIFER_SD, gt=_LEIFER_SD + "_strictgt",
                                   emb_from="leifer_stardist", fingerprint_gt=True),
    # The paper's Leifer GT (2026-11-30; gt_sd_paper.h5 from project_reanalysis/leifer_click_assignment/
    # leifer_click_rules.py): strict GT minus corrupted volumes 78/405/945/1516 and clicks at or beyond 30%
    # of the way to the nearest StarDist neighbour. Screened clicks are NaN in this GT, so it must be matched
    # with gt_valid (nandist counts tracking them as disagreements, ~2 pt low). Scores are accuracy over
    # assigned clicks and run ~0.4 pt above the supplement's convention (identities matched on the full
    # strict GT); paper numbers come from score_saved_tracks.py on saved tracks, all-kept = this x
    # all_kept_factor (0.961648, sd_paper_provenance.json). Fine for ranking trials on one denominator.
    "leifer_stardist_paper": dict(source="project", project=_LEIFER_SD, gt=_LEIFER_SD + "_papergt",
                                  emb_from="leifer_stardist", gt_matching="gt_valid", fingerprint_gt=True),
    # fingerprint_gt: both Leifer GTs were regenerated in place at 0.25 um (2026-12-11, same paths and labels).
    # A cell counts as done only if its record's gt_sha matches the GT on disk, so old-GT records are rerun.
}


def dataset_gt_matching(lab, args):
    """GT matching of a dataset's cells: the dataset's own setting (a filtered GT needs gt_valid), else --gt_matching."""
    requested = getattr(args, "gt_matching", "nandist")
    fixed = DATASETS[lab].get("gt_matching")
    if fixed is not None and requested not in ("nandist", fixed):
        raise ValueError(f"{lab} is scored with gt_matching={fixed}; --gt_matching {requested} conflicts")
    return fixed or requested

# eval_accuracy.py addresses projects by lab; nwb-source datasets reuse the
# matching lab entry and override the NWB path.
LAB_FOR_DATASET = {name: name.split("_")[0] for name in DATASETS}

# Default evaluation set: one zimmer dataset plus the three external labs.
# The other zimmer datasets remain available via --labs.
DEFAULT_LABS = ["zimmer_1128", "flavell", "leifer", "samuel"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained trials on all ground truth datasets.")
    parser.add_argument("--trial_parent_dir", required=True,
                        help="Folder with trial_N subfolders (each with resnet50.pth)")
    parser.add_argument("--trials", nargs="+", type=int, default=None,
                        help="Which trials to run, e.g. --trials 0 1 (default: all with a model file)")
    parser.add_argument("--all", dest="run_all", action="store_true",
                        help="Run every trial_N with a model file (same as omitting --trials; "
                             "mutually exclusive with --trials)")
    parser.add_argument("--top_k", type=int, default=None,
                        help="Take the top-K trials by test_loss (fallback: last val_loss) from the "
                             "sweep in --trial_parent_dir instead of --trials (trained mode only)")
    parser.add_argument("--labs", nargs="+", default=None, choices=list(DATASETS),
                        help="Subset of datasets (default: all)")
    parser.add_argument("--model_fname", default="resnet50.pth")
    parser.add_argument("--device", default="cuda", help="torch device for embedding")
    parser.add_argument("--results_jsonl", default=None,
                        help="Where to append results (default: <trial_parent_dir>/exp_results.jsonl)")
    parser.add_argument("--unified_json", default=None,
                        help="Write this run's records as one JSON array here "
                             "(default: <results_jsonl basename>_unified.json alongside it)")
    parser.add_argument("--emb_dir", default=None,
                        help="Embedding cache dir (default: <trial_parent_dir>/emb_cache)")
    parser.add_argument("--max_frames", type=int, default=None, help="Frame cap per dataset (smoke test)")
    parser.add_argument("--cluster", default="labelprop", choices=["labelprop", "global"])
    parser.add_argument("--mode", default="trained",
                        choices=["trained", "image", "position", "posonly", "attention", "both"],
                        help="trained: evaluate trial checkpoints (--trials/--trial_parent_dir); "
                             "otherwise run the reference untrained baselines once per dataset")
    parser.add_argument("--num_seeds", type=int, default=None,
                        help="eval_accuracy --num_seeds (default: 25 with --labelprop legacy, the recipe's own otherwise)")
    parser.add_argument("--labelprop", choices=["legacy", "v2"], default="legacy",
                        help="eval_accuracy --labelprop (default legacy, every recorded score); v2 cells are "
                             "separate records, so a v2 run re-scores every cell")
    parser.add_argument("--descriptor_stage", default="auto",
                        choices=["auto", "backbone", "fused", "contextual", "projected"])
    parser.add_argument("--center_per_volume", action="store_true",
                        help="Subtract the per-frame descriptor mean before tracking "
                             "(re-scores existing checkpoints for mean pollution)")
    parser.add_argument("--l2_per_volume", action="store_true",
                        help="Row-wise L2-normalize descriptors before tracking")
    parser.add_argument("--track_device", choices=["embed_device", "cpu", "cuda"], default=None,
                        help="eval_accuracy --track_device (default: not passed, i.e. the embed device); "
                             "cpu avoids OOM in full-video label propagation on a shared GPU")
    parser.add_argument("--svd", choices=["scaled", "whiten"], default="scaled",
                        help="eval_accuracy --svd (default scaled, every recorded score)")
    parser.add_argument("--gt_matching", choices=["nandist", "gt_valid"], default="nandist",
                        help="eval_accuracy --gt_matching (default nandist, every recorded score); a dataset "
                             "with its own gt_matching (leifer_stardist_paper: gt_valid) always uses that")
    parser.add_argument("--debug", action="store_true",
                        help="Print commands without running them, and verify the torch --device actually loads")
    parser.add_argument("--jobs", type=int, default=None,
                        help="Max concurrent evaluations (default: one per GPU in --gpus)")
    parser.add_argument("--sequential", action="store_true",
                        help="Run evaluations one at a time (equivalent to --jobs 1)")
    parser.add_argument("--slurm", action="store_true",
                        help="Submit one Slurm job per evaluation instead of running locally "
                             "(--jobs/--gpus/--sequential then only affect the debug preview)")
    parser.add_argument("--slurm_time", default="04:00:00",
                        help="Slurm wall time per evaluation job (leifer cells and "
                             "CPU-contended zimmer cells can exceed 1 h; a timeout "
                             "under --fail_fast cancels every sibling job)")
    parser.add_argument("--slurm_cpus", type=int, default=16,
                        help="CPUs per evaluation job (tracking is CPU-bound)")
    parser.add_argument("--slurm_mem", default="32G", help="Memory per evaluation job")
    parser.add_argument("--gpus", default="auto",
                        help="GPUs to round-robin jobs over, e.g. '0,1' (default: all visible via nvidia-smi); "
                             "'none' hides every GPU from the workers (with --device cpu --jobs N)")
    parser.add_argument("--fail_fast", dest="fail_fast", action="store_true",
                        help="stop starting new evaluations after the first failure (default)")
    parser.add_argument("--no_fail_fast", dest="fail_fast", action="store_false",
                        help="keep running remaining evaluations even if one fails")
    parser.set_defaults(fail_fast=True)
    parser.add_argument("--rerun_completed", action="store_true",
                        help="re-run (trial, dataset) tags already present in --results_jsonl "
                             "(default is to skip them, so a killed run resumes; reruns "
                             "overwrite the old records instead of appending duplicates)")
    return parser.parse_args()


def recorded_tags(path, settings=None):
    """Tags already present in a results file (empty if there is none).

    The skip/resume decision for a whole (trial, dataset) cell. Reads through
    the same reader as the sweep's resume, so the two agree on what is done.
    With settings, only records measured that way count (see requested_settings).
    """
    return set(read_results_by_tag(path, settings=settings))


def _num_seeds(args):
    from barlow_track.utils.labelprop_recipes import eval_num_seeds
    return eval_num_seeds(getattr(args, "labelprop", "legacy"), getattr(args, "num_seeds", None))


def requested_settings(lab, args):
    """RECORD_SETTINGS of the cell this run would write for dataset lab.

    A record under the same tag but measured differently (the in-sweep objective's
    project GT, a --max_frames smoke run, another descriptor stage) is not this cell.
    """
    spec = DATASETS[lab]
    nwb = spec["source"] == "nwb"
    return dict(source=spec["source"],
                gt=spec["nwb"] if nwb else os.path.join(spec["gt"], "project_config.yaml"),
                descriptor_stage=args.descriptor_stage if args.mode == "trained" else None,
                cluster=args.cluster, num_seeds=_num_seeds(args), seed=0,
                labelprop=getattr(args, "labelprop", "legacy"),
                center_per_volume=bool(args.center_per_volume), l2_per_volume=bool(args.l2_per_volume),
                nwb_objects="gt" if nwb else None, max_frames=args.max_frames,
                svd=getattr(args, "svd", "scaled"), gt_matching=dataset_gt_matching(lab, args),
                gt_sha=_gt_sha(spec["gt"]) if spec.get("fingerprint_gt") else None)


@functools.lru_cache()
def _gt_sha(gt):
    from barlow_track.utils.utils_ground_truth import gt_fingerprint
    sha = gt_fingerprint(gt)
    if sha is None:
        raise FileNotFoundError(f"{gt}: no final_3d_tracks_df to fingerprint")
    return sha


def check_device(device_str):
    """Smoke-test that torch can actually use the requested device."""
    try:
        import torch
    except ImportError:
        print("WARNING: torch is not importable here; cannot verify --device")
        return False
    try:
        d = torch.device(device_str)
        if d.type == "cuda" and not torch.cuda.is_available():
            print(f"WARNING: device '{device_str}' requested but torch.cuda.is_available() is False")
            return False
        _ = (torch.ones(4, device=d) + 1).sum().item()  # real op on the device
        name = torch.cuda.get_device_name(d) if d.type == "cuda" else "cpu"
        print(f"Device check OK: '{device_str}' ({name})")
        return True
    except Exception as e:
        print(f"Device check FAILED for '{device_str}': {e}")
        return False


def resolve_trials(trial_parent_dir, trials, model_fname):
    if trials is None:
        trials = sorted(int(m.group(1)) for d in os.listdir(trial_parent_dir)
                        if os.path.isdir(os.path.join(trial_parent_dir, d))
                        for m in [re.match(r"trial_(\d+)", d)] if m)
    selected = []
    for trial_num in sorted(trials):
        model_path = os.path.join(trial_parent_dir, f"trial_{trial_num}", model_fname)
        if not os.path.isfile(model_path):
            print(f"trial_{trial_num}: no model file at {model_path}; skipping")
            continue
        selected.append(trial_num)
    return selected


def top_k_trials(trial_parent_dir, k, model_fname):
    """Trial numbers with the lowest test_loss (fallback: last val_loss).

    Only trials with a model file and a usable loss are ranked.
    """
    from barlow_track.utils.utils_ground_truth import discover_trials, extract_val_from_json
    scored = []
    for trial_num in discover_trials(trial_parent_dir):
        trial_dir = os.path.join(trial_parent_dir, f"trial_{trial_num}")
        if not os.path.isfile(os.path.join(trial_dir, model_fname)):
            print(f"trial_{trial_num}: no model file; skipping")
            continue
        val = extract_val_from_json(trial_dir, key="test_loss")
        if val is None:
            val = extract_val_from_json(trial_dir, key="val_loss")
        if val is None or val != val:  # None or NaN
            print(f"trial_{trial_num}: no usable loss; skipping")
            continue
        scored.append((float(val), trial_num))
    scored.sort()
    top = [t for _, t in scored[:k]]
    print(f"Top {k} by loss: {[(t, round(v, 6)) for v, t in scored[:k]]}")
    return top


def resolve_gpus(gpus_arg):
    """Return a list of GPU indices; 'auto' queries nvidia-smi."""
    if gpus_arg == "none":
        return [""]  # CUDA_VISIBLE_DEVICES='' in every worker: CPU only (with --device cpu --jobs N)
    if gpus_arg != "auto":
        return [g.strip() for g in gpus_arg.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        gpus = [line.strip() for line in out.splitlines() if line.strip()]
        if gpus:
            return gpus
    except Exception as e:
        print(f"nvidia-smi query failed ({e}); trying torch")
    try:
        import torch
        n = torch.cuda.device_count()
        if n:
            return [str(i) for i in range(n)]
    except ImportError:
        pass
    print("WARNING: no GPUs detected; falling back to a single worker")
    return ["0"]


def run_one(cmd, gpu, label):
    """Run one evaluation, optionally pinned to a single visible GPU.

    gpu=None leaves GPU selection to the environment (e.g. Slurm-assigned).
    Must stay module-level and picklable for submitit.
    """
    if gpu is None:
        env = dict(os.environ)
        where = "slurm-assigned GPU"
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        where = f"gpu {gpu}"
    rc = 0
    for c in (cmd if isinstance(cmd[0], list) else [cmd]):  # a chain runs in order (shared embedding)
        print(f"\n### {label} [{where}]\n{' '.join(c)}", flush=True)
        rc = max(rc, subprocess.call(c, env=env))
    return rc


def run_slurm(tasks, results_jsonl, args):
    """Submit one Slurm job per evaluation; poll until all finish.

    Returns a list of (trial_num, lab, exit_code) failures.
    """
    import time
    from submitit import AutoExecutor
    folder = os.path.dirname(os.path.abspath(results_jsonl))
    executor = AutoExecutor(folder=folder, cluster="slurm")
    params = dict(slurm_time=args.slurm_time, cpus_per_task=args.slurm_cpus, slurm_mem=args.slurm_mem,
                  slurm_job_name="barlow_benchmark")
    if not str(args.device).startswith("cpu"):
        # --device cpu (with --track_device cpu) runs on CPU-only nodes: ask for no GPU
        params["slurm_gres"] = "gpu:1"
    executor.update_parameters(**params)
    future_to_task = {}
    for lab, trial_num, tag, cmd in tasks:
        fut = executor.submit(run_one, cmd, None, tag)
        future_to_task[fut] = (trial_num, lab, tag)
        print(f"Submitted {tag} (job {fut.job_id})", flush=True)
    failures = []
    pending = dict(future_to_task)
    while pending:
        for fut in list(pending):
            try:
                finished = fut.done()
            except Exception:
                finished = False
            if not finished:
                continue
            trial_num, lab, tag = pending.pop(fut)
            try:
                rc = fut.result()
            except Exception as e:
                print(f"### {tag} raised: {e}", flush=True)
                rc = 1
            print(f"### {tag} finished with exit code {rc}", flush=True)
            if rc != 0:
                failures.append((trial_num, lab, rc))
                if args.fail_fast:
                    print("Fail-fast: cancelling remaining jobs", flush=True)
                    for other in pending:
                        try:
                            other.cancel()
                        except Exception:
                            pass
                    pending.clear()
                    break
        if pending:
            time.sleep(30)
    return failures


def build_eval_cmd(lab, tag, weights, args, results_jsonl, emb_dir):
    """eval_accuracy.py command line for one (dataset, checkpoint) cell."""
    spec = DATASETS[lab]
    cmd = [sys.executable, "-u", EVAL_SCRIPT, "--lab", LAB_FOR_DATASET[lab],
           "--source", spec["source"], "--mode", args.mode,
           "--device", args.device,
           "--cluster", args.cluster, "--num_seeds", str(_num_seeds(args)),
           "--labelprop", getattr(args, "labelprop", "legacy"),
           "--descriptor_stage", args.descriptor_stage,
           "--tag", tag, "--results_jsonl", results_jsonl, "--emb_dir", emb_dir]
    if weights is not None:
        cmd += ["--weights", weights]
    emb_lab = spec.get("emb_from") or (lab if any(d.get("emb_from") == lab for d in DATASETS.values()) else None)
    if emb_lab is not None and tag.endswith(lab):
        # One cache for every dataset that crops the same frames (cache key: checkpoint sha1 + project)
        cmd += ["--skip_embed", "--emb_tag", tag[:len(tag) - len(lab)] + emb_lab]
    if spec["source"] == "nwb":
        # --gt too, so the record names this NWB rather than the lab's default GT (for the
        # default datasets the two are the same file); requested_settings expects it
        cmd += ["--nwb", spec["nwb"], "--gt", spec["nwb"]]
    else:
        cmd += ["--project", os.path.join(spec["project"], "project_config.yaml")]
        # Without --gt, eval_accuracy falls back to its lab-level GT (the 1128
        # project for every zimmer dataset)
        cmd += ["--gt", os.path.join(spec["gt"], "project_config.yaml")]
    if args.max_frames is not None:
        cmd += ["--max_frames", str(args.max_frames)]
    if args.center_per_volume:
        cmd += ["--center_per_volume"]
    if args.l2_per_volume:
        cmd += ["--l2_per_volume"]
    if getattr(args, "track_device", None):
        cmd += ["--track_device", args.track_device]
    if getattr(args, "svd", "scaled") != "scaled":
        cmd += ["--svd", args.svd]
    if dataset_gt_matching(lab, args) != "nandist":
        cmd += ["--gt_matching", dataset_gt_matching(lab, args)]
    return cmd


def chain_shared_embeddings(tasks):
    """Run a cell whose dataset has emb_from right after that dataset's cell of the same
    trial, in the same worker, so it loads the cached embedding instead of embedding again."""
    first = {(lab, trial_num): i for i, (lab, trial_num, _, _) in enumerate(tasks)}
    out, merged = [list(t) for t in tasks], set()
    for i, (lab, trial_num, _, cmd) in enumerate(tasks):
        j = first.get((DATASETS[lab].get("emb_from"), trial_num))
        if j is not None and j not in merged:
            prev = out[j][3]
            out[j][3] = (prev if isinstance(prev[0], list) else [prev]) + [cmd]
            merged.add(i)
    return [tuple(t) for i, t in enumerate(out) if i not in merged]


def main():
    args = parse_args()
    trial_parent_dir = os.path.abspath(args.trial_parent_dir)
    results_jsonl = args.results_jsonl or os.path.join(trial_parent_dir, "exp_results.jsonl")
    emb_dir = args.emb_dir or os.path.join(trial_parent_dir, "emb_cache")
    labs = args.labs or DEFAULT_LABS

    if args.top_k is not None:
        if args.mode != "trained":
            raise SystemExit("--top_k only applies to --mode trained")
        if args.trials is not None or args.run_all:
            print("WARNING: --trials/--all ignored because --top_k was given")
        trials = top_k_trials(trial_parent_dir, args.top_k, args.model_fname)
    else:
        if args.run_all and args.trials is not None:
            raise SystemExit("--all and --trials are mutually exclusive; use one or the other")
        trials = resolve_trials(trial_parent_dir, args.trials, args.model_fname)
    if args.mode == "trained" and not trials:
        raise SystemExit("No runnable trials found.")
    trial_str = trials if args.mode == "trained" else "(untrained baselines; no checkpoints)"
    print(f"Mode: {args.mode}; Trials: {trial_str}\nDatasets: {labs}\nResults: {results_jsonl}\n")

    tasks = []  # (lab, trial_num, tag, cmd)
    if args.mode == "trained":
        trial_jobs = [(lab, trial_num,
                       record_tag(trial_parent_dir, trial_num, lab),
                       os.path.join(trial_parent_dir, f"trial_{trial_num}", args.model_fname))
                      for trial_num in trials for lab in labs]
    else:
        # Untrained reference baselines: one run per dataset, no checkpoint.
        trial_jobs = [(lab, None, f"untrained_{args.mode}_{lab}", None) for lab in labs]
    if not args.rerun_completed:
        done = {lab: recorded_tags(results_jsonl, requested_settings(lab, args)) for lab in labs}
        before = len(trial_jobs)
        trial_jobs = [t for t in trial_jobs if t[2] not in done[t[0]]]
        skipped = before - len(trial_jobs)
        if skipped:
            print(f"Skipping {skipped}/{before} evaluations already recorded "
                  f"(pass --rerun_completed to redo them); {len(trial_jobs)} remaining")
        if not trial_jobs:
            print("Nothing left to run.")
            return
    for lab, trial_num, tag, weights in trial_jobs:
        tasks.append((lab, trial_num, tag, build_eval_cmd(lab, tag, weights, args, results_jsonl, emb_dir)))
    tags = [(lab, trial_num, tag) for lab, trial_num, tag, _ in tasks]
    tasks = chain_shared_embeddings(tasks)

    gpus = resolve_gpus(args.gpus)
    jobs = 1 if args.sequential else (args.jobs or len(gpus))
    print(f"GPUs: {gpus}; max concurrent jobs: {jobs}")

    if args.debug:
        for i, (lab, trial_num, tag, cmd) in enumerate(tasks):
            where = "slurm" if args.slurm else f"gpu {gpus[i % len(gpus)]}"
            for c in (cmd if isinstance(cmd[0], list) else [cmd]):
                print(f"\n### {tag} [{where}]\n{' '.join(c)}", flush=True)
        check_device(args.device)
        return

    if args.slurm:
        print(f"Submitting {len(tasks)} evaluations as Slurm jobs "
              f"({args.slurm_cpus} cpus, {args.slurm_mem}, {args.slurm_time} each)", flush=True)
        failures = run_slurm(tasks, results_jsonl, args)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        failures = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            future_to_task = {}
            for i, (lab, trial_num, tag, cmd) in enumerate(tasks):
                gpu = gpus[i % len(gpus)]
                fut = pool.submit(run_one, cmd, gpu, tag)
                future_to_task[fut] = (trial_num, lab, tag)
            for fut in as_completed(list(future_to_task)):
                if fut.cancelled():
                    continue
                trial_num, lab, tag = future_to_task[fut]
                rc = fut.result()
                print(f"### {tag} finished with exit code {rc}", flush=True)
                if rc != 0:
                    failures.append((trial_num, lab, rc))
                    if args.fail_fast:
                        print("Fail-fast: no further evaluations will be started "
                              "(running ones finish)", flush=True)
                        for other in future_to_task:
                            other.cancel()
                        break
    print(f"\n{'=' * 60}\nSummary (from {results_jsonl}):")
    print(f"{'dataset':<14}{'trial':<8}{'accuracy':<10}{'miss':<8}{'mismatch':<10}n_frames")
    try:
        with open(results_jsonl) as f:
            records = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        # Fail-fast (or a cluster-wide kill) can leave zero completed
        # evaluations; report cleanly instead of crashing on the summary.
        print(f"No results file (no evaluation completed): {results_jsonl}")
        records = []
    if records:
        # Overwrite, don't accumulate: reruns append duplicates (workers share
        # one file), so collapse to the latest record per (tag, settings) in place.
        before, after = deduplicate_results(results_jsonl)
        if after != before:
            print(f"Deduplicated {results_jsonl}: {before} -> {after} records")
            with open(results_jsonl) as f:
                records = [json.loads(line) for line in f if line.strip()]
    run_records = []
    for lab, trial_num, tag in tags:
        matches = [r for r in records if r.get("tag") == tag
                   and settings_match(r, requested_settings(lab, args))]
        rec = matches[-1] if matches else None
        if rec is None:
            print(f"{lab:<14}{trial_num:<8}{'MISSING':<10}")
        else:
            run_records.append(rec)
            print(f"{lab:<14}{trial_num:<8}{rec['accuracy']:<10.4f}{rec['misses']:<8d}"
                  f"{rec['mismatches']:<10d}{rec['n_frames']}")
    if failures:
        print(f"\nFAILED: {failures}")
    # Unified output: one JSON array with this run's full records (weights
    # paths + training configs included) for future display/analysis.
    unified_json = args.unified_json or (os.path.splitext(results_jsonl)[0] + "_unified.json")
    with open(unified_json, "w") as f:
        json.dump(run_records, f, indent=2)
    print(f"Unified JSON ({len(run_records)} records) written to {unified_json}")
    if failures or not run_records:
        raise SystemExit(f"Benchmark incomplete: {len(failures)} failures, "
                         f"{len(run_records)}/{len(tags)} records")


if __name__ == "__main__":
    main()
