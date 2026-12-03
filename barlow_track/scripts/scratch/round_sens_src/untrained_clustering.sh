#!/usr/bin/env bash
# Untrained networks x tracker: how much of the accuracy comes from training and how much from the tracker.
# The trial 59 recipe at epochs 0 (5 initialisations per recording) on the six tuning recordings and Leifer (paper
# GT), scored with label propagation v2 in the job, then rescored from the cached embeddings with HDBSCAN on CPU
# (global and global_excl at the defaults, as T3 did for trial 59). Run on the login node, with the env active:
#
#   cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track && git pull
#   X=barlow_track/scripts/scratch/round_sens_src/untrained_clustering.sh
#   bash $X stage     # round_sens_untrained_<label> for the six tuning recordings (Leifer's exists)
#   bash $X launch    # one dispatcher per recording, 5 initialisations; Leifer keeps its 3 and adds 2
#   bash $X hdbscan   # after launch has finished: CPU dispatchers, 2 per recording
#   bash $X status
#   bash $X report    # untrained_clustering_report.py
#   DRY=1 bash $X <stage>
#
# Finished cells skip on a rerun (launch: --skip_completed_grid_jobs; hdbscan: rescore_round), so any stage can be
# relaunched after a failure.
set -euo pipefail
B=${B:-/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/config_files}
CODE=${CODE:-/lisc/data/scratch/neurobiology/zimmer/wbfm/code/barlow_track}
S=barlow_track/scripts/scratch/round_sens_src
TUNING="zimmer_1210 zimmer_1123 flavell_2022033002 flavell_2022032402 samuel_137 samuel_184"
ALL="$TUNING leifer_stardist_paper"
P=barlow_track/scripts/scratch/gt_free_proxy/rescore_round.py
cd "$CODE"

run() { if [ -n "${DRY:-}" ]; then echo "DRY: $*"; else "$@"; fi; }

case ${1:-} in
  stage)
    for L in $TUNING; do
      [ -e $B/round_sens_untrained_$L ] && { echo "$B/round_sens_untrained_$L exists; not restaging"; exit 1; }
    done
    run env LABELS="$TUNING" bash $S/launch_sensitivity.sh stage untrained
    ;;
  launch)
    run env SKIP=1 LABELS="$ALL" bash $S/launch_sensitivity.sh launch untrained
    ;;
  hdbscan)
    for L in $ALL; do
      R=$B/round_sens_untrained_$L
      n=$(grep -c '"accuracy"' $R/exp_results.jsonl 2>/dev/null || true)
      [ "${n:-0}" -ge 5 ] || echo "warning: $L has ${n:-0} scored networks of 5 (launch not finished?); scoring those"
      for c in global global_excl; do
        run env BARLOW_DISPATCHER=$P sbatch --job-name=untr_${c}_$L --output=$R/${c}_%j.log \
            barlow_track/scripts/sbatch_dispatcher.sbatch --round_dir $R --cluster $c --track_device cpu --slurm 2
      done
    done
    ;;
  status)
    for L in $ALL; do
      R=$B/round_sens_untrained_$L
      printf '%-24s' $L
      for f in exp_results.jsonl exp_results_global_mcs0.5_ms0.02.jsonl exp_results_global_excl_mcs0.5_ms0.02.jsonl; do
        printf ' %s %s' ${f%.jsonl} $({ grep -o '"tag": "[^"]*"' $R/$f 2>/dev/null || true; } | sort -u | wc -l)
      done
      echo
    done
    squeue -u "$USER" -h -o '%i %j %T' | grep -E ' (sens_untrained|untr_)' || echo "no untrained jobs in the queue"
    ;;
  report)
    python $S/untrained_clustering_report.py --out $B/untrained_clustering.tsv
    ;;
  *)
    echo "usage: $0 stage|launch|hdbscan|status|report"; exit 1 ;;
esac
