#!/bin/bash
# Re-track the novel-condition projects on this workstation (one GPU), as a systemd user unit so that closing the
# terminal does not kill it. Conditions run sequentially; finished steps are skipped, so re-running resumes.
#
#   bash barlow_track/scripts/paper_scripts/revision/novel_conditions/run_local.sh            # all conditions
#   bash barlow_track/scripts/paper_scripts/revision/novel_conditions/run_local.sh larval     # one
#   journalctl --user -u <unit> / tail -f <log>; systemctl --user stop <unit>
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../../../.." && pwd)
PY=/home/charles/anaconda3/envs/wbfm/bin/python
OUT=/lisc/data/scratch/neurobiology/zimmer/fieseler/barlow_track_revisions/revision_analysis/novel_conditions
CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/barlow_scratch/novel_conditions
mkdir -p "$OUT/logs" "$CACHE/numba" "$CACHE/mpl"
STAMP=$(date +%Y%m%d_%H%M%S)
UNIT=novel-conditions-$STAMP
LOG=$OUT/logs/retrack_$STAMP.log
ARGS=(--keep_going)
[ $# -gt 0 ] && ARGS+=(--conditions "$@")

systemd-run --user --unit="$UNIT" --working-directory="$REPO" -p MemoryMax=150G \
    -E NUMBA_CACHE_DIR="$CACHE/numba" -E MPLCONFIGDIR="$CACHE/mpl" -E PYTHONUNBUFFERED=1 \
    /bin/bash -c "nice -n 5 $PY -m barlow_track.scripts.paper_scripts.revision.novel_conditions.retrack ${ARGS[*]} > '$LOG' 2>&1"
echo "unit $UNIT"
echo "log  $LOG"
