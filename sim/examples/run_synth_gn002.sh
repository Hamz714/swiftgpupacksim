#!/usr/bin/bash
#
# Synthetic pack/unpack kernels (swiftgpupacksim_synth) on gn002 (Grace
# Hopper, aarch64), which is not in Slurm. Runs job_synth_gn003.slm with
# NODE=gn002 for each experiment, one after the other:
#
#   1. EAGLE25_72threads   2. Gresho256_72threads
#
# Each step builds the executable on the node and replays the logs once per
# configuration (72 threads, likwid-pin). Resumable: an experiment whose CSV
# is complete is skipped by the executable ("all configurations already
# done"); an interrupted one continues where it stopped. Just start the
# script again.
#
# Usage (on gn002, ideally inside tmux):
#   bash run_synth_gn002.sh [--dry-run] [--reduced] 2>&1 | tee -a <RESULTS>/logs/synth_gn002_driver.log
#
#   --reduced   use the reduced configuration lists
#               (sim/synth/configs_gh_<exp>_reduced.txt) instead of the full ones
#
# Environment: REPO (default: two levels above this script), RESULTS
# (default /cosma/apps/do015/dc-ibra4/swiftgpupacksim_results), EXPS
# (default "EAGLE25_72threads Gresho256_72threads").
#
# Output: <RESULTS>/synth_gn002/: synth_<EXP>.csv, run and build logs,
# git_commit_<EXP>.txt, load.log (load before/after and every 15 min),
# driver.status. Stop with Ctrl-c in the tmux session.

set -e

DRYRUN=0
CONFIG_SET=full
for a in "$@"; do
  case "$a" in
  --dry-run) DRYRUN=1 ;;
  --reduced) CONFIG_SET=reduced ;;
  *) echo "unknown option $a"; exit 1 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"
RESULTS="${RESULTS:-/cosma/apps/do015/dc-ibra4/swiftgpupacksim_results}"
EXPS="${EXPS:-EAGLE25_72threads Gresho256_72threads}"
NODE=gn002
OUTDIR="$RESULTS/synth_${NODE}"
JOB="$HERE/job_synth_gn003.slm"
STATUS_FILE="$OUTDIR/driver.status"

host="$(hostname -s)"
arch="$(uname -m)"
host_ok=0
[[ "$host" == "$NODE" && "$arch" == "aarch64" ]] && host_ok=1

if [[ $DRYRUN -eq 1 ]]; then
  echo "dry run on $host ($arch): host check $([[ $host_ok -eq 1 ]] && echo passes || echo 'would REFUSE to start')"
  echo "repo:    $REPO @ $(git -C "$REPO" rev-parse --short HEAD)"
  echo "results: $OUTDIR, config set: $CONFIG_SET"
  for e in $EXPS; do
    cfg="$REPO/sim/synth/configs_gh_${e%%_*}_${CONFIG_SET}.txt"
    rows=$(grep -c '^[0-9]' "$OUTDIR/synth_$e.csv" 2> /dev/null || true)
    echo "  $e: configs $cfg ($([[ -f $cfg ]] && echo found || echo MISSING)), rows done: ${rows:-0}"
    echo "      NODE=$NODE EXP=$e REPO=$REPO CONFIG_SET=$CONFIG_SET LOAD_LOG=$OUTDIR/load.log" \
      "STATUS_FILE=$STATUS_FILE bash -l $JOB   (in $OUTDIR)"
  done
  exit 0
fi

if [[ $host_ok -ne 1 ]]; then
  echo "ERROR: this must run on $NODE (aarch64); this is $host ($arch)"
  exit 2
fi

mkdir -p "$OUTDIR" "$RESULTS/logs"
cd "$OUTDIR"
echo "driver start $(date -Is) on $host, repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD), config set $CONFIG_SET" |
  tee -a "$STATUS_FILE"
trap 'echo "driver stopped $(date -Is) (exit $?)" >> "$STATUS_FILE"' EXIT
for e in $EXPS; do
  echo "##### $(date -Is) $e" | tee -a "$STATUS_FILE"
  env NODE="$NODE" EXP="$e" REPO="$REPO" CONFIG_SET="$CONFIG_SET" \
    LOAD_LOG="$OUTDIR/load.log" STATUS_FILE="$STATUS_FILE" bash -l "$JOB"
done
trap - EXIT
echo "driver DONE $(date -Is)" | tee -a "$STATUS_FILE"
