#!/bin/bash
#
# Build global-var configurations with --enable-optreport (no runs) and keep
# the raw compiler output per configuration. Same flags as the benchmark
# builds (make_buffer_layout_variants.sh: CFLAGS=-march=native, --with-cuda).
#
# With icx (-ipo), the pack/unpack functions are optimised at link time, so
# the relevant report is ipo_out.optrpt written by the final link.
#
# Usage:
#   ./optreport_configs.sh -o <outdir> -f <config list> [-n <workers>] [-c <cuda>]
# Config list: one "<split>:<layout>:<buffer>" per line ('#' comments allowed).
#
# Output: <outdir>/raw/<split>_<layout>_<buffer>/{build.log,configure.log,
#         ipo_out.optrpt,optrpt/<all other non-empty .optrpt>}, <outdir>/status.txt

set -u

SIMDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTDIR=""
LIST=""
NWORKERS=8
CUDA="${CUDA_HOME:-/cosma/local/Nvidia-hpc-sdk/2024_245/Linux_x86_64/24.5/cuda}"
MYCFLAGS="${MYCFLAGS:--march=native}"

while [[ $# -gt 0 ]]; do
  case "$1" in
  -o) OUTDIR="$2"; shift ;;
  -f) LIST="$2"; shift ;;
  -n) NWORKERS="$2"; shift ;;
  -c) CUDA="$2"; shift ;;
  *) echo "unknown option '$1'"; exit 2 ;;
  esac
  shift
done
[[ -n "$OUTDIR" && -f "$LIST" ]] || { echo "need -o <outdir> -f <config list>"; exit 2; }
mkdir -p "$OUTDIR"/{raw,work}
OUTDIR="$(cd "$OUTDIR" && pwd)"
mapfile -t CONFIGS < <(grep -v -E '^\s*(#|$)' "$LIST")
cp "$LIST" "$OUTDIR/configs.txt"
{
  echo "# optreport builds: $(date)"
  echo "# git: $(git -C "$SIMDIR" rev-parse HEAD)$(git -C "$SIMDIR" diff --quiet HEAD -- . || echo ' +uncommitted changes')"
  echo "# host: $(hostname), CC: $(command -v icx || command -v "${CC:-cc}"), CFLAGS: $MYCFLAGS"
  echo "# configs: ${#CONFIGS[@]}"
} > "$OUTDIR/header.txt"

worker() {
  local wid=$1 i cfg split layout buffer dst tree="$OUTDIR/work/sim_$1" st
  rsync -a --delete --exclude '/swiftgpupack' --exclude '/swiftgpupack_*' \
    --exclude '/buffer_check' "$SIMDIR/" "$tree/"
  (cd "$tree" && ./autogen.sh > /dev/null 2>&1) || { echo "worker $wid: autogen failed"; return 1; }
  for ((i = wid; i < ${#CONFIGS[@]}; i += NWORKERS)); do
    cfg=${CONFIGS[$i]}
    IFS=: read -r split layout buffer <<< "$cfg"
    dst="$OUTDIR/raw/${split}_${layout}_${buffer}"
    mkdir -p "$dst/optrpt"
    (
      cd "$tree" || exit 1
      make distclean > /dev/null 2>&1
      find . -name '*.optrpt' -delete
      CFLAGS="$MYCFLAGS" ./configure --with-particle-memory-layout="$layout" \
        --with-particle-access=global-var --with-loop-split="$split" \
        --with-buffer-layout="$buffer" --with-cuda="$CUDA" --enable-optreport \
        > "$dst/configure.log" 2>&1 || exit 1
      make -j 8 > "$dst/build.log" 2>&1 || exit 1
      find . -name '*.optrpt' -size +0 | while read -r f; do
        if [[ "$(basename "$f")" == ipo_out.optrpt ]]; then cp "$f" "$dst/ipo_out.optrpt"
        else cp "$f" "$dst/optrpt/$(echo "${f#./}" | tr / _)"; fi
      done
      [[ -s "$dst/ipo_out.optrpt" ]]
    ) && st=OK || st=FAIL
    echo "$cfg $st" >> "$OUTDIR/work/status_$wid.txt"
    echo "[$(date +%T)] worker $wid: $cfg $st"
  done
}

rm -f "$OUTDIR"/work/status_*.txt
for ((w = 0; w < NWORKERS; w++)); do worker "$w" & done
wait
sort "$OUTDIR"/work/status_*.txt > "$OUTDIR/status.txt"
nok=$(grep -c ' OK$' "$OUTDIR/status.txt")
echo "# done $(date): $nok of ${#CONFIGS[@]} OK" | tee -a "$OUTDIR/header.txt"
[[ $nok -eq ${#CONFIGS[@]} ]]
