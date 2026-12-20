#!/bin/bash
# worker.sh <case list> <gpu index>: take cases from the list one at a time and run
# them on one GPU. A case is claimed by creating <case>/claim (mkdir is atomic on the
# shared file system); completion and the attempt count are checked only while the
# claim is held. Case folders hold only the heightmap, so the STL is rebuilt here.
# After the run, qa_case.py checks the solver exit code and the output; an accepted
# case gets <case>/done. Each attempt is logged under <case>/attempts/; a case is not
# started a fourth time. A rejected attempt's results are removed to free space.
# LUW_BIN must name the LatticeUrbanWind solver binary (CoolLBM_LUW).
BIN=${LUW_BIN:?set LUW_BIN to the CoolLBM_LUW binary}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=$2
while read -r d; do
  [ -f "$d/done" ] && continue
  [ -d "$d" ] || { echo "missing case folder $d" >&2; continue; }
  mkdir "$d/claim" 2>/dev/null || continue
  n=$(ls -d "$d"/attempts/* 2>/dev/null | wc -l)
  if [ -f "$d/done" ] || [ "$n" -ge 3 ]; then rmdir "$d/claim"; continue; fi
  a="$d/attempts/$((n + 1))"
  if ! mkdir -p "$a" || ! rm -rf "$d/RESULTS" || ! mkdir -p "$d/RESULTS"; then
    echo "cannot prepare $d" >&2; rmdir "$d/claim"; continue
  fi
  echo "$(hostname) gpu$2 $(date -u +%FT%TZ)" > "$a/who"
  nvidia-smi -i $2 --query-gpu=name,memory.total --format=csv,noheader > "$d/gpu.txt" 2>&1
  if python3 $HERE/../geometry/hm2stl.py "$d" > "$a/stl.log" 2>&1; then
    "$BIN" "$d/conf.luwpf" > "$d/run.log" 2>&1 < /dev/null
    rc=$?; echo $rc > "$a/exit.txt"
    python3 $HERE/qa_case.py "$d" $rc > "$a/qa.log" 2>&1 || rm -rf "$d/RESULTS"
  else
    echo stl > "$a/exit.txt"
  fi
  cp "$d/run.log" "$a/run.log" 2>/dev/null
  rmdir "$d/claim" 2>/dev/null || rm -rf "$d/claim"
done < "$1"
