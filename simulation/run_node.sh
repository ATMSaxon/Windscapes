#!/bin/bash
# run_node.sh <case list>: run one worker.sh per GPU of this node on the shared case list.
HERE=$(cd "$(dirname "$0")" && pwd)
n=$(nvidia-smi -L | wc -l)
for ((g = 0; g < n; g++)); do bash "$HERE/worker.sh" "$1" $g & done
wait
