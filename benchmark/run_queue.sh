#!/bin/bash
# run_queue.sh <tasks file> <number of GPUs>: one taskq.py worker per GPU of this node. Workers on
# several nodes may share the queue in $WINDSCAPES_RUNS/queue.
HERE=$(cd "$(dirname "$0")" && pwd)
V=${WINDSCAPES_RUNS:-runs}
mkdir -p "$V/queue" "$V/sel" "$V/eval/metrics" "$V/val/metrics"
cd "$HERE"
for g in $(seq 0 $(($2 - 1))); do
  CUDA_VISIBLE_DEVICES=$g python3 taskq.py "$1" "$V/queue" > "$V/queue/worker_$(hostname)_$g.log" 2>&1 &
  sleep 5
done
wait
