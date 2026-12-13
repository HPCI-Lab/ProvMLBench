#!/usr/bin/env bash
# usage: [TRACKERS=none,mlflow,...] [OFFLINE=true] [RESUME=false] [REPEATS=5] [PIPELINE=synthetic] ./baseline.sh [extra hydra overrides]
# Runs the baseline configuration (pipeline defaults) for every tracker, REPEATS times (seeds 0..REPEATS-1).
# Run i is stored in baseline_runs/run_i/<tracker>/results.json. `none` must stay in TRACKERS.
# RESUME=true (default): the seed is part of the config hash, so each repeat is its own resumable run
# (finished tracker/seed pairs in results_done/ are skipped; an interrupted repeat continues where it stopped).
set -e
T=${TRACKERS:-none,mlflow,wandb,clearml,aim,dvclive,neptune,flowcept,zenml,yprov4ml,sacred,jfrogml,pachyderm,flyte,polyaxon,chapman}
N=${REPEATS:-5}
for ((i = 0; i < N; i++)); do
  echo "=== baseline repeat $((i + 1))/$N (seed=$i) ==="
  python main.py -m pipeline=${PIPELINE:-synthetic} tracker=$T offline=${OFFLINE:-true} resume=${RESUME:-true} \
    seed=$i "hydra.sweep.dir=baseline_runs/run_$i" 'hydra.sweep.subdir=${tracker.name}' "$@"
done