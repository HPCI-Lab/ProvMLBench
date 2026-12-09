#!/usr/bin/env bash
# usage: [TRACKERS=none,mlflow,...] [OFFLINE=true] [RESUME=false] ./bench.sh [sweep numbers, default 1 2 3 4 5]
# `none` must stay in TRACKERS (baseline for deltas). clear.sh is run by main.py before every job.
# RESUME=true (default): skips runs already saved in results_done/ (delete that dir or RESUME=false to rerun).
set -e
T=${TRACKERS:-none,mlflow,aim,dvclite,flowcept,zenml,yprov4ml,sacred} #clearml,neptune
B="python main.py -m pipeline=synthetic tracker=$T offline=${OFFLINE:-false} resume=${RESUME:-true}"
S=("$@"); [ ${#S[@]} -eq 0 ] && S=(5) #  1 2 3 4 5
for s in "${S[@]}"; do case $s in
  1) $B pipeline.n_steps=500;;          #20,50,100                   # step count scaling ,
  2) $B pipeline.n_steps=100 pipeline.fanin=1,3,6,10;;              # fan-in / edge density
  3) $B pipeline.n_steps=50 pipeline.size=100,1000,50000,250000;;   # payload size
  4) $B pipeline.n_steps=100 pipeline.metric_every=1,5,25,100;;     # metric frequency
  5) $B pipeline.n_steps=50 pipeline.work_ms=100,200,500;; # 0,5,25,50          # compute:tracker ratio
esac; done