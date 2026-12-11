#!/usr/bin/env bash
# usage: [TRACKERS=none,mlflow,...] [OFFLINE=true] [RESUME=false] ./bench.sh [sweep numbers, default 1 2 3 4 5]
# `none` must stay in TRACKERS (baseline for deltas). clear.sh is run by main.py before every job.
# RESUME=true (default): skips runs already saved in results_done/ (delete that dir or RESUME=false to rerun).
set -e
T=${TRACKERS:-chapman} #dlprov, mlflow,wandb,clearml,aim,dvclive,neptune,flowcept,zenml,yprov4ml,sacred, jfrogml,pachyderm,flyte,polyaxon
B="python main.py -m pipeline=synthetic tracker=$T offline=${OFFLINE:-true} resume=${RESUME:-true}"
S=("$@"); [ ${#S[@]} -eq 0 ] && S=(1 2 3 4 5) #  
for s in "${S[@]}"; do case $s in
  1) $B pipeline.n_steps=20,50,100,500;;          #                   # step count scaling ,
  2) $B pipeline.n_steps=100 pipeline.fanin=1,3,6,10;;              # fan-in / edge density
  3) $B pipeline.n_steps=50 pipeline.size=100,1000,50000,250000;;   # payload size
  4) $B pipeline.n_steps=100 pipeline.metric_every=1,5,25,100;;     # metric frequency
  5) $B pipeline.n_steps=50 pipeline.work_ms=0,5,25,50,100,200,500;; #           # compute:tracker ratio
esac; done