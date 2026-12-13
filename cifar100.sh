#!/usr/bin/env bash
# usage: [TRACKERS=none,mlflow,...] [OFFLINE=true] [RESUME=true] [OUT_DIR=results_cifar100] ./run_cifar100.sh
# Runs `pipeline=cifar100` once per tracker (no multi-point parameter sweep) and saves outputs to `results_cifar100`.
# `none` should stay in TRACKERS (baseline for deltas).
set -e

DEFAULT_TRACKERS="jfrogml,pachyderm,flyte,polyaxon" #none,chapman,mlflow,wandb,clearml,aim,dvclive,neptune,flowcept,zenml,yprov4ml,sacred,
T="${TRACKERS:-$DEFAULT_TRACKERS}"
OFFLINE_VAL="${OFFLINE:-true}"
RESUME_VAL="${RESUME:-true}"
OUT_DIR="${OUT_DIR:-results_cifar100}"

mkdir -p "${OUT_DIR}"

python main.py -m \
  pipeline=cifar100 \
  "tracker=$T" \
  "offline=${OFFLINE_VAL}" \
  "resume=${RESUME_VAL}" \
  "hydra.sweep.dir=${OUT_DIR}" \
  "hydra.sweep.subdir=\${tracker.name}" \
  "$@"