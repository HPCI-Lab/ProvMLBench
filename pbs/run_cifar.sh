#!/bin/bash
#PBS -N pds_gpu
#PBS -l select=1:ncpus=2:ngpus=1:mem=8gb
#PBS -l walltime=01:00:00
#PBS -q shortGPUQ

set -euo pipefail

# Move to submission directory when running under PBS
if [ -n "${PBS_O_WORKDIR:-}" ]; then
  cd "${PBS_O_WORKDIR}"
fi

: "${TRACKER:?TRACKER is required}"
: "${OFFLINE:=true}"
: "${RESUME:=true}"
: "${OUT_DIR:=results_cifar100}"

# Isolate each tracker's Hydra output dir to avoid multi-job collisions
mkdir -p "${OUT_DIR}/${TRACKER}"

source ProvMLBench/.venv/bin/activate

python ProvMLBench/main.py \
  pipeline=cifar100 \
  "tracker=${TRACKER}" \
  "offline=${OFFLINE}" \
  "resume=${RESUME}" \
  "hydra.run.dir=${OUT_DIR}/${TRACKER}"