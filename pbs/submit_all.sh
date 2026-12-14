#!/usr/bin/env bash
# Usage: bash pbs/submit_cifar100.sh [tracker1,tracker2,...]
# Env overrides: OFFLINE=true RESUME=true OUT_DIR=results_cifar100 PBS_OPTS="-l select=1:ncpus=8:ngpus=1,walltime=02:00:00"
set -euo pipefail

DEFAULT_TRACKERS="none,chapman,mlflow,wandb,clearml,aim,dvclive,neptune,flowcept,zenml,yprov4ml,sacred"
TRACKERS_CSV="${1:-${TRACKERS:-$DEFAULT_TRACKERS}}"
OFFLINE_VAL="${OFFLINE:-true}"
RESUME_VAL="${RESUME:-true}"
OUT_DIR="${OUT_DIR:-results_cifar100}"
LOG_DIR="${LOG_DIR:-pbs_logs/cifar100}"
PBS_OPTS="${PBS_OPTS:-}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

IFS=',' read -r -a TRACKER_LIST <<< "${TRACKERS_CSV}"
for raw_t in "${TRACKER_LIST[@]}"; do
  t="$(echo "${raw_t}" | xargs)"
  [ -z "${t}" ] && continue

  # Sanitize job name for PBS (alphanumeric + underscore)
  safe_t="${t//[^a-zA-Z0-9_]/_}"

  qsub -N "c100_${safe_t}" \
    -o "${LOG_DIR}/pbs_${safe_t}.out" \
    -e "${LOG_DIR}/pbs_${safe_t}.err" \
    ${PBS_OPTS} \
    -v "TRACKER=${t},OFFLINE=${OFFLINE_VAL},RESUME=${RESUME_VAL},OUT_DIR=${OUT_DIR}" \
    ProvMLBench/pbs/run_cifar.sh
done