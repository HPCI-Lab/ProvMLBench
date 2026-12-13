#!/usr/bin/env bash
# usage: [TRACKERS=aim,mlflow,...] [STEPS=12] [WORKERS=4] [OUT=results_fidelity] [RESUME=false] [FID_KEEP=1] ./fidelity.sh
# Runs the capture-fidelity probes (src/fidelity.py) one tracker at a time, so a failing tracker does not stop the others.
# RESUME=true (default): skips trackers that already have $OUT/<tracker>.json (RESUME=false or delete the file to rerun).
# FID_KEEP=1 keeps each tracker's temp store dirs for inspection. Run from the project root.
T=${TRACKERS:-aim,mlflow,flowcept,sacred,dvclive,jfrogml,flyte,pachyderm,polyaxon,yprov4ml,clearml,neptune,wandb,zenml}
O=${OUT:-results_fidelity}
mkdir -p "$O"; failed=()
for t in ${T//,/ }; do
  if [ "${RESUME:-true}" = "true" ] && [ -f "$O/$t.json" ]; then echo "[resume] skipping $t"; continue; fi
  echo "=== fidelity: $t ==="
  python -m src.fidelity --trackers "$t" --out "$O" --steps "${STEPS:-12}" --workers "${WORKERS:-4}" || failed+=("$t")
done
[ ${#failed[@]} -gt 0 ] && echo "FAILED: ${failed[*]}" || echo "all done -> $O/"