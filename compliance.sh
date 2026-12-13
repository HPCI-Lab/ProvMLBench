#!/usr/bin/env bash
# Run a tiny pipeline per tool, then fill the detected table.  usage: [TRACKERS=a,b] [OFFLINE=true] [M2P_CMD=/path/to/mlflow2prov] ./compliance.sh
set -e
T=${TRACKERS:-mlflow,wandb,clearml,aim,dvclive,neptune,flowcept,zenml,yprov4ml,sacred,jfrogml,pachyderm,flyte,polyaxon,chapman}
[ -f clear.sh ] && bash clear.sh
for t in ${T//,/ }; do
  X=""; [ "$t" = yprov4ml ] && X="tracker.export_ro_crate=true"
  python main.py pipeline=synthetic pipeline.n_steps=5 tracker=$t offline=${OFFLINE:-true} clear=false $X || echo "!! $t failed"
done
python check_compliance.py "tools=[$T]" from_results=false ${M2P_CMD:+mlflow2prov.enabled=true mlflow2prov.cmd=$M2P_CMD}