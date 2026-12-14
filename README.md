# ProvMLBench

Benchmark of ML provenance and experiment-tracking tools behind one adapter interface. Companion code for the paper *A Standardized Benchmark for Evaluating Overhead, Storage Footprint, and Lineage in Machine Learning Provenance Trackers* (code and data: https://github.com/HPCI-Lab/ProvMLBench).

Every tracker implements the same adapter contract (`start`, `step`, `metric`, `end`, `edges`, `tracker_paths`) and runs the same workload; the `none` tracker (no-op) is the baseline for all deltas. Ground-truth lineage is the declared inputs/outputs of each pipeline step. Trackers: Aim, ClearML, DVCLive, Flowcept, MLflow, Neptune, Sacred, W&B, yProv4ML, ZenML, JFrogML, Pachyderm, Flyte, Polyaxon, plus the Chapman reference adapter (and DLProv, which needs its own server, see below).

## Setup (venv only)
Requires Python 3.11 (the paper used 3.11.14) and `git`.
```bash
./setup.sh                 # creates .venv, installs requirements.txt + requirements-extras.txt
./setup.sh --m2p           # also MLflow2PROV in its own .m2p venv (needs mlflow<=2.5.0, so it cannot share .venv)
./setup.sh --pachyderm     # also .venv-pachyderm for the Pachyderm tracker (see below)
./setup.sh --dlprov        # also the DLProv client (needs a running DLProv server, see "DLProv")
source .venv/bin/activate  # all commands below assume the venv is active
```
Use another interpreter with `PYTHON=/path/to/python3.11 ./setup.sh`. Package versions are pinned to Table 1 of the paper where the pip name is unambiguous (`requirements.txt`). ZenML 0.99 needs `sqlmodel==0.0.38`, `pydantic<=2.12.5`, `alembic<=1.15.2`; newer versions break its local DB creation. If another tool conflicts with these pins, run ZenML in its own venv.

### Pachyderm needs its own venv
`python-pachyderm` pins `protobuf<4`, while wandb needs `protobuf>=5` and Flyte `>=6.30`, so it cannot live in `.venv`. `./setup.sh --pachyderm` creates `.venv-pachyderm` with only what that tracker needs. Run the Pachyderm tracker with that interpreter via the `PY` variable, for example:
```bash
PY=.venv-pachyderm/bin/python TRACKERS=none,pachyderm ./baseline.sh pipeline.n_steps=100 pipeline.fanin=1 pipeline.work_ms=5 pipeline.size=1000 pipeline.metric_every=5
PY=.venv-pachyderm/bin/python TRACKERS=none,pachyderm ./bench.sh      # same for fidelity.sh, cifar100.sh, compliance.sh
```
Runs of both environments land in the same `results_done/`, so analysis scripts need no changes. Run all other trackers with the main venv (`TRACKERS` without `pachyderm`). Include `none` in the Pachyderm run too (or accept the main-venv baseline): the baseline then also measures that environment, which keeps its deltas fair.

## Reproducing the paper
All experiments run **offline** (`OFFLINE=true`, the default of every script) so that cloud-first tools are measured locally. Every script accepts `TRACKERS=a,b,...` (default: all trackers of the paper, `none` first; run `pachyderm` separately, see above), `PY=<interpreter>`, `OFFLINE=true|false` and `RESUME=true|false`, and **resumes by default**: each finished run is stored in `results_done/` under a hash of its full configuration and skipped on rerun (`RESUME=false` or delete the folder to force). `clear.sh` wipes every tool's local store before each job, so runs never see each other's state.

| Paper | What | Command | Raw output |
|---|---|---|---|
| Sec. 3.2.1, Table 2, Fig. 2 | Baseline synthetic workload (100 steps, fan-in 1, 5 ms work, 1000 floats, metric every 5), repeated **5 times** (seeds 0-4), averaged | `./baseline.sh pipeline.n_steps=100 pipeline.fanin=1 pipeline.work_ms=5 pipeline.size=1000 pipeline.metric_every=5` | `baseline_runs/run_<i>/<tracker>/results.json` |
| Figs. 3-5 | Scaling sweeps (see below) | `./bench.sh` (or `./bench.sh 1 3`) | `results_done/*.json`, `multirun/` |
| Table 3 | Lineage-fidelity probes (12 steps, 4 concurrent workers) | `./fidelity.sh` | `results_fidelity/<tracker>.json` |
| Sec. 5.2 | Standards compliance on a 5-step synthetic run (RO-Crate export enabled for yProv4ML) | `./compliance.sh` | `compliance_detected.*` |
| Sec. 5.3, Figs. 6-7, Table 5 | CIFAR-100 pipeline (12 steps), one run per tracker | `./cifar100.sh` | `results_cifar100/<tracker>/results.json` |

Sweeps in `bench.sh` (everything else at the baseline; `bench.sh` runs all five by default):

| # | Sweep | Values | Figure |
|---|---|---|---|
| 1 | `pipeline.n_steps` | 20, 50, 100, 500 | Fig. 4 |
| 2 | `pipeline.fanin` (100 steps) | 1, 3, 6, 10 | (edge density) |
| 3 | `pipeline.size` (50 steps) | 100, 1000, 50000, 250000 | Fig. 3 left |
| 4 | `pipeline.metric_every` (100 steps) | 1, 5, 25, 100 | Fig. 5 |
| 5 | `pipeline.work_ms` (50 steps) | 0, 5, 25, 50, 100, 200, 500 | Fig. 3 right |

Standards compliance: `./compliance.sh` runs the tiny pipeline per tool and then `check_compliance.py`, which scans each tool's output directory for PROV-JSON, RO-Crate and OpenLineage files. For the MLflow2PROV conversion run `./setup.sh --m2p` first and pass `M2P_CMD=.m2p/bin/mlflow2prov ./compliance.sh` (MLflow2PROV is evaluated only for compliance; Sec. 3.4).

### Everything, in order
```bash
./setup.sh --m2p && source .venv/bin/activate
./baseline.sh pipeline.n_steps=100 pipeline.fanin=1 pipeline.work_ms=5 pipeline.size=1000 pipeline.metric_every=5
./bench.sh
./fidelity.sh
M2P_CMD=.m2p/bin/mlflow2prov ./compliance.sh
./cifar100.sh
```
`compliance.sh` clears the local stores at its start and `clear.sh` deletes `multirun/`, `outputs/`, `results/` and every tool directory (but not `results_done/`, `baseline_runs/`, `results_fidelity/` or `results_cifar100/`), so generate tables and plots after all runs are finished.

### Tables and plots
```bash
python src/compare.py                              # tables with deltas vs `none` -> results/summary.csv (--cols, --trackers, --offline to filter)
python -m src.viz --offline true                   # standalone PDFs in plots/offline_true/ (overview_*, n_steps_*, work_ms_*, size_*)
python cpu_table.py results_cifar100               # Table 5 (tracker CPU, CPU util.) -> cpu_overhead.{csv,tex}
```
The CIFAR-100 figures (Figs. 6-7) come from `plot.py` (`generate_plots(df, out_dir)`) applied to the `results_cifar100/*/results.json` files. Repeated runs with identical parameters are averaged.

## Metrics
Per run: `import_s` (cold SDK import), `start_s` (init), `first_step_s` (first step/metric call, often lazy init), `step_s` / `step_median_ms` (tracker time in `step()` + `metric()`), `end_s` (flush/close), `query_s` (lineage readback), `compute_s` (pipeline work, excluded from overhead), `wall_s`; `storage_b` (bytes written under `tracker_paths()`), `loc` (adapter lines of code), CPU time (`cpu_*`) and `rss_peak_b`. Lineage: `edge_recall`, `node_recall`, `false_links`, `edges_source` (`lib` = read back from the tool; `unreadable_offline` = not readable without a server, reported as not evaluated rather than 0). Deltas vs `none` use identical parameters. Result JSONs also carry the declared capability flags (`*_declared`, `streams_online`) next to the **measured** `w3c_prov`, `ro_crate`, `openlineage` (`True` / `"partial"` / `False`) and `compliance_files_scanned`.

Fidelity levels (`src/fidelity.py`, Table 3) are `readback`, `store` (fresh instance reading only from disk), `attr_value` / `attr_type` (typed step attributes and artifact hashes), `abort` (exception mid-run, `end()` still called), `crash` (process hard-killed, no `end()`) and `multiproc` (concurrent workers on one store). Cells are in [0, 1], `n/s` (not supported) or `n/e` (not evaluated); neither is ever scored as 0.

## Running a single experiment
```bash
python main.py pipeline=synthetic tracker=mlflow offline=true     # one run
python main.py -m pipeline=synthetic tracker=none,mlflow,aim      # several trackers
python main.py pipeline=synthetic pipeline.n_steps=100 pipeline.fanin=4 tracker=mlflow
python main.py pipeline=cifar100 tracker=sacred
```
`pipeline=<name>` selects `conf/pipeline/<name>.yaml` (`synthetic`, `cifar100`). A pipeline is an ordered list of `{name, fn, inputs, outputs}`, listed in YAML (`pipeline.steps`) or generated by `pipeline.builder`. Each `fn(cfg, artifacts, tracker, spec)` receives its input artifacts and returns `{output_name: object}` for exactly its declared outputs; it may call `tracker.metric(k, v, step)`. Step names must not contain `_` (DLProv tag parsing). Every job writes `results.json` in its own Hydra directory (including swept values as `p_*` columns), and a copy to `results_done/` when it completes. Use `clear=false` to skip `clear.sh`, `clear_script=` to change it, `resume=false` to ignore `results_done/`.

## Offline toggle
`offline=true` forces local-only storage for every tool (W&B/Neptune offline mode, ClearML offline, MLflow local `file:` store). `offline=false` keeps each tool's default behaviour (needs credentials/servers for W&B, Neptune, ClearML). Tools that are already local (Aim, Sacred, DVCLive, yProv4ML, Flowcept, ZenML) are unaffected. Flowcept's live Redis queue is disabled (JSONL buffer), and Neptune's offline cache cannot be read back for lineage without syncing to a server.

## Adding a tool or a pipeline
1. Tracker: class in `src/trackers.py` (override `start/step/metric/end/edges/tracker_paths`; add `read_store()` / `prepare_shared()` for the fidelity probes), register it in `REG`, add `conf/tracker/<name>.yaml` with `name: <name>`, and a row in `CAPS` for its declared capabilities.
2. Pipeline: `conf/pipeline/<name>.yaml` as described above.

## DLProv (optional, not in the paper's results)
Needs its server (DfAnalyzer on :22000 and MonetDB on :50000, see https://github.com/dbpina/dlprov) and `./setup.sh --dlprov`. Override connection settings in `conf/tracker/dlprov.yaml` (`host, port, db, user, pw`). A Redis server (`docker run -d -p 6379:6379 redis`) is only needed to run Flowcept in its live (non-offline) mode.