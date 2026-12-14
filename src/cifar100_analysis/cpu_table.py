"""usage: python cpu_table.py [results_dir=results_cifar100] [--out cpu_overhead] [--ncpus 2]
Reads <results_dir>/**/results.json and writes <out>.csv and <out>.tex (booktabs): tracker CPU time and estimated tracker CPU utilisation (%)."""
import argparse, glob, json, os, re
import pandas as pd

# Default PBS resource request: #PBS -l select=1:ncpus=2:ngpus=1:mem=8gb
DEFAULT_PBS_SPEC = "select=1:ncpus=2:ngpus=1:mem=8gb"

CPU_PARTS = ["cpu_import_s", "cpu_start_s", "cpu_end_s", "cpu_query_s"]
ALL_TRACKER_CPU_PARTS = ["cpu_import_s", "cpu_start_s", "cpu_end_s", "cpu_query_s", "cpu_child_s"]
COLS = [
    "tracker",
    *CPU_PARTS,
    "tracker_cpu_util_pct",
    "run_cpu_util_pct",
]


def parse_ncpus_from_pbs(spec: str | None) -> float | None:
    if not spec:
        return None
    m = re.search(r"(?:^|:)ncpus=(\d+(?:\.\d+)?)", spec)
    return float(m.group(1)) if m else None


ap = argparse.ArgumentParser()
ap.add_argument("results_dir", nargs="?", default="results_cifar100")
ap.add_argument("--out", default="cpu_overhead")
ap.add_argument(
    "--ncpus",
    type=float,
    default=None,
    help="Allocated CPUs per run for %% of allocation (defaults to JSON ncpus/num_cpus, PBS_NCPUS, PBS spec, or 2)",
)
a = ap.parse_args()

fs = glob.glob(f"{a.results_dir}/**/results.json", recursive=True)
if not fs:
    raise SystemExit(f"no results.json under {a.results_dir}")

raw = pd.DataFrame([json.load(open(f)) for f in fs])
df = raw.groupby("tracker", as_index=False).mean(numeric_only=True)
for c in [*ALL_TRACKER_CPU_PARTS, "cpu_s", "wall_s", "cpu_util"]:
    if c not in df.columns:
        df[c] = 0.0
df[[*ALL_TRACKER_CPU_PARTS, "cpu_s", "wall_s", "cpu_util"]] = df[
    [*ALL_TRACKER_CPU_PARTS, "cpu_s", "wall_s", "cpu_util"]
].fillna(0.0)

pbs_ncpus = parse_ncpus_from_pbs(os.environ.get("PBS_RESOURCE_LIST") or DEFAULT_PBS_SPEC)
if a.ncpus is not None:
    denom = a.ncpus
elif "ncpus" in df.columns and df["ncpus"].notna().any():
    denom = df["ncpus"].fillna(pbs_ncpus or 2.0)
elif "num_cpus" in df.columns and df["num_cpus"].notna().any():
    denom = df["num_cpus"].fillna(pbs_ncpus or 2.0)
elif os.environ.get("PBS_NCPUS"):
    denom = float(os.environ["PBS_NCPUS"])
else:
    denom = pbs_ncpus or 2.0

total_tracker_cpu_s = df[ALL_TRACKER_CPU_PARTS].sum(axis=1)
cpu_denom = df["cpu_s"].where(df["cpu_s"] > 0)
wall_denom = df["wall_s"].where(df["wall_s"] > 0)

tracker_cores = (total_tracker_cpu_s / wall_denom).fillna(
    df["cpu_util"] * (total_tracker_cpu_s / cpu_denom).fillna(0.0)
)
df["tracker_cpu_util_pct"] = (tracker_cores / denom) * 100.0
df["run_cpu_util_pct"] = (df["cpu_util"] / denom) * 100.0

out = df[df.tracker != "none"].sort_values("tracker_cpu_util_pct")[COLS].copy()
out.to_csv(f"{a.out}.csv", index=False, float_format="%.4f")

rows = [
    (
        f"\\texttt{{{r.tracker}}} & {r.cpu_import_s:.2f} & {r.cpu_start_s:.2f} & "
        f"{r.cpu_end_s:.2f} & {r.cpu_query_s:.2f} & "
        f"{r.tracker_cpu_util_pct:.2f}\\% & {r.run_cpu_util_pct:.2f}\\% \\\\"
    )
    for r in out.itertuples(index=False)
]
header = (
    "Tracker & Import (s) & Start (s) & End (s) & Query (s) & "
    "Est. util. (\\%) & Run util. (\\%) \\\\"
)
tex = (
    "\\begin{table}[t]\n\\centering\\small\n"
    "\\caption{CPU cost per tracker on the CIFAR-100 pipeline (averaged across runs; 2 CPUs allocated per job). "
    "Est. util. (\\%) is estimated tracker CPU cores over wall time divided by allocated CPUs; "
    "Run util. (\\%) is total process CPU utilization over allocated CPUs.}\n"
    "\\label{tab:cpu-overhead}\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    + header + "\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
)
open(f"{a.out}.tex", "w").write(tex)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
preview = out.copy()
for col in ["tracker_cpu_util_pct", "run_cpu_util_pct"]:
    preview[col] = preview[col].map(lambda x: f"{x:.2f}%")
print(preview.to_string(index=False))
print(f"\nwrote {a.out}.csv, {a.out}.tex")