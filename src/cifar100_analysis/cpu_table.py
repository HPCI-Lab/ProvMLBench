"""usage: python cpu_table.py [results_dir=results_cifar100] [--out cpu_overhead]
Reads <results_dir>/**/results.json and writes <out>.csv and <out>.tex (booktabs): tracker CPU time and CPU utilisation."""
import argparse, glob, json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("results_dir", nargs="?", default="results_cifar100"); ap.add_argument("--out", default="cpu_overhead")
a = ap.parse_args()

fs = glob.glob(f"{a.results_dir}/**/results.json", recursive=True)
if not fs: raise SystemExit(f"no results.json under {a.results_dir}")
df = pd.DataFrame([json.load(open(f)) for f in fs]).groupby("tracker", as_index=False).mean(numeric_only=True)  # average repeats
# tracker-attributable CPU: import + init + teardown + query + child processes (cpu_step_s is excluded: it contains the pipeline's own CPU)
df["tracker_cpu_s"] = df[["cpu_import_s", "cpu_start_s", "cpu_end_s", "cpu_query_s", "cpu_child_s"]].sum(axis=1)
out = df[df.tracker != "none"].sort_values("tracker_cpu_s")[["tracker", "tracker_cpu_s", "cpu_util"]]
out.to_csv(f"{a.out}.csv", index=False)

rows = [f"\\texttt{{{r.tracker}}} & {r.tracker_cpu_s:.2f} & {r.cpu_util:.2f} \\\\" for r in out.itertuples(index=False)]
tex = ("\\begin{table}[t]\n\\centering\\small\n"
       "\\caption{CPU cost per tracker on the CIFAR-100 pipeline (single run). Tracker CPU is the CPU time (s) spent in import, initialization, teardown, lineage query, and child processes. CPU util. is total process CPU time over wall time (average number of busy cores).}\n"
       "\\label{tab:cpu-overhead}\n\\begin{tabular}{lrr}\n\\toprule\nTracker & Tracker CPU (s) & CPU util. \\\\\n\\midrule\n"
       + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open(f"{a.out}.tex", "w").write(tex)
print(out.to_string(index=False)); print(f"\nwrote {a.out}.csv, {a.out}.tex")