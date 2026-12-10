"""usage: python src/compare.py [--cols wall_s,d_wall_s,...] [--trackers a,b] [--pipeline p] [--offline true|false] [--csv-all]
Reads results_done/*.json (falls back to multirun/, outputs/). Always writes the FULL table to results/summary.csv;
--cols / --trackers / --pipeline / --offline only restrict what is printed (and what goes to results/summary_selected.csv)."""
import argparse, glob, json, os, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cols", default="pipeline,offline,streams_online,w3c_prov_declared,ro_crate_declared,openlineage_declared,w3c_prov,ro_crate,openlineage,compliance_files_scanned", help="comma-separated columns to show (identifier cols pipeline/offline/p_*/tracker are always kept)")
ap.add_argument("--trackers"); ap.add_argument("--pipeline"); ap.add_argument("--offline")
a = ap.parse_args()

fs = glob.glob("results_done/*.json") or \
     glob.glob("multirun/**/results.json", recursive=True) + glob.glob("outputs/**/results.json", recursive=True)
if not fs: raise SystemExit("no results found (results_done/, multirun/, outputs/)")
df = pd.DataFrame([json.load(open(f)) for f in fs])
P = ["pipeline", "offline"] + [c for c in df if c.startswith("p_")]
df[P] = df[P].fillna("").astype(str)
M = [c for c in ["wall_s", "import_s", "start_s", "step_s", "end_s", "storage_b"] if c in df]
b = df[df.tracker == "none"].groupby(P)[M].mean().add_prefix("none_").reset_index()
df = df.merge(b, on=P, how="left")
for m in M: df["d_" + m] = df[m] - df["none_" + m]      # deltas vs `none` with identical params
df = df.drop(columns=[c for c in ["report"] + ["none_" + m for m in M] if c in df]).sort_values(P + ["tracker"])
os.makedirs("results", exist_ok=True); df.to_csv("results/summary.csv", index=False)

v = df
if a.trackers: v = v[v.tracker.isin(a.trackers.split(","))]
if a.pipeline: v = v[v.pipeline == a.pipeline]
if a.offline: v = v[v.offline.str.lower() == a.offline.lower()]
if a.cols:
    want = [c.strip() for c in a.cols.split(",")]
    bad = [c for c in want if c not in df]
    if bad: raise SystemExit(f"unknown columns: {bad}\navailable: {list(df.columns)}")
    v = v[[c for c in P + ["tracker"] if c in v] + [c for c in want if c not in P + ["tracker"]]]
    v.to_csv("results/summary_selected.csv", index=False)

v = v[v["p_fanin"] == "1"]
print(v.drop(columns=["job_dir"], errors="ignore").to_string())


