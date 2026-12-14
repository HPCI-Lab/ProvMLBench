"""usage: python -m src.viz [--offline true|false|all] [--out plots]  -> standalone PDFs in plots/offline_<v>/"""
import argparse
from pathlib import Path
from .common import load
from . import overview, sweeps, cpu_plot, fanin

ap = argparse.ArgumentParser(); ap.add_argument("--offline", default="all"); ap.add_argument("--out", default="plots")
a = ap.parse_args(); df, P = load(pattern="results_cifar100/**/*.json")
vals = sorted(df.offline.unique()) if a.offline == "all" else [a.offline.lower() == "true"]
for v in vals:
    d = df[df.offline.astype(str).str.lower() == str(v).lower()]
    if d.empty: continue
    out = Path(a.out) / f"offline_{str(v).lower()}"
    for mod in (overview, sweeps, cpu_plot, fanin): mod.run(d, P, out)
