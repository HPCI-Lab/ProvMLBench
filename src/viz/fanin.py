import argparse
from pathlib import Path
import pandas as pd
import sys
sys.path.append("./")
from src.viz.common import load, colors, groups, line, boxplot_by_tool

ITEMS = [
    ("step", "step_s", "Total step time (s)", True),
    ("finalize", "end_s", "Finalize time (s)", True),
    ("storage", "storage_b", "Storage (bytes)", True),
]


def run(df, P, out, offline="all"):
    if "p_metric_every" not in P:
        return

    out = Path(out)
    col = colors(df)
    vals = sorted(df.offline.unique()) if offline == "all" else [str(offline).lower() == "true"]

    for v in vals:
        d = df[df.offline.astype(str).str.lower() == str(v).lower()]
        if d.empty:
            continue
        gs = list(groups(d, P, "p_metric_every"))
        if not gs:
            continue
        pooled = pd.concat([g for _, g in gs])
        sub_out = out
        for name, m, yl, log_y in ITEMS:
            if m in pooled:
                boxplot_by_tool(pooled, m, yl, sub_out / f"metric_every_{name}_box.pdf", col, log_y=log_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--offline", default="all")
    ap.add_argument("--out", default="plots")
    args = ap.parse_args()

    df, P = load(args.root)
    if "p_metric_every" not in P:
        raise SystemExit("p_metric_every not found in results")

    run(df, P, args.out, offline=args.offline)


if __name__ == "__main__":
    main()