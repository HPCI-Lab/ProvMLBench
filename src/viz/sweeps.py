import pandas as pd
from .common import colors, groups, line, bars, bars_by_tool

XLABELS = {
    "p_n_steps": "Number of workflow steps",
    "p_work_ms": "Simulated work per step (ms)",
    "p_size": "Payload size per step",
}

LOG_Y = {"storage_b", "step_s", "step_median_ms", "query_s", "end_s"}

# kind: "line" | "bar" (grouped by x) | "tool" (one bar per tool, averaged over x and workloads)
SPEC = {
    "p_n_steps": [("init", "start_s", "Init time (s)", "bar"),
                  ("step", "step_s", "Total step time (s)", "line"),
                  ("finalize", "end_s", "Finalize time (s)", "bar"),
                  ("query", "query_s", "Lineage query time (s)", "line"),
                  ("storage", "storage_b", "Storage (bytes)", "line")],
    "p_work_ms": [("step_latency", "step_median_ms", "Median step latency (ms)", "line"),
                  ("init", "start_s", "Init time (s)", "tool"),
                  ("finalize", "end_s", "Finalize time (s)", "tool")],
    "p_size": [("step_latency", "step_median_ms", "Median step latency (ms)", "tool"),
               ("init", "start_s", "Init time (s)", "tool"),
               ("finalize", "end_s", "Finalize time (s)", "tool")],
}


def run(df, P, out):
    col = colors(df)
    for x, items in SPEC.items():
        if x not in P:
            continue
        gs = list(groups(df, P, x))
        if not gs:
            continue
        xl = XLABELS.get(x, x[2:])
        pooled = pd.concat([g for _, g in gs])

        for name, m, yl, kind in items:
            log = m in LOG_Y
            if kind == "tool":
                if m in pooled:
                    bars_by_tool(pooled, m, yl, out / f"{x[2:]}_{name}.pdf", col, log_y=log)
                continue
            f = bars if kind == "bar" else line
            for suf, g in gs:
                if m in g:
                    f(g, x, m, yl, out / f"{x[2:]}{suf}_{name}.pdf", col, log_y=log, xlabel=xl)