from .common import colors, groups, line, bars

# (param, [(file, metric, ylabel, kind)])
SPEC = {"p_n_steps": [("init", "start_s", "Init time (s)", "bar"), ("step", "step_s", "Total step time (s)", "line"),
                      ("finalize", "end_s", "Finalize time (s)", "bar"), ("query", "query_s", "Lineage query time (s)", "line"),
                      ("storage", "storage_b", "Storage (bytes)", "line")],
        "p_work_ms": [("step_latency", "step_median_ms", "Median step latency (ms)", "line"), ("init", "start_s", "Init time (s)", "bar"),
                      ("finalize", "end_s", "Finalize time (s)", "bar")],
        "p_size": [("step_latency", "step_median_ms", "Median step latency (ms)", "line"), ("init", "start_s", "Init time (s)", "bar"),
                   ("finalize", "end_s", "Finalize time (s)", "bar")]}

def run(df, P, out):
    col = colors(df)
    for x, items in SPEC.items():
        if x not in P: continue
        for suf, g in groups(df, P, x):
            for name, m, yl, kind in items:
                if m not in g: continue
                path = out / f"{x[2:]}{suf}_{name}.pdf"
                # bars(g, x, m, yl, path, col) if kind == "bar" else 
                line(g, x, m, yl, path, col, log_y=True)#log_y=(m == "storage_b"))
