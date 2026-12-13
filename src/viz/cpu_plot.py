import pandas as pd
from .common import colors, groups, line, boxplot_by_tool, save

# Candidate CPU metric columns in order of preference (raw and delta vs `none`)
CPU_CANDIDATES = [
    ("cpu_total", "cpu_s", "Total CPU time (s)"),
    ("cpu_time", "cpu_time_s", "Total CPU time (s)"),
    ("cpu_delta", "d_cpu_s", "CPU time overhead vs. none (s)"),
    ("cpu_time_delta", "d_cpu_time_s", "CPU time overhead vs. none (s)"),
]

COMPONENT_CANDIDATES = [
    ("cpu_user", "cpu_user_s", "User CPU time (s)"),
    ("cpu_sys", "cpu_sys_s", "System CPU time (s)"),
]


def _available_cpu_metrics(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    found = [(tag, col, label) for tag, col, label in CPU_CANDIDATES if col in df.columns]
    # If user + sys CPU times exist and total isn't present, compute cpu_total_s
    if not found and "cpu_user_s" in df.columns and "cpu_sys_s" in df.columns:
        df["cpu_total_s"] = df["cpu_user_s"] + df["cpu_sys_s"]
        found.append(("cpu_total", "cpu_total_s", "Total CPU time (user + sys, s)"))
    for tag, col, label in COMPONENT_CANDIDATES:
        if col in df.columns:
            found.append((tag, col, label))
    return found


def run(df: pd.DataFrame, P: list[str], out):
    metrics = _available_cpu_metrics(df)
    if not metrics:
        print("skip cpu plots: no CPU metric column found in results")
        return

    col = colors(df)
    synthetic = df[df.pipeline == "cifar100"] if "pipeline" in df.columns else df
    # synthetic = df[df.pipeline == "synthetic"] if "pipeline" in df.columns else df

    print(synthetic.columns)
    for tag, m, ylabel in metrics:
        # 1. Boxplot across all synthetic runs per tracker
        if not synthetic.empty and m in synthetic:
            boxplot_by_tool(
                synthetic,
                m,
                ylabel,
                out / f"cpu_{tag}_box.pdf",
                col,
                log_y=True,
            )

        # 2. Sweep scaling plots wherever a sweep parameter varies over >= 3 values
        for x in [p for p in P if p.startswith("p_")]:
            for suf, g in groups(df, P, x):
                if m in g:
                    line(
                        g,
                        x,
                        m,
                        ylabel,
                        out / f"cpu_{tag}_{x[2:]}{suf}.pdf",
                        col,
                        log_y=True,
                    )