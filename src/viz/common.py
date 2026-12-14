import glob, json
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEP = ["n_steps", "fanin", "size", "metric_every", "work_ms"]
T = ["wall_s", "import_s", "start_s", "step_s", "end_s", "storage_b"]

def load(root=".", pattern="results_cifar100/**/results.json"):
    """results_done/ is the source of truth (survives clear.sh); falls back to multirun/outputs.
    Repeated runs are aggregated per (params, tracker): mean in <col>, sample std in <col>_std (0 for a single run), count in n_runs.
    Deltas vs `none` (d_*) are computed per run against the mean `none` of the same params, so their std is meaningful too.
    For repeats use e.g. pattern="baseline_runs/**/results.json"."""
    # fs = glob.glob(f"{root}/results_done/*.json") or \
    #      glob.glob(f"{root}/multirun/**/results.json", recursive=True) + glob.glob(f"{root}/outputs/**/results.json", recursive=True)
    fs = glob.glob(f"{root}/{pattern}", recursive=True)
    if not fs: raise SystemExit(f"no results found ({pattern})")
    df = pd.DataFrame([json.load(open(f)) for f in fs])
    for s in SWEEP:
        if f"p_{s}" in df: df[f"p_{s}"] = pd.to_numeric(df[f"p_{s}"], errors="coerce")
    P = ["pipeline", "offline"] + [c for c in df if c.startswith("p_")]
    df[P] = df[P].fillna(-1)
    cold = [c for c in ("import_s", "start_s", "end_s") if c in df]
    if cold: df["cold_s"] = df[cold].sum(axis=1)                              # per-run cold-start + finalise cost
    base = df[df.tracker == "none"].groupby(P)[[m for m in T if m in df]].mean().add_prefix("none_")
    df = df.join(base, on=P)
    for m in T:
        if m in df: df["d_" + m] = df[m] - df["none_" + m]                    # per-run delta vs mean `none`, same params
    num = [c for c in df if df[c].dtype.kind in "fi" and c not in P]
    g = df.groupby(P + ["tracker"])
    out = g[num].mean().join(g[num].std().fillna(0.0).add_suffix("_std")).join(g.size().rename("n_runs")).reset_index()
    return out, P

TRACKERS = None
def colors(df):
    names = sorted(df.tracker.unique()); cm = plt.get_cmap("tab20")
    return {t: cm(i % 20) for i, t in enumerate(names)}

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", path)

def groups(df, P, x):
    """yield (suffix, frame) for every context where `x` varies over >=3 values with all other params fixed."""
    df = df[df.pipeline == "synthetic"]; others = [p for p in P if p != x and p.startswith("p_")]
    gs = [g for _, g in (df.groupby(others) if others else [(0, df)]) if g[x].nunique() >= 3]
    for i, g in enumerate(gs): yield ("" if len(gs) == 1 else f"_{i}"), g

def line(g, x, m, ylabel, path, col, log_y=False, xlabel=None):
    fig, a = plt.subplots(figsize=(7, 4.5))
    for t, h in g.groupby("tracker"):
        h = h.sort_values(x); a.plot(h[x], h[m], "o-", color=col[t], label=t, ms=4)
    _fmt(a, g, x, ylabel, log_y, xlabel=xlabel); save(fig, path)

def bars(g, x, m, ylabel, path, col, log_y=False, xlabel=None):
    fig, a = plt.subplots(figsize=(9, 4.5)); xs = sorted(g[x].unique()); ts = sorted(g.tracker.unique()); w = .8 / len(ts)
    for k, t in enumerate(ts):
        h = g[g.tracker == t].set_index(x).reindex(xs)
        a.bar([i + k * w - .4 + w / 2 for i in range(len(xs))], h[m], w, color=col[t], label=t)
    a.set_xticks(range(len(xs))); a.set_xticklabels([f"{v:g}" for v in xs])
    _fmt(a, g, x, ylabel, log_y, xlabel=xlabel); save(fig, path)

def _fmt(a, g, x, ylabel, log_y, legend=True, xlabel=None):
    if xlabel is None: xlabel = x[2:]
    a.set(xlabel=xlabel, ylabel=ylabel); a.grid(alpha=.3, axis="y")
    if log_y: a.set_yscale("log")
    a.legend(fontsize=7, ncol=2, frameon=False)


def bars_by_tool(g, m, ylabel, path, col, log_y=False):
    """One bar per tracker: mean of m over everything in g."""
    avg = g.groupby("tracker")[m].mean().sort_values()
    fig, a = plt.subplots(figsize=(7, 4.5))
    a.bar(range(len(avg)), avg.values, color=[col[t] for t in avg.index])
    a.set_xticks(range(len(avg))); a.set_xticklabels(avg.index, rotation=45, ha="right")
    a.set(xlabel="Tool", ylabel=ylabel); a.grid(alpha=.3, axis="y")
    if log_y: a.set_yscale("log")
    save(fig, path)


def boxplot_by_tool(g, m, ylabel, path, col, log_y=False):
    """One box per tracker showing distribution of m across rows in g."""
    order = (
        g.groupby("tracker")[m]
        .median()
        .sort_values()
        .index
        .tolist()
    )
    data = [g.loc[g["tracker"] == t, m].dropna().to_numpy() for t in order]
    fig, a = plt.subplots(figsize=(7.5, 4.5))
    bp = a.boxplot(
        data,
        tick_labels=order,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.4},
    )
    for patch, t in zip(bp["boxes"], order):
        patch.set_facecolor(col[t])
        patch.set_alpha(0.85)
    a.tick_params(axis="x", rotation=45)
    for lbl in a.get_xticklabels():
        lbl.set_ha("right")
    a.set(xlabel="Tool", ylabel=ylabel)
    a.grid(alpha=0.3, axis="y")
    if log_y:
        a.set_yscale("log")
    save(fig, path)