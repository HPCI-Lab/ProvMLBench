import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
STYLE = {
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "figure.dpi": 120,
}

SCATTER_STYLE = {
    **STYLE,
    "font.size": 11.5,
    "axes.labelsize": 11.5,
}


def _save(fig, out_dir, name):
    fig.tight_layout()
    for ext in ["pdf"]:  # png for slides, pdf for the paper/thesis
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots(df: pd.DataFrame, out_dir: str) -> None:
    if df.empty:
        return
    os.makedirs(out_dir, exist_ok=True)
    cmap = plt.get_cmap("tab20")
    col = {t: cmap(i % 20) for i, t in enumerate(sorted(df["tracker"].astype(str).unique()))}  # one colour per tracker, all figures

    with plt.rc_context(STYLE):
        # 1. Compute vs tracker overhead (left) and tracker phase breakdown, zoomed (right)
        # In horizontal barh, index 0 is at the bottom; put "none" at index 0 so it sits at the bottom.
        ordered_df = df.sort_values(by="wall_s", ascending=False).copy()
        non_none = ordered_df[ordered_df["tracker"].astype(str) != "none"]
        none_rows = ordered_df[ordered_df["tracker"].astype(str) == "none"]
        plot_df = pd.concat([none_rows, non_none], ignore_index=True)

        trackers = plot_df["tracker"].astype(str).tolist()
        phases = ["import_s", "start_s", "step_s", "end_s", "query_s"]
        labels = ["Import", "Init (start)", "Steps", "Teardown (end)", "Query"]
        comp = plot_df["compute_s"].fillna(0.0).to_numpy(dtype=float)
        ovh = sum(plot_df[c].fillna(0.0).to_numpy(dtype=float) for c in phases)
        fig, (a1, a2) = plt.subplots(
            1,
            2,
            figsize=(13, max(3.5, 0.42 * len(trackers) + 1)),
            sharey=True,
            gridspec_kw={"width_ratios": [1, 1.1]},
        )
        a1.barh(trackers, comp, color="#BBBBBB", label="Compute (pipeline work)", height=0.72, edgecolor="white")
        a1.barh(trackers, ovh, left=comp, color="#E45756", label="Tracker overhead", height=0.72, edgecolor="white")
        for y, (c, o) in enumerate(zip(comp, ovh)):
            a1.text(
                c + o + (comp + ovh).max() * 0.01,
                y,
                f"{c + o:.1f}s  (+{100 * o / max(c + o, 1e-9):.2f}%)",
                va="center",
                fontsize=8,
                color="#444444",
            )
        a1.set_xlim(0, (comp + ovh).max() * 1.35)
        a1.set_xlabel("Wall time (s)")
        a1.set_title("Compute vs. tracker overhead")
        a1.legend(loc="lower left", fontsize=8.5)
        a1.grid(axis="x", linestyle="--")

        left = np.zeros(len(trackers))
        for c, lab, color in zip(phases, labels, PHASE_COLORS):
            v = plot_df[c].fillna(0.0).to_numpy(dtype=float)
            a2.barh(trackers, v, left=left, label=lab, color=color, edgecolor="white", linewidth=0.6, height=0.72)
            left += v
        for y, tot in enumerate(left):
            a2.text(tot + left.max() * 0.01, y, f"{tot:.2f}s", va="center", fontsize=8, color="#444444")
        a2.set_xlim(0, left.max() * 1.15)
        a2.set_xlabel("Tracker time only (s)")
        a2.set_title("Tracker phase breakdown")
        a2.legend(loc="lower right", ncol=2, fontsize=8.5)
        a2.grid(axis="x", linestyle="--")
        _save(fig, out_dir, "lifecycle_overhead_stacked")

    with plt.rc_context(SCATTER_STYLE):
        # 2. Storage vs. net wall-time overhead
        sub = df.dropna(subset=["storage_kb", "overhead_vs_compute_s"]).copy()
        if not sub.empty:
            fig, ax = plt.subplots(figsize=(7.5, 5.2))
            for _, r in sub.iterrows():
                t = str(r["tracker"])
                ax.scatter(
                    r["overhead_vs_compute_s"],
                    r["storage_kb"],
                    s=120,
                    color=col[t],
                    edgecolor="white",
                    linewidth=0.9,
                    zorder=3,
                )
                pos = (7, 6) if t not in ["pachyderm", "polyaxon", "neptune"] else (7, -7)
                ax.annotate(
                    t,
                    (r["overhead_vs_compute_s"], r["storage_kb"]),
                    xytext=pos,
                    textcoords="offset points",
                    fontsize=10.5,
                )
            ax.set_yscale("log")
            ax.set_xscale("log")  # wide range: log x keeps small trackers readable
            ax.set_xlabel("Net overhead: wall_s − compute_s (s, log)")
            ax.set_ylabel("Storage footprint (KB, log)")
            ax.grid(True, which="major", linestyle="--")
            ax.text(
                0.02,
                0.03,
                "lower-left is better",
                transform=ax.transAxes,
                fontsize=9.5,
                color="#888888",
                style="italic",
            )
            _save(fig, out_dir, "storage_vs_overhead")

    with plt.rc_context(STYLE):
        # 3. Edge & node recall
        lin = df.dropna(subset=["edge_recall"]).sort_values(
            by=["edge_recall", "node_recall", "tracker"], ascending=[False, False, True]
        ).copy()
        if not lin.empty:
            x = np.arange(len(lin))
            w = 0.38
            fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(lin) + 2), 4.6))
            b1 = ax.bar(x - w / 2, lin["edge_recall"].astype(float), w, label="Edge recall", color="#4C78A8")
            bars = [b1]
            if "node_recall" in lin.columns and lin["node_recall"].notna().any():
                bars.append(
                    ax.bar(x + w / 2, lin["node_recall"].fillna(0.0).astype(float), w, label="Node recall", color="#F58518")
                )
            for b in bars:
                ax.bar_label(b, fmt="%.2f", fontsize=7.5, padding=2)
            tl = [
                f"{r['tracker']}\n({r['edges_source']})" if pd.notna(r.get("edges_source")) else str(r["tracker"])
                for _, r in lin.iterrows()
            ]
            ax.set_xticks(x)
            ax.set_xticklabels(tl, rotation=35, ha="right", fontsize=8.5)
            ax.set_ylim(0, 1.15)
            ax.set_ylabel("Recall")
            ax.legend(loc="upper right", ncol=2)
            ax.grid(axis="y", linestyle="--")
            _save(fig, out_dir, "lineage_recall_summary")

    print(f"Saved CIFAR-100 plots to: {out_dir}")