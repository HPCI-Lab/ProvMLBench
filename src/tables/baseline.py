#!/usr/bin/env python3
"""Generate LaTeX baseline performance table (tab:hundred) with mean +- spread from baseline_runs."""
import argparse
import json
import math
import statistics
from pathlib import Path

DEFAULT_ORDER = [
    "none",
    "zenml",
    "sacred",
    "dvclive",
    "flowcept",
    "neptune",
    "yprov4ml",
    "clearml",
    "aim",
    "mlflow",
    "wandb",
    "chapman",
    "pachyderm",
    "flyte",
    "jfrogml",
    "polyaxon",
]

DEFAULT_COMMENTED = {"pachyderm", "flyte", "jfrogml", "polyaxon"}


def _num(d: dict, *keys: str) -> float | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
    return None


def extract_metrics(data: dict) -> dict[str, float] | None:
    """Extract step_ms, init_s, teardown_s, and storage_bytes from results.json."""
    step_ms = _num(data, "step_median_ms", "step_ms", "mean_step_ms")
    if step_ms is None:
        step_s = _num(data, "step_s")
        if step_s is not None:
            step_ms = step_s * 1000.0

    init_s = _num(data, "start_s", "init_s")
    teardown_s = _num(data, "end_s", "teardown_s")
    storage_b = _num(data, "storage_b", "storage_bytes")

    if None in (step_ms, init_s, teardown_s, storage_b):
        return None

    return {
        "step_ms": step_ms,
        "init_s": init_s,
        "teardown_s": teardown_s,
        "storage_b": storage_b,
    }


def collect_runs(baseline_dir: Path, n_steps: int | None = None) -> dict[str, list[dict[str, float]]]:
    grouped: dict[str, list[dict[str, float]]] = {}
    run_dirs = sorted(
        p for p in baseline_dir.iterdir() if p.is_dir() and p.name.startswith("run_")
    )
    for run_dir in run_dirs:
        for tracker_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            res_file = tracker_dir / "results.json"
            if not res_file.exists():
                continue
            data = json.loads(res_file.read_text())
            if n_steps is not None:
                run_steps = data.get("p_n_steps", data.get("n_steps"))
                if run_steps != n_steps:
                    continue
            tracker = str(data.get("tracker") or tracker_dir.name)
            parsed = extract_metrics(data)
            if parsed is not None:
                grouped.setdefault(tracker, []).append(parsed)
    return grouped


def _spread(values: list[float], mode: str) -> float:
    if len(values) < 2:
        return 0.0
    if mode == "var":
        return statistics.variance(values)
    sd = statistics.stdev(values)
    if mode == "sem":
        return sd / math.sqrt(len(values))
    return sd


def format_tracker_cell(tracker: str) -> str:
    if tracker == "none":
        return r"\texttt{none} (baseline)"
    return rf"\texttt{{{tracker}}}"


def build_table(
    baseline_dir: Path,
    order: list[str],
    commented: set[str],
    sort_by_step: bool = True,
    n_steps: int | None = None,
    spread_mode: str = "std",
) -> str:
    grouped = collect_runs(baseline_dir, n_steps=n_steps)
    summary: dict[str, dict[str, tuple[float, float]]] = {}
    for tracker, samples in grouped.items():
        summary[tracker] = {}
        for key in ("step_ms", "init_s", "teardown_s", "storage_b"):
            vals = [s[key] for s in samples]
            summary[tracker][key] = (statistics.fmean(vals), _spread(vals, spread_mode))

    known = [t for t in order if t in summary]
    extras = [t for t in sorted(summary) if t not in order]
    all_trackers = known + extras

    active = [t for t in all_trackers if t not in commented]
    inactive = [t for t in all_trackers if t in commented]

    if sort_by_step and active:
        baseline = active[:1] if "none" in active else []
        rest = [t for t in active if t != "none"]
        rest.sort(key=lambda t: summary[t]["step_ms"][0])
        active = baseline + rest

    ordered = active + inactive
    name_col_width = max(
        (len(format_tracker_cell(t)) for t in ordered), default=24
    )

    spread_label = {"std": "SD", "sem": "SEM", "var": "var"}[spread_mode]
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        rf"  \caption{{100-step synthetic run ($n_{{\text{{steps}}}}=100$, $\text{{fanin}}=1$, $\text{{work}}=5\text{{ ms}}$, $\text{{size}}=1000$, $\text{{metric\_every}}=5$, offline mode; mean $\pm$ {spread_label} across runs). \texttt{{none}} is the uninstrumented baseline.}}",
        r"  \label{tab:hundred}",
        r"  \begin{tabular}{l r r r r}",
        r"    \toprule",
        r"    Tracker & Step (ms) & Init (s) & Teardown (s) & Storage (B) \\",
        r"    \midrule",
    ]

    rows = []
    for t in ordered:
        s = summary[t]
        step_m, step_d = s["step_ms"]
        init_m, init_d = s["init_s"]
        tear_m, tear_d = s["teardown_s"]
        stor_m, stor_d = s["storage_b"]

        if spread_mode == "var":
            stor_cell = f"${round(stor_m):,} \\pm {stor_d:,.1f}$"
        else:
            stor_cell = f"${round(stor_m):,} \\pm {round(stor_d):,}$"

        rows.append((
            t in commented,
            format_tracker_cell(t),
            f"${step_m:.4f} \\pm {step_d:.4f}$",
            f"${init_m:.3f} \\pm {init_d:.3f}$",
            f"${tear_m:.3f} \\pm {tear_d:.3f}$",
            stor_cell,
        ))

    col_w = [
        max((len(r[i]) for r in rows), default=6)
        for i in range(1, 6)
    ]
    for is_commented, lbl, c1, c2, c3, c4 in rows:
        prefix = "    % " if is_commented else "    "
        lines.append(
            f"{prefix}{lbl.ljust(max(name_col_width, col_w[0]))} & "
            f"{c1.rjust(col_w[1])} & "
            f"{c2.rjust(col_w[2])} & "
            f"{c3.rjust(col_w[3])} & "
            f"{c4.rjust(col_w[4])} \\\\"
        )

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("baseline_runs"))
    ap.add_argument("--out", type=Path, default=None, help="Optional output .tex path")
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional filter on p_n_steps / n_steps (e.g., 100)",
    )
    ap.add_argument(
        "--stat",
        choices=["std", "sem", "var"],
        default="std",
        help="Dispersion after +-: std (default), sem, or var (sample variance)",
    )
    ap.add_argument(
        "--comment",
        default="pachyderm,flyte,jfrogml,polyaxon",
        help="Comma-separated trackers to comment out (empty string for none)",
    )
    ap.add_argument(
        "--no-sort",
        action="store_true",
        help="Keep DEFAULT_ORDER instead of sorting active non-baseline rows by Step (ms)",
    )
    args = ap.parse_args()

    commented = {x.strip() for x in args.comment.split(",") if x.strip()}
    tex = build_table(
        args.dir,
        DEFAULT_ORDER,
        commented,
        sort_by_step=not args.no_sort,
        n_steps=args.steps,
        spread_mode=args.stat,
    )
    if args.out:
        args.out.write_text(tex + "\n")
    else:
        print(tex)


if __name__ == "__main__":
    main()