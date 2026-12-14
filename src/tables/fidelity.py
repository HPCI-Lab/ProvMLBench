#!/usr/bin/env python3
"""Generate LaTeX fidelity table (tab:fidelity) from results_fidelity/*.json."""
import argparse
import json
import math
from pathlib import Path

COLUMNS = [
    ("readback", "Readback"),
    ("store", "Store"),
    ("attr_value", "Attr. value"),
    ("attr_type", "Attr. type"),
    ("abort", "Abort"),
    ("crash", "Crash"),
    ("multiproc", "Multiproc"),
]

DISPLAY_NAMES = {
    "aim": "Aim",
    "mlflow": "MLflow",
    "flowcept": "Flowcept",
    "sacred": "Sacred",
    "dvclive": "DVCLive",
    "yprov4ml": "yProv4ML",
    "clearml": "ClearML",
    "neptune": "Neptune",
    "wandb": r"W\&B",
    "zenml": "ZenML",
    "jfrogml": "JFrogML",
    "flyte": "Flyte",
    "pachyderm": "Pachyderm",
    "polyaxon": "Polyaxon",
    "dlprov": "DLProv",
    "chapman": "Chapman",
}

DEFAULT_ORDER = [
    "aim",
    "mlflow",
    "flowcept",
    "sacred",
    "dvclive",
    "yprov4ml",
    "clearml",
    "neptune",
    "wandb",
    "zenml",
    "jfrogml",
    "flyte",
    "pachyderm",
    "polyaxon",
]

DEFAULT_COMMENTED = {"jfrogml", "flyte", "pachyderm", "polyaxon"}


def fmt_cell(entry: dict | None) -> str:
    if not entry:
        return "n/e"
    status = entry.get("status")
    if status == "not_supported":
        return "n/s"
    if status == "not_evaluated":
        return "n/e"
    if status == "error":
        return "err"
    val = entry.get("value")
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/e"
    val = float(val)
    if val in (0.0, 1.0):
        return f"{val:.1f}"
    # Preserve exact decimals like 0.25 or 0.375 without trailing zeros
    return f"{val:.3f}".rstrip("0").rstrip(".")


def build_table(
    results_dir: Path,
    order: list[str],
    commented: set[str],
    sort_by_score: bool = False,
) -> str:
    records = {}
    for p in sorted(results_dir.glob("*.json")):
        data = json.loads(p.read_text())
        records[data.get("tracker", p.stem)] = data

    trackers = [t for t in order if t in records] + [
        t for t in sorted(records) if t not in order
    ]

    if sort_by_score:
        active = [t for t in trackers if t not in commented]
        inactive = [t for t in trackers if t in commented]

        def score_key(t: str):
            s = records[t].get("fidelity_score")
            s_val = -1.0 if s is None or (isinstance(s, float) and math.isnan(s)) else float(s)
            n_ok = sum(
                1
                for k, _ in COLUMNS
                if records[t].get("levels", {}).get(k, {}).get("status") == "ok"
            )
            return (-s_val, -n_ok, order.index(t) if t in order else 999)

        trackers = sorted(active, key=score_key) + inactive

    name_width = max(
        (len(DISPLAY_NAMES.get(t, t)) for t in trackers), default=10
    )

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Per-level lineage fidelity scores. n/s: not supported or not applicable; n/e: not evaluated (unreadable offline).}",
        r"  \label{tab:fidelity}",
        r"  \begin{tabular}{l" + "c" * len(COLUMNS) + "}",
        r"    \toprule",
        "    Tracker & " + " & ".join(label for _, label in COLUMNS) + r" \\",
        r"    \midrule",
    ]

    for t in trackers:
        levels = records[t].get("levels", {})
        label = DISPLAY_NAMES.get(t, t).ljust(name_width)
        cells = " & ".join(f"{fmt_cell(levels.get(k)):<4}" for k, _ in COLUMNS)
        prefix = "    % " if t in commented else "    "
        lines.append(f"{prefix}{label} & {cells} \\\\")

    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results_fidelity"))
    ap.add_argument("--out", type=Path, default=None, help="Optional output .tex path")
    ap.add_argument(
        "--comment",
        default="jfrogml,flyte,pachyderm,polyaxon",
        help="Comma-separated trackers to comment out (empty string for none)",
    )
    ap.add_argument(
        "--sort",
        action="store_true",
        help="Sort active rows by descending fidelity_score instead of fixed order",
    )
    args = ap.parse_args()

    commented = {x.strip() for x in args.comment.split(",") if x.strip()}
    tex = build_table(args.dir, DEFAULT_ORDER, commented, sort_by_score=args.sort)
    if args.out:
        args.out.write_text(tex + "\n")
    else:
        print(tex)


if __name__ == "__main__":
    main()