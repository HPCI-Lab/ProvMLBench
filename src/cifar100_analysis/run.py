import argparse
import os
import sys
sys.path.append("./")
from src.cifar100_analysis.load_results import check_workload_consistency, load_cifar100_records, to_dataframe
from src.cifar100_analysis.plot import generate_plots
from src.cifar100_analysis.summary import build_summary_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CIFAR-100 provenance benchmark JSON outputs.")
    parser.add_argument("results_dir", help="Directory containing per-tracker JSON result files")
    parser.add_argument("--out-dir", default="cifar100_analysis_out", help="Output directory for tables and plots")
    parser.add_argument("--pipeline", default="cifar100", help="Pipeline name filter (default: cifar100)")
    args = parser.parse_args()

    records = load_cifar100_records(args.results_dir, pipeline_filter=args.pipeline)
    df = to_dataframe(records)

    check_workload_consistency(df)
    if df.empty:
        return

    tables_dir = os.path.join(args.out_dir, "tables")
    plots_dir = os.path.join(args.out_dir, "plots")

    build_summary_tables(df, tables_dir)
    generate_plots(df, plots_dir)


if __name__ == "__main__":
    main()