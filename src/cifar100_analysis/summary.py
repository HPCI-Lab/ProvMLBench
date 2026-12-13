import os
import pandas as pd


def build_summary_tables(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # 1. Runtime & Lifecycle Breakdown
    runtime_cols = [
        "tracker", "wall_s", "compute_s", "overhead_vs_compute_s",
        "overhead_pct_of_compute", "import_s", "start_s", "step_s",
        "step_median_ms", "end_s", "query_s"
    ]
    runtime_df = df[[c for c in runtime_cols if c in df.columns]].copy()

    # 2. Lineage Fidelity
    lineage_cols = [
        "tracker", "edges_source", "edge_recall", "node_recall", "false_links", "loc"
    ]
    lineage_df = df[[c for c in lineage_cols if c in df.columns]].sort_values(
        by=["edge_recall", "node_recall", "false_links"],
        ascending=[False, False, True],
        na_position="last",
    )

    # 3. Storage & System Footprint
    storage_cols = [
        "tracker", "storage_b", "storage_kb", "rss_peak_gb",
        "cpu_util", "compliance_files_scanned"
    ]
    storage_df = df[[c for c in storage_cols if c in df.columns]].sort_values(
        by="storage_b", ascending=True, na_position="last"
    )

    # 4. Standards Compliance (Declared vs Actual)
    comp_cols = [
        "tracker",
        "w3c_prov_declared", "w3c_prov",
        "ro_crate_declared", "ro_crate",
        "openlineage_declared", "openlineage",
    ]
    comp_df = df[[c for c in comp_cols if c in df.columns]].copy()

    runtime_df.to_csv(os.path.join(out_dir, "cifar100_runtime.csv"), index=False)
    lineage_df.to_csv(os.path.join(out_dir, "cifar100_lineage.csv"), index=False)
    storage_df.to_csv(os.path.join(out_dir, "cifar100_storage.csv"), index=False)
    comp_df.to_csv(os.path.join(out_dir, "cifar100_compliance.csv"), index=False)

    md_path = os.path.join(out_dir, "cifar100_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# CIFAR-100 Benchmark Summary\n\n")

        f.write("## 1. Runtime & Lifecycle Overhead\n\n")
        f.write(runtime_df.round(4).to_markdown(index=False))
        f.write("\n\n")

        f.write("## 2. Lineage Fidelity (Branching/Join DAG)\n\n")
        f.write(lineage_df.round(4).to_markdown(index=False))
        f.write("\n\n")

        f.write("## 3. Storage & Resource Footprint\n\n")
        f.write(storage_df.round(4).to_markdown(index=False))
        f.write("\n\n")

        f.write("## 4. Standards Compliance (Declared vs. Materialized)\n\n")
        f.write(comp_df.to_markdown(index=False))
        f.write("\n")

    print(f"Saved summary CSVs and Markdown tables to: {out_dir}")