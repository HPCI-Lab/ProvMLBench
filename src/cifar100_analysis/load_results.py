import glob
import json
import os
from typing import Any, Dict, List
import pandas as pd


def load_cifar100_records(results_dir: str, pipeline_filter: str = "cifar100") -> List[Dict[str, Any]]:
    pattern = os.path.join(results_dir, "**", "*.json")
    files = sorted(glob.glob(pattern, recursive=True))
    records: List[Dict[str, Any]] = []

    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[WARN] Skipping unreadable JSON {path}: {exc}")
            continue

        if not isinstance(data, dict) or "tracker" not in data:
            continue

        if pipeline_filter and data.get("pipeline") != pipeline_filter:
            continue

        report = data.get("report") or {}
        wall_s = float(data.get("wall_s") or 0.0)
        compute_s = float(data.get("compute_s") or 0.0)
        import_s = float(data.get("import_s") or 0.0)
        start_s = float(data.get("start_s") or 0.0)
        step_s = float(data.get("step_s") or 0.0)
        end_s = float(data.get("end_s") or 0.0)
        query_s = float(data.get("query_s") or 0.0)
        export_s = float(data.get("export_s") or 0.0)

        lifecycle_tracker_s = import_s + start_s + step_s + end_s
        overhead_vs_compute_s = wall_s - compute_s
        overhead_pct_of_compute = (
            (overhead_vs_compute_s / compute_s) * 100.0 if compute_s > 0 else None
        )

        storage_b = data.get("storage_b")
        rss_peak_b = data.get("rss_peak_b")

        records.append({
            "file": os.path.relpath(path, results_dir),
            "tracker": data.get("tracker"),
            "pipeline": data.get("pipeline"),
            "offline": data.get("offline"),
            "n_steps": data.get("n_steps"),
            "edges_source": data.get("edges_source"),
            "edge_recall": data.get("edge_recall"),
            "node_recall": data.get("node_recall"),
            "false_links": data.get("false_links"),
            "wall_s": wall_s,
            "compute_s": compute_s,
            "overhead_vs_compute_s": overhead_vs_compute_s,
            "overhead_pct_of_compute": overhead_pct_of_compute,
            "lifecycle_tracker_s": lifecycle_tracker_s,
            "import_s": import_s,
            "start_s": start_s,
            "first_step_s": data.get("first_step_s"),
            "step_s": step_s,
            "step_median_ms": data.get("step_median_ms"),
            "end_s": end_s,
            "query_s": query_s,
            "export_s": export_s,
            "exported": data.get("exported"),
            "storage_b": storage_b,
            "storage_kb": (float(storage_b) / 1024.0) if storage_b is not None else None,
            "storage_mb": (float(storage_b) / (1024.0 ** 2)) if storage_b is not None else None,
            "rss_peak_b": rss_peak_b,
            "rss_peak_gb": (float(rss_peak_b) / (1024.0 ** 3)) if rss_peak_b is not None else None,
            "cpu_s": data.get("cpu_s"),
            "cpu_util": data.get("cpu_util"),
            "loc": data.get("loc"),
            "streams_online": data.get("streams_online"),
            "w3c_prov_declared": data.get("w3c_prov_declared"),
            "ro_crate_declared": data.get("ro_crate_declared"),
            "openlineage_declared": data.get("openlineage_declared"),
            "w3c_prov": data.get("w3c_prov"),
            "ro_crate": data.get("ro_crate"),
            "openlineage": data.get("openlineage"),
            "compliance_files_scanned": data.get("compliance_files_scanned"),
            "test_acc": report.get("test_acc"),
            "test_loss": report.get("test_loss"),
            "val_selective_acc": report.get("val_selective_acc"),
            "params": report.get("params"),
        })

    return records


def to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(by=["overhead_vs_compute_s", "tracker"], ascending=[True, True]).reset_index(drop=True)
    return df


def check_workload_consistency(df: pd.DataFrame) -> None:
    if df.empty:
        print("[WARN] No CIFAR-100 records found.")
        return

    unique_steps = df["n_steps"].dropna().unique().tolist()
    unique_acc = df["test_acc"].dropna().round(6).unique().tolist()
    print("=== CIFAR-100 Workload Consistency Check ===")
    print(f"Trackers loaded: {len(df)} ({', '.join(df['tracker'].astype(str))})")
    print(f"Observed n_steps values: {unique_steps}")
    print(f"Observed test_acc values (rounded 6dp): {unique_acc}")

    compute_min = df["compute_s"].min()
    compute_max = df["compute_s"].max()
    print(f"compute_s range: {compute_min:.3f}s .. {compute_max:.3f}s")
    if compute_max - compute_min > 1.0:
        print("[NOTE] compute_s varies by >1s across runs; inspect hardware/background contention.")