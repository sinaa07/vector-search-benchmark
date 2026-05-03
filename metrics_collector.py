"""Metric aggregation, display, and export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from tabulate import tabulate


def collect_build_metrics(benchmark_results: List[Dict]) -> pd.DataFrame:
    rows = []
    for r in benchmark_results:
        size = r["dataset_size"]
        rows.extend(
            [
                {
                    "engine": "pgvector-exact",
                    "dataset_size": size,
                    "build_time_seconds": r.get("pgvector_exact_build_time_seconds", 0.0),
                    "memory_mb": r.get("pgvector_exact_memory_bytes", 0) / (1024 * 1024),
                },
                {
                    "engine": "pgvector-hnsw",
                    "dataset_size": size,
                    "build_time_seconds": r.get("pgvector_hnsw_build_time_seconds", 0.0),
                    "memory_mb": r.get("pgvector_hnsw_index_memory_bytes", 0) / (1024 * 1024),
                },
                {
                    "engine": "faiss-ivf",
                    "dataset_size": size,
                    "build_time_seconds": r.get("faiss_ivf_build_time_seconds", 0.0),
                    "memory_mb": r.get("faiss_ivf_memory_bytes", 0) / (1024 * 1024),
                },
                {
                    "engine": "faiss-hnsw",
                    "dataset_size": size,
                    "build_time_seconds": r.get("faiss_hnsw_build_time_seconds", 0.0),
                    "memory_mb": r.get("faiss_hnsw_memory_bytes", 0) / (1024 * 1024),
                },
            ]
        )
    return pd.DataFrame(rows)


def collect_recall_qps_metrics(benchmark_results: List[Dict]) -> pd.DataFrame:
    rows = []
    for r in benchmark_results:
        size = r["dataset_size"]
        rows.extend(
            [
                {
                    "engine": "pgvector-exact",
                    "dataset_size": size,
                    "recall_at_10": r.get("pgvector_exact_recall", 0.0),
                    "qps": r.get("pgvector_exact_qps", 0.0),
                },
                {
                    "engine": "pgvector-hnsw",
                    "dataset_size": size,
                    "recall_at_10": r.get("pgvector_hnsw_recall", 0.0),
                    "qps": r.get("pgvector_hnsw_qps", 0.0),
                },
                {
                    "engine": "faiss-ivf",
                    "dataset_size": size,
                    "recall_at_10": r.get("faiss_ivf_recall", 0.0),
                    "qps": r.get("faiss_ivf_qps", 0.0),
                },
                {
                    "engine": "faiss-hnsw",
                    "dataset_size": size,
                    "recall_at_10": r.get("faiss_hnsw_recall", 0.0),
                    "qps": r.get("faiss_hnsw_qps", 0.0),
                },
            ]
        )
    return pd.DataFrame(rows)


def collect_concurrency_metrics(concurrency_results: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(concurrency_results)[
        ["dataset_size", "engine", "num_clients", "queries_per_client", "mean_latency_ms", "p95_latency_ms", "throughput_qps"]
    ]


def save_all_metrics_to_csv(output_dir: str | Path, metrics: Dict[str, pd.DataFrame]) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics["recall_qps"].to_csv(out / "recall_qps_metrics.csv", index=False)
    metrics["build"].to_csv(out / "build_metrics.csv", index=False)
    metrics["concurrency"].to_csv(out / "concurrency_metrics.csv", index=False)


def print_summary_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n{title}")
    print(tabulate(df, headers="keys", tablefmt="grid", showindex=False))


def build_all_metric_frames(
    benchmark_results: List[Dict], concurrency_results: List[Dict]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    recall_qps = collect_recall_qps_metrics(benchmark_results)
    build = collect_build_metrics(benchmark_results)
    concurrency = collect_concurrency_metrics(concurrency_results)
    return recall_qps, build, concurrency
