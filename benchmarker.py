"""Benchmark computations for recall and throughput."""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from faiss_engine import query_index
from pgvector_engine import query_exact, query_hnsw


def compute_ground_truth(embeddings: np.ndarray, query_embeddings: np.ndarray, top_k: int) -> np.ndarray:
    scores = query_embeddings @ embeddings.T
    idx = np.argpartition(-scores, kth=top_k - 1, axis=1)[:, :top_k]
    row_indices = np.arange(scores.shape[0])[:, None]
    row_scores = scores[row_indices, idx]
    order = np.argsort(-row_scores, axis=1)
    return idx[row_indices, order]


def compute_recall_at_k(retrieved_ids: np.ndarray, ground_truth_ids: np.ndarray, k: int) -> float:
    recalls: List[float] = []
    for got, truth in zip(retrieved_ids[:, :k], ground_truth_ids[:, :k], strict=True):
        recalls.append(len(set(got.tolist()) & set(truth.tolist())) / float(k))
    return float(np.mean(recalls)) if recalls else 0.0


def measure_qps_pgvector(conn, table_name: str, query_embeddings: np.ndarray, top_k: int, mode: str):
    fn = query_exact if mode == "exact" else query_hnsw
    start = time.perf_counter()
    for q in query_embeddings:
        fn(conn, table_name, q.tolist(), top_k)
    elapsed = time.perf_counter() - start
    return len(query_embeddings) / elapsed if elapsed > 0 else 0.0


def measure_qps_faiss(index, query_embeddings: np.ndarray, top_k: int, nprobe: int = 10, batch_size: int = 256):
    start = time.perf_counter()
    for i in range(0, len(query_embeddings), batch_size):
        batch = query_embeddings[i : i + batch_size]
        query_index(index, batch, top_k=top_k, nprobe=nprobe)
    elapsed = time.perf_counter() - start
    return len(query_embeddings) / elapsed if elapsed > 0 else 0.0


def run_full_benchmark(
    dataset_size: int,
    corpus_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    pg_conn,
    table_name: str,
    faiss_ivf,
    faiss_hnsw,
    build_metrics: Dict[str, float],
    memory_metrics: Dict[str, int],
    top_k: int,
) -> Dict:
    gt = compute_ground_truth(corpus_embeddings, query_embeddings, top_k)

    pg_exact_results = np.array(
        [[row[0] - 1 for row in query_exact(pg_conn, table_name, q.tolist(), top_k)] for q in query_embeddings]
    )
    pg_hnsw_results = np.array(
        [[row[0] - 1 for row in query_hnsw(pg_conn, table_name, q.tolist(), top_k)] for q in query_embeddings]
    )

    _, ivf_ids = query_index(faiss_ivf, query_embeddings, top_k=top_k, nprobe=10)
    _, hnsw_ids = query_index(faiss_hnsw, query_embeddings, top_k=top_k, nprobe=10)

    return {
        "dataset_size": dataset_size,
        "pgvector_exact_recall": compute_recall_at_k(pg_exact_results, gt, top_k),
        "pgvector_exact_qps": measure_qps_pgvector(pg_conn, table_name, query_embeddings, top_k, mode="exact"),
        "pgvector_hnsw_recall": compute_recall_at_k(pg_hnsw_results, gt, top_k),
        "pgvector_hnsw_qps": measure_qps_pgvector(pg_conn, table_name, query_embeddings, top_k, mode="hnsw"),
        "faiss_ivf_recall": compute_recall_at_k(ivf_ids, gt, top_k),
        "faiss_ivf_qps": measure_qps_faiss(faiss_ivf, query_embeddings, top_k, nprobe=10),
        "faiss_hnsw_recall": compute_recall_at_k(hnsw_ids, gt, top_k),
        "faiss_hnsw_qps": measure_qps_faiss(faiss_hnsw, query_embeddings, top_k, nprobe=10),
        "pgvector_hnsw_build_time_seconds": build_metrics.get("pgvector_hnsw", 0.0),
        "pgvector_exact_build_time_seconds": build_metrics.get("pgvector_exact", 0.0),
        "faiss_ivf_build_time_seconds": build_metrics.get("faiss_ivf", 0.0),
        "faiss_hnsw_build_time_seconds": build_metrics.get("faiss_hnsw", 0.0),
        "pgvector_exact_memory_bytes": memory_metrics.get("pgvector_exact", 0),
        "pgvector_hnsw_index_memory_bytes": memory_metrics.get("pgvector_hnsw_index", 0),
        "pgvector_hnsw_total_memory_bytes": memory_metrics.get("pgvector_hnsw_total", 0),
        "faiss_ivf_memory_bytes": memory_metrics.get("faiss_ivf", 0),
        "faiss_hnsw_memory_bytes": memory_metrics.get("faiss_hnsw", 0),
    }


def benchmark_all_sizes(sizes, runner_fn):
    results = []
    for size in sizes:
        results.append(runner_fn(size))
    return results
