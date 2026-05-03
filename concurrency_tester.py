"""Concurrency stress tests for pgvector and FAISS engines."""

from __future__ import annotations

import random
import threading
import time
from typing import Dict, List

import numpy as np

from faiss_engine import query_index
from pgvector_engine import connect, query_exact, query_hnsw


def worker_pgvector(
    conn_string,
    table_name,
    query_vectors,
    top_k,
    mode,
    queries_per_client,
    results_list,
    lock,
    barrier,
):
    conn = connect(conn_string)
    try:
        barrier.wait()
        start = time.perf_counter()
        for i in range(queries_per_client):
            q = query_vectors[i % len(query_vectors)]
            if mode == "exact":
                query_exact(conn, table_name, q.tolist(), top_k)
            else:
                query_hnsw(conn, table_name, q.tolist(), top_k)
        latency_ms = (time.perf_counter() - start) * 1000.0 / float(queries_per_client)
        with lock:
            results_list.append(latency_ms)
    finally:
        conn.close()


def worker_faiss(index, query_vectors, top_k, nprobe, queries_per_client, results_list, lock, barrier):
    barrier.wait()
    start = time.perf_counter()
    for i in range(queries_per_client):
        q = query_vectors[i % len(query_vectors)]
        query_index(index, q[None, :], top_k=top_k, nprobe=nprobe)
    latency_ms = (time.perf_counter() - start) * 1000.0 / float(queries_per_client)
    with lock:
        results_list.append(latency_ms)


def run_concurrent_benchmark(
    engine_name,
    num_clients,
    query_embeddings: np.ndarray,
    engine_params: Dict,
    queries_per_client: int = 20,
):
    latencies: List[float] = []
    lock = threading.Lock()
    barrier = threading.Barrier(num_clients)
    threads = []

    start_wall = time.perf_counter()
    for _ in range(num_clients):
        picks = [query_embeddings[random.randrange(len(query_embeddings))] for _ in range(queries_per_client)]
        q_batch = np.array(picks, dtype=np.float32)
        if engine_name.startswith("pgvector"):
            thread = threading.Thread(
                target=worker_pgvector,
                args=(
                    engine_params["conn_string"],
                    engine_params["table_name"],
                    q_batch,
                    engine_params["top_k"],
                    engine_params["mode"],
                    queries_per_client,
                    latencies,
                    lock,
                    barrier,
                ),
                daemon=True,
            )
        else:
            thread = threading.Thread(
                target=worker_faiss,
                args=(
                    engine_params["index"],
                    q_batch,
                    engine_params["top_k"],
                    engine_params.get("nprobe", 10),
                    queries_per_client,
                    latencies,
                    lock,
                    barrier,
                ),
                daemon=True,
            )
        threads.append(thread)
        thread.start()

    for t in threads:
        t.join()
    wall_elapsed = time.perf_counter() - start_wall

    arr = np.array(latencies, dtype=np.float64)
    return {
        "engine": engine_name,
        "num_clients": num_clients,
        "queries_per_client": queries_per_client,
        "mean_latency_ms": float(np.mean(arr)) if len(arr) else 0.0,
        "p95_latency_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
        "p99_latency_ms": float(np.percentile(arr, 99)) if len(arr) else 0.0,
        "throughput_qps": float((len(arr) * queries_per_client) / wall_elapsed) if wall_elapsed > 0 else 0.0,
    }


def benchmark_concurrency_all_levels(
    levels,
    query_embeddings,
    pg_conn_string,
    faiss_indexes,
    table_name,
    top_k,
    queries_per_client: int = 20,
    dataset_size: int | None = None,
):
    results = []
    for num_clients in levels:
        results.append(
            run_concurrent_benchmark(
                "pgvector-exact",
                num_clients,
                query_embeddings,
                {
                    "conn_string": pg_conn_string,
                    "table_name": table_name,
                    "top_k": top_k,
                    "mode": "exact",
                },
                queries_per_client=queries_per_client,
            )
        )
        results.append(
            run_concurrent_benchmark(
                "pgvector-hnsw",
                num_clients,
                query_embeddings,
                {
                    "conn_string": pg_conn_string,
                    "table_name": table_name,
                    "top_k": top_k,
                    "mode": "hnsw",
                },
                queries_per_client=queries_per_client,
            )
        )
        results.append(
            run_concurrent_benchmark(
                "faiss-ivf",
                num_clients,
                query_embeddings,
                {
                    "index": faiss_indexes["ivf"],
                    "top_k": top_k,
                    "nprobe": 10,
                },
                queries_per_client=queries_per_client,
            )
        )
        results.append(
            run_concurrent_benchmark(
                "faiss-hnsw",
                num_clients,
                query_embeddings,
                {
                    "index": faiss_indexes["hnsw"],
                    "top_k": top_k,
                    "nprobe": 10,
                },
                queries_per_client=queries_per_client,
            )
        )
    if dataset_size is not None:
        for row in results:
            row["dataset_size"] = dataset_size
    return results
