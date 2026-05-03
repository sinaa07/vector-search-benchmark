"""FAISS index creation and querying utilities."""

from __future__ import annotations

import time
from typing import Dict

import faiss
import numpy as np
import psutil


def build_ivf_flat_index(embeddings: np.ndarray, nlist: int):
    d = embeddings.shape[1]
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    start = time.perf_counter()
    index.train(embeddings)
    index.add(embeddings)
    elapsed = time.perf_counter() - start
    return index, elapsed


def build_hnsw_index(embeddings: np.ndarray, M: int, ef_construction: int):
    d = embeddings.shape[1]
    index = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    start = time.perf_counter()
    index.add(embeddings)
    elapsed = time.perf_counter() - start
    return index, elapsed


def save_index(index, filepath: str) -> None:
    faiss.write_index(index, filepath)


def load_index(filepath: str):
    return faiss.read_index(filepath)


def query_index(index, query_vectors: np.ndarray, top_k: int, nprobe: int = 10):
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe
    distances, indices = index.search(query_vectors.astype(np.float32, copy=False), top_k)
    return distances, indices


def get_index_memory_bytes(index) -> int:
    # Serialized size is a close proxy of in-memory index footprint and
    # significantly more reliable than rough dimensionality formulas.
    try:
        serialized = faiss.serialize_index(index)
        return int(serialized.nbytes)
    except Exception:
        if hasattr(index, "d") and hasattr(index, "ntotal"):
            return int(index.d * index.ntotal * 4)
        return 0


def measure_build_time_and_memory(embeddings: np.ndarray, index_type: str, params: Dict):
    process = psutil.Process()
    before = process.memory_info().rss
    if index_type == "ivf_flat":
        index, build_time = build_ivf_flat_index(embeddings, params.get("nlist", 100))
    elif index_type == "hnsw":
        index, build_time = build_hnsw_index(
            embeddings,
            M=params.get("M", 32),
            ef_construction=params.get("ef_construction", 200),
        )
    else:
        raise ValueError(f"Unsupported index_type: {index_type}")
    after = process.memory_info().rss
    serialized_bytes = get_index_memory_bytes(index)
    rss_delta_bytes = max(after - before, 0)
    memory_bytes = max(serialized_bytes, rss_delta_bytes)
    return {
        "index_object": index,
        "build_time_seconds": build_time,
        "memory_bytes": int(memory_bytes),
        "serialized_index_bytes": int(serialized_bytes),
        "rss_delta_bytes": int(rss_delta_bytes),
    }
