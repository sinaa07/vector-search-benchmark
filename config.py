"""Central configuration for vector search benchmarks."""

from pathlib import Path


DATASET_SIZES = [10_000, 100_000, 500_000]
EMBEDDING_DIM = 384
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Override at runtime with --pg-conn if needed.
PG_CONNECTION_STRING = "postgresql://aarushi@localhost:5432/vector_benchmark"

FAISS_INDEX_DIR = str(Path("./faiss_indexes").resolve())
TOP_K = 10
CONCURRENCY_LEVELS = [5, 10]
CONCURRENCY_QUERIES_PER_CLIENT = 20
BENCHMARK_QUERY_COUNT = 500

# FAISS IVF settings
IVF_NLIST = 100

# FAISS HNSW settings
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200

# pgvector HNSW settings
PGVECTOR_HNSW_M = 32
PGVECTOR_HNSW_EF_CONSTRUCTION = 200
