# Vector Similarity Benchmark: pgvector vs FAISS

Benchmark project comparing PostgreSQL `pgvector` and FAISS for dense vector similarity search with sentence embeddings.

## Objective

Benchmark `pgvector` (exact + HNSW ANN) against FAISS (`IVF_FLAT`, `HNSW`) on:

- recall@10
- queries per second (QPS)
- index build time
- memory footprint
- concurrency behavior (5 and 10 clients)

## What This Project Runs End-to-End

- Downloads and cleans a sentence corpus (Wikipedia preferred; fallback sources enabled in code)
- Generates `sentence-transformers/all-MiniLM-L6-v2` embeddings (`384` dimensions)
- Builds and benchmarks:
  - `pgvector-exact` (sequential exact cosine search)
  - `pgvector-hnsw`
  - `faiss-ivf`
  - `faiss-hnsw`
- Computes recall@10 with brute-force ground truth
- Benchmarks each dataset tier (`10K`, `100K`, `500K`)
- Runs concurrency tests per dataset size at 5 and 10 parallel clients
- Exports CSV metrics + PNG plots

## Project Structure

- `config.py` - central config values
- `data_pipeline.py` - corpus download + preprocessing
- `embedding_generator.py` - model loading, encoding, cache
- `pgvector_engine.py` - PostgreSQL schema/index/query helpers
- `faiss_engine.py` - FAISS index build/query helpers
- `benchmarker.py` - recall/QPS benchmark logic
- `concurrency_tester.py` - threaded concurrency benchmark
- `metrics_collector.py` - metrics tables + CSV export
- `plotter.py` - plotting utilities
- `main.py` - end-to-end pipeline orchestration

## Prerequisites

- Python `3.10+` recommended
- PostgreSQL `14+` recommended
- `pgvector` extension installed on PostgreSQL server

## 1) Clone and enter project

```bash
git clone <your-repo-url>
cd vector_search_benchmark
```

## 2) Create Python environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) PostgreSQL + pgvector setup

### macOS (Homebrew example)

```bash
brew install postgresql pgvector
brew services start postgresql
```

If your local PostgreSQL package does not include pgvector automatically, install the extension package matching your PostgreSQL version.

### Ubuntu/Debian (example)

```bash
sudo apt update
sudo apt install postgresql postgresql-contrib
# pgvector package name may vary by distro/PG version
```

### Create Database and Enable Extension

```sql
CREATE DATABASE vector_benchmark;
```

Connect to `vector_benchmark` and run:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Verify extension:

```sql
\dx
```

Look for `vector` in the extension list.

## 4) Configure connection string

Use either:

- Edit `PG_CONNECTION_STRING` in `config.py`, or
- Pass runtime override:

```bash
--pg-conn "postgresql://USER:PASSWORD@HOST:5432/vector_benchmark"
```

Default in project:

```text
postgresql://postgres:postgres@localhost:5432/vector_benchmark
```

## 5) Run benchmark end-to-end

```bash
python main.py --sizes 10000 100000 500000 --output-dir ./results
```

This command performs the full workflow:

1. Download/prepare sentence corpus
2. Generate or load cached embeddings
3. Load vectors into PostgreSQL
4. Build pgvector + FAISS indexes
5. Run recall/QPS benchmarks
6. Run concurrency benchmarks per dataset size
7. Save metrics and plots

Useful flags:

- `--sizes` to run a subset (for example `--sizes 10000`)
- `--pg-conn` to override DB connection string
- `--output-dir` to choose export folder

Note: embeddings are cached automatically under `--output-dir` and reused when cache files exist.

## 6) Quick sanity run (small)

```bash
python main.py --sizes 10000 --output-dir ./results_smoke
```

## Outputs

### CSV files

- `results/recall_qps_metrics.csv`
- `results/build_metrics.csv`
- `results/concurrency_metrics.csv`

Key columns:

- `recall_qps_metrics.csv`: `engine`, `dataset_size`, `recall_at_10`, `qps`
- `build_metrics.csv`: `engine`, `dataset_size`, `build_time_seconds`, `memory_mb`
- `concurrency_metrics.csv`: `dataset_size`, `engine`, `num_clients`, `queries_per_client`, latency and throughput metrics

### Plot PNG files

- `results/recall_vs_dataset_size.png`
- `results/qps_vs_dataset_size.png`
- `results/build_time_comparison.png`
- `results/memory_footprint.png`
- `results/recall_qps_tradeoff.png`
- `results/concurrency_latency.png`
- `results/concurrency_throughput.png`

## Memory accounting details

- `pgvector-exact` memory: PostgreSQL table heap size.
- `pgvector-hnsw` memory: PostgreSQL HNSW index relation size.
- FAISS memory: max of serialized index bytes and process RSS delta during index build.

## Notes and Troubleshooting

- First run can take time due to dataset/model download and embedding generation.
- If NLTK tokenizer errors appear, run:
  ```bash
  python -c "import nltk; nltk.download('punkt')"
  ```
- If FAISS installation fails on your platform, try a clean virtual environment and updated `pip`.
- If PostgreSQL connection fails, test with:
  ```bash
  psql "postgresql://USER:PASSWORD@HOST:5432/vector_benchmark"
  ```
- Large dataset tiers (`100K`, `500K`) may require significant RAM and runtime.
- Concurrency defaults are in `config.py`:
  - `CONCURRENCY_LEVELS = [5, 10]`
  - `CONCURRENCY_QUERIES_PER_CLIENT = 20`

## License

Add your preferred license for distribution/use.
