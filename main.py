"""Top-level benchmark pipeline for pgvector vs FAISS."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarker import run_full_benchmark
from config import (
    BENCHMARK_QUERY_COUNT,
    CONCURRENCY_LEVELS,
    CONCURRENCY_QUERIES_PER_CLIENT,
    DATASET_SIZES,
    FAISS_INDEX_DIR,
    IVF_NLIST,
    PG_CONNECTION_STRING,
    PGVECTOR_HNSW_EF_CONSTRUCTION,
    PGVECTOR_HNSW_M,
    TOP_K,
)
from concurrency_tester import benchmark_concurrency_all_levels
from data_pipeline import (
    download_wikipedia_sentences,
    load_sentences_from_disk,
    save_sentences_to_disk,
    split_query_and_corpus,
)
from embedding_generator import encode_and_cache, load_model
from faiss_engine import measure_build_time_and_memory
from metrics_collector import build_all_metric_frames, print_summary_table, save_all_metrics_to_csv
from pgvector_engine import (
    bulk_insert_embeddings,
    connect,
    create_hnsw_index,
    get_index_size_bytes,
    get_table_heap_size_bytes,
    get_table_size_bytes,
    setup_schema,
)
from plotter import save_all_plots


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark pgvector vs FAISS for vector search")
    parser.add_argument("--sizes", nargs="+", type=int, default=DATASET_SIZES, help="Dataset sizes to benchmark")
    parser.add_argument("--skip-embedding", action="store_true", help="Load embeddings from cache if available")
    parser.add_argument("--output-dir", type=str, default="./results", help="Directory for CSV and PNG outputs")
    parser.add_argument("--pg-conn", type=str, default=PG_CONNECTION_STRING, help="PostgreSQL connection string")
    return parser.parse_args()


def setup_output_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def run_pipeline():
    args = parse_args()
    sizes = sorted(set(args.sizes))
    setup_output_dir(args.output_dir)
    Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)

    max_size = max(sizes)
    sentence_cache = Path(args.output_dir) / f"sentences_{max_size}.jsonl"

    print(f"Downloading/preparing sentences for {max_size} records...")
    if sentence_cache.exists():
        sentences = load_sentences_from_disk(sentence_cache)
    else:
        # Keep enough extra rows for query split across all sizes.
        sentences = download_wikipedia_sentences(max_size + BENCHMARK_QUERY_COUNT)
        save_sentences_to_disk(sentences, sentence_cache)

    corpus_sentences, query_sentences = split_query_and_corpus(sentences, query_fraction=0.05)
    query_sentences = query_sentences[:BENCHMARK_QUERY_COUNT]

    print("Loading embedding model...")
    model = load_model()

    corpus_cache = Path(args.output_dir) / f"corpus_embeddings_{len(corpus_sentences)}.npy"
    query_cache = Path(args.output_dir) / f"query_embeddings_{len(query_sentences)}.npy"

    print("Generating/loading corpus embeddings...")
    corpus_embeddings = encode_and_cache(model, corpus_sentences, corpus_cache)
    print("Generating/loading query embeddings...")
    query_embeddings = encode_and_cache(model, query_sentences, query_cache)

    pg_conn = connect(args.pg_conn)
    table_name = "benchmark_vectors"
    benchmark_results = []
    concurrency_results = []

    try:
        for size in sizes:
            print(f"\n=== Running benchmark for dataset size {size} ===")
            corpus_slice_sentences = corpus_sentences[:size]
            corpus_slice_embeddings = corpus_embeddings[:size]

            setup_schema(pg_conn, table_name)
            bulk_insert_embeddings(pg_conn, table_name, corpus_slice_sentences, corpus_slice_embeddings)

            print(f"Building pgvector HNSW index for {size} vectors...")
            pg_build_time = create_hnsw_index(
                pg_conn,
                table_name,
                m=PGVECTOR_HNSW_M,
                ef_construction=PGVECTOR_HNSW_EF_CONSTRUCTION,
            )
            pg_exact_memory = get_table_heap_size_bytes(pg_conn, table_name)
            pg_hnsw_index_memory = get_index_size_bytes(pg_conn, f"{table_name}_embedding_hnsw_idx")
            pg_hnsw_total_memory = get_table_size_bytes(pg_conn, table_name)

            print(f"Building FAISS IVF_FLAT index for {size} vectors...")
            ivf_info = measure_build_time_and_memory(
                corpus_slice_embeddings,
                "ivf_flat",
                {"nlist": IVF_NLIST},
            )
            print(f"Building FAISS HNSW index for {size} vectors...")
            hnsw_info = measure_build_time_and_memory(
                corpus_slice_embeddings,
                "hnsw",
                {"M": 32, "ef_construction": 200},
            )

            current_indexes = {
                "ivf": ivf_info["index_object"],
                "hnsw": hnsw_info["index_object"],
            }

            print(f"Running recall benchmark for pgvector-exact at {size}...")
            result = run_full_benchmark(
                dataset_size=size,
                corpus_embeddings=corpus_slice_embeddings,
                query_embeddings=query_embeddings,
                pg_conn=pg_conn,
                table_name=table_name,
                faiss_ivf=current_indexes["ivf"],
                faiss_hnsw=current_indexes["hnsw"],
                build_metrics={
                    "pgvector_exact": 0.0,
                    "pgvector_hnsw": pg_build_time,
                    "faiss_ivf": ivf_info["build_time_seconds"],
                    "faiss_hnsw": hnsw_info["build_time_seconds"],
                },
                memory_metrics={
                    "pgvector_exact": pg_exact_memory,
                    "pgvector_hnsw_index": pg_hnsw_index_memory,
                    "pgvector_hnsw_total": pg_hnsw_total_memory,
                    "faiss_ivf": ivf_info["memory_bytes"],
                    "faiss_hnsw": hnsw_info["memory_bytes"],
                },
                top_k=TOP_K,
            )
            benchmark_results.append(result)
            print(
                f"Running concurrency benchmarks for dataset size {size} "
                f"(queries/client={CONCURRENCY_QUERIES_PER_CLIENT})..."
            )
            concurrency_results.extend(
                benchmark_concurrency_all_levels(
                    levels=CONCURRENCY_LEVELS,
                    query_embeddings=query_embeddings,
                    pg_conn_string=args.pg_conn,
                    faiss_indexes=current_indexes,
                    table_name=table_name,
                    top_k=TOP_K,
                    queries_per_client=CONCURRENCY_QUERIES_PER_CLIENT,
                    dataset_size=size,
                )
            )
    finally:
        pg_conn.close()

    recall_qps_df, build_df, concurrency_df = build_all_metric_frames(benchmark_results, concurrency_results)
    metrics = {"recall_qps": recall_qps_df, "build": build_df, "concurrency": concurrency_df}

    save_all_metrics_to_csv(args.output_dir, metrics)
    print_summary_table(recall_qps_df, "Recall@10 and QPS")
    print_summary_table(build_df, "Build Time and Memory")
    print_summary_table(concurrency_df, "Concurrency Metrics")

    save_all_plots(metrics, args.output_dir)
    print(f"\nBenchmark complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    run_pipeline()
