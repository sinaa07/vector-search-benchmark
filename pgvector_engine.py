"""pgvector engine for schema, indexing, and querying."""

from __future__ import annotations

import time
from typing import Iterable, List, Sequence, Tuple

import psycopg2
from pgvector import Vector
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values

from config import EMBEDDING_DIM


def connect(connection_string: str):
    conn = psycopg2.connect(connection_string)
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()
    register_vector(conn)
    return conn


def setup_schema(conn, table_name: str) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {table_name};")
        cur.execute(
            f"""
            CREATE TABLE {table_name} (
                id BIGINT PRIMARY KEY,
                sentence TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}) NOT NULL
            );
            """
        )
    conn.commit()


def _iter_rows(
    sentences: Sequence[str], embeddings: Sequence[Sequence[float]]
) -> Iterable[Tuple[int, str, Sequence[float]]]:
    for i, (sentence, embedding) in enumerate(zip(sentences, embeddings, strict=True), start=1):
        yield (i, sentence, embedding)


def bulk_insert_embeddings(conn, table_name: str, sentences, embeddings, batch_size: int = 2000) -> None:
    rows = list(_iter_rows(sentences, embeddings))
    with conn.cursor() as cur:
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
            execute_values(
                cur,
                f"INSERT INTO {table_name} (id, sentence, embedding) VALUES %s",
                chunk,
            )
    conn.commit()
    print(f"Inserted {len(rows)} rows")


def create_exact_index(conn, table_name: str) -> None:
    # No ANN index for exact search path; sequential scan is expected.
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
    conn.commit()


def create_hnsw_index(conn, table_name: str, m: int, ef_construction: int) -> float:
    index_name = f"{table_name}_embedding_hnsw_idx"
    start = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS {index_name};")
        cur.execute(
            f"""
            CREATE INDEX {index_name}
            ON {table_name}
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = %s, ef_construction = %s);
            """,
            (m, ef_construction),
        )
    conn.commit()
    elapsed = time.perf_counter() - start
    print(f"pgvector HNSW build time: {elapsed:.3f}s")
    return elapsed


def drop_index(conn, table_name: str, index_name: str) -> None:
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS {index_name};")
    conn.commit()


def query_exact(conn, table_name: str, query_vector, top_k: int):
    vector_param = Vector(query_vector)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT id, embedding <=> %s AS distance
            FROM {table_name}
            ORDER BY embedding <=> %s
            LIMIT %s;
            """,
            (vector_param, vector_param, top_k),
        )
        return cur.fetchall()


def query_hnsw(conn, table_name: str, query_vector, top_k: int, ef_search: int = 40):
    vector_param = Vector(query_vector)
    with conn.cursor() as cur:
        cur.execute("SET LOCAL hnsw.ef_search = %s;", (ef_search,))
        cur.execute(
            f"""
            SELECT id, embedding <=> %s AS distance
            FROM {table_name}
            ORDER BY embedding <=> %s
            LIMIT %s;
            """,
            (vector_param, vector_param, top_k),
        )
        return cur.fetchall()


def measure_index_build_time(conn, table_name: str, index_type: str, params: dict) -> float:
    start = time.perf_counter()
    if index_type == "hnsw":
        create_hnsw_index(
            conn,
            table_name,
            m=params.get("m", 32),
            ef_construction=params.get("ef_construction", 200),
        )
    elif index_type == "exact":
        create_exact_index(conn, table_name)
    else:
        raise ValueError(f"Unsupported index_type: {index_type}")
    return time.perf_counter() - start


def get_table_size_bytes(conn, table_name: str) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_total_relation_size(%s);", (table_name,))
        return int(cur.fetchone()[0])


def get_table_heap_size_bytes(conn, table_name: str) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_relation_size(%s);", (table_name,))
        return int(cur.fetchone()[0])


def get_index_size_bytes(conn, index_name: str) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT pg_relation_size(%s);", (index_name,))
        return int(cur.fetchone()[0])
