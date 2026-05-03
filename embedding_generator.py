"""Embedding model loading, encoding, and caching helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import EMBEDDING_MODEL_NAME


def load_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def encode_sentences(
    model: SentenceTransformer, sentences: Sequence[str], batch_size: int = 128
) -> np.ndarray:
    outputs = []
    for i in tqdm(range(0, len(sentences), batch_size), desc="Encoding"):
        batch = list(sentences[i : i + batch_size])
        emb = model.encode(
            batch,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        outputs.append(emb.astype(np.float32, copy=False))
    vectors = np.vstack(outputs).astype(np.float32, copy=False)
    print(f"Encoded {len(vectors)} vectors, shape {vectors.shape}, dtype {vectors.dtype}")
    return vectors


def save_embeddings(embeddings: np.ndarray, filepath: str | Path) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings.astype(np.float32, copy=False))


def load_embeddings(filepath: str | Path) -> np.ndarray:
    return np.load(Path(filepath)).astype(np.float32, copy=False)


def encode_and_cache(
    model: SentenceTransformer, sentences: Sequence[str], cache_path: str | Path, batch_size: int = 128
) -> np.ndarray:
    path = Path(cache_path)
    if path.exists():
        return load_embeddings(path)
    embeddings = encode_sentences(model, sentences, batch_size=batch_size)
    save_embeddings(embeddings, path)
    return embeddings
