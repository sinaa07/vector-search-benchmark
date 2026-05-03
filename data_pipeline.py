"""Data download and preprocessing utilities for text corpora."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import List, Sequence, Tuple

import nltk


def _ensure_punkt() -> None:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    # Newer NLTK sentence tokenizer variants may require punkt_tab.
    try:
        nltk.data.find("tokenizers/punkt_tab/english")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def clean_sentence(text: str) -> str | None:
    """Clean and validate sentence text."""
    if not text:
        return None
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    word_count = len(text.split())
    if word_count < 10 or word_count > 100:
        return None
    return text


def _extract_sentences_from_texts(texts: Sequence[str], target_count: int) -> List[str]:
    _ensure_punkt()
    seen = set()
    sentences: List[str] = []
    for raw in texts:
        for sent in nltk.tokenize.sent_tokenize(raw or ""):
            cleaned = clean_sentence(sent)
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            sentences.append(cleaned)
            if len(sentences) >= target_count:
                return sentences
    return sentences


def _download_with_hf_datasets(target_count: int) -> List[str]:
    from datasets import load_dataset

    # Try modern, parquet-backed Wikipedia datasets first; older script-based
    # variants can fail with "Dataset scripts are no longer supported".
    candidates = [
        ("wikimedia/wikipedia", "20231101.en"),
        ("wikipedia", "20220301.en"),
    ]
    last_error = None
    for dataset_name, config_name in candidates:
        try:
            dataset = load_dataset(dataset_name, config_name, split="train", streaming=True)
            texts = []
            for row in dataset:
                texts.append(row.get("text", ""))
                if len(texts) >= target_count // 4 + 5000:
                    break
            if texts:
                return _extract_sentences_from_texts(texts, target_count)
        except Exception as exc:  # pragma: no cover - network/runtime variability
            last_error = exc
    raise RuntimeError(last_error or "No usable HF Wikipedia dataset available")


def _download_with_hf_fallback(target_count: int) -> List[str]:
    from datasets import load_dataset

    # Aggregate multiple large HF corpora to reach high target counts.
    fallback_sources = [
        ("ag_news", "train"),
        ("dbpedia_14", "train"),
        ("yelp_review_full", "train"),
    ]
    texts = []
    for source_name, split in fallback_sources:
        ds = load_dataset(source_name, split=split)
        for row in ds:
            if "text" in row:
                texts.append(row.get("text", ""))
            else:
                title = row.get("title", "")
                desc = row.get("description", "")
                texts.append(f"{title}. {desc}".strip())
            if len(texts) >= target_count:
                break
        if len(texts) >= target_count:
            break
    return _extract_sentences_from_texts(texts, target_count)


def _download_with_wikipedia_api(target_count: int) -> List[str]:
    import wikipediaapi

    wiki = wikipediaapi.Wikipedia("vector-search-benchmark", "en")
    seeds = [
        "Machine learning",
        "Artificial intelligence",
        "Database",
        "Information retrieval",
        "Natural language processing",
        "PostgreSQL",
        "Vector database",
    ]
    texts = []
    for topic in seeds:
        page = wiki.page(topic)
        if page.exists():
            texts.append(page.text)
    return _extract_sentences_from_texts(texts, target_count)


def download_wikipedia_sentences(target_count: int) -> List[str]:
    """Download and clean sentence corpus up to target_count."""
    strategies = [
        _download_with_hf_datasets,
        _download_with_hf_fallback,
        _download_with_wikipedia_api,
    ]
    last_sentences: List[str] = []
    for strategy in strategies:
        try:
            sentences = strategy(target_count)
            last_sentences = sentences
            print(f"Downloaded {len(sentences)} sentences")
            if len(sentences) >= target_count:
                print(f"Cleaned to {len(sentences)} sentences after filtering")
                return sentences[:target_count]
        except Exception as exc:  # pragma: no cover - network/runtime variability
            print(f"Data source {strategy.__name__} failed: {exc}")
    if not last_sentences:
        raise RuntimeError("Failed to gather sentences from all data sources.")
    print(f"Cleaned to {len(last_sentences)} sentences after filtering")
    return last_sentences[:target_count]


def save_sentences_to_disk(sentences: Sequence[str], filepath: str | Path) -> None:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps({"sentence": s}, ensure_ascii=True) + "\n")


def load_sentences_from_disk(filepath: str | Path) -> List[str]:
    path = Path(filepath)
    sentences: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sentence = row.get("sentence")
            if sentence:
                sentences.append(sentence)
    return sentences


def split_query_and_corpus(
    sentences: Sequence[str], query_fraction: float
) -> Tuple[List[str], List[str]]:
    if not 0.0 < query_fraction < 1.0:
        raise ValueError("query_fraction must be between 0 and 1")
    n = len(sentences)
    query_count = max(1, int(n * query_fraction))
    indices = list(range(n))
    random.shuffle(indices)
    query_idx = set(indices[:query_count])
    queries = [sentences[i] for i in query_idx]
    corpus = [sentences[i] for i in range(n) if i not in query_idx]
    return corpus, queries
