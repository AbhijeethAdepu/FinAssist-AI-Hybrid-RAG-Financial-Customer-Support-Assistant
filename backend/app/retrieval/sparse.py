
import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi


BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    BACKEND_DIR
    / "data"
    / "embedding_ready"
    / "chunks.jsonl"
)


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


@lru_cache(maxsize=1)
def load_bm25_index():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(DATASET_FILE)

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    index = BM25Okapi(tokenized_corpus)

    return index, chunks


def search_sparse(
    query: str,
    top_k: int = 10,
) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    index, chunks = load_bm25_index()

    query_tokens = tokenize(query)

    scores = index.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    results = []

    for idx in ranked_indices:
        if scores[idx] <= 0:
            continue

        chunk = chunks[idx]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[idx]),
        })

        if len(results) >= top_k:
            break

    return results
