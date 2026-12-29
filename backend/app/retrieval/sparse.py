import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.retrieval.dense import (
    get_qdrant_client,
    is_transient_error,
)


logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    BACKEND_DIR
    / "data"
    / "embedding_ready"
    / "chunks.jsonl"
)

SCROLL_BATCH_SIZE = 100
MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 1.0


class SparseCorpusUnavailableError(OSError):
    """Raised when the sparse retrieval corpus is unavailable."""


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def validate_chunks(chunks: list[dict]) -> list[dict]:
    """Validate corpus structure and detect duplicate IDs."""

    if not chunks:
        raise SparseCorpusUnavailableError(
            "The sparse retrieval corpus is empty."
        )

    seen_ids = set()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise SparseCorpusUnavailableError(
                "Invalid chunk structure."
            )

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")
        metadata = chunk.get("metadata")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
            or not isinstance(text, str)
            or not text.strip()
            or not isinstance(metadata, dict)
        ):
            raise SparseCorpusUnavailableError(
                "Invalid chunk payload."
            )

        if chunk_id in seen_ids:
            raise SparseCorpusUnavailableError(
                "Duplicate chunk ID detected."
            )

        seen_ids.add(chunk_id)

    return sorted(
        chunks,
        key=lambda chunk: chunk["chunk_id"],
    )


def load_local_chunks() -> list[dict]:
    """Load the locally prepared JSONL corpus."""

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return chunks


def load_cloud_chunks() -> list[dict]:
    """Reconstruct the sparse corpus from Qdrant payloads."""

    if not settings.qdrant_url:
        raise SparseCorpusUnavailableError(
            "Local corpus is missing and Qdrant Cloud "
            "is not configured."
        )

    client = get_qdrant_client()

    chunks = []
    offset = None

    while True:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                points, next_offset = client.scroll(
                    collection_name=settings.qdrant_collection,
                    limit=SCROLL_BATCH_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )

                break

            except Exception as exc:
                if not is_transient_error(exc):
                    raise

                if attempt == MAX_ATTEMPTS:
                    raise SparseCorpusUnavailableError(
                        "Unable to retrieve the cloud corpus."
                    ) from exc

                delay = INITIAL_RETRY_DELAY * (
                    2 ** (attempt - 1)
                )

                logger.warning(
                    "Cloud corpus fetch attempt %d/%d "
                    "failed. Retrying in %.1f seconds.",
                    attempt,
                    MAX_ATTEMPTS,
                    delay,
                )

                time.sleep(delay)

        for point in points:
            payload = point.payload or {}

            chunks.append({
                "chunk_id": payload.get("chunk_id"),
                "text": payload.get("text"),
                "metadata": payload.get("metadata"),
            })

        logger.info(
            "Fetched %d cloud corpus chunks.",
            len(chunks),
        )

        if next_offset is None:
            break

        if next_offset == offset:
            raise SparseCorpusUnavailableError(
                "Cloud corpus pagination did not advance."
            )

        offset = next_offset

    return chunks


@lru_cache(maxsize=1)
def load_bm25_index():
    """Initialize and cache the BM25 retrieval index."""

    if DATASET_FILE.exists():
        logger.info("Loading local BM25 corpus.")
        chunks = load_local_chunks()

    else:
        logger.info("Loading BM25 corpus from Qdrant Cloud.")
        chunks = load_cloud_chunks()

    chunks = validate_chunks(chunks)

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    if not any(tokenized_corpus):
        raise SparseCorpusUnavailableError(
            "The corpus contains no searchable tokens."
        )

    index = BM25Okapi(tokenized_corpus)

    logger.info(
        "BM25 index initialized with %d chunks.",
        len(chunks),
    )

    return index, chunks


def search_sparse(
    query: str,
    top_k: int = 10,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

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