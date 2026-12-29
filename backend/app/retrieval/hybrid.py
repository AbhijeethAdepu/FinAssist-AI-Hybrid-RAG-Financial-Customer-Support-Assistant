
import logging

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.config import settings
from app.retrieval.dense import search_dense, is_transient_error
from app.retrieval.sparse import search_sparse


logger = logging.getLogger(__name__)

RRF_K = 60


class RetrievalUnavailableError(RuntimeError):
    """Raised when neither retrieval system is available."""


def search_hybrid(
    query: str,
    top_k: int = 5,
    dense_k: int | None = None,
    sparse_k: int | None = None,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    dense_results = []
    sparse_results = []

    dense_available = True
    sparse_available = True

    # 1. Dense retrieval
    try:
        dense_results = search_dense(
            query,
            top_k=dense_k or settings.dense_top_k,
        )

    except (ResponseHandlingException, httpx.TransportError) as exc:
        if not is_transient_error(exc):
            raise

        dense_available = False

        logger.warning(
            "Dense retrieval unavailable. "
            "Attempting sparse-only retrieval."
        )

    # 2. Sparse retrieval
    try:
        sparse_results = search_sparse(
            query,
            top_k=sparse_k or settings.sparse_top_k,
        )

    except OSError:
        sparse_available = False

        logger.warning(
            "Sparse retrieval unavailable.",
            exc_info=True,
        )

    # 3. Handle complete retrieval failure
    if not dense_available and not sparse_available:
        raise RetrievalUnavailableError(
            "Both retrieval systems are temporarily unavailable."
        )

    # 4. Record retrieval mode
    if dense_available and sparse_available:
        logger.info("Retrieval mode: hybrid")

    elif dense_available:
        logger.warning("Retrieval mode: dense-only fallback")

    else:
        logger.warning("Retrieval mode: sparse-only fallback")

    # 5. Reciprocal Rank Fusion
    fused = {}

    def add_results(results, source):
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "retrieval_sources": [],
                }

            fused[chunk_id]["rrf_score"] += (
                1.0 / (RRF_K + rank)
            )

            fused[chunk_id][f"{source}_rank"] = rank
            fused[chunk_id]["retrieval_sources"].append(source)

    add_results(dense_results, "dense")
    add_results(sparse_results, "sparse")

    ranked_results = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked_results[:top_k]
