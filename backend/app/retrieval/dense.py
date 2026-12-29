
import logging
import time
from functools import lru_cache
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.config import settings
from app.ingestion.embedder import embed_query


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 1.0


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    # Remote Qdrant for hosted deployments.
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=10,
        )

    # Local persistent Qdrant for development.
    backend_dir = Path(__file__).resolve().parents[2]
    storage_path = backend_dir / "data" / "qdrant_storage"
    storage_path.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(storage_path))


def is_transient_error(exc: Exception) -> bool:
    """
    Identify temporary network and timeout failures.

    Qdrant may wrap HTTP transport exceptions inside
    ResponseHandlingException.
    """

    if isinstance(exc, httpx.TransportError):
        return True

    if isinstance(exc, ResponseHandlingException):
        underlying_error = getattr(exc, "source", None)

        if isinstance(underlying_error, httpx.TransportError):
            return True

        if isinstance(exc.__cause__, httpx.TransportError):
            return True

        if isinstance(exc.__context__, httpx.TransportError):
            return True

    return False


def search_dense(
    query: str,
    top_k: int | None = None,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    limit = top_k or settings.dense_top_k

    # Generate the embedding once, outside the retry loop.
    query_vector = embed_query(query)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            client = get_qdrant_client()

            response = client.query_points(
                collection_name=settings.qdrant_collection,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )

            break

        except (ResponseHandlingException, httpx.TransportError) as exc:
            if not is_transient_error(exc):
                raise

            if attempt == MAX_ATTEMPTS:
                logger.error(
                    "Dense retrieval failed after %d attempts.",
                    MAX_ATTEMPTS,
                )
                raise

            delay = INITIAL_RETRY_DELAY * (2 ** (attempt - 1))

            logger.warning(
                "Dense retrieval attempt %d/%d failed. "
                "Retrying in %.1f seconds. Error type: %s",
                attempt,
                MAX_ATTEMPTS,
                delay,
                type(exc).__name__,
            )

            time.sleep(delay)

    results = []

    for point in response.points:
        payload = point.payload or {}

        results.append({
            "chunk_id": payload.get("chunk_id"),
            "text": payload.get("text", ""),
            "metadata": payload.get("metadata", {}),
            "score": point.score,
        })

    return results
