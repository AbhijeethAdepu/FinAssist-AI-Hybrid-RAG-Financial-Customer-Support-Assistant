
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

from app.core.config import settings
from app.ingestion.embedder import embed_query


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    # Remote Qdrant for Docker or hosted deployments.
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

    # Local persistent Qdrant for development.
    backend_dir = Path(__file__).resolve().parents[2]
    storage_path = backend_dir / "data" / "qdrant_storage"
    storage_path.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(storage_path))


def search_dense(
    query: str,
    top_k: int | None = None,
) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    limit = top_k or settings.dense_top_k
    query_vector = embed_query(query)

    client = get_qdrant_client()

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )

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
