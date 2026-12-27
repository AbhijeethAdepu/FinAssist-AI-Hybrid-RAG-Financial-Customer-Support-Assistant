
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import settings


QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""

    model = SentenceTransformer(
        settings.embedding_model,
        device="cpu",
    )

    model.max_seq_length = 512

    return model


def embed_documents(
    texts: list[str],
    batch_size: int = 16,
) -> list[list[float]]:
    """Generate normalized embeddings for document chunks."""

    if not texts:
        return []

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Generate an embedding for a user search query."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    model = load_embedding_model()

    embedding = model.encode(
        [QUERY_INSTRUCTION + query.strip()],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    return embedding.tolist()
