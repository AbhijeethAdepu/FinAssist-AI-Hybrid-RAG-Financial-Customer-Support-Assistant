
import numpy as np

from app.core.config import settings
from app.core.onnx_inference import run_onnx_inference


QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

MAX_SEQUENCE_LENGTH = 512


def encode_texts(
    texts: list[str],
    batch_size: int = 16,
) -> list[list[float]]:

    if not texts:
        return []

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    embeddings = []

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        hidden_states = run_onnx_inference(
            model_name=settings.embedding_model,
            texts=batch,
            max_length=MAX_SEQUENCE_LENGTH,
        )

        # BGE uses the CLS token representation.
        vectors = hidden_states[:, 0, :]

        # L2 normalization.
        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True,
        )

        vectors = vectors / np.maximum(norms, 1e-12)

        if vectors.shape[1] != settings.embedding_dimension:
            raise ValueError(
                "Unexpected embedding dimension: "
                f"{vectors.shape[1]}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embedding contains non-finite values."
            )

        embeddings.extend(vectors.tolist())

    return embeddings


def embed_documents(
    texts: list[str],
    batch_size: int = 16,
) -> list[list[float]]:

    return encode_texts(
        texts,
        batch_size=batch_size,
    )


def embed_query(query: str) -> list[float]:

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    text = QUERY_INSTRUCTION + query.strip()

    return encode_texts(
        [text],
        batch_size=1,
    )[0]
