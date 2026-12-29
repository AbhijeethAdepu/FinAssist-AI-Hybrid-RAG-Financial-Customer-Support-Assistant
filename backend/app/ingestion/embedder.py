
"""Production embedding interface backed by ONNX Runtime."""

from app.ingestion.onnx_embedder import (
    QUERY_INSTRUCTION,
    embed_documents,
    embed_query,
)


__all__ = [
    "QUERY_INSTRUCTION",
    "embed_documents",
    "embed_query",
]

