
import numpy as np

from app.core.config import settings
from app.core.onnx_inference import run_onnx_inference


MAX_SEQUENCE_LENGTH = 512
INFERENCE_BATCH_SIZE = 8


def rerank_results(
    query: str,
    candidates: list[dict],
    top_k: int | None = None,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not candidates:
        return []

    limit = (
        settings.rerank_top_k
        if top_k is None
        else top_k
    )

    if limit <= 0:
        raise ValueError("top_k must be positive.")

    reranked = []

    for start in range(
        0,
        len(candidates),
        INFERENCE_BATCH_SIZE,
    ):

        batch = candidates[
            start:start + INFERENCE_BATCH_SIZE
        ]

        pairs = [
            (query, candidate["text"])
            for candidate in batch
        ]

        logits = run_onnx_inference(
            model_name=settings.reranker_model,
            texts=pairs,
            max_length=MAX_SEQUENCE_LENGTH,
        )

        scores = logits.reshape(-1)

        if len(scores) != len(batch):
            raise ValueError(
                "Unexpected number of reranking scores."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Reranking contains non-finite scores."
            )

        for candidate, score in zip(batch, scores):

            result = candidate.copy()

            result["rerank_score"] = float(score)

            reranked.append(result)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return reranked[:limit]
