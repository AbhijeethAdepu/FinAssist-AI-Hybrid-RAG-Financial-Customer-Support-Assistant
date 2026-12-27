from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import settings


@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder(
        settings.reranker_model,
        device="cpu",
    )


def rerank_results(
    query: str,
    candidates: list[dict],
    top_k: int | None = None,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not candidates:
        return []

    model = load_reranker()

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    scores = model.predict(pairs)

    reranked = []

    for candidate, score in zip(candidates, scores):
        result = candidate.copy()
        result["rerank_score"] = float(score)
        reranked.append(result)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    limit = top_k or settings.rerank_top_k

    return reranked[:limit]