
from app.core.config import settings
from app.retrieval.dense import search_dense
from app.retrieval.sparse import search_sparse


RRF_K = 60


def search_hybrid(
    query: str,
    top_k: int = 5,
    dense_k: int | None = None,
    sparse_k: int | None = None,
) -> list[dict]:

    dense_results = search_dense(
        query,
        top_k=dense_k or settings.dense_top_k,
    )

    sparse_results = search_sparse(
        query,
        top_k=sparse_k or settings.sparse_top_k,
    )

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
