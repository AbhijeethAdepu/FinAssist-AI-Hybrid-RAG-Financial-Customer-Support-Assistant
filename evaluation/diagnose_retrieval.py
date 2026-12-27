
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.retrieval.hybrid import search_hybrid
from app.retrieval.reranker import rerank_results
from app.retrieval.diversity import diversify_results
from app.retrieval.dense import get_qdrant_client

DATASET_FILE = ROOT_DIR / "evaluation" / "dataset.json"


def describe(result):
    metadata = result.get("metadata", {})
    return (
        f"chunk={result.get('chunk_id')} | "
        f"source={metadata.get('source')} | "
        f"type={metadata.get('content_type')} | "
        f"question_id={metadata.get('question_id')} | "
        f"rerank_score={result.get('rerank_score', 'N/A')}"
    )


def main():
    with DATASET_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    answerable = [item for item in dataset if not item["should_abstain"]]

    try:
        for index, item in enumerate(answerable, start=1):
            expected_id = item["expected_chunk_id"]

            hybrid = search_hybrid(item["question"], top_k=20)
            reranked = rerank_results(
                item["question"], hybrid, top_k=20
            )
            final = diversify_results(reranked, top_k=5)

            hybrid_rank = next(
                (i for i, r in enumerate(hybrid, 1)
                 if r["chunk_id"] == expected_id),
                None
            )
            reranked_rank = next(
                (i for i, r in enumerate(reranked, 1)
                 if r["chunk_id"] == expected_id),
                None
            )

            print("\n" + "=" * 90)
            print(f"{index}/18: {item['id']}")
            print(f"Question: {item['question']}")
            print(f"Expected chunk: {expected_id}")
            print(f"Hybrid rank: {hybrid_rank}")
            print(f"Reranked rank: {reranked_rank}")

            print("\nFINAL DIVERSIFIED RESULTS:")
            for rank, result in enumerate(final, 1):
                marker = " <-- EXPECTED" if result["chunk_id"] == expected_id else ""
                print(f"{rank}. {describe(result)}{marker}")

            survived = any(r["chunk_id"] == expected_id for r in final)
            print(f"\nExpected chunk survived diversity: {survived}")

    finally:
        client = get_qdrant_client()
        client.close()
        get_qdrant_client.cache_clear()


if __name__ == "__main__":
    main()
