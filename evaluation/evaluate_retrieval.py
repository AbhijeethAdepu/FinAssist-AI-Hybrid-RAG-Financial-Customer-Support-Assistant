
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"

sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.hybrid import search_hybrid
from app.retrieval.reranker import rerank_results
from app.retrieval.diversity import diversify_results
from app.retrieval.dense import get_qdrant_client


DATASET_FILE = ROOT_DIR / "evaluation" / "dataset.json"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"
OUTPUT_FILE = RESULTS_DIR / "retrieval_results.json"

TOP_K = 20
PRODUCTION_CONTEXT_SIZE = 2


def find_rank(results, expected_chunk_id):
    """Return the 1-based rank of the expected chunk."""
    for rank, result in enumerate(results, start=1):
        if result["chunk_id"] == expected_chunk_id:
            return rank
    return None


def reciprocal_rank(rank):
    """Calculate reciprocal rank; zero if the chunk was not retrieved."""
    return 1 / rank if rank is not None else 0.0


def calculate_metrics(evaluated_cases):
    total = len(evaluated_cases)

    if total == 0:
        return {}

    def hit_rate(rank_key, cutoff):
        hits = sum(
            case[rank_key] is not None
            and case[rank_key] <= cutoff
            for case in evaluated_cases
        )
        return round(hits / total, 4)

    def mrr(rank_key):
        score = sum(
            reciprocal_rank(case[rank_key])
            for case in evaluated_cases
        )
        return round(score / total, 4)

    return {
        "evaluated_questions": total,

        # Production: Hybrid RRF
        "production_hybrid_hit_rate_at_2": hit_rate(
            "hybrid_rank", 2
        ),
        "production_hybrid_hit_rate_at_5": hit_rate(
            "hybrid_rank", 5
        ),
        "production_hybrid_hit_rate_at_10": hit_rate(
            "hybrid_rank", 10
        ),
        "production_hybrid_mrr_at_20": mrr(
            "hybrid_rank"
        ),

        # Experimental: Hybrid + Cross-Encoder
        "experimental_reranked_hit_rate_at_2": hit_rate(
            "reranked_rank", 2
        ),
        "experimental_reranked_hit_rate_at_5": hit_rate(
            "reranked_rank", 5
        ),
        "experimental_reranked_mrr_at_20": mrr(
            "reranked_rank"
        ),
    }


def main():
    with DATASET_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    answerable_cases = [
        item for item in dataset
        if not item["should_abstain"]
    ]

    evaluated_cases = []
    started_at = time.time()

    try:
        for index, item in enumerate(answerable_cases, start=1):
            question = item["question"]
            expected_id = item["expected_chunk_id"]

            print(
                f"\n[{index}/{len(answerable_cases)}] "
                f"{item['id']}: {question}"
            )

            # -------------------------------------------------
            # Stage 1: Production retrieval - Hybrid RRF
            # -------------------------------------------------
            hybrid_results = search_hybrid(
                query=question,
                top_k=TOP_K,
            )

            # The production service uses the original hybrid
            # ranking and selects the top two chunks.
            production_results = diversify_results(
                results=hybrid_results,
                top_k=PRODUCTION_CONTEXT_SIZE,
            )

            # -------------------------------------------------
            # Stage 2: Experimental retrieval - Cross-Encoder
            # -------------------------------------------------
            reranked_results = rerank_results(
                query=question,
                candidates=hybrid_results,
                top_k=TOP_K,
            )

            experimental_results = diversify_results(
                results=reranked_results,
                top_k=PRODUCTION_CONTEXT_SIZE,
            )

            # -------------------------------------------------
            # Stage 3: Calculate exact chunk ranks
            # -------------------------------------------------
            hybrid_rank = find_rank(
                hybrid_results,
                expected_id,
            )

            reranked_rank = find_rank(
                reranked_results,
                expected_id,
            )

            production_hit_at_2 = any(
                result["chunk_id"] == expected_id
                for result in production_results
            )

            experimental_hit_at_2 = any(
                result["chunk_id"] == expected_id
                for result in experimental_results
            )

            case_result = {
                "id": item["id"],
                "question": question,
                "expected_chunk_id": expected_id,
                "expected_document": item["expected_document"],
                "expected_question_id": item.get(
                    "expected_question_id"
                ),

                "hybrid_rank": hybrid_rank,
                "reranked_rank": reranked_rank,

                "production_hit_at_2": production_hit_at_2,
                "experimental_hit_at_2": experimental_hit_at_2,

                "hybrid_reciprocal_rank": reciprocal_rank(
                    hybrid_rank
                ),
                "reranked_reciprocal_rank": reciprocal_rank(
                    reranked_rank
                ),

                "hybrid_candidate_count": len(hybrid_results),
                "production_context_count": len(production_results),
                "experimental_context_count": len(
                    experimental_results
                ),
            }

            evaluated_cases.append(case_result)

            print(f"  Hybrid rank:             {hybrid_rank}")
            print(f"  Reranked rank:           {reranked_rank}")
            print(
                "  Production top 2:        "
                f"{'HIT' if production_hit_at_2 else 'MISS'}"
            )
            print(
                "  Experimental top 2:     "
                f"{'HIT' if experimental_hit_at_2 else 'MISS'}"
            )

        # -----------------------------------------------------
        # Stage 4: Aggregate metrics
        # -----------------------------------------------------
        metrics = calculate_metrics(evaluated_cases)

        elapsed = round(time.time() - started_at, 2)

        output = {
            "evaluation_type": "exact_chunk_retrieval",
            "dataset_size": len(dataset),
            "answerable_questions": len(answerable_cases),

            "production_pipeline": [
                "dense_retrieval",
                "bm25_sparse_retrieval",
                "reciprocal_rank_fusion",
                "top_2_context_selection",
            ],

            "experimental_pipeline": [
                "dense_retrieval",
                "bm25_sparse_retrieval",
                "reciprocal_rank_fusion",
                "cross_encoder_reranking",
                "top_2_context_selection",
            ],

            "metrics": metrics,
            "results": evaluated_cases,
            "elapsed_seconds": elapsed,
        }

        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_FILE.open("w", encoding="utf-8") as file:
            json.dump(
                output,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("\n" + "=" * 60)
        print("RETRIEVAL EVALUATION SUMMARY")
        print("=" * 60)

        for name, value in metrics.items():
            print(f"{name}: {value}")

        print(f"\nTime taken: {elapsed} seconds")
        print(f"Results saved to: {OUTPUT_FILE}")

    finally:
        client = get_qdrant_client()
        client.close()
        get_qdrant_client.cache_clear()


if __name__ == "__main__":
    main()
