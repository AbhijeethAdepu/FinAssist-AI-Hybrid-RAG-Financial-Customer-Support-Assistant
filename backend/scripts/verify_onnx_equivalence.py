from pytorch_embedder import (
    embed_query as pytorch_embed,
)

from pytorch_reranker import (
    rerank_results as pytorch_rerank,
)
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.ingestion.embedder import (
    embed_query as pytorch_embed,
)
from app.ingestion.onnx_embedder import (
    embed_query as onnx_embed,
)
from app.retrieval.reranker import (
    rerank_results as pytorch_rerank,
)
from app.retrieval.onnx_reranker import (
    rerank_results as onnx_rerank,
)
from app.retrieval.dense import get_qdrant_client


QUESTIONS = [
    "What happens if I withdraw my fixed deposit early?",
    "How long does a failed UPI refund take?",
    "What is the over-limit fee for a credit card?",
    "Does the over-limit fee apply to FinBase Neo?",
    "What is the minimum balance for a savings account?",
    "What is the maximum tenure for a personal loan?",
    "What documents are required for Video KYC?",
    "Can I purchase Bitcoin using FinBase?",
]

TOP_K = 20

MIN_COSINE_SIMILARITY = 0.9999
MAX_EMBEDDING_ERROR = 0.001
MAX_RERANKING_ERROR = 0.001


def search_qdrant(client, vector):

    response = client.query_points(
        collection_name=settings.qdrant_collection,
        query=vector,
        limit=TOP_K,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "chunk_id": point.payload["chunk_id"],
            "text": point.payload["text"],
            "metadata": point.payload["metadata"],
            "score": point.score,
        }
        for point in response.points
    ]


def cosine_similarity(a, b):

    return float(
        np.dot(a, b)
        / (np.linalg.norm(a) * np.linalg.norm(b))
    )


def get_ids(results):

    return [
        item["chunk_id"]
        for item in results
    ]


def main():

    client = get_qdrant_client()

    print("Warming up inference engines...")

    pytorch_embed(QUESTIONS[0])
    onnx_embed(QUESTIONS[0])

    warmup_candidates = [
        {
            "chunk_id": "warmup",
            "text": "Financial customer support.",
        }
    ]

    pytorch_rerank(
        QUESTIONS[0],
        warmup_candidates,
    )

    onnx_rerank(
        QUESTIONS[0],
        warmup_candidates,
    )

    results = []

    for number, question in enumerate(QUESTIONS, 1):

        print("\n" + "=" * 70)
        print(f"QUESTION {number}: {question}")

        start = perf_counter()
        pt_vector = pytorch_embed(question)
        pt_embedding_time = perf_counter() - start

        start = perf_counter()
        ox_vector = onnx_embed(question)
        ox_embedding_time = perf_counter() - start

        a = np.asarray(pt_vector)
        b = np.asarray(ox_vector)

        cosine = cosine_similarity(a, b)
        embedding_error = float(
            np.max(np.abs(a - b))
        )

        pt_dense = search_qdrant(
            client,
            pt_vector,
        )

        ox_dense = search_qdrant(
            client,
            ox_vector,
        )

        pt_ids = get_ids(pt_dense)
        ox_ids = get_ids(ox_dense)

        dense_identical = pt_ids == ox_ids

        dense_overlap = (
            len(set(pt_ids) & set(ox_ids))
            / max(len(pt_ids), len(ox_ids), 1)
        )

        # Use the same candidates to isolate
        # differences in reranking inference.

        start = perf_counter()

        pt_ranked = pytorch_rerank(
            question,
            pt_dense,
            top_k=TOP_K,
        )

        pt_rerank_time = perf_counter() - start

        start = perf_counter()

        ox_ranked = onnx_rerank(
            question,
            pt_dense,
            top_k=TOP_K,
        )

        ox_rerank_time = perf_counter() - start

        rerank_identical = (
            get_ids(pt_ranked)
            == get_ids(ox_ranked)
        )

        top5_identical = (
            get_ids(pt_ranked[:5])
            == get_ids(ox_ranked[:5])
        )

        pt_scores = {
            item["chunk_id"]: item["rerank_score"]
            for item in pt_ranked
        }

        ox_scores = {
            item["chunk_id"]: item["rerank_score"]
            for item in ox_ranked
        }

        rerank_error = max(
            abs(pt_scores[key] - ox_scores[key])
            for key in pt_scores
        )

        numerical_pass = (
            cosine >= MIN_COSINE_SIMILARITY
            and embedding_error <= MAX_EMBEDDING_ERROR
            and rerank_error <= MAX_RERANKING_ERROR
        )

        print(f"Cosine similarity: {cosine:.12f}")
        print(f"Embedding max error: {embedding_error:.10f}")
        print(f"Dense rankings identical: {dense_identical}")
        print(f"Dense top-20 overlap: {dense_overlap:.2%}")
        print(f"Reranking identical: {rerank_identical}")
        print(f"Reranking top-5 identical: {top5_identical}")
        print(f"Reranking max error: {rerank_error:.10f}")

        print(
            f"Embedding latency PT/ONNX: "
            f"{pt_embedding_time:.4f}s / "
            f"{ox_embedding_time:.4f}s"
        )

        print(
            f"Reranking latency PT/ONNX: "
            f"{pt_rerank_time:.4f}s / "
            f"{ox_rerank_time:.4f}s"
        )

        print(
            "Numerical validation:",
            "PASS" if numerical_pass else "FAIL",
        )

        results.append({
            "numerical_pass": numerical_pass,
            "dense_identical": dense_identical,
            "dense_overlap": dense_overlap,
            "rerank_identical": rerank_identical,
            "top5_identical": top5_identical,
            "pt_embedding_time": pt_embedding_time,
            "ox_embedding_time": ox_embedding_time,
            "pt_rerank_time": pt_rerank_time,
            "ox_rerank_time": ox_rerank_time,
        })

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    total = len(results)

    print("Questions evaluated:", total)

    for key in [
        "numerical_pass",
        "dense_identical",
        "rerank_identical",
        "top5_identical",
    ]:

        passed = sum(
            item[key]
            for item in results
        )

        print(f"{key}: {passed}/{total}")

    print(
        "Mean dense overlap:",
        f"{np.mean([r['dense_overlap'] for r in results]):.2%}",
    )

    for key in [
        "pt_embedding_time",
        "ox_embedding_time",
        "pt_rerank_time",
        "ox_rerank_time",
    ]:

        average = np.mean([
            item[key]
            for item in results
        ])

        print(f"Mean {key}: {average:.4f}s")


if __name__ == "__main__":
    main()
