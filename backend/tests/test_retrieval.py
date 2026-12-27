
import json

import pytest

from app.retrieval import dense, sparse, hybrid


def test_dense_search_formats_qdrant_results(monkeypatch):
    class FakePoint:
        def __init__(self, score, payload):
            self.score = score
            self.payload = payload

    class FakeResponse:
        points = [
            FakePoint(
                0.95,
                {
                    "chunk_id": "chunk-1",
                    "text": "FD interest rates",
                    "metadata": {"content_type": "faq"},
                },
            )
        ]

    class FakeClient:
        def query_points(self, **kwargs):
            assert kwargs["collection_name"] == dense.settings.qdrant_collection
            assert kwargs["limit"] == 5
            assert kwargs["with_payload"] is True
            return FakeResponse()

    monkeypatch.setattr(
        dense,
        "embed_query",
        lambda query: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        dense,
        "get_qdrant_client",
        lambda: FakeClient(),
    )

    results = dense.search_dense("FD interest rates", top_k=5)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["score"] == 0.95
    assert results[0]["metadata"]["content_type"] == "faq"


def test_dense_search_rejects_empty_query():
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        dense.search_dense(" ")


def test_sparse_tokenize():
    result = sparse.tokenize("FinBase Credit CARD Fee 500")

    assert result == ["finbase", "credit", "card", "fee", "500"]


def test_sparse_search_ranks_relevant_chunks(tmp_path, monkeypatch):
    dataset = [
        {
            "chunk_id": "chunk-1",
            "text": "Credit card over-limit fee is 500 rupees",
            "metadata": {"content_type": "faq"},
        },
        {
            "chunk_id": "chunk-2",
            "text": "Fixed deposit interest rates and tenure",
            "metadata": {"content_type": "policy"},
        },
        {
            "chunk_id": "chunk-3",
            "text": "Credit card annual fee and renewal charges",
            "metadata": {"content_type": "table"},
        },
    ]

    dataset_file = tmp_path / "chunks.jsonl"

    with dataset_file.open("w", encoding="utf-8") as file:
        for chunk in dataset:
            file.write(json.dumps(chunk) + "\n")

    monkeypatch.setattr(sparse, "DATASET_FILE", dataset_file)
    sparse.load_bm25_index.cache_clear()

    try:
        results = sparse.search_sparse(
            "credit card over-limit fee",
            top_k=3,
        )

        assert results
        assert results[0]["chunk_id"] == "chunk-1"
        assert results[0]["score"] > 0
        assert all(result["score"] > 0 for result in results)

    finally:
        sparse.load_bm25_index.cache_clear()


def test_sparse_search_rejects_empty_query():
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        sparse.search_sparse(" ")


def test_hybrid_search_fuses_dense_and_sparse_results(monkeypatch):
    dense_results = [
        {
            "chunk_id": "chunk-1",
            "text": "Credit card fee",
            "metadata": {},
            "score": 0.9,
        },
        {
            "chunk_id": "chunk-2",
            "text": "FD interest",
            "metadata": {},
            "score": 0.8,
        },
    ]

    sparse_results = [
        {
            "chunk_id": "chunk-2",
            "text": "FD interest",
            "metadata": {},
            "score": 10.0,
        },
        {
            "chunk_id": "chunk-3",
            "text": "UPI payment",
            "metadata": {},
            "score": 8.0,
        },
    ]

    monkeypatch.setattr(
        hybrid,
        "search_dense",
        lambda query, top_k: dense_results,
    )

    monkeypatch.setattr(
        hybrid,
        "search_sparse",
        lambda query, top_k: sparse_results,
    )

    results = hybrid.search_hybrid(
        "financial services",
        top_k=3,
        dense_k=2,
        sparse_k=2,
    )

    assert len(results) == 3

    # chunk-2 appears in both lists and should be merged.
    merged = next(
        result for result in results
        if result["chunk_id"] == "chunk-2"
    )

    assert merged["retrieval_sources"] == ["dense", "sparse"]
    assert merged["dense_rank"] == 2
    assert merged["sparse_rank"] == 1

    expected_score = (
        1 / (hybrid.RRF_K + 2)
        + 1 / (hybrid.RRF_K + 1)
    )

    assert merged["rrf_score"] == pytest.approx(expected_score)


def test_hybrid_search_returns_results_in_rrf_order(monkeypatch):
    monkeypatch.setattr(
        hybrid,
        "search_dense",
        lambda query, top_k: [
            {
                "chunk_id": "shared",
                "text": "Shared result",
                "metadata": {},
            },
            {
                "chunk_id": "dense-only",
                "text": "Dense result",
                "metadata": {},
            },
        ],
    )

    monkeypatch.setattr(
        hybrid,
        "search_sparse",
        lambda query, top_k: [
            {
                "chunk_id": "shared",
                "text": "Shared result",
                "metadata": {},
            },
            {
                "chunk_id": "sparse-only",
                "text": "Sparse result",
                "metadata": {},
            },
        ],
    )

    results = hybrid.search_hybrid("test query", top_k=2)

    assert results[0]["chunk_id"] == "shared"
    assert len(results) == 2
