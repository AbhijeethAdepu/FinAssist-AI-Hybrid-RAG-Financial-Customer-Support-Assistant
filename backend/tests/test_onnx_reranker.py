
import numpy as np
import pytest

from app.retrieval import reranker, onnx_reranker


def test_reranker_sorts_and_limits_results(monkeypatch):

    candidates = [
        {"chunk_id": "1", "text": "Savings account"},
        {"chunk_id": "2", "text": "Over-limit fee"},
        {"chunk_id": "3", "text": "Annual fee"},
    ]

    def fake_inference(
        model_name,
        texts,
        max_length,
    ):
        assert texts[0] == (
            "What is the over-limit fee?",
            "Savings account",
        )

        return np.array([
            [-8.0],
            [9.0],
            [2.0],
        ], dtype=np.float32)

    monkeypatch.setattr(
        onnx_reranker,
        "run_onnx_inference",
        fake_inference,
    )

    results = reranker.rerank_results(
        "What is the over-limit fee?",
        candidates,
        top_k=2,
    )

    assert [
        item["chunk_id"]
        for item in results
    ] == ["2", "3"]

    assert results[0]["rerank_score"] == 9.0

    # Original candidates must not be modified.
    assert all(
        "rerank_score" not in item
        for item in candidates
    )


def test_reranker_returns_empty_candidates():

    assert reranker.rerank_results(
        "FD rates",
        [],
    ) == []


def test_reranker_rejects_empty_query():

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        reranker.rerank_results(" ", [])


def test_reranker_rejects_invalid_top_k():

    with pytest.raises(
        ValueError,
        match="top_k must be positive",
    ):
        reranker.rerank_results(
            "FD rates",
            [{"text": "Fixed deposits"}],
            top_k=0,
        )


def test_reranker_processes_batches(monkeypatch):

    batch_sizes = []

    def fake_inference(
        model_name,
        texts,
        max_length,
    ):
        batch_sizes.append(len(texts))

        return np.ones(
            (len(texts), 1),
            dtype=np.float32,
        )

    monkeypatch.setattr(
        onnx_reranker,
        "run_onnx_inference",
        fake_inference,
    )

    candidates = [
        {
            "chunk_id": str(i),
            "text": f"Document {i}",
        }
        for i in range(20)
    ]

    results = reranker.rerank_results(
        "Financial services",
        candidates,
        top_k=5,
    )

    assert batch_sizes == [8, 8, 4]
    assert len(results) == 5


def test_reranker_rejects_non_finite_scores(
    monkeypatch,
):
    monkeypatch.setattr(
        onnx_reranker,
        "run_onnx_inference",
        lambda **kwargs: np.array([[np.nan]]),
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        reranker.rerank_results(
            "FD rates",
            [{"text": "Fixed deposits"}],
        )


def test_reranker_rejects_invalid_score_count(
    monkeypatch,
):
    monkeypatch.setattr(
        onnx_reranker,
        "run_onnx_inference",
        lambda **kwargs: np.array([[1.0], [2.0]]),
    )

    with pytest.raises(
        ValueError,
        match="Unexpected number",
    ):
        reranker.rerank_results(
            "FD rates",
            [{"text": "Fixed deposits"}],
        )
