from qdrant_client.http.exceptions import ResponseHandlingException
from unittest.mock import Mock

import httpx
import pytest

from app.retrieval import dense, hybrid
from app.retrieval.hybrid import RetrievalUnavailableError


def make_chunk(chunk_id="chunk-1"):
    return {
        "chunk_id": chunk_id,
        "text": "The over-limit fee is 2.5%.",
        "metadata": {
            "source": "sample_3.pdf",
            "page_start": 9,
            "page_end": 9,
        },
        "score": 1.0,
    }


def unavailable(*args, **kwargs):
    raise httpx.ConnectError("Simulated DNS failure")


# --------------------------------------------------
# Dense retrieval retry tests
# --------------------------------------------------

def test_dense_retries_after_connection_failure(monkeypatch):
    client = Mock()

    client.query_points.side_effect = [
        httpx.ConnectError("Temporary DNS failure"),
        Mock(points=[]),
    ]

    embed = Mock(return_value=[0.1] * 384)
    sleep = Mock()

    monkeypatch.setattr(dense, "embed_query", embed)
    monkeypatch.setattr(
        dense, "get_qdrant_client", lambda: client
    )
    monkeypatch.setattr(dense.time, "sleep", sleep)

    result = dense.search_dense("Credit card fee")

    assert result == []
    assert client.query_points.call_count == 2
    assert embed.call_count == 1
    sleep.assert_called_once_with(1.0)


def test_dense_stops_after_maximum_attempts(monkeypatch):
    client = Mock()

    client.query_points.side_effect = httpx.ConnectError(
        "Persistent DNS failure"
    )

    embed = Mock(return_value=[0.1] * 384)
    sleep = Mock()

    monkeypatch.setattr(dense, "embed_query", embed)
    monkeypatch.setattr(
        dense, "get_qdrant_client", lambda: client
    )
    monkeypatch.setattr(dense.time, "sleep", sleep)

    with pytest.raises(httpx.ConnectError):
        dense.search_dense("Credit card fee")

    assert client.query_points.call_count == 3
    assert embed.call_count == 1
    assert sleep.call_count == 2

    delays = [
        call.args[0]
        for call in sleep.call_args_list
    ]

    assert delays == [1.0, 2.0]


# --------------------------------------------------
# Hybrid retrieval fallback tests
# --------------------------------------------------

def test_hybrid_falls_back_to_sparse(monkeypatch):
    monkeypatch.setattr(
        hybrid, "search_dense", unavailable
    )

    monkeypatch.setattr(
        hybrid,
        "search_sparse",
        lambda *args, **kwargs: [make_chunk()],
    )

    results = hybrid.search_hybrid("Credit card fee")

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["sparse"]
    assert results[0]["dense_rank"] is None
    assert results[0]["sparse_rank"] == 1


def test_hybrid_falls_back_to_dense(monkeypatch):
    def missing_dataset(*args, **kwargs):
        raise FileNotFoundError("chunks.jsonl")

    monkeypatch.setattr(
        hybrid,
        "search_dense",
        lambda *args, **kwargs: [make_chunk()],
    )

    monkeypatch.setattr(
        hybrid, "search_sparse", missing_dataset
    )

    results = hybrid.search_hybrid("Credit card fee")

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["dense"]
    assert results[0]["dense_rank"] == 1
    assert results[0]["sparse_rank"] is None


def test_hybrid_raises_when_both_retrievers_fail(monkeypatch):
    def missing_dataset(*args, **kwargs):
        raise FileNotFoundError("chunks.jsonl")

    monkeypatch.setattr(
        hybrid, "search_dense", unavailable
    )

    monkeypatch.setattr(
        hybrid, "search_sparse", missing_dataset
    )

    with pytest.raises(RetrievalUnavailableError):
        hybrid.search_hybrid("Credit card fee")


def test_hybrid_does_not_hide_programming_errors(monkeypatch):
    def programming_error(*args, **kwargs):
        raise TypeError("Unexpected programming error")

    monkeypatch.setattr(
        hybrid, "search_dense", programming_error
    )

    with pytest.raises(TypeError):
        hybrid.search_hybrid("Credit card fee")


def test_dense_retries_wrapped_qdrant_error(monkeypatch):
    client = Mock()

    wrapped_error = ResponseHandlingException(
        httpx.ConnectError("Simulated DNS failure")
    )

    client.query_points.side_effect = [
        wrapped_error,
        Mock(points=[]),
    ]

    embed = Mock(return_value=[0.1] * 384)
    sleep = Mock()

    monkeypatch.setattr(dense, "embed_query", embed)
    monkeypatch.setattr(
        dense, "get_qdrant_client", lambda: client
    )
    monkeypatch.setattr(dense.time, "sleep", sleep)

    results = dense.search_dense("Credit card fee")

    assert results == []
    assert client.query_points.call_count == 2
    assert embed.call_count == 1
    sleep.assert_called_once_with(1.0)


def test_hybrid_handles_wrapped_qdrant_error(monkeypatch):
    def qdrant_unavailable(*args, **kwargs):
        raise ResponseHandlingException(
            httpx.ConnectError("Persistent DNS failure")
        )

    monkeypatch.setattr(
        hybrid, "search_dense", qdrant_unavailable
    )

    monkeypatch.setattr(
        hybrid,
        "search_sparse",
        lambda *args, **kwargs: [make_chunk()],
    )

    results = hybrid.search_hybrid("Credit card fee")

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["sparse"]
    assert results[0]["dense_rank"] is None
    assert results[0]["sparse_rank"] == 1

