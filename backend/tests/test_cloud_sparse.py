from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from app.retrieval import sparse


def make_chunk(chunk_id="chunk-1"):
    return {
        "chunk_id": chunk_id,
        "text": "Credit card over-limit fee is 500 rupees.",
        "metadata": {
            "source": "sample_3.pdf",
            "page_start": 9,
        },
    }


@pytest.fixture(autouse=True)
def clear_bm25_cache():
    sparse.load_bm25_index.cache_clear()
    yield
    sparse.load_bm25_index.cache_clear()


@pytest.fixture
def cloud_client(monkeypatch):
    client = Mock()

    monkeypatch.setattr(
        sparse.settings,
        "qdrant_url",
        "https://example.invalid",
    )

    monkeypatch.setattr(
        sparse,
        "get_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        sparse.time,
        "sleep",
        lambda _: None,
    )

    return client


def test_validate_chunks_sorts_ids():
    chunks = [
        make_chunk("chunk-2"),
        make_chunk("chunk-1"),
    ]

    result = sparse.validate_chunks(chunks)

    assert [c["chunk_id"] for c in result] == [
        "chunk-1",
        "chunk-2",
    ]


def test_validate_chunks_rejects_duplicates():
    with pytest.raises(sparse.SparseCorpusUnavailableError):
        sparse.validate_chunks([
            make_chunk(),
            make_chunk(),
        ])


def test_validate_chunks_rejects_empty_corpus():
    with pytest.raises(sparse.SparseCorpusUnavailableError):
        sparse.validate_chunks([])


def test_validate_chunks_rejects_invalid_payload():
    chunk = make_chunk()
    chunk["text"] = ""

    with pytest.raises(sparse.SparseCorpusUnavailableError):
        sparse.validate_chunks([chunk])


def test_cloud_pagination(cloud_client):
    cloud_client.scroll.side_effect = [
        (
            [SimpleNamespace(payload=make_chunk("chunk-1"))],
            "next-page",
        ),
        (
            [SimpleNamespace(payload=make_chunk("chunk-2"))],
            None,
        ),
    ]

    chunks = sparse.load_cloud_chunks()

    assert len(chunks) == 2
    assert cloud_client.scroll.call_count == 2

    calls = cloud_client.scroll.call_args_list

    assert calls[0].kwargs["offset"] is None
    assert calls[1].kwargs["offset"] == "next-page"
    assert calls[0].kwargs["with_vectors"] is False


def test_cloud_retry_success(cloud_client):
    cloud_client.scroll.side_effect = [
        httpx.ConnectError("Temporary network failure"),
        (
            [SimpleNamespace(payload=make_chunk())],
            None,
        ),
    ]

    chunks = sparse.load_cloud_chunks()

    assert len(chunks) == 1
    assert cloud_client.scroll.call_count == 2


def test_cloud_retry_exhausted(cloud_client):
    cloud_client.scroll.side_effect = httpx.ConnectError(
        "Network unavailable"
    )

    with pytest.raises(sparse.SparseCorpusUnavailableError):
        sparse.load_cloud_chunks()

    assert cloud_client.scroll.call_count == sparse.MAX_ATTEMPTS


def test_cloud_initialization_when_local_missing(
    monkeypatch,
    tmp_path,
    cloud_client,
):
    monkeypatch.setattr(
        sparse,
        "DATASET_FILE",
        tmp_path / "missing.jsonl",
    )

    cloud_client.scroll.return_value = (
        [SimpleNamespace(payload=make_chunk())],
        None,
    )

    index, chunks = sparse.load_bm25_index()

    assert index.corpus_size == 1
    assert len(chunks) == 1


def test_bm25_cache_reuses_cloud_index(
    monkeypatch,
    tmp_path,
    cloud_client,
):
    monkeypatch.setattr(
        sparse,
        "DATASET_FILE",
        tmp_path / "missing.jsonl",
    )

    cloud_client.scroll.return_value = (
        [SimpleNamespace(payload=make_chunk())],
        None,
    )

    first_index, _ = sparse.load_bm25_index()
    second_index, _ = sparse.load_bm25_index()

    assert first_index is second_index
    assert cloud_client.scroll.call_count == 1


def test_cloud_propagates_unexpected_errors(cloud_client):
    cloud_client.scroll.side_effect = TypeError(
        "Unexpected programming error"
    )

    with pytest.raises(TypeError):
        sparse.load_cloud_chunks()

    assert cloud_client.scroll.call_count == 1