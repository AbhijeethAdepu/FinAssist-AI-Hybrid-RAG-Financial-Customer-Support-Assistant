
import numpy as np
import pytest

from app.ingestion import embedder


class FakeEmbeddingModel:
    max_seq_length = 512

    def __init__(self):
        self.received_texts = None
        self.received_options = None

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_options = kwargs

        return np.array([
            [0.6, 0.8, 0.0]
            for _ in texts
        ])


def test_embed_documents_returns_normalized_vectors(monkeypatch):
    fake_model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedder,
        "load_embedding_model",
        lambda: fake_model,
    )

    result = embedder.embed_documents(
        ["Fixed deposit rules", "Credit card fees"]
    )

    assert len(result) == 2
    assert len(result[0]) == 3
    assert result[0] == pytest.approx([0.6, 0.8, 0.0])

    assert fake_model.received_options["normalize_embeddings"] is True
    assert fake_model.received_options["batch_size"] == 16


def test_embed_documents_returns_empty_list_for_empty_input():
    result = embedder.embed_documents([])

    assert result == []


def test_embed_documents_respects_custom_batch_size(monkeypatch):
    fake_model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedder,
        "load_embedding_model",
        lambda: fake_model,
    )

    embedder.embed_documents(
        ["Question one"],
        batch_size=4,
    )

    assert fake_model.received_options["batch_size"] == 4


def test_embed_query_adds_search_instruction(monkeypatch):
    fake_model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedder,
        "load_embedding_model",
        lambda: fake_model,
    )

    result = embedder.embed_query("  What are FD rates?  ")

    assert result == pytest.approx([0.6, 0.8, 0.0])

    assert fake_model.received_texts == [
        embedder.QUERY_INSTRUCTION + "What are FD rates?"
    ]


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_embed_query_rejects_empty_input(query):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        embedder.embed_query(query)
