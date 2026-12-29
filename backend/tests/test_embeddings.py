
import numpy as np
import pytest

from app.ingestion import embedder, onnx_embedder


class FakeONNXInference:

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        model_name,
        texts,
        max_length=512,
    ):
        self.calls.append({
            "model_name": model_name,
            "texts": texts,
            "max_length": max_length,
        })

        hidden_states = np.zeros(
            (len(texts), 3, 384),
            dtype=np.float32,
        )

        # CLS token representation.
        hidden_states[:, 0, 0] = 3.0
        hidden_states[:, 0, 1] = 4.0

        # Non-CLS token to verify correct pooling.
        hidden_states[:, 1, 2] = 10.0

        return hidden_states


@pytest.fixture
def fake_inference(monkeypatch):

    fake = FakeONNXInference()

    monkeypatch.setattr(
        onnx_embedder,
        "run_onnx_inference",
        fake,
    )

    return fake


def test_embed_documents_returns_normalized_vectors(
    fake_inference,
):
    result = embedder.embed_documents([
        "Fixed deposit rules",
        "Credit card fees",
    ])

    assert len(result) == 2
    assert len(result[0]) == 384

    assert result[0][:3] == pytest.approx(
        [0.6, 0.8, 0.0]
    )

    assert np.linalg.norm(result[0]) == pytest.approx(
        1.0
    )


def test_embed_documents_returns_empty_list_for_empty_input():
    assert embedder.embed_documents([]) == []


def test_embed_documents_respects_custom_batch_size(
    fake_inference,
):
    texts = [
        f"Document {i}"
        for i in range(10)
    ]

    result = embedder.embed_documents(
        texts,
        batch_size=4,
    )

    assert len(result) == 10

    assert [
        len(call["texts"])
        for call in fake_inference.calls
    ] == [4, 4, 2]


def test_embed_query_adds_search_instruction(
    fake_inference,
):
    result = embedder.embed_query(
        "  What are FD rates?  "
    )

    assert len(result) == 384

    assert result[:3] == pytest.approx(
        [0.6, 0.8, 0.0]
    )

    assert fake_inference.calls[0]["texts"] == [
        embedder.QUERY_INSTRUCTION
        + "What are FD rates?"
    ]

    assert (
        fake_inference.calls[0]["max_length"]
        == 512
    )


@pytest.mark.parametrize(
    "query",
    ["", " ", "\n\t"],
)
def test_embed_query_rejects_empty_input(query):

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        embedder.embed_query(query)


def test_invalid_embedding_dimension(monkeypatch):

    monkeypatch.setattr(
        onnx_embedder,
        "run_onnx_inference",
        lambda **kwargs: np.ones(
            (1, 3, 128),
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="Unexpected embedding dimension",
    ):
        embedder.embed_query("FD rates")


def test_invalid_batch_size():

    with pytest.raises(
        ValueError,
        match="Batch size must be positive",
    ):
        embedder.embed_documents(
            ["FD rates"],
            batch_size=0,
        )


def test_non_finite_embeddings(monkeypatch):

    monkeypatch.setattr(
        onnx_embedder,
        "run_onnx_inference",
        lambda **kwargs: np.full(
            (1, 3, 384),
            np.nan,
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        embedder.embed_query("FD rates")

