
from unittest.mock import Mock

import pytest

from app.services import rag_service
from app.generation.grounding import ABSTENTION_MESSAGE


@pytest.fixture
def mock_pipeline(monkeypatch):
    candidates = [
        {"chunk_id": "chunk-1"},
        {"chunk_id": "chunk-2"},
    ]

    sources = [
        {
            "citation_id": "S1",
            "source": "sample_3.pdf",
        },
        {
            "citation_id": "S2",
            "source": "sample_3.pdf",
        },
    ]

    retrieval = Mock(return_value=candidates)
    reranker = Mock(return_value=candidates)
    context_builder = Mock(
        return_value=("Retrieved financial evidence", sources)
    )
    generator = Mock(
        return_value="The over-limit fee is 2.5% [S1]."
    )
    contextualizer = Mock(
        return_value="Does the over-limit fee apply to FinBase Neo?"
    )

    monkeypatch.setattr(
        rag_service, "search_hybrid", retrieval
    )
    monkeypatch.setattr(
        rag_service, "rerank_results", reranker
    )
    monkeypatch.setattr(
        rag_service, "build_context", context_builder
    )
    monkeypatch.setattr(
        rag_service, "generate_answer", generator
    )
    monkeypatch.setattr(
        rag_service, "contextualize_question", contextualizer
    )

    return {
        "retrieval": retrieval,
        "reranker": reranker,
        "context_builder": context_builder,
        "generator": generator,
        "contextualizer": contextualizer,
    }


def test_valid_answer_returns_only_cited_sources(mock_pipeline):
    result = rag_service.answer_question(
        "What is the over-limit fee?"
    )

    assert "2.5%" in result["answer"]
    assert result["grounding"]["is_valid"] is True
    assert result["grounding"]["is_abstention"] is False

    assert len(result["sources"]) == 1
    assert result["sources"][0]["citation_id"] == "S1"

    assert result["retrieval"]["candidate_count"] == 2
    assert result["retrieval"]["selected_count"] == 2

    mock_pipeline["contextualizer"].assert_not_called()


@pytest.mark.parametrize(
    "invalid_answer",
    [
        "The over-limit fee is 2.5% [S99].",
        "The over-limit fee is 2.5%.",
        ABSTENTION_MESSAGE + " Bitcoin costs 90000 dollars.",
        "",
    ],
)
def test_invalid_answer_is_replaced_with_abstention(
    mock_pipeline,
    invalid_answer,
):
    mock_pipeline["generator"].return_value = invalid_answer

    result = rag_service.answer_question(
        "What is the over-limit fee?"
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["grounding"]["is_valid"] is True
    assert result["grounding"]["is_abstention"] is True


def test_pure_abstention_removes_sources(mock_pipeline):
    mock_pipeline["generator"].return_value = ABSTENTION_MESSAGE

    result = rag_service.answer_question(
        "What is the current Bitcoin price?"
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["grounding"]["is_abstention"] is True


def test_empty_retrieval_skips_generation(mock_pipeline):
    mock_pipeline["retrieval"].return_value = []

    result = rag_service.answer_question(
        "What is the current Bitcoin price?"
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["retrieval"]["candidate_count"] == 0
    assert result["retrieval"]["selected_count"] == 0

    mock_pipeline["reranker"].assert_not_called()
    mock_pipeline["generator"].assert_not_called()


def test_follow_up_uses_contextualized_question(mock_pipeline):
    history = [
        {
            "role": "user",
            "content": "What is the over-limit fee?",
        },
        {
            "role": "assistant",
            "content": "The over-limit fee is 2.5%.",
        },
    ]

    rag_service.answer_question(
        question="Does this apply to FinBase Neo?",
        conversation_history=history,
    )

    mock_pipeline["contextualizer"].assert_called_once_with(
        question="Does this apply to FinBase Neo?",
        conversation_history=history,
    )

    mock_pipeline["retrieval"].assert_called_once_with(
        query="Does the over-limit fee apply to FinBase Neo?",
        top_k=40,
        dense_k=20,
        sparse_k=20,
    )


def test_empty_reranking_skips_generation(mock_pipeline):
    mock_pipeline["reranker"].return_value = []

    result = rag_service.answer_question(
        "What is the over-limit fee?"
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["retrieval"]["selected_count"] == 0

    mock_pipeline["generator"].assert_not_called()


def test_empty_context_skips_generation(mock_pipeline):
    mock_pipeline["context_builder"].return_value = ("", [])

    result = rag_service.answer_question(
        "What is the over-limit fee?"
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []

    mock_pipeline["generator"].assert_not_called()
