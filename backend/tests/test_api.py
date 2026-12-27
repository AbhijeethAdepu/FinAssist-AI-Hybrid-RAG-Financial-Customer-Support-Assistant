
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import chat


client = TestClient(app)


def valid_chat_response():
    return {
        "answer": "The over-limit fee is 2.5%, with a minimum of ₹500 [S1].",
        "sources": [
            {
                "citation_id": "S1",
                "source": "sample_3.pdf",
                "page_start": 9,
                "page_end": 9,
                "content_type": "faq",
                "document_code": "FB-POL-CC-2026-V5",
                "chunk_id": "chunk-123",
            }
        ],
        "grounding": {
            "is_valid": True,
            "cited_source_ids": ["S1"],
            "invalid_source_ids": [],
            "missing_citation": False,
            "is_abstention": False,
        },
        "retrieval": {
            "candidate_count": 15,
            "selected_count": 5,
        },
    }


def test_chat_endpoint_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(
        chat,
        "answer_question",
        lambda question: valid_chat_response(),
    )

    response = client.post(
        "/api/chat",
        json={"question": "What is the over-limit fee?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert "2.5%" in data["answer"]
    assert data["sources"][0]["citation_id"] == "S1"
    assert data["grounding"]["is_valid"] is True
    assert data["retrieval"]["candidate_count"] == 15


def test_chat_endpoint_rejects_short_question():
    response = client.post(
        "/api/chat",
        json={"question": "Hi"},
    )

    assert response.status_code == 422


def test_chat_endpoint_rejects_question_over_maximum_length():
    response = client.post(
        "/api/chat",
        json={"question": "A" * 1001},
    )

    assert response.status_code == 422


def test_chat_endpoint_returns_400_for_value_error(monkeypatch):
    def raise_value_error(question):
        raise ValueError("Question cannot be empty.")

    monkeypatch.setattr(
        chat,
        "answer_question",
        raise_value_error,
    )

    response = client.post(
        "/api/chat",
        json={"question": "Test question"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_chat_endpoint_hides_internal_errors(monkeypatch):
    def raise_internal_error(question):
        raise RuntimeError("Sensitive internal details")

    monkeypatch.setattr(
        chat,
        "answer_question",
        raise_internal_error,
    )

    response = client.post(
        "/api/chat",
        json={"question": "Test question"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal error occurred while processing your question."
    )
    assert "Sensitive internal details" not in response.text
