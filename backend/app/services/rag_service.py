
import logging

from app.retrieval.hybrid import search_hybrid
from app.retrieval.reranker import rerank_results
from app.services.context_builder import build_context
from app.generation.llm import (
    contextualize_question,
    generate_answer,
)
from app.generation.grounding import (
    ABSTENTION_MESSAGE,
    validate_citations,
)


logger = logging.getLogger(__name__)


def build_abstention_response(
    candidate_count: int = 0,
    selected_count: int = 0,
) -> dict:
    """Return a standardized safe abstention response."""

    return {
        "answer": ABSTENTION_MESSAGE,
        "sources": [],
        "grounding": validate_citations(
            answer=ABSTENTION_MESSAGE,
            sources=[],
        ),
        "retrieval": {
            "candidate_count": candidate_count,
            "selected_count": selected_count,
        },
    }


def answer_question(
    question: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict:
    """
    Answer financial support questions using Hybrid RAG.

    Pipeline:
    1. Validate the question.
    2. Contextualize follow-up questions.
    3. Retrieve dense and sparse candidates.
    4. Combine rankings using Reciprocal Rank Fusion.
    5. Rerank candidates using a cross-encoder.
    6. Build context with source references.
    7. Generate a grounded answer using Gemini.
    8. Enforce citation validation.
    9. Return only cited source references.

    Conversation history is used only to clarify the latest
    question and is never treated as financial evidence.
    """

    # 1. Validate input
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    # 2. Resolve follow-up references
    if conversation_history:
        question = contextualize_question(
            question=question,
            conversation_history=conversation_history,
        )

    if not question or not question.strip():
        raise ValueError(
            "Question contextualization returned an empty question."
        )

    question = question.strip()

    # 3. Retrieve hybrid candidates
    candidates = search_hybrid(
        query=question,
        top_k=40,
        dense_k=20,
        sparse_k=20,
    )

    # 4. Handle empty retrieval
    if not candidates:
        logger.info("No retrieval candidates found.")

        return build_abstention_response()

    # 5. Rerank candidates
    selected = rerank_results(
        query=question,
        candidates=candidates,
        top_k=5,
    )

    if not selected:
        return build_abstention_response(
            candidate_count=len(candidates),
        )

    # 6. Build context and source references
    context, sources = build_context(
        results=selected,
        max_chunks=5,
    )

    if not context or not context.strip() or not sources:
        logger.warning("Retrieved context is empty.")

        return build_abstention_response(
            candidate_count=len(candidates),
            selected_count=len(selected),
        )

    # 7. Generate answer
    answer = generate_answer(
        question=question,
        context=context,
    )

    # 8. Validate citation references
    grounding = validate_citations(
        answer=answer,
        sources=sources,
    )

    # 9. Reject structurally invalid answers
    if not grounding["is_valid"]:
        logger.warning(
            "Generated answer failed citation validation. "
            "Invalid source IDs: %s. Missing citation: %s.",
            grounding["invalid_source_ids"],
            grounding["missing_citation"],
        )

        return build_abstention_response(
            candidate_count=len(candidates),
            selected_count=len(selected),
        )

    # 10. Handle pure abstention
    if grounding["is_abstention"]:
        return build_abstention_response(
            candidate_count=len(candidates),
            selected_count=len(selected),
        )

    # 11. Return only sources actually cited in the answer
    cited_ids = set(grounding["cited_source_ids"])

    cited_sources = [
        source
        for source in sources
        if source["citation_id"] in cited_ids
    ]

    # 12. Return structured response
    return {
        "answer": answer,
        "sources": cited_sources,
        "grounding": grounding,
        "retrieval": {
            "candidate_count": len(candidates),
            "selected_count": len(selected),
        },
    }
