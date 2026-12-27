
from app.retrieval.hybrid import search_hybrid
from app.retrieval.diversity import diversify_results
from app.services.context_builder import build_context
from app.generation.llm import generate_answer
from app.generation.grounding import validate_citations


ABSTENTION_MESSAGE = (
    "I couldn't find sufficient information in the available "
    "FinBase documents to answer that question."
)


def answer_question(question: str) -> dict:
    """
    Answer a financial support question using the Hybrid RAG pipeline.

    Pipeline:
    1. Validate the question.
    2. Retrieve candidates using dense + sparse hybrid search.
    3. Preserve the original RRF ranking.
    4. Select the top two relevant chunks.
    5. Build context with source references.
    6. Generate a grounded answer using Gemini.
    7. Validate citations against retrieved sources.
    """

    # 1. Validate input
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    # 2. Retrieve candidates using hybrid search
    candidates = search_hybrid(
        query=question,
        top_k=20,
    )

    # 3. Handle cases where retrieval returns no results
    if not candidates:
        return {
            "answer": ABSTENTION_MESSAGE,
            "sources": [],
            "grounding": validate_citations(
                ABSTENTION_MESSAGE,
                [],
            ),
            "retrieval": {
                "candidate_count": 0,
                "selected_count": 0,
            },
        }

    # 4. Preserve the original hybrid RRF ranking
    selected = diversify_results(
        results=candidates,
        top_k=5,
    )

    # 5. Build context and source references
    context, sources = build_context(
        results=selected,
        max_chunks=5,
    )

    # 6. Generate answer using Gemini
    answer = generate_answer(
        question=question,
        context=context,
    )

    # 7. Validate citations
    grounding = validate_citations(
        answer=answer,
        sources=sources,
    )

    # 8. Return structured response
    return {
        "answer": answer,
        "sources": sources,
        "grounding": grounding,
        "retrieval": {
            "candidate_count": len(candidates),
            "selected_count": len(selected),
        },
    }
