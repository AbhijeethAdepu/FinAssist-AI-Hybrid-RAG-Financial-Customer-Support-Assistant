
import logging

from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_service import answer_question
from app.retrieval.hybrid import RetrievalUnavailableError


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api",
    tags=["Chat"],
)


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = answer_question(
            question=request.question,
            conversation_history=[
                message.model_dump()
                for message in request.conversation_history
            ],
        )

        return result

    except RetrievalUnavailableError as exc:
        logger.warning(
            "Knowledge retrieval is temporarily unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The knowledge base is temporarily unavailable. "
                "Please try again shortly."
            ),
            headers={"Retry-After": "5"},
        ) from exc

    except ValueError as exc:
        logger.warning(
            "Chat request validation failed: %s",
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected error while processing chat request."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An internal error occurred while "
                "processing your question."
            ),
        ) from exc
