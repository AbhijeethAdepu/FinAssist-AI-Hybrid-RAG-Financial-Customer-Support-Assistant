
from pydantic import BaseModel, Field

class ConversationMessage(BaseModel):
    role: str = Field(
        ...,
        pattern="^(user|assistant)$",
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Customer question",
    )
    conversation_history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=6,
        description="Recent conversation turns",
    )


class SourceResponse(BaseModel):
    citation_id: str
    source: str
    page_start: int | None = None
    page_end: int | None = None
    content_type: str
    document_code: str | None = None
    chunk_id: str | None = None


class GroundingResponse(BaseModel):
    is_valid: bool
    cited_source_ids: list[str]
    invalid_source_ids: list[str]
    missing_citation: bool
    is_abstention: bool


class RetrievalResponse(BaseModel):
    candidate_count: int
    selected_count: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    grounding: GroundingResponse
    retrieval: RetrievalResponse
