"""Pydantic v2 request and response models for the TraceRAG API."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.security import AccessLevel, UserRole

WORKSPACE_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
SESSION_PATTERN = r"^[a-zA-Z0-9_.:-]{1,128}$"


class StrictSchema(BaseModel):
    """Base schema with strict Pydantic v2 defaults."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TokenRequest(StrictSchema):
    """Request payload for issuing a signed JWT access token."""

    user_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    role: UserRole = "viewer"
    clearance: AccessLevel = "internal"


class TokenResponse(BaseModel):
    """JWT access token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_minutes: int
    user_id: str
    role: UserRole
    clearance: AccessLevel


class QARequest(StrictSchema):
    """Request payload for asking a question against a workspace collection."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    workspace: str = Field(
        default="default",
        pattern=WORKSPACE_PATTERN,
        description="Workspace namespace isolating ChromaDB collections",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Override number of retrieved context chunks before reranking",
    )

    @field_validator("question")
    @classmethod
    def ensure_non_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank.")
        return value.strip()


class ChatStreamRequest(QARequest):
    """Request payload for streaming chat with session-based memory."""

    session_id: Optional[str] = Field(
        default=None,
        pattern=SESSION_PATTERN,
        description="Conversation session ID; generated automatically if omitted",
    )


class SourceChunk(BaseModel):
    """TraceRAG-style citation with exact quote, page number, and character offsets."""

    model_config = ConfigDict(extra="ignore")

    citation_id: int
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    quote: str
    score: Optional[float] = None


class QAResponse(BaseModel):
    """Response payload containing the grounded answer and structured inline citations."""

    model_config = ConfigDict(extra="ignore")

    answer: str
    workspace: str
    model: str
    standalone_question: Optional[str] = None
    retrieval_latency_ms: float = 0.0
    guardrail_status: dict[str, str] = Field(default_factory=dict)
    cited_ids: list[int] = Field(default_factory=list)
    sources: list[SourceChunk] = Field(default_factory=list)


class ChatTurn(BaseModel):
    """A single user/assistant exchange stored in session memory."""

    role: Literal["human", "ai"]
    content: str


class ChatSessionResponse(BaseModel):
    """Session conversation history response."""

    session_id: str
    workspace: str
    turns: list[ChatTurn] = Field(default_factory=list)


class FileIngestionStatus(BaseModel):
    """Processing status for a single uploaded PDF file."""

    model_config = ConfigDict(extra="ignore")

    filename: str
    document_id: str
    file_hash: str
    status: Literal["queued", "processing", "completed", "skipped_duplicate", "failed"]
    chunks_created: int = 0
    pii_redacted: bool = False
    security_flagged: bool = False
    message: Optional[str] = None


class IngestJobResponse(BaseModel):
    """Background ingestion job status response."""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    workspace: str
    status: Literal["queued", "processing", "completed", "partial_failure", "failed"]
    files: list[FileIngestionStatus] = Field(default_factory=list)
    created_at: datetime
    completed_at: Optional[datetime] = None


class IndexedDocumentInfo(BaseModel):
    """Summary metadata for a document stored in a ChromaDB workspace collection."""

    model_config = ConfigDict(extra="ignore")

    document_id: str
    filename: str
    file_hash: str
    workspace: str
    owner_id: str = "system"
    access_level: str = "internal"
    pii_redacted: bool = False
    security_flagged: bool = False
    page_count: int = 0
    chunk_count: int
    ingested_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    """List of indexed documents and chunk counts for a workspace."""

    model_config = ConfigDict(extra="ignore")

    workspace: str
    total_documents: int
    total_chunks: int
    documents: list[IndexedDocumentInfo] = Field(default_factory=list)


class WorkspaceStatsResponse(BaseModel):
    """Collection-level statistics for a workspace."""

    model_config = ConfigDict(extra="ignore")

    workspace: str
    collection_name: str
    total_documents: int
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    """Result of deleting a document from a workspace collection."""

    model_config = ConfigDict(extra="ignore")

    workspace: str
    document_id: str
    deleted_chunks: int
    status: str = "deleted"


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["ok"] = "ok"
    version: str


class ReadinessResponse(BaseModel):
    """Readiness probe response verifying dependencies."""

    status: Literal["ready", "not_ready"]
    vector_store: bool
    llm_provider: str
    embedding_provider: str


class ErrorResponse(BaseModel):
    """Standardized error response payload."""

    error: str
    detail: str
