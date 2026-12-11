"""Streaming SSE chat endpoints with session-based conversation memory."""

import uuid

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    enforce_rate_limit,
    get_client_ip,
    get_rag_service,
    get_session_memory,
)
from app.core.security import AuthenticatedUser
from app.models.schemas import (
    WORKSPACE_PATTERN,
    ChatSessionResponse,
    ChatStreamRequest,
)
from app.services.memory import SessionMemoryService
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["Streaming Chat"])


@router.post(
    "/stream",
    summary="Stream grounded RAG responses via Server-Sent Events (SSE) with citations",
)
async def stream_chat(
    request: Request,
    payload: ChatStreamRequest,
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    rag_service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Reformulate follow-ups, stream answer tokens, and emit final citation metadata."""
    client_ip = get_client_ip(request)
    session_id = payload.session_id or uuid.uuid4().hex

    # Run prompt-injection guardrail before opening the SSE stream
    rag_service.validate_query(
        payload.question,
        workspace=payload.workspace,
        user=user,
        client_ip=client_ip,
    )

    event_stream = rag_service.stream_ask(
        payload.question,
        session_id=session_id,
        workspace=payload.workspace,
        top_k=payload.top_k,
        user=user,
        client_ip=client_ip,
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionResponse,
    summary="Retrieve conversation turns for a chat session",
)
async def get_chat_session(
    session_id: str,
    workspace: str = Query(default="default", pattern=WORKSPACE_PATTERN),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    memory: SessionMemoryService = Depends(get_session_memory),
) -> ChatSessionResponse:
    """Return stored user/assistant turns for the caller's session."""
    turns = await memory.get_turns(user.user_id, workspace, session_id)
    return ChatSessionResponse(session_id=session_id, workspace=workspace, turns=turns)


@router.delete(
    "/sessions/{session_id}",
    summary="Clear conversation history for a chat session",
)
async def clear_chat_session(
    session_id: str,
    workspace: str = Query(default="default", pattern=WORKSPACE_PATTERN),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    memory: SessionMemoryService = Depends(get_session_memory),
) -> dict[str, str | bool]:
    """Delete stored turns for the caller's session."""
    cleared = await memory.clear_session(user.user_id, workspace, session_id)
    return {"session_id": session_id, "workspace": workspace, "cleared": cleared}
