"""Question-answering endpoints powered by guarded hybrid retrieval, reranking, and LCEL."""

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import enforce_rate_limit, get_client_ip, get_rag_service
from app.core.security import AuthenticatedUser
from app.models.schemas import QARequest, QAResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/qa", tags=["RAG Q&A"])


@router.post(
    "",
    response_model=QAResponse,
    summary="Ask a question with hybrid retrieval, reranking, RBAC, and exact citations",
)
async def ask_question(
    request: Request,
    payload: QARequest,
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    rag_service: RAGService = Depends(get_rag_service),
) -> QAResponse:
    """Run guarded hybrid retrieval, cross-encoder reranking, and LCEL generation."""
    return await rag_service.ask(
        question=payload.question,
        workspace=payload.workspace,
        top_k=payload.top_k,
        user=user,
        client_ip=get_client_ip(request),
    )
