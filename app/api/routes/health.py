"""Liveness and readiness endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_app_settings, get_vector_store
from app.core.config import Settings
from app.models.schemas import HealthResponse, ReadinessResponse
from app.services.vectorstore import VectorStoreService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return basic service liveness information."""
    return HealthResponse(status="ok", version=settings.app_version)


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness check")
async def readiness_check(
    settings: Settings = Depends(get_app_settings),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> ReadinessResponse:
    """Verify ChromaDB connectivity and provider configuration."""
    db_ok = vector_store.health_check()
    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store is not ready.",
        )
    return ReadinessResponse(
        status="ready",
        vector_store=db_ok,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
    )
