"""FastAPI dependency injection providers, JWT/API-key auth, and rate limiting."""

import secrets
from typing import Optional

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.audit import AuditLogger
from app.core.config import Settings
from app.core.exceptions import AuthenticationError, RateLimitExceededError
from app.core.rate_limit import RateLimiter
from app.core.security import AuthenticatedUser, decode_access_token
from app.services.ingestion import IngestionService
from app.services.memory import SessionMemoryService
from app.services.rag import RAGService
from app.services.vectorstore import VectorStoreService

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Return active Settings stored on app state."""
    return request.app.state.settings


def get_vector_store(request: Request) -> VectorStoreService:
    """Return initialized VectorStoreService."""
    return request.app.state.vector_store


def get_ingestion_service(request: Request) -> IngestionService:
    """Return initialized IngestionService."""
    return request.app.state.ingestion_service


def get_rag_service(request: Request) -> RAGService:
    """Return initialized RAGService."""
    return request.app.state.rag_service


def get_session_memory(request: Request) -> SessionMemoryService:
    """Return initialized SessionMemoryService."""
    return request.app.state.session_memory


def get_audit_logger(request: Request) -> AuditLogger:
    """Return initialized AuditLogger."""
    return request.app.state.audit_logger


def get_rate_limiter(request: Request) -> RateLimiter:
    """Return initialized RateLimiter."""
    return request.app.state.rate_limiter


def get_client_ip(request: Request) -> str:
    """Extract client IP address from request."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def get_current_user(
    request: Request,
    bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
    api_key: Optional[str] = Security(_api_key_header),
    settings: Settings = Depends(get_app_settings),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> AuthenticatedUser:
    """Authenticate caller via Bearer JWT (or static X-API-Key when configured)."""
    if not settings.auth_enabled:
        return AuthenticatedUser(user_id="dev_user", role="admin", clearance="restricted")

    client_ip = get_client_ip(request)

    if bearer is not None and bearer.credentials:
        try:
            return decode_access_token(bearer.credentials, settings)
        except AuthenticationError as exc:
            audit_logger.log_event(
                "auth_failed",
                status="denied",
                client_ip=client_ip,
                details={"reason": exc.message},
            )
            raise

    expected_api_key = settings.api_key.get_secret_value() if settings.api_key else ""
    if expected_api_key and api_key and secrets.compare_digest(api_key, expected_api_key):
        return AuthenticatedUser(user_id="api_key_admin", role="admin", clearance="restricted")

    audit_logger.log_event(
        "auth_failed",
        status="denied",
        client_ip=client_ip,
        details={"reason": "Missing Bearer JWT or valid API key"},
    )
    raise AuthenticationError("Missing or invalid authentication credentials.")


async def enforce_rate_limit(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
    rate_limiter: RateLimiter = Depends(get_rate_limiter),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> AuthenticatedUser:
    """Enforce sliding-window rate limiting per user or IP and return the caller."""
    if not settings.rate_limit_enabled:
        return user

    client_ip = get_client_ip(request)
    rate_key = user.user_id if settings.auth_enabled else client_ip
    try:
        await rate_limiter.check(rate_key)
    except RateLimitExceededError:
        audit_logger.log_event(
            "rate_limit_exceeded",
            status="blocked",
            user_id=user.user_id,
            role=user.role,
            client_ip=client_ip,
            details={"rate_key": rate_key},
        )
        raise
    return user
