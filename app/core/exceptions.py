"""Domain exceptions and FastAPI error handlers."""

import logging
from typing import Optional

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base application exception mapped to a structured JSON HTTP response."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.headers = headers or {}


class ConfigurationError(AppError):
    """Raised when required provider settings or packages are missing/invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="configuration_error",
        )


class AuthenticationError(AppError):
    """Raised when JWT or API credentials are missing, expired, or invalid."""

    def __init__(self, message: str = "Authentication required.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="authentication_error",
            headers={"WWW-Authenticate": "Bearer"},
        )


class AuthorizationError(AppError):
    """Raised when an authenticated user lacks RBAC clearance or ownership."""

    def __init__(self, message: str = "Access denied.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="authorization_error",
        )


class PromptInjectionError(AppError):
    """Raised when an input query contains prompt injection payloads."""

    def __init__(self, message: str = "Potential prompt injection detected and blocked.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="prompt_injection_blocked",
        )


class RateLimitExceededError(AppError):
    """Raised when a client exceeds the configured request rate limit."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(
            message=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_code="rate_limit_exceeded",
            headers={"Retry-After": str(retry_after)},
        )


class DocumentValidationError(AppError):
    """Raised when an uploaded document fails validation."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="document_validation_error",
        )


class DocumentNotFoundError(AppError):
    """Raised when a requested document, session, or job cannot be found."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="not_found",
        )


class VectorStoreError(AppError):
    """Raised when a vector store operation fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="vector_store_error",
        )


class LLMInvocationError(AppError):
    """Raised when the upstream LLM provider fails to generate a response."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="llm_invocation_error",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach standardized exception handlers to the FastAPI application."""
    from app.models.schemas import ErrorResponse

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        logger.warning("Application error [%s]: %s", exc.error_code, exc.message)
        payload = ErrorResponse(error=exc.error_code, detail=exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected error occurred. Please check server logs.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )
