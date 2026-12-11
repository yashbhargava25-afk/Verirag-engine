"""Authentication endpoints for issuing JWT access tokens."""

import secrets
from typing import Optional

from fastapi import APIRouter, Depends, Security
from fastapi.security import APIKeyHeader

from app.api.dependencies import get_app_settings
from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import create_access_token
from app.models.schemas import TokenRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@router.post(
    "/token",
    response_model=TokenResponse,
    summary="Issue a signed JWT with user_id, role, and clearance",
)
async def issue_token(
    payload: TokenRequest,
    api_key: Optional[str] = Security(_api_key_header),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    """Mint an HS256 JWT (requires X-API-Key in production when API_KEY is set)."""
    expected_key = settings.api_key.get_secret_value() if settings.api_key else ""
    if settings.environment == "production":
        if not expected_key or not api_key or not secrets.compare_digest(api_key, expected_key):
            raise AuthenticationError("Valid X-API-Key is required to mint tokens in production.")

    token = create_access_token(
        user_id=payload.user_id,
        role=payload.role,
        clearance=payload.clearance,
        settings=settings,
    )
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_access_token_expire_minutes,
        user_id=payload.user_id,
        role=payload.role,
        clearance=payload.clearance,
    )
