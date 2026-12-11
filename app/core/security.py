"""JWT authentication and document-level RBAC clearance primitives."""

from datetime import datetime, timedelta, timezone
from typing import Literal

import jwt
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import AuthenticationError

AccessLevel = Literal["public", "internal", "confidential", "restricted"]
UserRole = Literal["viewer", "editor", "admin"]

ACCESS_LEVEL_RANK: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}


class AuthenticatedUser(BaseModel):
    """Represents the authenticated caller and their RBAC clearance."""

    user_id: str
    role: UserRole = "viewer"
    clearance: AccessLevel = "internal"


def allowed_access_levels(clearance: AccessLevel) -> list[str]:
    """Return all access levels at or below the user's clearance rank."""
    max_rank = ACCESS_LEVEL_RANK[clearance]
    return [level for level, rank in ACCESS_LEVEL_RANK.items() if rank <= max_rank]


def create_access_token(
    *,
    user_id: str,
    role: UserRole,
    clearance: AccessLevel,
    settings: Settings,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed HS256 JWT containing user identity, role, and clearance."""
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=settings.jwt_access_token_expire_minutes))
    payload = {
        "sub": user_id,
        "role": role,
        "clearance": clearance,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> AuthenticatedUser:
    """Verify and decode a JWT into an AuthenticatedUser."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
        )
        user_id = payload.get("sub")
        role = payload.get("role", "viewer")
        clearance = payload.get("clearance", "internal")
        if not user_id or role not in ("viewer", "editor", "admin") or clearance not in ACCESS_LEVEL_RANK:
            raise AuthenticationError("JWT token contains invalid claims.")
        return AuthenticatedUser(user_id=str(user_id), role=role, clearance=clearance)
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("JWT token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid JWT token.") from exc
