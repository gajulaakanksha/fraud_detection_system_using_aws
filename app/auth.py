"""
app/auth.py — FastAPI authentication dependency.

Provides the `verify_auth` dependency that protects sensitive endpoints.

Two authentication modes are supported:

1. **JWT mode** (enabled when `JWT_SECRET` is set in settings):
   If the `X-API-Key` header value starts with "Bearer ", the token is
   extracted and validated using `python-jose`:
   - Signature verification (HMAC HS256)
   - Expiry (`exp` claim)
   - Issuer (`iss` claim, checked against `JWT_ISSUER` when set)
   Raises HTTP 401 with "Invalid or expired token" on any failure.

2. **API key mode** (default):
   The header value is compared directly against `settings.API_KEY`.
   Raises HTTP 401 with "Invalid or missing API key" if absent or mismatched.

Requirements: 6.1, 6.2, 6.3
"""

from __future__ import annotations

import logging

from fastapi import Header, HTTPException
from jose import JWTError, jwt

from app.config import Settings

logger = logging.getLogger(__name__)

# Instantiate settings once at module level (already validated by main.py on
# startup; importing here is safe because pydantic-settings caches the object).
settings = Settings()


async def verify_auth(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency — enforces API key or JWT authentication.

    Inject via ``Depends(verify_auth)`` on any route that requires auth.

    Raises:
        HTTPException(401): When authentication fails or credentials are absent.
    """
    # ── JWT path ──────────────────────────────────────────────────────────────
    # Only attempted when JWT_SECRET is configured AND the header value looks
    # like a Bearer token.
    if settings.JWT_SECRET and x_api_key and x_api_key.startswith("Bearer "):
        token = x_api_key[len("Bearer "):]
        _validate_jwt(token)
        return

    # ── API key path ──────────────────────────────────────────────────────────
    if x_api_key != settings.API_KEY:
        logger.warning("Authentication failed: invalid or missing API key")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
        )


def _validate_jwt(token: str) -> None:
    """Decode and verify a JWT token using python-jose.

    Validates:
    - Signature (HMAC HS256 with ``JWT_SECRET``)
    - Expiry (``exp`` claim)
    - Issuer (``iss`` claim, if ``JWT_ISSUER`` is configured)

    Raises:
        HTTPException(401): On any JWT validation failure.
    """
    options: dict = {"verify_exp": True}
    decode_kwargs: dict = {
        "algorithms": ["HS256"],
        "options": options,
    }

    # Only enforce issuer validation when JWT_ISSUER is explicitly configured.
    if settings.JWT_ISSUER:
        decode_kwargs["issuer"] = settings.JWT_ISSUER

    try:
        jwt.decode(
            token,
            settings.JWT_SECRET,  # type: ignore[arg-type]  # guarded by caller
            **decode_kwargs,
        )
    except JWTError as exc:
        logger.warning("JWT validation failed: %s", exc)
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
        ) from exc
