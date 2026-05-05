"""
MemBrain — API Authentication Middleware

Provides API key authentication and bearer token verification for FastAPI routes.
"""

from __future__ import annotations

import structlog
from fastapi import HTTPException, Request

logger = structlog.get_logger(__name__)


class APIKeyAuth:
    """FastAPI dependency for API key authentication via Bearer token.

    Checks the ``Authorization: Bearer <key>`` header against the expected
    API key. If the configured key is empty, authentication is skipped
    (development mode).
    """

    def __init__(self, api_key: str) -> None:
        """Initialize the API key authenticator.

        Args:
            api_key: The expected API key. Empty string disables auth.
        """
        self._api_key = api_key
        if not api_key:
            logger.warning(
                "API key authentication is DISABLED (empty key) — "
                "set MEMBRAIN_API_KEY to enable"
            )
        else:
            logger.info("API key authentication enabled")

    async def __call__(self, request: Request) -> None:
        """FastAPI dependency: validate the Authorization header.

        Args:
            request: The incoming FastAPI request.

        Raises:
            HTTPException 401: If the API key is missing or invalid.
        """
        # Skip auth in development mode (empty key)
        if not self._api_key:
            return

        auth_header = request.headers.get("Authorization")
        if not auth_header:
            logger.warning(
                "Missing Authorization header",
                path=request.url.path,
                method=request.method,
            )
            raise HTTPException(
                status_code=401,
                detail="Missing Authorization header",
            )

        # Expect format: "Bearer <key>"
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0] != "Bearer":
            logger.warning(
                "Malformed Authorization header",
                path=request.url.path,
            )
            raise HTTPException(
                status_code=401,
                detail="Malformed Authorization header. Expected: Bearer <key>",
            )

        token = parts[1]
        if token != self._api_key:
            logger.warning(
                "Invalid API key",
                path=request.url.path,
                method=request.method,
            )
            raise HTTPException(
                status_code=401,
                detail="Invalid API key",
            )

        logger.debug(
            "API key authenticated",
            path=request.url.path,
            method=request.method,
        )


class BearerAuth:
    """Bearer token authentication for user-level auth.

    Phase 7: Validates API keys only. JWT verification deferred to Phase 8+.
    """

    def __init__(self, secret: str) -> None:
        """Initialize bearer auth.

        Args:
            secret: Shared secret for token verification (future JWT use).
        """
        self._secret = secret
        logger.info("BearerAuth initialized (API-key mode; JWT in Phase 8+)")

    def verify_token(self, token: str) -> bool:
        """Verify a bearer token.

        Phase 7: Simply checks against the configured secret.
        Phase 8+: Will verify JWT signature, expiry, and claims.

        Args:
            token: The bearer token string.

        Returns:
            True if the token is valid.
        """
        if not self._secret:
            return True  # development mode
        return token == self._secret
