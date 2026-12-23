"""RS256 JWT TokenVerifier for the ITSM MCP server.

MVP Authorization Note:
    This verifier validates short-lived (5-minute) RS256 JWTs minted directly by
    the ITSM support desk backend after user login. This is an MVP shortcut
    rather than a full OAuth 2.1 Authorization Server (no RFC 8414 metadata or
    RFC 7591 dynamic client registration). The MCP server acts strictly as a
    Resource Server: it only verifies tokens and never issues them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import jwt
from mcp.server.auth.provider import AccessToken, TokenVerifier


def _extract_scopes(payload: dict[str, Any]) -> list[str]:
    raw_scope = payload.get("scope")
    if isinstance(raw_scope, str):
        return [s for s in raw_scope.split() if s]
    raw_scp = payload.get("scp")
    if isinstance(raw_scp, list):
        return [str(s) for s in raw_scp if str(s).strip()]
    if isinstance(raw_scp, str):
        return [s for s in raw_scp.split() if s]
    return []


class RS256TokenVerifier(TokenVerifier):
    """Verifies RS256 bearer JWTs against public key, issuer, audience, and expiry."""

    async def verify_token(self, token: str) -> AccessToken | None:
        """Verify RS256 JWT and return AccessToken or None (never logs tokens)."""
        if not token:
            return None

        public_key_pem = os.environ.get("MCP_JWT_PUBLIC_KEY", "").strip()
        if not public_key_pem:
            key_path = os.environ.get("MCP_JWT_PUBLIC_KEY_PATH", "").strip()
            if key_path:
                public_key_pem = Path(key_path).read_text(encoding="utf-8")

        issuer = os.environ.get("MCP_JWT_ISSUER", "").strip()
        audience = os.environ.get(
            "MCP_RESOURCE_SERVER_URL",
            os.environ.get("MCP_JWT_AUDIENCE", ""),
        ).strip()

        if not public_key_pem or not issuer or not audience:
            return None

        try:
            payload = jwt.decode(
                token,
                public_key_pem,
                algorithms=["RS256"],
                issuer=issuer,
                audience=audience,
                options={
                    "require": ["iss", "aud", "sub", "exp", "iat"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
            )
        except jwt.InvalidTokenError:
            return None

        sub = payload.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            return None

        exp = payload.get("exp")
        expires_at = int(exp) if isinstance(exp, (int, float)) else None
        scopes = _extract_scopes(payload)
        client_id = str(payload.get("client_id") or sub)

        return AccessToken(
            token=token,
            client_id=client_id,
            scopes=scopes,
            expires_at=expires_at,
            resource=audience,
            subject=sub,
            claims={
                "iss": payload["iss"],
                "aud": payload["aud"],
                "sub": sub,
                "iat": payload["iat"],
                "exp": payload["exp"],
            },
        )
