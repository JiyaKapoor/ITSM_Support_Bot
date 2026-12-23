"""ITSM MCP Server exposing exactly one tool (`insert_ticket`) over Streamable HTTP.

MVP Authorization Shortcut:
    This server acts strictly as an OAuth 2.1 Resource Server (`token_verifier`
    + `AuthSettings`) and never issues tokens. In this MVP, the ITSM support
    desk backend mints short-lived (5-minute) RS256 JWTs directly after user
    login instead of running a full OAuth 2.1 Authorization Server (RFC 8414
    metadata / RFC 7591 dynamic client registration). Clients must send
    `Authorization: Bearer <jwt>` on every HTTP request.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AnyHttpUrl

from src.mcp_server.auth import RS256TokenVerifier
from src.mcp_server.db import PostgresTicketRepository, TicketPriority, TicketRepository


def create_mcp_server(
    *,
    token_verifier: TokenVerifier,
    issuer_url: str,
    resource_server_url: str,
    repository: TicketRepository | None = None,
) -> MCPServer:
    """Create and configure the ITSM MCPServer with exactly one tool: insert_ticket."""
    owned_repo: PostgresTicketRepository | None = None
    active_repo: TicketRepository

    if repository is not None:
        active_repo = repository
    else:
        owned_repo = PostgresTicketRepository.from_env()
        active_repo = owned_repo

    @asynccontextmanager
    async def lifespan(_server: MCPServer[Any]) -> AsyncIterator[None]:
        if owned_repo is not None:
            await owned_repo.open()
        try:
            yield
        finally:
            if owned_repo is not None:
                await owned_repo.close()

    server = MCPServer(
        name="ITSM Ticket Server",
        instructions="Provides idempotent ITSM ticket creation via insert_ticket.",
        token_verifier=token_verifier,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(issuer_url),
            resource_server_url=AnyHttpUrl(resource_server_url),
            required_scopes=["itsm:access"],
            validate_token_resource=True,
        ),
        lifespan=lifespan,
    )

    @server.tool()
    async def insert_ticket(
        title: str,
        description: str,
        priority: TicketPriority,
        request_id: str,
    ) -> dict[str, Any]:
        """Create an ITSM support ticket idempotently using application-supplied request_id."""
        access_token = get_access_token()
        if access_token is None or "tickets:create" not in access_token.scopes:
            raise ToolError("Insufficient scope: 'tickets:create' is required.")

        created_by = access_token.subject or access_token.client_id
        if not created_by:
            raise ToolError("Authenticated token is missing subject ('sub').")

        if not title.strip() or not description.strip() or not request_id.strip():
            raise ToolError("title, description, and request_id must be non-empty.")

        record = await active_repo.insert_ticket(
            title=title.strip(),
            description=description.strip(),
            priority=priority,
            request_id=request_id.strip(),
            created_by=created_by,
        )
        return {
            "id": record.id,
            "request_id": record.request_id,
            "title": record.title,
            "description": record.description,
            "priority": record.priority,
            "created_by": record.created_by,
            "created_at": record.created_at,
            "created": record.created,
        }

    return server


def main() -> None:
    """Run the ITSM MCP server over Streamable HTTP transport."""
    host = os.environ.get("MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("MCP_PORT", "8000"))
    issuer_url = os.environ["MCP_JWT_ISSUER"]
    resource_server_url = os.environ.get(
        "MCP_RESOURCE_SERVER_URL",
        f"http://{host}:{port}/mcp",
    )

    verifier = RS256TokenVerifier()
    server = create_mcp_server(
        token_verifier=verifier,
        issuer_url=issuer_url,
        resource_server_url=resource_server_url,
    )
    server.run(transport="streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
