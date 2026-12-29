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
import asyncio
import sys
import anyio
import os
from src.agent.state import StepDict
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AnyHttpUrl

from src.mcp_server.auth import RS256TokenVerifier
from src.mcp_server.db import PostgresTicketRepository, TicketPriority, TicketRepository
#To make this production ready, the db connection should be taken from a connection pool rather than opening a new connection for every request

def create_mcp_server(
    *,
    token_verifier: TokenVerifier,
    issuer_url: str,
    resource_server_url: str,
) -> MCPServer:
    """Create and configure the ITSM MCPServer with exactly one tool: insert_ticket."""

    server = MCPServer(
        name="ITSM Ticket Server",
        instructions="Provides idempotent ITSM ticket creation via insert_ticket.",
        token_verifier=token_verifier,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(issuer_url),#Informs where to get the token from, here it will be one of our backend end point 
            resource_server_url=AnyHttpUrl(resource_server_url), # This is the url of the MCP server 
            required_scopes=["itsm:access"],# It checks if the incoming token has all the required scopes 
            validate_token_resource=True,   #checks if the incoming token is for this mcp server by matching AccessToken.resource=resource_Server
        )
    )

    @server.tool()
    async def insert_ticket(
        *,        
        summary: str,
        priority: TicketPriority,
        affected_service: str,     
        pinned_facts: list[str],
        attempted_steps: list[StepDict], 
        idempotency_key:str
    ) -> str:
        """Create an ITSM support ticket idempotently and return its ticket ID."""
        access_token = get_access_token()
        if access_token is None or "tickets:create" not in access_token.scopes:
            raise ToolError("Insufficient scope: 'tickets:create' is required.")

        created_by = access_token.subject or access_token.client_id       
        active_repo=PostgresTicketRepository()
        return await active_repo.insert_ticket(
            summary=summary.strip(),            
            priority=priority,           
            created_by=created_by,
            affected_service=affected_service,
            pinned_facts=pinned_facts,
            attempted_steps=attempted_steps,
            idempotency_key=idempotency_key,
        )

    return server


def main() -> None:
    """Run the ITSM MCP server over Streamable HTTP transport."""
    host = os.environ.get("MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("MCP_PORT", "8000"))
    issuer_url = os.environ["KEYCLOAK_REALM_URL"]
    resource_server_url = os.environ.get(
        "MCP_RESOURCE_URL",
        f"http://{host}:{port}/mcp",
    )

    verifier = RS256TokenVerifier()
    server = create_mcp_server(
        token_verifier=verifier,
        issuer_url=issuer_url,
        resource_server_url=resource_server_url,
    )
    options = {"loop_factory": asyncio.SelectorEventLoop} if sys.platform == "win32" else {}

    anyio.run(
        lambda: server.run_streamable_http_async(host=host, port=port),
        backend_options=options,
    )


if __name__ == "__main__":
    main()
