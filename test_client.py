"""Manual end-to-end test for the ITSM MCP server."""

import asyncio
import os
import uuid

import httpx
import httpx2
import jwt
from dotenv import load_dotenv
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

load_dotenv()

KEYCLOAK = os.environ["KEYCLOAK_REALM_URL"]
MCP_URL = os.environ["MCP_RESOURCE_URL"]


def get_token() -> str:
    """Testing only: password login (needs Direct access grants ON)."""
    r = httpx.post(
        f"{KEYCLOAK}/protocol/openid-connect/token",
        data={
            "grant_type": "password",
            "client_id": "supportdesk",
            "client_secret": os.environ["KEYCLOAK_CLIENT_SECRET"],
            "username": "jiya@123",
            "password": "jiya@123",
            "scope": "openid itsm:access tickets:create",
        },
    )
    if r.is_error:
        raise SystemExit(f"Keycloak login failed: {r.status_code} {r.text}")
    return r.json()["access_token"]


async def main() -> None:
    # 1. No token must be rejected
    r = httpx.post(MCP_URL, json={})
    print("Without token:", r.status_code, "(expected 401)")

    # 2. Valid token
    token = get_token()
    claims = jwt.decode(token, options={"verify_signature": False})  # debug only
    print("aud:", claims.get("aud"))
    print("scope:", claims.get("scope"))

    ticket = {
        "summary": "My VPN is down since morning",        
        "priority": "P3",
        "affected_service":"VPN",
        "pinned_facts":[],
        "attempted_steps":[],
        "idempotency_key": str(uuid.uuid4()),
    }

    async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as http:
        transport = streamable_http_client(MCP_URL, http_client=http)
        async with Client(transport) as client:
            tools = await client.list_tools()
            print("Tools:", [t.name for t in tools.tools])

            first = await client.call_tool("insert_ticket", ticket)
            print("First call:", first.is_error, first.content[0].text)

            # 3. Same request_id must not create a second ticket
            second = await client.call_tool("insert_ticket", ticket)
            print("Retry:     ", second.is_error, second.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())