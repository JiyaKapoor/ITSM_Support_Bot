"""HTTP integration tests for the ITSM MCP server (auth, scopes, and idempotency)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx2
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.transport_security import TransportSecuritySettings

from src.mcp_server.auth import RS256TokenVerifier
from src.mcp_server.db import TicketPriority, TicketRecord
from src.mcp_server.server import create_mcp_server

ISSUER = "https://support-desk.internal"


def _generate_rsa_keypair() -> tuple[str, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_pem, public_pem


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _mint_jwt(
    private_pem: str,
    *,
    issuer: str = ISSUER,
    audience: str,
    sub: str = "user-42",
    scopes: str = "itsm:access tickets:create",
    ttl_seconds: int = 300,
    omit_claims: tuple[str, ...] = (),
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": sub,
        "iat": now,
        "exp": now + ttl_seconds,
        "scope": scopes,
    }
    for claim in omit_claims:
        payload.pop(claim, None)
    return jwt.encode(payload, private_pem, algorithm="RS256")


@dataclass
class InMemoryTicketRepository:
    """In-memory stand-in for PostgresTicketRepository enforcing request_id uniqueness."""

    rows: dict[str, TicketRecord]

    def __init__(self) -> None:
        self.rows = {}

    async def insert_ticket(
        self,
        *,
        title: str,
        description: str,
        priority: TicketPriority,
        request_id: str,
        created_by: str,
    ) -> TicketRecord:
        existing = self.rows.get(request_id)
        if existing is not None:
            return TicketRecord(
                id=existing.id,
                request_id=existing.request_id,
                title=existing.title,
                description=existing.description,
                priority=existing.priority,
                created_by=existing.created_by,
                created_at=existing.created_at,
                created=False,
            )
        record = TicketRecord(
            id=f"TCK-{uuid.uuid4().hex[:10].upper()}",
            request_id=request_id,
            title=title,
            description=description,
            priority=priority,
            created_by=created_by,
            created_at="2026-12-23T00:00:00+00:00",
            created=True,
        )
        self.rows[request_id] = record
        return record


async def _start_test_server():
    private_pem, public_pem = _generate_rsa_keypair()
    other_private_pem, _ = _generate_rsa_keypair()
    port = _free_port()
    resource_url = f"http://localhost:{port}/mcp"

    repo = InMemoryTicketRepository()
    os.environ["MCP_JWT_PUBLIC_KEY"] = public_pem
    os.environ["MCP_JWT_ISSUER"] = ISSUER
    os.environ["MCP_RESOURCE_SERVER_URL"] = resource_url
    verifier = RS256TokenVerifier()
    mcp_server = create_mcp_server(
        token_verifier=verifier,
        issuer_url=ISSUER,
        resource_server_url=resource_url,
        repository=repo,
    )
    app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
        ),
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    task = asyncio.create_task(uvicorn_server.serve())

    # Wait for server socket to listen
    for _ in range(50):
        if uvicorn_server.started:
            break
        await asyncio.sleep(0.05)

    return {
        "url": resource_url,
        "repo": repo,
        "private_pem": private_pem,
        "other_private_pem": other_private_pem,
        "uvicorn": uvicorn_server,
        "task": task,
    }


async def _stop_test_server(ctx: dict[str, Any]) -> None:
    ctx["uvicorn"].should_exit = True
    await ctx["task"]


def _mcp_init_payload() -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest-client", "version": "1.0"},
        },
    }


def test_http_auth_401_and_403_responses() -> None:
    async def _run() -> None:
        ctx = await _start_test_server()
        try:
            url = ctx["url"]
            priv = ctx["private_pem"]
            other_priv = ctx["other_private_pem"]
            headers_base = {"Accept": "application/json, text/event-stream"}

            async with httpx2.AsyncClient(trust_env=False) as client:
                # Missing token -> 401
                r_missing = await client.post(
                    url, json=_mcp_init_payload(), headers=headers_base
                )
                assert r_missing.status_code == 401, r_missing.text

                # Expired token -> 401
                expired = _mint_jwt(priv, audience=url, ttl_seconds=-10)
                r_exp = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {expired}"},
                )
                assert r_exp.status_code == 401

                # Wrong issuer -> 401
                wrong_iss = _mint_jwt(priv, issuer="https://evil.example", audience=url)
                r_iss = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {wrong_iss}"},
                )
                assert r_iss.status_code == 401

                # Wrong audience -> 401
                wrong_aud = _mint_jwt(priv, audience="http://127.0.0.1:9999/mcp")
                r_aud = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {wrong_aud}"},
                )
                assert r_aud.status_code == 401

                # Badly signed token -> 401
                bad_sig = _mint_jwt(other_priv, audience=url)
                r_sig = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {bad_sig}"},
                )
                assert r_sig.status_code == 401

                # Missing required claim (iat) -> 401
                no_iat = _mint_jwt(priv, audience=url, omit_claims=("iat",))
                r_iat = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {no_iat}"},
                )
                assert r_iat.status_code == 401

                # Missing itsm:access scope -> 403
                no_access = _mint_jwt(priv, audience=url, scopes="tickets:create")
                r_403 = await client.post(
                    url,
                    json=_mcp_init_payload(),
                    headers={**headers_base, "Authorization": f"Bearer {no_access}"},
                )
                assert r_403.status_code == 403
        finally:
            await _stop_test_server(ctx)

    asyncio.run(_run())


def test_http_valid_token_tool_scope_and_idempotency() -> None:
    async def _run() -> None:
        ctx = await _start_test_server()
        try:
            url = ctx["url"]
            priv = ctx["private_pem"]
            repo: InMemoryTicketRepository = ctx["repo"]

            # 1. Valid token with itsm:access + tickets:create
            valid_token = _mint_jwt(
                priv,
                audience=url,
                sub="agent-user-42",
                scopes="itsm:access tickets:create",
            )
            async with httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {valid_token}"},
                trust_env=False,
            ) as http_client:
                async with streamable_http_client(
                    url, http_client=http_client
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()

                        tools = await session.list_tools()
                        assert [t.name for t in tools.tools] == ["insert_ticket"]

                        # First call creates ticket
                        res1 = await session.call_tool(
                            "insert_ticket",
                            {
                                "title": "Webhook 500",
                                "description": "Fails on retry",
                                "priority": "P1",
                                "request_id": "req-100",
                            },
                        )
                        assert not res1.is_error
                        data1 = json.loads(res1.content[0].text)
                        assert data1["created"] is True
                        assert data1["created_by"] == "agent-user-42"

                        # Retry with same request_id returns existing ticket
                        res2 = await session.call_tool(
                            "insert_ticket",
                            {
                                "title": "Webhook 500",
                                "description": "Fails on retry",
                                "priority": "P1",
                                "request_id": "req-100",
                            },
                        )
                        assert not res2.is_error
                        data2 = json.loads(res2.content[0].text)
                        assert data2["created"] is False
                        assert data2["id"] == data1["id"]
                        assert len(repo.rows) == 1

            # 2. Token with itsm:access but missing tickets:create -> tool error
            no_create_token = _mint_jwt(
                priv,
                audience=url,
                sub="agent-user-42",
                scopes="itsm:access",
            )
            async with httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {no_create_token}"},
                trust_env=False,
            ) as http_client:
                async with streamable_http_client(
                    url, http_client=http_client
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        res_err = await session.call_tool(
                            "insert_ticket",
                            {
                                "title": "Should fail",
                                "description": "Missing tickets:create",
                                "priority": "P2",
                                "request_id": "req-200",
                            },
                        )
                        assert res_err.is_error is True
                        assert "tickets:create" in res_err.content[0].text
                        assert len(repo.rows) == 1
        finally:
            await _stop_test_server(ctx)

    asyncio.run(_run())
