"""PostgreSQL persistence layer for the insert_ticket MCP tool."""

from __future__ import annotations

import os
import uuid
from typing import Literal, Protocol
import psycopg
from  src.agent.state import StepDict
TicketPriority = Literal["P1", "P2", "P3", "P4"]
from psycopg.types.json import Jsonb
_SELECT_SQL = """
SELECT id FROM tickets WHERE created_by = %s AND idempotency_key = %s
"""
_INSERT_TICKET_SQL = """
INSERT INTO tickets
  (id,idempotency_key,created_by, summary, priority,
   affected_service, pinned_facts, attempted_steps)
VALUES (%s, %s, %s, %s, %s, %s, %s,%s)
ON CONFLICT (created_by, idempotency_key) DO NOTHING
"""


class TicketRepository(Protocol):
    """Repository protocol for idempotent ticket insertion."""

    async def insert_ticket(
        self,
        *,
        summary: str,
        priority: TicketPriority,
        request_id: str,
        created_by: str,
        affected_service: str,     
        pinned_facts: list[str],
        attempted_steps: list[StepDict],   
        
    ) -> str: ...


class PostgresTicketRepository:
    """Parameterized async PostgreSQL repository using direct per-call connections."""

    async def insert_ticket(
        self,
        *,
        summary: str,
        priority: TicketPriority,
        created_by: str,
        affected_service: str,     
        pinned_facts: list[str],
        attempted_steps: list[StepDict], 
        idempotency_key:str,
    ) -> str:
        """Open a Postgres connection, insert idempotently, and return the ticket ID."""
        dsn = os.environ.get("ITSM_DB_DSN", "").strip()
        if not dsn:
            raise ValueError("Database connection string (ITSM_DB_DSN) must not be empty.")

        new_id = f"TCK-{uuid.uuid4().hex[:10].upper()}"
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    _INSERT_TICKET_SQL,
                    (
                        new_id,
                        idempotency_key,
                        created_by,                        
                        summary,
                        priority,
                        affected_service,
                        pinned_facts,
                        attempted_steps,  
                                           
                    ),
                )
                await cur.execute(_SELECT_SQL, (created_by, idempotency_key))
                row = await cur.fetchone()
        if row is None:
            raise RuntimeError("Failed to insert or retrieve ticket.")
        return str(row[0])
