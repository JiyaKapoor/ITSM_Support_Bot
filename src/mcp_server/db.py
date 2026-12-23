"""PostgreSQL persistence layer for the insert_ticket MCP tool."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

from psycopg_pool import AsyncConnectionPool

TicketPriority = Literal["P1", "P2", "P3", "P4"]

_INSERT_TICKET_SQL = """
WITH inserted AS (
    INSERT INTO mcp_tickets (id, request_id, title, description, priority, created_by)
    VALUES (%s, %s, %s, %s, %s, %s)
    ON CONFLICT (request_id) DO NOTHING
    RETURNING id, request_id, title, description, priority, created_by, created_at
)
SELECT id, request_id, title, description, priority, created_by, created_at, TRUE AS created
FROM inserted
UNION ALL
SELECT id, request_id, title, description, priority, created_by, created_at, FALSE AS created
FROM mcp_tickets
WHERE request_id = %s
LIMIT 1;
"""


@dataclass(frozen=True, slots=True)
class TicketRecord:
    """Persisted ticket row returned by insert_ticket."""

    id: str
    request_id: str
    title: str
    description: str
    priority: TicketPriority
    created_by: str
    created_at: str
    created: bool


class TicketRepository(Protocol):
    """Repository protocol for idempotent ticket insertion."""

    async def insert_ticket(
        self,
        *,
        title: str,
        description: str,
        priority: TicketPriority,
        request_id: str,
        created_by: str,
    ) -> TicketRecord: ...


class PostgresTicketRepository:
    """Parameterized async PostgreSQL repository using psycopg_pool."""

    def __init__(self, dsn: str) -> None:
        if not dsn.strip():
            raise ValueError("Database connection string (ITSM_DB_DSN) must not be empty.")
        self._pool = AsyncConnectionPool(conninfo=dsn, open=False)

    @classmethod
    def from_env(cls) -> PostgresTicketRepository:
        """Create repository from ITSM_DB_DSN environment variable."""
        dsn = os.environ.get("ITSM_DB_DSN", "").strip()
        return cls(dsn=dsn)

    async def open(self) -> None:
        """Open the connection pool."""
        await self._pool.open()

    async def close(self) -> None:
        """Close the connection pool."""
        await self._pool.close()

    async def insert_ticket(
        self,
        *,
        title: str,
        description: str,
        priority: TicketPriority,
        request_id: str,
        created_by: str,
    ) -> TicketRecord:
        """Insert a ticket idempotently by request_id using parameterized SQL."""
        new_id = f"TCK-{uuid.uuid4().hex[:10].upper()}"
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    _INSERT_TICKET_SQL,
                    (
                        new_id,
                        request_id,
                        title,
                        description,
                        priority,
                        created_by,
                        request_id,
                    ),
                )
                row = await cur.fetchone()
        if row is None:
            raise RuntimeError("Failed to insert or retrieve ticket.")
        return TicketRecord(
            id=str(row[0]),
            request_id=str(row[1]),
            title=str(row[2]),
            description=str(row[3]),
            priority=row[4],
            created_by=str(row[5]),
            created_at=row[6].isoformat() if hasattr(row[6], "isoformat") else str(row[6]),
            created=bool(row[7]),
        )
