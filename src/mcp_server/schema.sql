-- Schema and least-privilege PostgreSQL role for the ITSM MCP insert_ticket tool.

CREATE TABLE IF NOT EXISTS mcp_tickets (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('P1', 'P2', 'P3', 'P4')),
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_mcp_tickets_created_by ON mcp_tickets (created_by);

-- Least-privilege role: only SELECT and INSERT on mcp_tickets (no UPDATE/DELETE/DDL).
-- Replace 'CHANGE_ME_STRONG_PASSWORD' before running in production.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'itsm_mcp_writer') THEN
        CREATE ROLE itsm_mcp_writer LOGIN PASSWORD 'CHANGE_ME_STRONG_PASSWORD';
    END IF;
END
$$;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM itsm_mcp_writer;
GRANT USAGE ON SCHEMA public TO itsm_mcp_writer;
GRANT SELECT, INSERT ON TABLE mcp_tickets TO itsm_mcp_writer;
