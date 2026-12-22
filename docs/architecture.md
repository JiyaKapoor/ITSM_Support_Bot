# Production Support Agent Architecture

## 1. System Overview
A 6-node LangGraph `StateGraph` customer support harness backed by PostgreSQL:
- **Checkpointing:** `AsyncPostgresSaver` keyed by `thread_id`
- **Cross-session memory:** `AsyncPostgresStore` keyed by `("users", user_id)`
- **HITL approval:** `interrupt()` inside `hitl_approval_gate_node`, resumed via `Command(resume=...)`


## 2. Graph Topology & Routers
```text
START
  │
  ▼
[1. context_hydrator]
  │
  ▼
[2. summarize_context]        # SummarizationMiddleware.abefore_model
  │
  ▼
[3. turn_evaluator]
  ├──(escalation_reason set)──────────────────────► [5. hitl_approval_gate]
  └──(no escalation_reason)──► [4. troubleshoot_agent]
                                    ├──(lacks_data)──► [5. hitl_approval_gate]
                                    └──(otherwise)───► END

[5. hitl_approval_gate]
  ├──(approval_status == "approved")──► [6. ticket_executor] ──► END
  └──(rejected / cancelled)───────────► END
```

## 3. State Schema (`SupportAgentState`)
Extends `MessagesState` with partial-patch semantics (nodes return only changed keys):

| Field | Type / Reducer | Ownership / Notes |
| --- | --- | --- |
| `messages` | `Annotated[list, add_messages]` | Trimmed/summarized by `summarize_context`; never overwrite manually. |
| `user_id`, `thread_id`, `idempotency_key` | `str` | Injected by harness; never supplied by the LLM. |
| `default_sla_priority` | `Literal["low", "medium", "high", "urgent"]` | Hydrated from internal DB on Turn 1; bumped to `"urgent"` if `user_sentiment == "angry"`. |
| `user_profile_facts` | `list[str]` | Loaded from `AsyncPostgresStore`; merged on ticket creation. |
| `active_tickets` | `list[dict]` | Open tickets fetched from internal DB on Turn 1. |
| `pinned_facts` | `Annotated[list[str], pin_unique_facts]` | Verbatim IDs, error codes, OS/browser facts; immune to summarization. |
| `steps_tried` | `Annotated[list[dict], upsert_steps]` | Canonical step dicts (`step_description`, `outcome`: `pending` / `worked` / `failed`). |
| `retrieval_confidence` | `float` | Highest similarity score from the latest indexed KB search. |
| `failed_attempts_count` | `int` | Incremented when a `pending` step fails; resets to `0` on HITL rejection. |
| `user_sentiment` | `Literal["neutral", "frustrated", "angry"]` | Updated by `turn_evaluator`. |
| `escalation_reason` | `Optional[Literal["lacks_data", "user_unconvinced", "user_frustrated", "explicit_human_request"]]` | Drives conditional routing; cleared on HITL rejection. |
| `pending_ticket` | `Optional[TicketPayload]` | Validated draft for UI preview and `ticket_executor`. |
| `approval_status` | `Literal["none", "pending", "approved", "rejected"]` | Controls `route_after_approval`. |
| `created_ticket_id` | `Optional[str]` | Populated by `ticket_executor` after DB/MCP write. |

## 4. Node Contracts & Side-Effect Boundaries
1. **`context_hydrator`:** Reads `user_id`, `active_tickets`; writes `default_sla_priority`, `active_tickets`, `user_profile_facts`, initial counters. No-op if already hydrated.
2. **`summarize_context`:** Reads/writes `messages` via `SummarizationMiddleware.abefore_model`.
3. **`turn_evaluator`:** Reads `messages[-2:]`, `steps_tried`, `failed_attempts_count`; writes `user_sentiment`, `failed_attempts_count`, `steps_tried`, `pinned_facts`, `escalation_reason`.
4. **`troubleshoot_agent`:** Reads `messages[-6:]`, `pinned_facts`, `user_profile_facts`, `active_tickets`, `steps_tried`. Runs `ClaritySchema` gate; if clear, runs `check_statuscraft` and `search_indexed_kb` in parallel (`asyncio.gather`); writes `messages`, `retrieval_confidence`, `steps_tried`, and optional `escalation_reason = "lacks_data"`.
5. **`hitl_approval_gate`:** Auto-classifies draft, pauses at `interrupt({...})`, sanitizes allowed edits (`summary`, `detailed_description`, `category`, `affected_service`), and resets escalation state on rejection. **Zero DB/MCP writes above `interrupt()`.**
6. **`ticket_executor`:** Performs idempotent ticket creation via internal DB / MCP server using `idempotency_key`, persists `created_ticket_id`, and merges `pinned_facts` into `AsyncPostgresStore`.

## 5. Resume Payload Contract
- **Pause payload (`interrupt` value):**
  ```json
  {
    "type": "ticket_approval_request",
    "escalation_reason": "lacks_data",
    "ticket_draft": {
      "summary": "...",
      "detailed_description": "...",
      "category": "technical",
      "priority": "high",
      "affected_service": "webhooks",
      "pinned_facts": ["Webhook ID: wh_901", "Error: E-992"],
      "attempted_steps": []
    },
    "allowed_actions": ["approve", "edit", "reject"]
  }
  ```
- **Resume payload (`Command(resume=...)`):**
  ```json
  {
    "approved": true,
    "edits": {
      "summary": "Optional edited summary"
    }
  }
  ```

## 6. PostgreSQL `tickets` Schema (DDL)
```sql
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    detailed_description TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('billing', 'technical', 'account', 'general')),
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    affected_service TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'resolved', 'closed')),
    escalation_reason TEXT,
    pinned_facts JSONB NOT NULL DEFAULT '[]'::jsonb,
    attempted_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tickets_user_status ON tickets (user_id, status);
CREATE INDEX IF NOT EXISTS idx_tickets_thread_id ON tickets (thread_id);
```
