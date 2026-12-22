"""6-Node Production LangGraph StateGraph for ITSM Support Agent."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from pydantic import ValidationError

from src.agent.state import (
    ClaritySchema,
    SupportAgentState,
    TicketPayload,
    TroubleshootDecision,
    TurnEvaluationResult,
)

# =============================================================================
# 1. MODELS & BUILT-IN SUMMARIZATION MIDDLEWARE
# =============================================================================
llm_fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_main = ChatOpenAI(model="gpt-4o", temperature=0.1)

summarizer = SummarizationMiddleware(
    model=llm_fast,
    trigger=("tokens", 4000),
    keep=("messages", 6),
)


# =============================================================================
# 2. EXTERNAL SERVICE HOOKS
# =============================================================================
async def db_get_user_context(user_id: str) -> tuple[str, list[dict[str, Any]]]:
    """Fetch SLA priority tier and open tickets from internal company Postgres DB."""
    return "high", []


async def check_statuscraft(service: str) -> str:
    """Check live system status and active incidents on Statuscraft."""
    return f"All systems operational for '{service}'. No active incidents."


async def search_indexed_kb(query: str) -> tuple[str, float]:
    """Search indexed Knowledge Base and return (formatted_docs, top_similarity_score)."""
    return "No matching troubleshooting articles found.", 0.30


async def db_or_mcp_create_ticket(
    user_id: str,
    thread_id: str,
    idempotency_key: str,
    payload: dict[str, Any],
) -> str:
    """Persist ticket idempotently to internal Postgres DB or MCP server."""
    return f"TCK-{uuid.uuid4().hex[:6].upper()}"


# =============================================================================
# 3. THE 6 GRAPH NODES
# =============================================================================
async def context_hydrator_node(state: SupportAgentState, store: BaseStore) -> dict[str, Any]:
    """Node 1: Hydrates DB SLA priority, open tickets, and cross-session profile facts on Turn 1."""
    if state.get("active_tickets") is not None:
        return {}

    sla_priority, open_tickets = await db_get_user_context(state["user_id"])
    profile_item = await store.aget(("users", state["user_id"]), "profile")
    profile_facts = profile_item.value.get("facts", []) if profile_item else []

    return {
        "default_sla_priority": sla_priority,
        "active_tickets": open_tickets,
        "user_profile_facts": profile_facts,
        "failed_attempts_count": state.get("failed_attempts_count", 0),
        "approval_status": state.get("approval_status", "none"),
    }


async def turn_evaluator_node(state: SupportAgentState) -> dict[str, Any]:
    """Node 3: Evaluates sentiment, checks pending step outcomes, pins facts, and sets escalation_reason."""
    pending = [s for s in state.get("steps_tried", []) if s.get("outcome") == "pending"]
    active_step_text = pending[-1]["step_description"] if pending else "None"

    sys_msg = SystemMessage(
        content=f"Active pending troubleshooting step awaiting user feedback: '{active_step_text}'."
    )
    eval_res: TurnEvaluationResult = await llm_fast.with_structured_output(
        TurnEvaluationResult
    ).ainvoke([sys_msg] + state["messages"][-2:])

    failed_count = state.get("failed_attempts_count", 0)
    updated_steps: list[dict[str, Any]] = []

    if pending and eval_res.last_step_outcome in ("worked", "failed"):
        updated_steps.append({**pending[-1], "outcome": eval_res.last_step_outcome})
        if eval_res.last_step_outcome == "failed":
            failed_count += 1

    reason = state.get("escalation_reason")
    if eval_res.explicit_human_request:
        reason = "explicit_human_request"
    elif eval_res.user_sentiment in ("frustrated", "angry"):
        reason = "user_frustrated"
    elif failed_count >= 2:
        reason = "user_unconvinced"

    return {
        "user_sentiment": eval_res.user_sentiment,
        "failed_attempts_count": failed_count,
        "steps_tried": updated_steps,
        "pinned_facts": eval_res.new_pinned_facts,
        "escalation_reason": reason,
    }


async def troubleshoot_agent_node(state: SupportAgentState) -> dict[str, Any]:
    """Node 4: Multi-turn clarity gate -> parallel Statuscraft + KB check -> grounded decision."""
    pinned_facts = state.get("pinned_facts", [])
    steps_tried = state.get("steps_tried", [])
    profile_facts = state.get("user_profile_facts", [])
    active_tickets = state.get("active_tickets", [])

    clarity_prompt = SystemMessage(
        content=f"""Review conversation history, Pinned Facts ({pinned_facts}), and User Profile ({profile_facts}).
1. Do NOT re-ask details already present in Pinned Facts or User Profile.
2. If symptom or affected feature is still too vague to diagnose or categorize later, set `is_clear=False` and ask 1-2 short diagnostic questions.
3. Otherwise set `is_clear=True` and write a standalone 1-sentence `clean_search_query`."""
    )
    clarity: ClaritySchema = await llm_fast.with_structured_output(ClaritySchema).ainvoke(
        [clarity_prompt] + state["messages"][-6:]
    )

    if not clarity.is_clear and clarity.clarifying_question:
        return {"messages": [AIMessage(content=clarity.clarifying_question)]}

    search_query = clarity.clean_search_query or str(state["messages"][-1].content)
    status_report, (kb_docs, top_score) = await asyncio.gather(
        check_statuscraft(service=clarity.service_name),
        search_indexed_kb(query=search_query),
    )

    decision_prompt = SystemMessage(
        content=f"""You are a senior technical support engineer. Solve the issue strictly from verified facts—never guess.

### CONTEXT & TELEMETRY
- Pinned Facts (Verbatim): {pinned_facts}
- User Profile: {profile_facts}
- Active Open Tickets: {active_tickets}
- Steps Already Tried (NEVER REPEAT): {steps_tried}

### LIVE SYSTEM & KNOWLEDGE BASE RESULTS
- Statuscraft Live Status: {status_report}
- Indexed KB Docs (Top Confidence: {top_score:.2f}):
{kb_docs}

### DECISION RULES
1. 'outage_acknowledged': If Statuscraft shows an active incident impacting the user's service, inform them clearly.
2. 'propose_solution': If Statuscraft is operational and KB Docs contain a direct fix not yet in `Steps Already Tried`, provide clear numbered steps and populate `proposed_step_summary`.
3. 'escalate_lacks_data': If Statuscraft is operational but KB Docs do not solve the problem (or Confidence < 0.60), choose `escalate_lacks_data` and explain in 1 sentence that you will prepare a support ticket."""
    )
    decision: TroubleshootDecision = await llm_main.with_structured_output(
        TroubleshootDecision
    ).ainvoke([decision_prompt] + state["messages"][-6:])

    updates: dict[str, Any] = {
        "messages": [AIMessage(content=decision.reply_to_user)],
        "retrieval_confidence": top_score,
    }

    if decision.action == "propose_solution" and decision.proposed_step_summary:
        updates["steps_tried"] = [
            {"step_description": decision.proposed_step_summary, "outcome": "pending"}
        ]
    elif decision.action == "escalate_lacks_data" or (
        top_score < 0.60 and decision.action != "outage_acknowledged"
    ):
        updates["escalation_reason"] = "lacks_data"

    return updates


async def hitl_approval_gate_node(state: SupportAgentState) -> dict[str, Any]:
    """Node 5: Synthesizes TicketPayload (DB priority via SkipJsonSchema), pauses via `interrupt()`, and handles resume."""
    sys_msg = SystemMessage(
        content=f"""Create a structured support ticket from this conversation.
Pinned Facts: {state.get('pinned_facts', [])}
Steps Tried: {state.get('steps_tried', [])}
Classify the category accurately based on the problem description."""
    )
    draft: TicketPayload = await llm_fast.with_structured_output(TicketPayload).ainvoke(
        [sys_msg] + state["messages"]
    )

    db_priority = state.get("default_sla_priority", "medium")
    draft.priority = "urgent" if state.get("user_sentiment") == "angry" else db_priority
    draft.pinned_facts = state.get("pinned_facts", [])
    draft.attempted_steps = state.get("steps_tried", [])

    user_decision = interrupt(
        {
            "type": "ticket_approval_request",
            "escalation_reason": state.get("escalation_reason"),
            "ticket_draft": draft.model_dump(mode="json"),
            "allowed_actions": ["approve", "edit", "reject"],
        }
    )

    if isinstance(user_decision, dict) and user_decision.get("approved"):
        raw_edits = user_decision.get("edits") or {}
        allowed_keys = {"summary", "detailed_description", "category", "affected_service"}
        sanitized_edits = {k: v for k, v in raw_edits.items() if k in allowed_keys and v}
        try:
            final_ticket = TicketPayload(**{**draft.model_dump(), **sanitized_edits})
        except ValidationError:
            final_ticket = draft

        return {"pending_ticket": final_ticket, "approval_status": "approved"}

    return {
        "pending_ticket": None,
        "approval_status": "rejected",
        "escalation_reason": None,
        "failed_attempts_count": 0,
        "messages": [
            AIMessage(content="Got it—I haven't created a ticket. How else can I help you?")
        ],
    }


async def ticket_executor_node(state: SupportAgentState, store: BaseStore) -> dict[str, Any]:
