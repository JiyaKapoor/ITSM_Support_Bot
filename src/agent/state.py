"""Pydantic schemas, state reducers, and SupportAgentState for the ITSM support agent."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

SlaPriority = Literal["P1", "p2", "P3", "P4"]
UserSentiment = Literal["neutral", "frustrated", "angry"]
EscalationReason = Literal[
    "lacks_data",
    "user_unconvinced",
    "user_frustrated",
    "explicit_human_request",
]
ApprovalStatus = Literal["none", "pending", "approved", "rejected"]
TicketCategory = Literal["billing", "technical", "account", "general"]
StepOutcome = Literal["pending", "worked", "failed"]


def pin_unique_facts(existing: list[str] | None, new: list[str] | None,) -> list[str]:
    """Deduplicate pinned facts (normalized) while preserving insertion order."""
    result: list[str] = []
    seen: set[str] = set()
    for fact in [*(existing or []), *(new or [])]:
        if isinstance(fact, str):
            cleaned = fact.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
    return result


class StepDict(TypedDict):
    """Typed dictionary representation of a troubleshooting step in state."""

    step_description: str
    outcome: StepOutcome


def upsert_steps(
    existing: list[StepDict] | list[dict[str, Any]] | None,
    new: list[StepDict] | list[dict[str, Any]] | None,
) -> list[StepDict]:
    """Upsert troubleshooting steps by canonical step_description."""
    result: list[StepDict] = [
        {
            "step_description": str(step.get("step_description", "")),
            "outcome": step.get("outcome", "pending"),
        }
        for step in (existing or [])
    ]
    index_by_key: dict[str, int] = {}
    for idx, step in enumerate(result):
        desc = step["step_description"].strip().lower()
        if desc:
            index_by_key[desc] = idx

    for raw_step in new or []:
        step = (
            raw_step.model_dump()
            if isinstance(raw_step, BaseModel)
            else dict(raw_step)
        )
        desc = str(step.get("step_description", "")).strip()
        if not desc:
            continue
        outcome: StepOutcome = step.get("outcome", "pending")
        canonical: StepDict = {
            "step_description": desc,
            "outcome": outcome,
        }
        key = desc.lower()
        if key in index_by_key:
            existing_desc = result[index_by_key[key]]["step_description"]
            result[index_by_key[key]] = {
                "step_description": existing_desc,
                "outcome": outcome,
            }
        else:
            index_by_key[key] = len(result)
            result.append(canonical)
    return result


class StepRecord(BaseModel):
    """Canonical troubleshooting step record."""

    model_config = ConfigDict(extra="forbid")

    step_description: str = Field(..., min_length=1)
    outcome: StepOutcome = "pending"


class TicketPayload(BaseModel):
    """Validated support ticket draft for HITL preview and idempotent creation."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        ...,
        min_length=1,
        description="Concise one-line summary of the user's issue for the support ticket.",
    ) 
    priority: SkipJsonSchema[SlaPriority] 
    affected_service: str =Field(description="Populate the affected service from the conversation.") 
    pinned_facts: SkipJsonSchema[list[str]] 
    attempted_steps: SkipJsonSchema[list[StepDict]]


class TurnEvaluationResult(BaseModel):
    """Structured output for turn_evaluator sentiment, step outcome, and fact pinning."""

    model_config = ConfigDict(extra="forbid")

    user_sentiment: UserSentiment = Field(
        default="neutral",
        description=(
            "Classify emotional tone ONLY from the latest user message. "
            "'neutral': Direct, polite, or matter-of-fact bug reports (e.g., 'Error 500'). "
            "'frustrated': Explicit impatience, sarcasm, or repeated annoyance (e.g., 'I already tried that'). "
            "'angry': Hostility, profanity, threats to cancel, or ALL-CAPS shouting."
        ),
    )
    last_step_outcome: Literal["not_applicable", "worked", "failed"] = Field(
        default="not_applicable",
        description=(
            "Evaluate ONLY against the active pending troubleshooting step. "
            "'worked': User confirms the issue is resolved. "
            "'failed': User explicitly states they tried the suggested step and the problem persists. "
            "'not_applicable': No pending step exists, OR user is asking a clarifying question "
            "about how to perform the step, OR changing topics."
        ),
    )
    explicit_human_request: bool = Field(
        default=False,
        description=(
            "Set True ONLY if the user explicitly asks to speak with a human, live agent, manager, "
            "or demands a support ticket be opened right now. Set False for general frustration."
        ),
    )
    new_pinned_facts: list[str] = Field(
        default_factory=list,
        description=(
            "Extract verbatim technical facts, error codes, IDs, OS/browser versions, or hard constraints "
            "stated in the latest message (e.g., 'Error code: E-409', 'Webhook ID: wh_992'). Return [] if none."
        ),
    )


class ClaritySchema(BaseModel):
    """Structured gate output for multi-turn clarity, query rewriting, and service extraction."""

    model_config = ConfigDict(extra="forbid")

    is_clear: bool = Field(
        description=(
            "True if conversation history + pinned facts give enough detail to identify the affected "
            "feature and symptom. False ONLY if critical diagnostic info is still missing."
        )
    )
    
    clarifying_question: Optional[str] = Field(
        default=None,
        description="If is_clear is False, ask 1-2 short, targeted diagnostic questions. Otherwise null.",
    )
    clean_search_query: Optional[str] = Field(
        default=None,
        description=(
            "If is_clear is True, combine conversation context and pinned facts into a single "
            "standalone 1-sentence search query (e.g., 'Webhooks API returning HTTP 403 on save')."
        ),
    )    


class TroubleshootDecision(BaseModel):
    """Structured decision output for troubleshoot_agent after Statuscraft & KB checks."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["outage_acknowledged", "propose_solution", "escalate_lacks_data"] = Field(
        description=(
            "'outage_acknowledged': Statuscraft reports an active incident affecting the user's service. "
            "'propose_solution': KB docs contain a verified fix not yet listed in `steps_tried`. "
            "'escalate_lacks_data': Statuscraft is operational, but KB docs do not cover the issue (or score < 0.60)."
        )
    )
    reply_to_user: str = Field(
        description="Clear, concise response to the user grounded strictly in Statuscraft or KB findings."
    )
    proposed_step_summary: Optional[str] = Field(
        default=None,
        description=(
            "Required ONLY if action == 'propose_solution'; otherwise null. A 4-to-8 word canonical action label "
            "(e.g., 'Regenerate webhook signing secret in Settings') for tracking in `steps_tried`."
        ),
    )
class SupportAgentState(MessagesState):
    """LangGraph state schema extending MessagesState with partial-patch semantics."""

    user_id: str
    thread_id: str
    idempotency_key: str
    user_sla_priority: SlaPriority
    user_profile_facts: list[str]
    active_tickets: list[dict[str, Any]]
    pinned_facts: Annotated[list[str], pin_unique_facts]
    steps_tried: Annotated[list[StepDict], upsert_steps]
    retrieval_confidence: float
    failed_attempts_count: int
    user_sentiment: UserSentiment
    escalation_reason: Optional[EscalationReason]
    pending_ticket: Optional[TicketPayload]
    approval_status: ApprovalStatus
    created_ticket_id: Optional[str]

