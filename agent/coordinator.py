"""
Coordinator Agent specification for future multi-agent orchestration.

This module defines the **blueprint** for a Coordinator Agent that will
eventually replace the monolithic graph in graph.py with a multi-agent
workflow. It is NOT integrated into the current graph — it exists solely
as a design document and type-safe skeleton for future implementation.

Current state: graph.py wires nodes directly via StateGraph edges.
Target state: graph.py delegates to the Coordinator, which dispatches
to specialist agents via AgentState.

Design principles:
- The Coordinator never executes business logic itself.
- It reads AgentState, decides which specialist agent runs next, and
  writes a dispatch record to state.
- Specialist agents remain the same node functions — the Coordinator
  only changes the orchestration layer.
- The Coordinator respects the existing interrupt_after mechanism for
  human approval.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Dispatch record — what the Coordinator writes to state
# ---------------------------------------------------------------------------

class DispatchStatus(str, Enum):
    """Status of a dispatch decision."""

    PENDING = "pending"
    DISPATCHED = "dispatched"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    HALTED = "halted"


class DispatchRecord(BaseModel):
    """
    A single dispatch decision by the Coordinator.

    Written to state.coordinator_log on every decision point.
    This is the audit trail for the orchestration layer itself.
    """

    step: int = Field(..., description="Sequential dispatch step number")
    from_agent: str = Field(
        ..., description="Node name that just completed (or 'START')"
    )
    to_agent: str = Field(..., description="Node name the Coordinator decided to run next")
    reason: str = Field(..., description="Why this routing decision was made")
    status: DispatchStatus = Field(
        default=DispatchStatus.PENDING,
        description="Dispatch status",
    )
    conditions: dict[str, Any] = Field(
        default_factory=dict,
        description="State conditions that influenced the decision",
    )


# ---------------------------------------------------------------------------
# Coordinator state extension
# ---------------------------------------------------------------------------

class CoordinatorState(BaseModel):
    """
    Additional state fields the Coordinator Agent requires.

    These are additive to AgentState — the Coordinator does not replace
    the existing state, it extends it. When the Coordinator is integrated,
    AgentState will gain these fields.

    NOT currently part of the live AgentState TypedDict.
    """

    dispatch_log: list[DispatchRecord] = Field(
        default_factory=list,
        description="Ordered log of all Coordinator dispatch decisions",
    )
    current_agent: Optional[str] = Field(
        None,
        description="Name of the agent currently executing (or None if idle)",
    )
    pipeline_phase: str = Field(
        "init",
        description=(
            "Current pipeline phase: init, parsing, scoring, deciding, "
            "scheduling, human_gate, governance, complete"
        ),
    )


# ---------------------------------------------------------------------------
# Routing rules — the Coordinator's decision logic (declarative)
# ---------------------------------------------------------------------------

class RoutingRule(BaseModel):
    """
    Declarative routing rule used by the Coordinator.

    Each rule maps a source agent + condition to a target agent.
    The Coordinator evaluates rules in order; first match wins.
    """

    source: str = Field(..., description="Node name this rule applies after")
    target: str = Field(..., description="Node to dispatch to if condition matches")
    condition: str = Field(
        ...,
        description=(
            "Human-readable condition expression, e.g. "
            "'injection_flagged == True' or 'always'"
        ),
    )
    priority: int = Field(
        default=0,
        description="Higher priority rules are evaluated first",
    )


# The exact routing rules that replicate the current graph.py edges.
# These are the source of truth for the Coordinator's decision logic.
COORDINATOR_ROUTING_RULES: list[RoutingRule] = [
    # After parse_node:
    RoutingRule(
        source="parse",
        target="guardrail",
        condition="injection_flagged == True",
        priority=10,
    ),
    RoutingRule(
        source="parse",
        target="score",
        condition="injection_flagged == False",
        priority=5,
    ),
    # After score_node:
    RoutingRule(
        source="score",
        target="decide",
        condition="always",
        priority=5,
    ),
    # After decide_node:
    RoutingRule(
        source="decide",
        target="schedule",
        condition="any(scorecards[name].recommendation == 'interview' for name in scorecards)",
        priority=10,
    ),
    RoutingRule(
        source="decide",
        target="guardrail",
        condition="no qualifiers (all recommendations != 'interview')",
        priority=5,
    ),
    # After schedule_node:
    RoutingRule(
        source="schedule",
        target="guardrail",
        condition="halted == False",
        priority=10,
    ),
    RoutingRule(
        source="schedule",
        target="__end__",
        condition="halted == True",
        priority=5,
    ),
    # After guardrail_node:
    RoutingRule(
        source="guardrail",
        target="__end__",
        condition="always",
        priority=5,
    ),
]


# ---------------------------------------------------------------------------
# Coordinator Agent specification
# ---------------------------------------------------------------------------

COORDINATOR_SPEC = {
    "role": "coordinator",
    "display_name": "Coordinator Agent",
    "description": (
        "Top-level orchestrator that dispatches work to specialist agents. "
        "Reads AgentState, evaluates routing rules, and decides which "
        "agent runs next. Never executes business logic — only routing. "
        "Respects the human-in-the-loop interrupt after scheduling. "
        "Maintains a dispatch log for full orchestration traceability."
    ),
    "responsibilities": [
        "Evaluate routing rules after each agent completes",
        "Write dispatch records to state for auditability",
        "Enforce pipeline phases (init -> parsing -> scoring -> deciding -> scheduling -> governance -> complete)",
        "Manage the human-in-the-loop interrupt point (after scheduling)",
        "Halt the pipeline if step cap is reached or injection is detected early",
        "Never modify business data in AgentState — only orchestration metadata",
    ],
    "inputs_from_state": [
        "injection_flagged — determines if parse -> guardrail short-circuits",
        "scorecards — determines if any candidate qualifies for scheduling",
        "ranked_candidates — determines if scheduling has work to do",
        "halted — determines if pipeline should stop",
        "step_count — determines if step cap is reached",
    ],
    "writes_to_state": [
        "dispatch_log — append-only log of routing decisions",
        "current_agent — which agent is currently running",
        "pipeline_phase — current phase of the pipeline",
    ],
    "does_not_modify": [
        "parsed_profiles",
        "scorecards",
        "ranked_candidates",
        "interview_proposals",
        "trajectory",
        "injection_flagged",
        "fairness_check_passed",
    ],
    "interrupt_points": [
        "After schedule_node completes — graph pauses for human approval",
        "Coordinator resumes execution after human approves/rejects proposals",
    ],
    "future_integration": (
        "To integrate: (1) add CoordinatorState fields to AgentState TypedDict, "
        "(2) replace graph.py edge definitions with Coordinator.dispatch() calls, "
        "(3) have Coordinator write DispatchRecords on every decision, "
        "(4) keep interrupt_after=['schedule'] for human-in-the-loop. "
        "The node functions themselves do not change."
    ),
}


# ---------------------------------------------------------------------------
# Pipeline phases — for validation and monitoring
# ---------------------------------------------------------------------------

PIPELINE_PHASES = {
    "init": {
        "description": "Initial state — inputs loaded, no processing yet",
        "allowed_next": ["parsing"],
        "required_fields": ["job_description", "rubric", "resume_texts"],
    },
    "parsing": {
        "description": "Resume Analyst Agent is processing resumes",
        "allowed_next": ["scoring", "governance"],
        "required_fields": ["resume_texts"],
    },
    "scoring": {
        "description": "Scoring Agent is evaluating candidates",
        "allowed_next": ["deciding"],
        "required_fields": ["parsed_profiles"],
    },
    "deciding": {
        "description": "Decision Agent is ranking candidates",
        "allowed_next": ["scheduling", "governance"],
        "required_fields": ["scorecards"],
    },
    "scheduling": {
        "description": "Scheduling Agent is proposing interviews",
        "allowed_next": ["human_gate"],
        "required_fields": ["ranked_candidates", "scorecards"],
    },
    "human_gate": {
        "description": "Graph paused — awaiting human approval of interview proposals",
        "allowed_next": ["governance"],
        "required_fields": ["interview_proposals"],
    },
    "governance": {
        "description": "Governance Agent is running guardrails and audit",
        "allowed_next": ["complete"],
        "required_fields": [],
    },
    "complete": {
        "description": "Pipeline finished — all artifacts persisted",
        "allowed_next": [],
        "required_fields": [],
    },
}
