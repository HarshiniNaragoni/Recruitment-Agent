"""
LangGraph graph definition for the Recruitment Agent.

Wires together the Coordinator Agent and five specialist nodes into a
compiled StateGraph that can be invoked with a job description, rubric,
and résumés.

Graph structure (coordinator-driven):

    [START]
       │
       ▼
    coordinator ──(dispatch)──▶ parse ──▶ coordinator
                                          │
                              score ◀──────┘
                                │
                                ▼
                           coordinator
                              │
                    decide ◀──┘
                      │
                      ▼
                 coordinator
                    │
          schedule ◀┘ ──(human gate)──▶ coordinator ──▶ guardrail ──▶ [END]

The coordinator inspects AgentState after every specialist completes
and delegates routing to the existing router functions.  It never
executes business logic, LLM calls, or tool invocations.

The graph includes:
- A MemorySaver checkpointer (enables human-in-the-loop pauses).
- A recursion limit of 25 steps.
- Trajectory logging at every node including the coordinator.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.nodes import (
    decide_node,
    guardrail_node,
    parse_node,
    schedule_node,
    score_node,
    verify_node,
)
from agent.router import (
    route_after_coordinator,
    route_after_decide,
    route_after_parse,
    route_after_schedule,
    route_after_score,
)
from agent.state import AgentState
from models.trajectory import TrajectoryStep

logger = logging.getLogger(__name__)


# ===========================================================================
# Coordinator Agent
# ===========================================================================
# The coordinator is a pure orchestration node.  It:
#   1. Inspects the current AgentState.
#   2. Validates that required inputs exist for the next phase.
#   3. Delegates routing to the existing specialist router functions.
#   4. Appends a trajectory entry for auditability.
#
# It never calls an LLM, never invokes a tool, and never mutates
# business data.  All state mutations come from the specialist nodes.
# ===========================================================================


def _determine_next(state: AgentState) -> str:
    """
    Inspect AgentState and return the name of the next specialist node.

    Delegates to the existing routing functions wherever possible.
    The only novel check is the ``availability_slots`` guard that
    prevents re-dispatching to schedule if it already ran.

    Args:
        state: Current agent state.

    Returns:
        Name of the next node to execute.
    """
    parsed = state.get("parsed_profiles", {})
    scorecards = state.get("scorecards", {})
    ranked = state.get("ranked_candidates", [])
    proposals = state.get("interview_proposals")
    halted = state.get("halted", False)

    # Pipeline halted — nothing more to do
    if halted:
        return "__end__"

    # No parsed profiles yet — dispatch to parse
    if not parsed and state.get("resume_texts"):
        # Guard: if coordinator has already dispatched (step_count > 1),
        # parse was attempted but produced no profiles. Do not re-dispatch.
        if state.get("step_count", 0) > 1:
            return "guardrail"
        return "parse"

    # Parsed but not scored — delegate to route_after_parse (checks injection)
    if parsed and not scorecards:
        return route_after_parse(state)

    # Scored but not decided — verify / revise / decide
    if scorecards and not ranked:
        if state.get("verification_passed") is None:
            return "verify"
        # Verification failed and revision not yet attempted → re-score
        if (
            state.get("verification_passed") is False
            and not state.get("revision_attempted", False)
        ):
            return "score"
        # Verification passed, or revision exhausted → delegate to route_after_score
        return route_after_score(state)

    # Decided, not scheduled — delegate to route_after_decide (checks qualifiers)
    if ranked and not proposals:
        # If availability_slots already populated, schedule ran but
        # produced no proposals — skip re-dispatch and go to guardrail.
        if state.get("availability_slots"):
            return "guardrail"
        return route_after_decide(state)

    # Proposals present (human gate resumed) — delegate to route_after_schedule
    if proposals:
        return route_after_schedule(state)

    # Nothing left to do
    return "__end__"


def _validate_inputs(target: str, state: AgentState) -> None:
    """
    Validate that required state fields exist before dispatching.

    This is a read-only check.  It never mutates state.

    Args:
        target: Name of the node about to be dispatched.
        state: Current agent state.

    Raises:
        ValueError: If a required field is missing or empty.
    """
    if target == "parse":
        resume_texts = state.get("resume_texts", {})
        if not resume_texts:
            raise ValueError(
                "Coordinator validation failed: "
                "resume_texts is empty — nothing to parse."
            )

    elif target == "score":
        parsed = state.get("parsed_profiles", {})
        if not parsed:
            raise ValueError(
                "Coordinator validation failed: "
                "parsed_profiles is empty — nothing to score."
            )

    elif target == "decide":
        scorecards = state.get("scorecards", {})
        if not scorecards:
            raise ValueError(
                "Coordinator validation failed: "
                "scorecards is empty — nothing to decide."
            )

    elif target == "schedule":
        ranked = state.get("ranked_candidates", [])
        if not ranked:
            raise ValueError(
                "Coordinator validation failed: "
                "ranked_candidates is empty — nothing to schedule."
            )


def coordinator_node(
    state: AgentState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """
    Recruitment Coordinator.

    Responsibility:
        Orchestrate the pipeline by dispatching control between specialist
        agents. Validate that required state exists for the next stage.

    State ownership:
        Reads:  (inspect-only) parsed_profiles, scorecards, ranked_candidates,
                interview_proposals, availability_slots, halted, resume_texts
        Writes: trajectory, step_count

    Behaviour:
        Inspects the current AgentState to determine which specialist
        agent should run next. Validates that required inputs exist
        before dispatching. Appends a trajectory entry for auditability.
        This agent never mutates business data — all state mutations
        come from the specialist agents.
    """
    step_number = state.get("step_count", 0)
    next_agent = _determine_next(state)

    # Validate that required state exists for the target node
    _validate_inputs(next_agent, state)

    logger.info(
        "coordinator_node: dispatching to %s (step %d)",
        next_agent, step_number + 1,
    )

    trajectory = [
        TrajectoryStep(
            timestamp=datetime.now(timezone.utc).isoformat(),
            step_number=step_number + 1,
            thought=(
                f"Recruitment Coordinator: Inspecting state and dispatching to "
                f"{next_agent}."
            ),
            selected_tool=None,
            tool_input_summary=None,
            observation=None,
            decision=f"Recruitment Coordinator: State validated. Dispatching to {next_agent}.",
            candidate_id=None,
        )
    ]

    return {
        "step_count": step_number + 1,
        "trajectory": trajectory,
    }


# ===========================================================================
# Graph construction
# ===========================================================================


def build_graph() -> StateGraph:
    """
    Build and return the Recruitment Agent's LangGraph StateGraph.

    Topology:
        START → coordinator → specialist → coordinator → … → guardrail → END

    Every specialist node routes back to the coordinator, which
    determines the next dispatch.  The guardrail node is the only
    terminal specialist (routes directly to END).

    Compiled with:
    - A MemorySaver checkpointer (enables human-in-the-loop).
    - ``interrupt_after=["schedule"]`` to pause for human approval.

    Returns:
        A compiled StateGraph ready for invocation.
    """
    # ------------------------------------------------------------------
    # 1. Initialise the graph with the state schema
    # ------------------------------------------------------------------
    builder = StateGraph(AgentState)

    # ------------------------------------------------------------------
    # 2. Register nodes
    # ------------------------------------------------------------------
    builder.add_node("coordinator", coordinator_node)
    builder.add_node("parse", parse_node)
    builder.add_node("score", score_node)
    builder.add_node("verify", verify_node)
    builder.add_node("decide", decide_node)
    builder.add_node("schedule", schedule_node)
    builder.add_node("guardrail", guardrail_node)

    # ------------------------------------------------------------------
    # 3. Define edges
    # ------------------------------------------------------------------
    # Entry point — coordinator runs first
    builder.set_entry_point("coordinator")

    # Coordinator → conditional dispatch to specialist
    builder.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {
            "parse": "parse",
            "score": "score",
            "verify": "verify",
            "decide": "decide",
            "schedule": "schedule",
            "guardrail": "guardrail",
            END: END,
        },
    )

    # Every specialist routes back to coordinator
    builder.add_edge("parse", "coordinator")
    builder.add_edge("score", "coordinator")
    builder.add_edge("verify", "coordinator")
    builder.add_edge("decide", "coordinator")
    builder.add_edge("schedule", "coordinator")

    # Guardrail is terminal — goes straight to END
    builder.add_edge("guardrail", END)

    # ------------------------------------------------------------------
    # 4. Compile with checkpointer and human-in-the-loop interrupt
    # ------------------------------------------------------------------
    checkpointer = MemorySaver()

    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["schedule"],
    )

    return graph


# ---------------------------------------------------------------------------
# Singleton — import once and reuse
# ---------------------------------------------------------------------------
agent_graph: StateGraph | None = None


def get_graph() -> StateGraph:
    """Return the compiled graph singleton."""
    global agent_graph
    if agent_graph is None:
        agent_graph = build_graph()
    return agent_graph


def run_agent(
    job_description: str,
    rubric: Any,  # Rubric model
    resume_texts: dict[str, str],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Convenience function to run the agent with a single invocation.

    Args:
        job_description: Raw text of the job description.
        rubric: A Rubric instance with criteria and weights.
        resume_texts: Mapping of candidate name → raw résumé text.
        config: Optional LangGraph run configuration (e.g. thread_id).

    Returns:
        The final AgentState after the graph completes.
    """
    graph = get_graph()

    initial_state = {
        "job_description": job_description,
        "rubric": rubric,
        "resume_texts": resume_texts,
        "parsed_profiles": {},
        "scorecards": {},
        "ranked_candidates": [],
        "availability_slots": {},
        "interview_proposals": [],
        "trajectory": [],
        "verification_passed": None,
        "verification_feedback": {},
        "revision_attempted": False,
        "injection_flagged": False,
        "fairness_check_passed": None,
        "step_count": 0,
        "halted": False,
    }

    run_config = config or {"configurable": {"thread_id": "recruitment-agent-run-1"}}

    result = graph.invoke(initial_state, run_config)
    return result