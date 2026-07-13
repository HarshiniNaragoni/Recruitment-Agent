"""
Conditional routing logic for the LangGraph agent graph.

Router functions determine which node to execute next based on the
current AgentState. They are used as `conditional_edges` in the graph.

The coordinator uses these functions to determine the next specialist
to dispatch.  ``route_after_coordinator`` is the single entry point
for all routing decisions made by the coordinator node.
"""

from __future__ import annotations

from agent.state import AgentState


# ---------------------------------------------------------------------------
# Coordinator router — inspects state and delegates to specialist routers
# ---------------------------------------------------------------------------

def route_after_coordinator(state: AgentState) -> str:
    """
    Determine the next node to execute based on the current AgentState.

    This is the coordinator's sole routing function.  It inspects which
    state fields are populated and delegates to the existing specialist
    routing functions wherever possible.

    State inspection order:
    1. ``halted``                        → END
    2. no ``parsed_profiles``            → parse
    3. ``parsed_profiles``, no ``scorecards`` → route_after_parse
    4. ``scorecards``, no ``ranked_candidates`` → route_after_score
    5. ``ranked_candidates``, no ``interview_proposals`` → route_after_decide
       (with avail_slots guard against re-dispatch)
    6. ``interview_proposals`` present   → route_after_schedule
    7. otherwise                         → END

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

    # 1. Pipeline halted — nothing more to do
    if halted:
        return "__end__"

    # 2. No parsed profiles yet — dispatch to parse
    if not parsed and state.get("resume_texts"):
        # Guard: if coordinator has already dispatched (step_count > 1),
        # parse was attempted but produced no profiles. Do not re-dispatch.
        if state.get("step_count", 0) > 1:
            return "guardrail"
        return "parse"

    # 3. Parsed but not scored — reuse route_after_parse (checks injection)
    if parsed and not scorecards:
        return route_after_parse(state)

    # 4. Scored but not decided — verify / revise / decide
    if scorecards and not ranked:
        if state.get("verification_passed") is None:
            return "verify"
        # Verification failed and revision not yet attempted → re-score
        if (
            state.get("verification_passed") is False
            and not state.get("revision_attempted", False)
        ):
            return "score"
        # Verification passed, or revision exhausted → proceed to decide
        return route_after_score(state)

    # 5. Decided, not scheduled — reuse route_after_decide (checks qualifiers)
    if ranked and not proposals:
        # Guard: if schedule already ran (slots exist) but produced no
        # proposals, skip re-dispatch and go straight to guardrail.
        if state.get("availability_slots"):
            return "guardrail"
        return route_after_decide(state)

    # 6. Proposals present (human gate resumed) — reuse route_after_schedule
    if proposals:
        return route_after_schedule(state)

    # 7. Nothing left to do
    return "__end__"


# ---------------------------------------------------------------------------
# Specialist routers (unchanged — kept for backward compatibility)
# ---------------------------------------------------------------------------

def route_after_parse(state: AgentState) -> str:
    """
    Decide which node to run after parsing is complete.

    Routes to:
    - ``"guardrail"``  — if injection was detected in any résumé
    - ``"score"``      — if all résumés were parsed successfully

    Args:
        state: Current agent state.

    Returns:
        Name of the next node to execute.
    """
    if state.get("injection_flagged", False):
        return "guardrail"

    return "score"


def route_after_score(state: AgentState) -> str:
    """
    Decide which node to run after scoring is complete.

    Routes to:
    - ``"decide"``  — to rank candidates and determine next steps

    Args:
        state: Current agent state.

    Returns:
        Name of the next node to execute.
    """
    return "decide"


def route_after_decide(state: AgentState) -> str:
    """
    Decide which node to run after ranking is complete.

    Routes to:
    - ``"schedule"``  — if at least one candidate is above the interview threshold
    - ``"__end__"``   — if no candidates qualify for interview

    Args:
        state: Current agent state.

    Returns:
        Name of the next node to execute, or ``"__end__"`` to finish.
    """
    scorecards = state.get("scorecards", {})

    for scorecard in scorecards.values():
        if scorecard.recommendation == "interview":
            return "schedule"

    return "guardrail"


def route_after_schedule(state: AgentState) -> str:
    """
    Decide which node to run after scheduling is complete.

    Routes to:
    - ``"guardrail"``  — to run final fairness and audit checks
    - ``"__end__"``    — if the agent was halted

    Args:
        state: Current agent state.

    Returns:
        Name of the next node to execute.
    """
    if state.get("halted", False):
        return "__end__"

    return "guardrail"


def route_after_guardrail(state: AgentState) -> str:
    """
    Decide which node to run after guardrail checks.

    Routes to:
    - ``"__end__"``  — the agent pipeline is complete

    Args:
        state: Current agent state.

    Returns:
        Always returns ``"__end__"``.
    """
    return "__end__"


def should_continue(state: AgentState) -> str:
    """
    Main routing decision: whether to continue the agent loop.

    Routes to:
    - ``"continue"``  — if step_count < max_steps and not halted
    - ``"end"``       — if step limit reached or agent halted

    Args:
        state: Current agent state.

    Returns:
        ``"continue"`` or ``"end"``.
    """
    max_steps = 25  # hard limit to prevent runaway loops

    if state.get("halted", False):
        return "end"

    if state.get("step_count", 0) >= max_steps:
        return "end"

    return "continue"