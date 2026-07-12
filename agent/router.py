"""
Conditional routing logic for the LangGraph agent graph.

Router functions determine which node to execute next based on the
current AgentState. They are used as `conditional_edges` in the graph.
"""

from __future__ import annotations

from agent.state import AgentState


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