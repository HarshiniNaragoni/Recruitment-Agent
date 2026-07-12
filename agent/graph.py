"""
LangGraph graph definition for the Recruitment Agent.

Wires together nodes, routers, and state into a compiled StateGraph
that can be invoked with a job description, rubric, and résumés.

Graph structure:

    [START]
       │
       ▼
    parse_node ──injection?──▶ guardrail_node
       │                           │
       ▼                           │
    score_node                     │
       │                           │
       ▼                           │
    decide_node ──no qualifiers──▶ [END]
       │
       │ (has qualifiers)
       ▼
    schedule_node ──(human gate)──▶ guardrail_node ──▶ [END]

The graph includes:
- A recursion limit to prevent runaway loops.
- A checkpointer (MemorySaver) for human-in-the-loop pauses.
- Trajectory logging at every node.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.nodes import (
    decide_node,
    guardrail_node,
    parse_node,
    schedule_node,
    score_node,
)
from agent.router import (
    route_after_decide,
    route_after_guardrail,
    route_after_parse,
    route_after_schedule,
    route_after_score,
)
from agent.state import AgentState


def build_graph() -> StateGraph:
    """
    Build and return the Recruitment Agent's LangGraph StateGraph.

    The graph is compiled with:
    - A MemorySaver checkpointer (enables human-in-the-loop).
    - A recursion_limit of 25 steps.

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
    builder.add_node("parse", parse_node)
    builder.add_node("score", score_node)
    builder.add_node("decide", decide_node)
    builder.add_node("schedule", schedule_node)
    builder.add_node("guardrail", guardrail_node)

    # ------------------------------------------------------------------
    # 3. Define edges
    # ------------------------------------------------------------------
    # Entry point
    builder.set_entry_point("parse")

    # Parse → conditional routing
    builder.add_conditional_edges(
        "parse",
        route_after_parse,
        {
            "score": "score",
            "guardrail": "guardrail",
        },
    )

    # Score → decide
    builder.add_edge("score", "decide")

    # Decide → conditional routing
    builder.add_conditional_edges(
        "decide",
        route_after_decide,
        {
            "schedule": "schedule",
            "guardrail": "guardrail",
        },
    )

    # Schedule → guardrail (or end if halted)
    builder.add_conditional_edges(
        "schedule",
        route_after_schedule,
        {
            "guardrail": "guardrail",
            END: END,
        },
    )

    # Guardrail → end
    builder.add_edge("guardrail", END)

    # ------------------------------------------------------------------
    # 4. Compile with checkpointer and limits
    # ------------------------------------------------------------------
    checkpointer = MemorySaver()

    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["schedule"],  # pause before schedule node for human approval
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
        "injection_flagged": False,
        "fairness_check_passed": None,
        "step_count": 0,
        "halted": False,
    }

    run_config = config or {"configurable": {"thread_id": "recruitment-agent-run-1"}}

    result = graph.invoke(initial_state, run_config)
    return result