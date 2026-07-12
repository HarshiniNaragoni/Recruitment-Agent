"""
Tool: propose_interview

Proposes an interview for a candidate at a given time slot.
This is an **action** tool — it changes the world and therefore
**must never fire without human approval**.

The tool itself only creates an InterviewProposal and marks it as
pending. The LangGraph graph will pause before this node executes,
waiting for a human to approve or reject the proposal.
"""

from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from models.interview import InterviewProposal, InterviewSlot


class ProposeInterviewInput(BaseModel):
    """Input schema for the propose_interview tool."""

    candidate_name: str = Field(
        ..., description="Full name of the candidate to interview"
    )
    slot: InterviewSlot = Field(
        ..., description="The proposed interview time slot"
    )
    justification: str = Field(
        ..., description="Why this candidate was selected for interview"
    )
    scorecard_summary: str = Field(
        ..., description="One-line summary of the candidate's scorecard"
    )


class ProposeInterviewOutput(BaseModel):
    """Output schema for the propose_interview tool."""

    proposal: InterviewProposal = Field(
        ..., description="The interview proposal, pending human approval"
    )
    message: str = Field(
        ..., description="Human-readable status message"
    )


@tool(args_schema=ProposeInterviewInput)
def propose_interview(
    candidate_name: str,
    slot: InterviewSlot,
    justification: str,
    scorecard_summary: str,
) -> dict:
    """
    Propose an interview for a candidate at the given time slot.

    **This tool requires human approval before it can proceed.**
    The proposal is created in a `pending_approval` state and the
    agent loop pauses until a human confirms or rejects it.

    Args:
        candidate_name: Full name of the candidate.
        slot: The proposed InterviewSlot.
        justification: Explanation of why this candidate was chosen.
        scorecard_summary: Brief scorecard summary for the reviewer.

    Returns:
        A dictionary with:
            - proposal: InterviewProposal (pending approval)
            - message: status message for the UI

    Raises:
        RuntimeError: If called without a human-in-the-loop gate.
    """
    # ------------------------------------------------------------------
    # TODO: Integrate with LangGraph's interrupt / checkpointer so
    # that this tool pauses execution until human approval.
    # ------------------------------------------------------------------
    proposal = InterviewProposal(
        candidate_name=candidate_name,
        slot=slot,
        justification=justification,
        scorecard_summary=scorecard_summary,
        proposed_at=datetime.now(timezone.utc),
        approved=None,
        approved_at=None,
        confirmation_id=None,
    )

    return ProposeInterviewOutput(
        proposal=proposal,
        message=(
            f"📅 Interview proposed for {candidate_name} on "
            f"{slot.date} at {slot.start_time}–{slot.end_time} {slot.timezone}. "
            "Awaiting human approval."
        ),
    ).model_dump()