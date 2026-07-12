"""
Tool: check_availability

Returns mock interview availability slots for a given candidate and week.
This is a **read** tool — safe to call without human approval.

In production, this would query a real calendar API (e.g. Google Calendar,
Outlook, or an MCP server). For now it returns deterministic mock data.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from models.interview import InterviewSlot


class CheckAvailabilityInput(BaseModel):
    """Input schema for the check_availability tool."""

    candidate_name: str = Field(
        ..., description="Full name of the candidate"
    )
    week_start: str = Field(
        ..., description="Start date of the week in YYYY-MM-DD format"
    )


class CheckAvailabilityOutput(BaseModel):
    """Output schema for the check_availability tool."""

    candidate_name: str = Field(
        ..., description="Candidate the slots are for"
    )
    slots: list[InterviewSlot] = Field(
        ..., description="List of available interview time slots"
    )


@tool(args_schema=CheckAvailabilityInput)
def check_availability(candidate_name: str, week_start: str) -> dict:
    """
    Return available interview slots for a candidate in a given week.

    This is a **read** tool — it only queries availability and does
    not book anything. The agent may call it freely.

    Args:
        candidate_name: Full name of the candidate.
        week_start: Start date of the week in YYYY-MM-DD format.

    Returns:
        A dictionary with:
            - candidate_name: the candidate's name
            - slots: list of available InterviewSlot objects
    """
    # ------------------------------------------------------------------
    # TODO: Replace with real calendar query (e.g. MCP tool).
    # For now, generate mock slots for the given week.
    # ------------------------------------------------------------------
    try:
        start = datetime.strptime(week_start, "%Y-%m-%d")
    except ValueError:
        raise ValueError(
            f"Invalid week_start format: '{week_start}'. Expected YYYY-MM-DD."
        )

    slots: list[InterviewSlot] = []
    # Generate one slot per day, Mon–Fri, at 10:00–11:00 UTC
    for day_offset in range(5):
        day = start + timedelta(days=day_offset)
        slots.append(
            InterviewSlot(
                candidate_name=candidate_name,
                date=day.strftime("%Y-%m-%d"),
                start_time="10:00",
                end_time="11:00",
                timezone="UTC",
            )
        )

    return CheckAvailabilityOutput(
        candidate_name=candidate_name,
        slots=slots,
    ).model_dump()