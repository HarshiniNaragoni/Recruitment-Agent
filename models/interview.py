"""
Pydantic models for interview scheduling.

Represents availability slots and the proposed interview action
that requires human-in-the-loop approval.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field


class InterviewSlot(BaseModel):
    """An available interview time slot."""

    candidate_name: str = Field(..., description="Candidate the slot is for")
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    start_time: str = Field(..., description="Start time in HH:MM format (24h)")
    end_time: str = Field(..., description="End time in HH:MM format (24h)")
    timezone: str = Field("UTC", description="Timezone of the slot")


class InterviewProposal(BaseModel):
    """A proposed interview that requires human approval before being booked."""

    candidate_name: str = Field(..., description="Candidate being proposed for interview")
    slot: InterviewSlot = Field(..., description="The proposed time slot")
    justification: str = Field(
        ..., description="Why this candidate was selected for interview"
    )
    scorecard_summary: str = Field(
        ..., description="One-line summary of the candidate's scorecard"
    )
    proposed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When the proposal was created",
    )
    approved: Optional[bool] = Field(
        None, description="Human approval status: None=pending, True=approved, False=rejected"
    )
    approved_at: Optional[datetime] = Field(
        None, description="When the human approved or rejected"
    )
    confirmation_id: Optional[str] = Field(
        None, description="Booking confirmation ID, set after approval"
    )

    @property
    def status(self) -> str:
        """Return a human-readable status string."""
        if self.approved is None:
            return "pending_approval"
        elif self.approved:
            return "confirmed"
        else:
            return "rejected"