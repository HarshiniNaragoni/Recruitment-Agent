"""
Pydantic model for structured trajectory logging.

Each step in the agent's reasoning process is captured as a
TrajectoryStep — the agentic equivalent of a citation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class TrajectoryStep(BaseModel):
    """A single step in the agent's reasoning trajectory."""

    timestamp: str = Field(
        ..., description="ISO-8601 timestamp when the step occurred"
    )
    step_number: int = Field(
        ..., ge=1, description="Sequential step number"
    )
    thought: str = Field(
        ..., description="What the agent decided to do next and why"
    )
    selected_tool: Optional[str] = Field(
        None, description="Name of the tool called (null for decisions)"
    )
    tool_input_summary: Optional[str] = Field(
        None, description="Key arguments passed to the tool"
    )
    observation: Optional[str] = Field(
        None, description="What the tool returned or key result"
    )
    decision: str = Field(
        ..., description="What the agent concluded from this step"
    )
    candidate_id: Optional[str] = Field(
        None, description="Candidate this step relates to, if any"
    )

    def summary(self) -> str:
        """Return a one-line summary of this step."""
        tool_part = f" → {self.selected_tool}" if self.selected_tool else ""
        return f"[{self.step_number}] {self.thought}{tool_part} → {self.decision}"