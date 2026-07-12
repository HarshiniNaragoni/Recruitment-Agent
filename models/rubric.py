"""
Pydantic models for the scoring rubric.

The rubric defines how every candidate is evaluated. It is loaded once
and used by the score_candidate tool to produce a ScoreCard.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Criterion(BaseModel):
    """A single evaluation criterion drawn from the job description."""

    name: str = Field(..., description="Short name, e.g. 'Python Proficiency'")
    description: str = Field(
        ..., description="What this criterion measures, tied to the JD"
    )
    weight: float = Field(
        ..., ge=0.0, le=1.0, description="Relative weight (all weights sum to 1.0)"
    )
    scale: dict[int, str] = Field(
        ...,
        description="0–5 scale with a descriptor per level, e.g. "
        "{0: 'No evidence', 1: 'Minimal', 2: 'Basic', "
        "3: 'Proficient', 4: 'Strong', 5: 'Exceptional'}",
    )


class Rubric(BaseModel):
    """The complete scoring rubric for a job description."""

    job_title: str = Field(..., description="Title of the role being evaluated")
    criteria: list[Criterion] = Field(
        ..., min_length=1, description="Ordered list of evaluation criteria"
    )

    def validate_weights(self) -> bool:
        """Verify all weights sum to 1.0 (within floating-point tolerance)."""
        total = sum(c.weight for c in self.criteria)
        return abs(total - 1.0) < 1e-6

    def get_criterion(self, name: str) -> Criterion | None:
        """Look up a criterion by name."""
        for c in self.criteria:
            if c.name == name:
                return c
        return None