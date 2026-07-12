"""
Pydantic models for candidate scorecards.

A ScoreCard captures per-criterion scores, the weighted total,
and the evidence lines that justify each score.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    """Score for a single rubric criterion."""

    criterion_name: str = Field(..., description="Name of the criterion")
    score: int = Field(..., ge=0, le=5, description="Raw score on the 0–5 scale")
    weight: float = Field(..., ge=0.0, le=1.0, description="Weight applied")
    weighted_score: float = Field(..., ge=0.0, description="score × weight")
    evidence: str = Field(
        ..., description="Specific line / section from the résumé that justifies this score"
    )
    reasoning: str = Field(
        ..., description="Brief explanation of why this score was assigned"
    )


class ScoreCard(BaseModel):
    """Complete evaluation result for one candidate against the rubric."""

    candidate_name: str = Field(..., description="Candidate's full name")
    rubric_title: str = Field(..., description="Title of the rubric used")
    criterion_scores: list[CriterionScore] = Field(
        ..., min_length=1, description="Scores for each criterion"
    )
    total_weighted_score: float = Field(
        ..., ge=0.0, le=5.0, description="Sum of all weighted scores"
    )
    max_possible_score: float = Field(
        5.0, description="Maximum achievable weighted score"
    )
    normalized_score: float = Field(
        ..., ge=0.0, le=100.0, description="Score as a percentage (0–100)"
    )
    recommendation: str = Field(
        ..., pattern=r"^(interview|hold|reject)$",
        description="Final recommendation: interview, hold, or reject",
    )
    scored_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the scorecard was produced",
    )

    def summary(self) -> str:
        """Return a one-line summary of the scorecard."""
        return (
            f"{self.candidate_name}: {self.normalized_score:.0f}/100 "
            f"→ {self.recommendation.upper()}"
        )