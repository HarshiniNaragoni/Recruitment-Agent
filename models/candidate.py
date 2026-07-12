"""
Pydantic models for candidate profiles.

Represents the structured output of résumé parsing — the agent's
internal representation of a candidate's qualifications.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class Project(BaseModel):
    """A single project listed on a candidate's résumé."""

    name: str = Field(..., description="Project title")
    description: str = Field(..., description="Brief description of the project")
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies / tools used in the project",
    )
    highlights: list[str] = Field(
        default_factory=list,
        description="Key achievements or outcomes",
    )


class Education(BaseModel):
    """An education entry from the candidate's résumé."""

    degree: str = Field(..., description="Degree name, e.g. 'B.Tech in Computer Science'")
    institution: str = Field(
        default="",
        description="University or college name"
    )
    year: Optional[int] = Field(None, description="Graduation year")


class Experience(BaseModel):
    """A single work-experience entry."""

    title: str = Field(..., description="Job title")
    company: str = Field(
        default="",
        description="Employer name"
    )
    duration_years: float = Field(..., ge=0, description="Duration in years")
    description: str = Field(..., description="What the candidate did in this role")


class CandidateProfile(BaseModel):
    """Full structured profile extracted from a résumé."""

    full_name: str = Field(..., description="Candidate's full name")
    email: Optional[str] = Field(None, description="Email address")
    skills: list[str] = Field(
        default_factory=list,
        description="Technical and soft skills mentioned",
    )
    years_of_experience: float = Field(
        ..., ge=0, description="Total years of professional experience"
    )
    education: list[Education] = Field(
        default_factory=list, description="Education history"
    )
    projects: list[Project] = Field(
        default_factory=list, description="Notable projects"
    )
    experience: list[Experience] = Field(
        default_factory=list, description="Work experience entries"
    )
    certifications: list[str] = Field(
        default_factory=list, description="Relevant certifications"
    )
    raw_text_snippet: str = Field(
        "", description="Short snippet of original résumé text for audit trail"
    )

    def summary(self) -> str:
        """Return a one-line summary of the profile."""
        return (
            f"{self.full_name} | {self.years_of_experience:.1f} yrs | "
            f"{len(self.skills)} skills | {len(self.projects)} projects"
        )