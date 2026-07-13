"""
LangGraph state definition for the Recruitment Agent.

The state is a TypedDict that flows through every node in the graph.
It holds the job description, rubric, candidate data, scorecards,
and the running shortlist — everything the agent needs to make decisions.
"""

from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from typing_extensions import NotRequired

from models.candidate import CandidateProfile
from models.interview import InterviewProposal, InterviewSlot
from models.rubric import Rubric
from models.scorecard import ScoreCard
from models.trajectory import TrajectoryStep


def _append_trajectory(
    existing: list[TrajectoryStep],
    new: list[TrajectoryStep],
) -> list[TrajectoryStep]:
    """
    Custom reducer for trajectory accumulation.

    Appends new TrajectoryStep entries to the existing list.
    Unlike ``add_messages``, this does not attempt deduplication
    by ``id`` — it simply concatenates.
    """
    if not new:
        return existing
    if not existing:
        return new
    return existing + new


class AgentState(TypedDict):
    """
    Shared state for the Recruitment Agent graph.

    Every node reads from and writes to this dictionary. Fields marked
    with ``Annotated[..., add_messages]`` accumulate messages across
    nodes (used for the trajectory log).
    """

    # ------------------------------------------------------------------
    # Inputs (set once at the start, never mutated)
    # ------------------------------------------------------------------
    job_description: str
    """Raw text of the job description."""
    rubric: Rubric
    """The scoring rubric loaded from config."""
    resume_texts: dict[str, str]
    """Mapping of candidate name → raw résumé text."""

    # ------------------------------------------------------------------
    # Parsed profiles (populated by the parse node)
    # ------------------------------------------------------------------
    parsed_profiles: dict[str, CandidateProfile]
    """Mapping of candidate name → structured profile, populated by parse_resume."""

    # ------------------------------------------------------------------
    # Scoring (populated by the score node)
    # ------------------------------------------------------------------
    scorecards: dict[str, ScoreCard]
    """Mapping of candidate name → final scorecard."""
    ranked_candidates: list[str]
    """Candidate names ranked by score (descending), populated by the decide node."""

    # ------------------------------------------------------------------
    # Scheduling (populated by the schedule node)
    # ------------------------------------------------------------------
    availability_slots: dict[str, list[InterviewSlot]]
    """Mapping of candidate name → available interview slots."""
    interview_proposals: list[InterviewProposal]
    """Proposals awaiting human approval."""

    # ------------------------------------------------------------------
    # Trajectory / audit log (accumulated across nodes via custom reducer)
    # ------------------------------------------------------------------
    trajectory: Annotated[list[TrajectoryStep], _append_trajectory]
    """
    Ordered log of the agent's reasoning: thoughts, tool calls,
    observations, and decisions. Each entry is a structured
    TrajectoryStep that can be rendered in the UI.
    """

    # ------------------------------------------------------------------
    # Verification (populated by the verify node)
    # ------------------------------------------------------------------
    verification_passed: NotRequired[Optional[bool]]
    """
    None = not yet verified, True = all scorecards passed verification,
    False = one or more scorecards failed verification.
    """
    verification_feedback: NotRequired[dict[str, list[str]]]
    """
    Per-candidate error lists produced by the Verifier Agent when
    verification fails.  Keys are candidate names, values are lists
    of human-readable issue descriptions.  Cleared after revision.
    """
    revision_attempted: NotRequired[bool]
    """
    True once the Candidate Evaluation Agent has performed one
    revision pass in response to verifier feedback.  Prevents
    more than one revision cycle.
    """

    # ------------------------------------------------------------------
    # Guardrails
    # ------------------------------------------------------------------
    injection_flagged: bool
    """True if a prompt-injection attempt was detected in a résumé."""
    fairness_check_passed: Optional[bool]
    """
    None = not yet checked, True = fairness validated,
    False = potential bias detected.
    """
    step_count: int
    """Number of steps taken so far (to enforce recursion limit)."""
    halted: bool
    """True if the agent was halted (e.g. step cap reached)."""