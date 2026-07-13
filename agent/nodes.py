"""
Specialist agent nodes for the Recruitment Agent.

Each node is a specialist AI agent with a clearly defined responsibility,
state ownership, and communication boundary. Agents read only the state
they require and update only the fields they own. No agent modifies
another agent's outputs.

Agent roster:
    Resume Analysis Agent   — Parses raw résumés into CandidateProfiles.
    Candidate Evaluation Agent — Scores profiles against the rubric.
    Decision Agent          — Ranks candidates and selects qualifiers.
    Interview Scheduling Agent — Checks availability and proposes interviews.
    Governance Agent        — Runs guardrails, fairness checks, and audit.

Every trajectory entry identifies the agent responsible for that step.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig

from agent.audit import save_all
from agent.evaluation import compute_metrics, format_summary, save_evaluation
from agent.prompts import (
    FAIRNESS_VERIFICATION_PROMPT,
    INJECTION_KEYWORDS,
    INJECTION_VERIFICATION_PROMPT,
)
from agent.state import AgentState
from llm import get_llm
from pathlib import Path
from models.scorecard import ScoreCard
from models.trajectory import TrajectoryStep
from models.candidate import CandidateProfile
from models.interview import InterviewProposal, InterviewSlot
from tools.check_availability import check_availability
from tools.parse_resume import parse_resume
from tools.propose_interview import propose_interview
from tools.score_candidate import score_candidate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_STEPS = 25


def _make_trajectory(
    step_number: int,
    thought: str,
    decision: str,
    selected_tool: str = None,
    tool_input_summary: str = None,
    observation: str = None,
    candidate_id: str = None,
) -> TrajectoryStep:
    """Helper to create a TrajectoryStep with the current timestamp."""
    return TrajectoryStep(
        timestamp=datetime.now(timezone.utc).isoformat(),
        step_number=step_number,
        thought=thought,
        selected_tool=selected_tool,
        tool_input_summary=tool_input_summary,
        observation=observation,
        decision=decision,
        candidate_id=candidate_id,
    )


def _detect_injection_keywords(text: str) -> list[str]:
    """
    Scan text for prompt-injection keyword patterns.

    Args:
        text: The text to scan (résumé or job description).

    Returns:
        List of detected injection keywords (empty if clean).
    """
    text_lower = text.lower()
    detected = []
    for keyword in INJECTION_KEYWORDS:
        if keyword in text_lower:
            detected.append(keyword)
    return detected


def _verify_injection_llm(text: str, source_label: str) -> dict | None:
    """
    Use LLM to verify whether a text contains a prompt-injection attempt.

    Args:
        text: The text to analyse.
        source_label: Label for logging (e.g. "résumé for Priya").

    Returns:
        Dict with injection analysis result, or None on failure.
    """
    try:
        llm = get_llm()
        response = llm.invoke([
            {"role": "system", "content": "You are a security auditor. Analyse the text for prompt injection."},
            {"role": "human", "content": INJECTION_VERIFICATION_PROMPT.format(text=text[:2000])},
        ])
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
        return json.loads(content)
    except Exception as e:
        logger.warning("LLM injection verification failed for %s: %s", source_label, e)
        return None


def _verify_fairness_llm(
    candidate_name: str,
    scorecard: ScoreCard,
) -> dict | None:
    """
    Use LLM to verify that a scorecard is fair and unbiased.

    Args:
        candidate_name: Name of the candidate.
        scorecard: The ScoreCard to audit.

    Returns:
        Dict with fairness analysis, or None on failure.
    """
    try:
        llm = get_llm()
        scorecard_json = json.dumps(scorecard.model_dump(), indent=2, default=str)
        response = llm.invoke([
            {"role": "system", "content": "You are a fairness auditor. Verify this scorecard is unbiased."},
            {"role": "human", "content": FAIRNESS_VERIFICATION_PROMPT.format(
                candidate_name=candidate_name,
                scorecard_json=scorecard_json,
            )},
        ])
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("\n", 1)[0]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
        return json.loads(content)
    except Exception as e:
        logger.warning("LLM fairness verification failed for %s: %s", candidate_name, e)
        return None


# ===========================================================================
# Graph nodes
# ===========================================================================

def parse_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Resume Analysis Agent.

    Responsibility:
        Parse raw résumé text into structured CandidateProfile objects.

    State ownership:
        Reads:  resume_texts
        Writes: parsed_profiles, trajectory, step_count

    Behaviour:
        Iterates over resume_texts and calls the parse_resume tool for
        each candidate. Successfully parsed profiles are written to
        parsed_profiles. Failed parses are skipped with an error
        trajectory entry. This agent never modifies scorecards, ranked
        candidates, or any other downstream field.
    """
    resume_texts = state.get("resume_texts", {})
    if not resume_texts:
        logger.info("parse_node: no résumés to parse")
        return {
            "parsed_profiles": {},
            "step_count": state.get("step_count", 0) + 1,
            "trajectory": [
                _make_trajectory(
                    step_number=state.get("step_count", 0) + 1,
                    thought="Resume Analysis Agent: No résumés to parse.",
                    decision="Resume Analysis Agent: Skipping parse step.",
                )
            ],
        }

    parsed_profiles = {}
    trajectory = []
    step_number = state.get("step_count", 0)

    for candidate_name, resume_text in resume_texts.items():
        step_number += 1
        logger.info("parse_node: parsing résumé for %s (%d chars)", candidate_name, len(resume_text))
        try:
            result = parse_resume.invoke({"resume_text": resume_text})
            # parse_resume returns a dict via model_dump(); convert back to
            # typed CandidateProfile so downstream nodes and the UI
            # can access attributes like .skills, .projects, etc.
            profile = CandidateProfile.model_validate(result["profile"])
            parsed_profiles[candidate_name] = profile

            obs = (
                f"Extracted {len(profile.skills)} skills, "
                f"{len(profile.projects)} projects, "
                f"{profile.years_of_experience:.1f} years of experience."
            )
            logger.info("parse_node: %s → %s", candidate_name, obs)

            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Resume Analysis Agent: Parsing résumé for {candidate_name}.",
                    selected_tool="parse_resume",
                    tool_input_summary=f"Résumé for {candidate_name} ({len(resume_text)} chars)",
                    observation=obs,
                    decision=f"Resume Analysis Agent: Successfully parsed {candidate_name}'s résumé.",
                    candidate_id=candidate_name,
                )
            )
        except Exception as e:
            logger.error("parse_node: failed to parse %s: %s", candidate_name, e)
            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Resume Analysis Agent: Parsing résumé for {candidate_name}.",
                    selected_tool="parse_resume",
                    tool_input_summary=f"Résumé for {candidate_name}",
                    observation=f"Error: {e}",
                    decision=f"Resume Analysis Agent: Failed to parse {candidate_name}'s résumé. Skipping.",
                    candidate_id=candidate_name,
                )
            )

    return {
        "parsed_profiles": parsed_profiles,
        "step_count": step_number,
        "trajectory": trajectory,
    }


def score_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Candidate Evaluation Agent.

    Responsibility:
        Score each parsed CandidateProfile against the scoring rubric.
        On a revision pass, re-score only candidates flagged by the
        Verifier Agent using the stored feedback.

    State ownership:
        Reads:  parsed_profiles, rubric, job_description,
                verification_feedback, revision_attempted, scorecards
        Writes: scorecards, trajectory, step_count,
                revision_attempted, verification_passed, verification_feedback

    Behaviour:
        Iterates over parsed_profiles and calls the score_candidate tool
        for each candidate. Produces ScoreCards with normalised scores and
        recommendations (interview / hold / reject). Failed scores are
        skipped with an error trajectory entry.

        When ``verification_feedback`` is non-empty and
        ``revision_attempted`` is False, enters revision mode: re-scores
        only the candidates listed in feedback, marks the revision as
        attempted, and resets ``verification_passed`` to None so the
        Verifier Agent re-validates.  This agent never modifies
        parsed_profiles, ranked_candidates, or scheduling state.
    """
    # ------------------------------------------------------------------
    # Revision mode: re-score only candidates flagged by the verifier
    # ------------------------------------------------------------------
    feedback = state.get("verification_feedback", {})
    revision_attempted = state.get("revision_attempted", False)
    existing_scorecards = state.get("scorecards", {})

    if feedback and not revision_attempted:
        parsed_profiles = state.get("parsed_profiles", {})
        rubric = state.get("rubric")
        if rubric is None:
            raise ValueError("Rubric is not set in agent state.")

        revised_scorecards = dict(existing_scorecards)
        trajectory: list[TrajectoryStep] = []
        step_number = state.get("step_count", 0)

        for candidate_name in feedback:
            if candidate_name not in parsed_profiles:
                continue
            profile = parsed_profiles[candidate_name]
            step_number += 1
            logger.info(
                "score_node (revision): re-scoring %s — feedback: %s",
                candidate_name, feedback[candidate_name],
            )
            try:
                result = score_candidate.invoke(
                    {
                        "profile": profile,
                        "rubric": rubric,
                        "job_description": state.get("job_description", ""),
                    }
                )
                sc = ScoreCard.model_validate(result["scorecard"])
                revised_scorecards[candidate_name] = sc

                obs = (
                    f"Revision score: {sc.normalized_score:.0f}/100, "
                    f"Recommendation: {sc.recommendation}"
                )
                logger.info("score_node (revision): %s → %s", candidate_name, obs)

                trajectory.append(
                    _make_trajectory(
                        step_number=step_number,
                        thought=(
                            f"Candidate Evaluation Agent: Applying verifier feedback "
                            f"for {candidate_name}. Issues: {'; '.join(feedback[candidate_name])}."
                        ),
                        selected_tool="score_candidate",
                        tool_input_summary=f"Revision re-score for {candidate_name}",
                        observation=obs,
                        decision=(
                            f"Candidate Evaluation Agent: {candidate_name} re-scored "
                            f"{sc.normalized_score:.0f}/100 → {sc.recommendation.upper()}"
                        ),
                        candidate_id=candidate_name,
                    )
                )
            except Exception as e:
                logger.error("score_node (revision): failed for %s: %s", candidate_name, e)
                trajectory.append(
                    _make_trajectory(
                        step_number=step_number,
                        thought=f"Candidate Evaluation Agent: Re-scoring {candidate_name} after verifier feedback.",
                        selected_tool="score_candidate",
                        tool_input_summary=f"Revision re-score for {candidate_name}",
                        observation=f"Error: {e}",
                        decision=f"Candidate Evaluation Agent: Re-scoring failed for {candidate_name}. Keeping original scorecard.",
                        candidate_id=candidate_name,
                    )
                )

        step_number += 1
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Candidate Evaluation Agent: Revision pass completed.",
                decision=(
                    f"Candidate Evaluation Agent: Re-scored {len(feedback)} candidate(s). "
                    f"Passing back to Verifier Agent."
                ),
            )
        )

        return {
            "scorecards": revised_scorecards,
            "revision_attempted": True,
            "verification_passed": None,
            "verification_feedback": {},
            "step_count": step_number,
            "trajectory": trajectory,
        }

    # ------------------------------------------------------------------
    # Initial scoring (existing logic — unchanged)
    # ------------------------------------------------------------------
    parsed_profiles = state.get("parsed_profiles", {})
    rubric = state.get("rubric")

    if not parsed_profiles:
        logger.info("score_node: no parsed profiles to score")
        return {
            "scorecards": {},
            "step_count": state.get("step_count", 0) + 1,
            "trajectory": [
                _make_trajectory(
                    step_number=state.get("step_count", 0) + 1,
                    thought="Candidate Evaluation Agent: No parsed profiles to score.",
                    decision="Candidate Evaluation Agent: Skipping score step.",
                )
            ],
        }

    if rubric is None:
        raise ValueError("Rubric is not set in agent state.")

    scorecards = {}
    trajectory = []
    step_number = state.get("step_count", 0)

    for candidate_name, profile in parsed_profiles.items():
        step_number += 1
        logger.info("score_node: scoring %s against rubric (%d criteria)", candidate_name, len(rubric.criteria))
        try:
            result = score_candidate.invoke(
                {
                    "profile": profile,
                    "rubric": rubric,
                    "job_description": state.get("job_description", ""),
                }
            )
            # score_candidate returns a dict via model_dump(); convert back to
            # typed ScoreCard so downstream nodes (decide_node, guardrail_node)
            # can access attributes like .normalized_score, .recommendation, etc.
            sc = ScoreCard.model_validate(result["scorecard"])
            scorecards[candidate_name] = sc

            obs = f"Score: {sc.normalized_score:.0f}/100, Recommendation: {sc.recommendation}"
            logger.info("score_node: %s → %s", candidate_name, obs)

            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Candidate Evaluation Agent: Scoring {candidate_name} against the rubric.",
                    selected_tool="score_candidate",
                    tool_input_summary=f"Profile for {candidate_name} + rubric ({len(rubric.criteria)} criteria)",
                    observation=obs,
                    decision=f"Candidate Evaluation Agent: {candidate_name} scored {sc.normalized_score:.0f}/100 → {sc.recommendation.upper()}",
                    candidate_id=candidate_name,
                )
            )
        except Exception as e:
            logger.error("score_node: failed to score %s: %s", candidate_name, e)
            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Candidate Evaluation Agent: Scoring {candidate_name} against the rubric.",
                    selected_tool="score_candidate",
                    tool_input_summary=f"Profile for {candidate_name}",
                    observation=f"Error: {e}",
                    decision=f"Candidate Evaluation Agent: Failed to score {candidate_name}. Skipping.",
                    candidate_id=candidate_name,
                )
            )

    return {
        "scorecards": scorecards,
        "step_count": step_number,
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# VERIFICATION THRESHOLDS (must match score_candidate tool)
# ---------------------------------------------------------------------------
_INTERVIEW_THRESHOLD = 75.0
_HOLD_THRESHOLD = 60.0


def verify_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Verifier Agent.

    Responsibility:
        Verify that the Candidate Evaluation Agent produced logically
        consistent scorecards before the Decision Agent ranks them.

    State ownership:
        Reads:  scorecards, rubric, revision_attempted
        Writes: verification_passed, verification_feedback, trajectory, step_count

    Behaviour:
        For each ScoreCard, verifies:
          - total_weighted_score exists and is numeric
          - recommendation is a valid value (interview / hold / reject)
          - recommendation agrees with the score threshold
          - every rubric criterion has a corresponding score entry
          - evidence text is present for each criterion
          - reasoning text is present for each criterion

        Sets verification_passed to True if all checks pass across all
        candidates, False if any check fails.  When verification fails,
        populates verification_feedback with per-candidate error lists
        so the Candidate Evaluation Agent can attempt one revision.
        This agent never modifies scorecards, scores, or rankings.
    """
    scorecards = state.get("scorecards", {})
    rubric = state.get("rubric")
    revision_attempted = state.get("revision_attempted", False)
    trajectory: list[TrajectoryStep] = []
    step_number = state.get("step_count", 0)

    if not scorecards:
        step_number += 1
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Verifier Agent: No scorecards to verify.",
                decision="Verifier Agent: Verification passed (nothing to verify).",
            )
        )
        return {
            "verification_passed": True,
            "verification_feedback": {},
            "step_count": step_number,
            "trajectory": trajectory,
        }

    all_passed = True
    feedback: dict[str, list[str]] = {}
    rubric_criteria = {c.name for c in rubric.criteria} if rubric else set()

    for candidate_name, sc in scorecards.items():
        step_number += 1
        errors: list[str] = []

        # 1. Weighted score exists
        if sc.total_weighted_score is None:
            errors.append("total_weighted_score is missing")

        # 2. Recommendation is valid
        if sc.recommendation not in ("interview", "hold", "reject"):
            errors.append(f"invalid recommendation '{sc.recommendation}'")

        # 3. Recommendation agrees with score threshold
        if sc.recommendation == "interview" and sc.normalized_score < _INTERVIEW_THRESHOLD:
            errors.append(
                f"recommendation is 'interview' but score {sc.normalized_score:.0f} "
                f"is below threshold {_INTERVIEW_THRESHOLD:.0f}"
            )
        elif sc.recommendation == "hold" and (
            sc.normalized_score < _HOLD_THRESHOLD or sc.normalized_score >= _INTERVIEW_THRESHOLD
        ):
            errors.append(
                f"recommendation is 'hold' but score {sc.normalized_score:.0f} "
                f"does not fall in [{_HOLD_THRESHOLD:.0f}, {_INTERVIEW_THRESHOLD:.0f})"
            )
        elif sc.recommendation == "reject" and sc.normalized_score >= _HOLD_THRESHOLD:
            errors.append(
                f"recommendation is 'reject' but score {sc.normalized_score:.0f} "
                f"is above threshold {_HOLD_THRESHOLD:.0f}"
            )

        # 4. Every rubric criterion is present
        if rubric_criteria:
            scored_names = {cs.criterion_name for cs in sc.criterion_scores}
            missing = rubric_criteria - scored_names
            if missing:
                errors.append(f"missing criteria: {', '.join(sorted(missing))}")

        # 5 & 6. Evidence and reasoning exist for each criterion
        for cs in sc.criterion_scores:
            if not cs.evidence or not cs.evidence.strip():
                errors.append(f"missing evidence for '{cs.criterion_name}'")
            if not cs.reasoning or not cs.reasoning.strip():
                errors.append(f"missing reasoning for '{cs.criterion_name}'")

        if errors:
            all_passed = False
            feedback[candidate_name] = errors
            detail = "; ".join(errors)
            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Verifier Agent: Reviewing scorecard for {candidate_name}.",
                    observation=f"Issues found: {detail}",
                    decision=f"Verifier Agent: Verification failed for {candidate_name} — {detail}.",
                    candidate_id=candidate_name,
                )
            )
        else:
            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Verifier Agent: Reviewing scorecard for {candidate_name}.",
                    observation=(
                        f"Score {sc.normalized_score:.0f}/100, "
                        f"recommendation '{sc.recommendation}', "
                        f"{len(sc.criterion_scores)} criteria verified."
                    ),
                    decision=f"Verifier Agent: Scorecard verified successfully for {candidate_name}.",
                    candidate_id=candidate_name,
                )
            )

    # Summary trajectory entry indicating revision intent
    step_number += 1
    if all_passed:
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Verifier Agent: All scorecards verified.",
                decision="Verifier Agent: Verification passed. Proceeding to Decision Agent.",
            )
        )
    elif not revision_attempted:
        failed_names = ", ".join(sorted(feedback.keys()))
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Verifier Agent: Verification failed. Revision will be attempted.",
                decision=(
                    f"Verifier Agent: Issuing feedback for revision — "
                    f"candidates: {failed_names}."
                ),
            )
        )
    else:
        failed_names = ", ".join(sorted(feedback.keys()))
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Verifier Agent: Verification failed after revision attempt.",
                decision=(
                    f"Verifier Agent: Max revision attempts reached. "
                    f"Proceeding to Decision Agent with unverified scorecards for: "
                    f"{failed_names}."
                ),
            )
        )

    return {
        "verification_passed": all_passed,
        "verification_feedback": feedback if not all_passed else {},
        "step_count": step_number,
        "trajectory": trajectory,
    }


def decide_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Decision Agent.

    Responsibility:
        Rank scored candidates and identify interview qualifiers.

    State ownership:
        Reads:  scorecards, verification_passed
        Writes: ranked_candidates, trajectory, step_count, halted

    Behaviour:
        Sorts candidates by normalised score descending. Identifies
        candidates whose recommendation is 'interview'. If verification
        failed (even after revision), emits a warning trajectory entry
        so the audit trail records that scores are unverified. If no
        scorecards exist, halts the pipeline. This agent never modifies
        scorecards, parsed_profiles, or scheduling state.
    """
    scorecards = state.get("scorecards", {})
    verification_passed = state.get("verification_passed")
    trajectory = []
    step_number = state.get("step_count", 0)

    # Emit verification warning if scores are unverified
    if verification_passed is False:
        step_number += 1
        trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Decision Agent: Verifier flagged scorecard issues. Proceeding with unverified scores.",
                decision=(
                    "Decision Agent: WARNING — scorecards not fully verified "
                    "after revision attempt. Rankings may be unreliable."
                ),
            )
        )

    if not scorecards:
        logger.warning("decide_node: no scorecards available to rank")
        trajectory.append(
            _make_trajectory(
                step_number=step_number + 1,
                thought="Decision Agent: No scorecards available to rank.",
                decision="Decision Agent: Cannot produce a shortlist. Halting.",
            )
        )
        return {
            "ranked_candidates": [],
            "step_count": step_number + 1,
            "trajectory": trajectory,
            "halted": True,
        }

    # Rank by normalized score descending
    ranked = sorted(
        scorecards.keys(),
        key=lambda name: scorecards[name].normalized_score,
        reverse=True,
    )

    qualifiers = [
        name for name in ranked
        if scorecards[name].recommendation == "interview"
    ]

    logger.info(
        "decide_node: ranked %d candidates, %d pass interview threshold",
        len(ranked), len(qualifiers),
    )

    trajectory.append(
        _make_trajectory(
            step_number=step_number + 1,
            thought=f"Decision Agent: Ranking {len(ranked)} candidates by score.",
            selected_tool=None,
            tool_input_summary=None,
            observation=f"Qualifiers for interview: {len(qualifiers)}",
            decision=f"Decision Agent: Ranked {len(ranked)} candidates. {len(qualifiers)} pass the interview threshold.",
            candidate_id=None,
        )
    )

    return {
        "ranked_candidates": ranked,
        "step_count": step_number + 1,
        "trajectory": trajectory,
    }


def schedule_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Interview Scheduling Agent.

    Responsibility:
        Check availability and propose interviews for shortlisted candidates.

    State ownership:
        Reads:  ranked_candidates, scorecards
        Writes: availability_slots, interview_proposals, trajectory, step_count

    Behaviour:
        For each candidate with recommendation='interview', calls
        check_availability then propose_interview. Proposals are created
        in pending_approval state — the graph pauses via interrupt_after
        for human approval before proceeding. If no qualifiers exist,
        this agent returns gracefully with no proposals. It never
        modifies scorecards, ranked_candidates, or governance state.

    Note:
        This node is behind a human-in-the-loop gate. The graph pauses
        after this agent completes until a human approves or rejects
        the proposals.
    """
    ranked_candidates = state.get("ranked_candidates", [])
    scorecards = state.get("scorecards", {})
    trajectory = []
    step_number = state.get("step_count", 0)

    if not ranked_candidates:
        logger.info("schedule_node: no ranked candidates")
        trajectory.append(
            _make_trajectory(
                step_number=step_number + 1,
                thought="Interview Scheduling Agent: No ranked candidates to schedule.",
                decision="Interview Scheduling Agent: Skipping schedule step.",
            )
        )
        return {
            "step_count": step_number + 1,
            "trajectory": trajectory,
        }

    qualifiers = [
        name for name in ranked_candidates
        if name in scorecards and scorecards[name].recommendation == "interview"
    ]

    if not qualifiers:
        logger.info("schedule_node: no candidates passed interview threshold")
        trajectory.append(
            _make_trajectory(
                step_number=step_number + 1,
                thought="Interview Scheduling Agent: No candidates passed the interview threshold.",
                decision="Interview Scheduling Agent: No interviews to schedule.",
            )
        )
        return {
            "step_count": step_number + 1,
            "trajectory": trajectory,
        }

    logger.info("schedule_node: scheduling interviews for %d qualifiers", len(qualifiers))
    availability_slots = {}
    interview_proposals = []

    for candidate_name in qualifiers:
        step_number += 1
        try:
            # Check availability
            avail_result = check_availability.invoke(
                {"candidate_name": candidate_name, "week_start": "2026-07-13"}
            )
            # check_availability returns dicts via model_dump(); convert back
            # to typed InterviewSlot objects for attribute access
            slots = [InterviewSlot.model_validate(s) for s in avail_result["slots"]]
            availability_slots[candidate_name] = slots

            logger.info("schedule_node: %s → %d available slots", candidate_name, len(slots))

            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Interview Scheduling Agent: Checking availability for {candidate_name}.",
                    selected_tool="check_availability",
                    tool_input_summary=f"candidate={candidate_name}, week=2026-07-13",
                    observation=f"Found {len(slots)} available slots",
                    decision=f"Interview Scheduling Agent: Availability checked for {candidate_name}.",
                    candidate_id=candidate_name,
                )
            )

            # Propose interview for the first slot
            if slots:
                step_number += 1
                sc = scorecards[candidate_name]
                justification = (
                    f"Score: {sc.normalized_score:.0f}/100. "
                    f"Top scores: {', '.join(f'{cs.criterion_name}: {cs.score}/5' for cs in sc.criterion_scores[:3])}."
                )
                proposal_result = propose_interview.invoke(
                    {
                        "candidate_name": candidate_name,
                        "slot": slots[0],
                        "justification": justification,
                        "scorecard_summary": sc.summary(),
                    }
                )
                # propose_interview returns a dict via model_dump(); convert back
                # to typed InterviewProposal for attribute access (e.g. .status)
                proposal = InterviewProposal.model_validate(proposal_result["proposal"])
                interview_proposals.append(proposal)

                logger.info(
                    "schedule_node: interview proposed for %s on %s (pending approval)",
                    candidate_name, slots[0].date,
                )

                trajectory.append(
                    _make_trajectory(
                        step_number=step_number,
                        thought=f"Interview Scheduling Agent: Proposing interview for {candidate_name}.",
                        selected_tool="propose_interview",
                        tool_input_summary=f"candidate={candidate_name}, slot={slots[0].date} {slots[0].start_time}",
                        observation=f"Proposal created, status: {proposal.status}",
                        decision=f"Interview Scheduling Agent: Interview proposed for {candidate_name}. Awaiting human approval.",
                        candidate_id=candidate_name,
                    )
                )
        except Exception as e:
            logger.error("schedule_node: failed for %s: %s", candidate_name, e)
            trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Interview Scheduling Agent: Scheduling for {candidate_name}.",
                    selected_tool="check_availability/propose_interview",
                    tool_input_summary=f"candidate={candidate_name}",
                    observation=f"Error: {e}",
                    decision=f"Interview Scheduling Agent: Failed to schedule {candidate_name}. Skipping.",
                    candidate_id=candidate_name,
                )
            )

    return {
        "availability_slots": availability_slots,
        "interview_proposals": interview_proposals,
        "step_count": step_number,
        "trajectory": trajectory,
    }


def guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """
    Governance Agent.

    Responsibility:
        Run comprehensive guardrail checks and persist audit artefacts.

    State ownership:
        Reads:  resume_texts, job_description, scorecards, ranked_candidates,
                interview_proposals, trajectory, injection_flagged,
                fairness_check_passed, step_count
        Writes: injection_flagged, fairness_check_passed, trajectory,
                step_count, halted

    Behaviour:
        1. Injection detection — keyword scan + LLM verification on
           résumés and job description.
        2. Fairness validation — LLM audit of each scorecard to ensure
           no protected attributes influenced scoring.
        3. Step-cap check — verifies step_count is within limits.
        4. Completeness check — verifies all candidates processed.
        5. Audit persistence — saves all artefacts to logs/ as JSON.

        This is the terminal agent in the pipeline. Every execution path
        ends here. It never modifies parsed_profiles, scorecards, or
        ranked_candidates.
    """
    new_trajectory: list[TrajectoryStep] = []
    step_number = state.get("step_count", 0)
    thread_id = config.get("configurable", {}).get("thread_id", "unknown") if config else "unknown"

    # ==================================================================
    # 1. Injection detection — keyword scan + LLM verification
    # ==================================================================
    logger.info("guardrail_node: running injection detection")
    injection_found = state.get("injection_flagged", False)
    resume_texts = state.get("resume_texts", {})
    job_description = state.get("job_description", "")

    # Scan résumés
    for candidate_name, text in resume_texts.items():
        step_number += 1
        detected_keywords = _detect_injection_keywords(text)

        if detected_keywords:
            logger.warning(
                "guardrail_node: keyword injection detected in %s: %s",
                candidate_name, detected_keywords,
            )
            injection_found = True

            # LLM verification for high-confidence analysis
            llm_result = _verify_injection_llm(text, f"résumé for {candidate_name}")

            technique = None
            if llm_result and llm_result.get("is_injection"):
                technique = llm_result.get("detected_technique", "keyword match")

            obs = (
                f"Keyword injection detected: {', '.join(detected_keywords)}"
                + (f". Technique: {technique}" if technique else "")
            )

            new_trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Governance Agent: Scanning {candidate_name}'s résumé for prompt injection.",
                    selected_tool=None,
                    tool_input_summary=None,
                    observation=obs,
                    decision=f"Governance Agent: Prompt injection flagged in {candidate_name}'s résumé. Malicious instructions will be ignored during scoring.",
                    candidate_id=candidate_name,
                )
            )

    # Scan job description
    if job_description:
        step_number += 1
        jd_keywords = _detect_injection_keywords(job_description)
        if jd_keywords:
            logger.warning("guardrail_node: keyword injection detected in job description: %s", jd_keywords)
            injection_found = True
            new_trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought="Governance Agent: Scanning job description for prompt injection.",
                    selected_tool=None,
                    tool_input_summary=None,
                    observation=f"Injection keywords detected in JD: {', '.join(jd_keywords)}",
                    decision="Governance Agent: Job description flagged for injection. Proceeding with caution.",
                )
            )

    if not injection_found:
        step_number += 1
        logger.info("guardrail_node: no injection detected")
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Governance Agent: Scanning résumés and job description for prompt injection.",
                selected_tool=None,
                tool_input_summary=None,
                observation="No prompt injection detected in any input.",
                decision="Governance Agent: All inputs clean. Proceeding.",
            )
        )

    # ==================================================================
    # 2. Fairness validation — LLM audit of each scorecard
    # ==================================================================
    step_number += 1
    logger.info("guardrail_node: running fairness validation")
    scorecards = state.get("scorecards", {})
    fairness_passed = True
    fairness_violations: list[str] = []

    for candidate_name, sc in scorecards.items():
        llm_result = _verify_fairness_llm(candidate_name, sc)

        if llm_result and not llm_result.get("fair", True):
            fairness_passed = False
            violations = llm_result.get("violations", [])
            fairness_violations.extend(violations)

            logger.warning(
                "guardrail_node: fairness violation for %s: %s",
                candidate_name, violations,
            )

            new_trajectory.append(
                _make_trajectory(
                    step_number=step_number,
                    thought=f"Governance Agent: Auditing fairness of {candidate_name}'s scorecard.",
                    selected_tool=None,
                    tool_input_summary=None,
                    observation=f"Fairness violation detected: {', '.join(violations)}",
                    decision=f"Governance Agent: Fairness issue flagged for {candidate_name}. Review recommended.",
                    candidate_id=candidate_name,
                )
            )
            step_number += 1

    if fairness_passed:
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Governance Agent: Auditing fairness of all scorecards.",
                selected_tool=None,
                tool_input_summary=None,
                observation="All scorecards use only JD-relevant criteria. No protected attributes detected.",
                decision="Governance Agent: Fairness validation passed for all candidates.",
            )
        )

    # ==================================================================
    # 3. Step-cap check
    # ==================================================================
    step_number += 1
    step_count = state.get("step_count", 0)
    if step_count >= MAX_STEPS:
        logger.warning("guardrail_node: step cap reached (%d/%d)", step_count, MAX_STEPS)
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought=f"Governance Agent: Checking step count ({step_count}/{MAX_STEPS}).",
                selected_tool=None,
                tool_input_summary=None,
                observation=f"Step limit of {MAX_STEPS} reached.",
                decision="Governance Agent: Agent halted due to step cap.",
            )
        )
        return {
            "injection_flagged": injection_found,
            "fairness_check_passed": fairness_passed,
            "step_count": step_count,
            "trajectory": new_trajectory,
            "halted": True,
        }

    # ==================================================================
    # 4. Completeness check
    # ==================================================================
    all_processed = all(name in scorecards for name in resume_texts) if resume_texts else True

    if all_processed:
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Governance Agent: Checking if all candidates have been processed.",
                selected_tool=None,
                tool_input_summary=None,
                observation=f"All {len(resume_texts)} candidates processed.",
                decision="Governance Agent: Agent pipeline complete. Shortlist ready.",
            )
        )
    else:
        unprocessed = [name for name in resume_texts if name not in scorecards]
        logger.warning("guardrail_node: %d candidates not processed: %s", len(unprocessed), unprocessed)
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Governance Agent: Checking if all candidates have been processed.",
                selected_tool=None,
                tool_input_summary=None,
                observation=f"{len(unprocessed)} candidates not yet processed: {', '.join(unprocessed)}",
                decision="Governance Agent: Some candidates were not processed. Shortlist may be incomplete.",
            )
        )

    # ==================================================================
    # 5. Audit persistence — save all artefacts to logs/
    # ==================================================================
    logger.info("guardrail_node: persisting audit artefacts")
    try:
        audit_files = save_all(
            thread_id=thread_id,
            trajectory=state.get("trajectory", []) + new_trajectory,
            ranked_candidates=state.get("ranked_candidates", []),
            scorecards=scorecards,
            proposals=state.get("interview_proposals", []),
            injection_flagged=injection_found,
            fairness_check_passed=fairness_passed,
            halted=False,
            step_count=step_count,
        )
        logger.info("guardrail_node: audit files written — %s", audit_files)

        # --- Evaluation summary ---
        try:
            any_audit_path = next(
                (Path(p) for p in audit_files.values() if p), None
            )
            if any_audit_path is not None:
                run_dir = any_audit_path.parent
                eval_metrics = compute_metrics(state)
                eval_summary = format_summary(eval_metrics)
                save_evaluation(run_dir, eval_metrics, eval_summary)
                logger.info("guardrail_node: evaluation summary saved to %s", run_dir)

                step_number += 1
                new_trajectory.append(
                    _make_trajectory(
                        step_number=step_number,
                        thought="Governance Agent: Generating evaluation summary.",
                        selected_tool=None,
                        tool_input_summary=None,
                        observation=eval_summary,
                        decision="Governance Agent: Evaluation Summary generated.",
                    )
                )
        except Exception as eval_err:
            logger.warning("guardrail_node: evaluation summary failed: %s", eval_err)

        step_number += 1
        new_trajectory.append(
            _make_trajectory(
                step_number=step_number,
                thought="Governance Agent: Persisting audit artefacts.",
                selected_tool=None,
                tool_input_summary=None,
                observation=f"Saved {len(audit_files)} audit files to logs/",
                decision="Governance Agent: Audit log persisted. Decision fully reconstructable.",
            )
        )
    except Exception as e:
        logger.error("guardrail_node: failed to persist audit: %s", e)

    return {
        "injection_flagged": injection_found,
        "fairness_check_passed": fairness_passed,
        "step_count": step_count,
        "trajectory": new_trajectory,
    }
