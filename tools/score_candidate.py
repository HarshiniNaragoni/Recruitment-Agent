"""
Tool: score_candidate

Applies the rubric to a parsed CandidateProfile and produces a
ScoreCard with per-criterion scores, evidence citations, and a
final recommendation.

The LLM only evaluates each criterion individually. Python calculates
weighted scores, totals, normalization, and recommendation.

This is a **read** tool — safe to call without human approval.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from llm import get_llm
from models.candidate import CandidateProfile
from models.rubric import Rubric
from models.scorecard import CriterionScore, ScoreCard

logger = logging.getLogger(__name__)


class ScoreCandidateInput(BaseModel):
    """Input schema for the score_candidate tool."""

    profile: CandidateProfile = Field(
        ..., description="Parsed candidate profile to evaluate"
    )
    rubric: Rubric = Field(
        ..., description="Scoring rubric with criteria and weights"
    )
    job_description: str = Field(
        ..., description="Full job description text for context-aware scoring"
    )


class ScoreCandidateOutput(BaseModel):
    """Output schema for the score_candidate tool."""

    scorecard: ScoreCard = Field(
        ..., description="Complete scorecard with per-criterion scores and recommendation"
    )


SCORE_SYSTEM_PROMPT = """\
You are an impartial candidate evaluator. Score the candidate against each
criterion in the rubric.

## Critical rules

1. **Missing required skills score 0** — If the candidate profile does not
   contain evidence of a skill, technology, or qualification that is listed
   as REQUIRED in the job description, score that criterion 0. Do not infer
   or assume they have it.

2. **Preferred skills only increase score** — Skills listed as "preferred"
   or "nice to have" in the job description may add to the score, but their
   absence must NOT reduce the score below what the required skills justify.

3. **No inferred skills** — Only score based on what is EXPLICITLY stated
   in the candidate profile. Do not assume a candidate has a skill because
   they have a related title or degree.

4. **No invented evidence** — Every score must cite a SPECIFIC line or
   section from the candidate profile. If no evidence exists, score 0.
   Do not fabricate or extrapolate evidence.

5. **More required-skill matches = higher score** — Candidates who match
   more required skills from the job description must receive higher scores
   on the relevant criteria. Scoring must be proportional to the number of
   required skills matched.

6. **Score each criterion independently** — Evaluate each criterion based
   only on the evidence relevant to that criterion. Do not carry scores
   across criteria.

For every criterion, you must:
1. Assign a score 0–5 using the scale descriptor provided.
2. Cite the SPECIFIC line or section from the candidate profile that supports the score.
3. Explain your reasoning briefly.

Return ONLY valid JSON matching this schema:
{
  "criterion_scores": [
    {
      "criterion_name": "string",
      "score": int,
      "evidence": "string (specific profile evidence)",
      "reasoning": "string (brief explanation)"
    }
  ]
}

- score must be an integer 0–5.
- Every score MUST cite evidence from the profile. No evidence = 0.
- Do NOT include any text outside the JSON object.
"""


@tool(args_schema=ScoreCandidateInput)
def score_candidate(
    profile: CandidateProfile,
    rubric: Rubric,
    job_description: str,
) -> dict:
    """
    Score a candidate profile against the provided rubric.

    The LLM evaluates each criterion individually (score, evidence,
    reasoning). Python then calculates weighted scores, totals,
    normalisation, and the final recommendation.

    Args:
        profile: The parsed CandidateProfile to evaluate.
        rubric: The scoring rubric with criteria and weights.
        job_description: The full job description text for context.

    Returns:
        A dictionary containing the ScoreCard.

    Raises:
        ValueError: If the rubric weights do not sum to 1.0.
    """
    if not rubric.validate_weights():
        raise ValueError(
            f"Rubric weights sum to {sum(c.weight for c in rubric.criteria):.4f}, "
            "expected 1.0."
        )

    if not rubric.criteria:
        raise ValueError("Rubric has no criteria defined.")

    llm = get_llm()

    # Build a readable profile summary for the LLM
    profile_lines = [
        f"Name: {profile.full_name}",
        f"Years of Experience: {profile.years_of_experience}",
        f"Skills: {', '.join(profile.skills)}",
        f"Education: {'; '.join(f'{e.degree} at {e.institution}' for e in profile.education)}",
        f"Experience: {'; '.join(f'{e.title} at {e.company} ({e.duration_years}yrs)' for e in profile.experience)}",
        f"Projects: {'; '.join(f'{p.name}: {p.description}' for p in profile.projects)}",
        f"Certifications: {', '.join(profile.certifications) if profile.certifications else 'None'}",
    ]

    rubric_lines = []
    for c in rubric.criteria:
        scale_desc = "; ".join(f"{k}: {v}" for k, v in sorted(c.scale.items()))
        rubric_lines.append(
            f"- {c.name} (weight: {c.weight}): {c.description}\n"
            f"  Scale: {scale_desc}"
        )

    profile_summary = "\n".join(profile_lines)
    rubric_summary = "\n".join(rubric_lines)

    try:
        response = llm.invoke(
            [
                {"role": "system", "content": SCORE_SYSTEM_PROMPT},
                {
                    "role": "human",
                    "content": (
                        f"## Job Description\n\n{job_description}\n\n"
                        f"## Candidate Profile\n\n{profile_summary}\n\n"
                        f"## Rubric\n\n{rubric_summary}\n\n"
                        f"Job Title: {rubric.job_title}"
                    ),
                },
            ]
        )

        raw_content = response.content.strip()
        # Strip markdown code fences if present
        if raw_content.startswith("```"):
            raw_content = raw_content.split("\n", 1)[1]
            raw_content = raw_content.rsplit("\n", 1)[0]
            if raw_content.endswith("```"):
                raw_content = raw_content[:-3]
            raw_content = raw_content.strip()

        data = json.loads(raw_content)

        # Build CriterionScore objects with Python-calculated values
        criterion_scores = []
        for cs_data in data["criterion_scores"]:
            criterion_name = cs_data["criterion_name"]
            raw_score = cs_data["score"]
            evidence = cs_data["evidence"]
            reasoning = cs_data["reasoning"]

            # Find the matching rubric criterion to get its weight
            matched_criterion = None
            for rc in rubric.criteria:
                if rc.name == criterion_name:
                    matched_criterion = rc
                    break

            if matched_criterion is None:
                logger.warning(
                    "LLM returned score for unknown criterion '%s', skipping",
                    criterion_name,
                )
                continue

            weight = matched_criterion.weight
            weighted_score = round(raw_score * weight, 4)

            criterion_scores.append(CriterionScore(
                criterion_name=criterion_name,
                score=raw_score,
                weight=weight,
                weighted_score=weighted_score,
                evidence=evidence,
                reasoning=reasoning,
            ))

        if not criterion_scores:
            raise ValueError("No valid criterion scores returned by LLM.")

        # Python calculates: total_weighted_score, normalized_score, recommendation
        total_weighted_score = round(sum(cs.weighted_score for cs in criterion_scores), 4)
        max_possible = 5.0
        normalized_score = round((total_weighted_score / max_possible) * 100.0, 1)

        # Recommendation determined by Python only
        if normalized_score >= 75.0:
            recommendation = "interview"
        elif normalized_score >= 60.0:
            recommendation = "hold"
        else:
            recommendation = "reject"

        scorecard = ScoreCard(
            candidate_name=profile.full_name,
            rubric_title=rubric.job_title,
            criterion_scores=criterion_scores,
            total_weighted_score=total_weighted_score,
            normalized_score=normalized_score,
            recommendation=recommendation,
            scored_at=datetime.now(timezone.utc),
        )

        logger.info(
            "score_candidate: %s → %.1f/100 → %s (%d criteria)",
            profile.full_name, normalized_score, recommendation, len(criterion_scores),
        )

    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse LLM output as JSON: {e}\n"
            f"Raw output: {response.content[:500]}"
        )
    except KeyError as e:
        raise ValueError(
            f"Missing required field in LLM output: {e}\n"
            f"Raw output: {response.content[:500]}"
        )
    except Exception as e:
        raise ValueError(f"Failed to score candidate: {e}")

    return ScoreCandidateOutput(scorecard=scorecard).model_dump()


def score_candidate_direct(
    profile: CandidateProfile,
    rubric: Rubric,
    job_description: str,
) -> ScoreCard:
    """
    Synchronous wrapper for direct (non-tool) use.

    Args:
        profile: Parsed candidate profile.
        rubric: Scoring rubric.
        job_description: Full job description text.

    Returns:
        A validated ScoreCard.
    """
    result = score_candidate.invoke({
        "profile": profile,
        "rubric": rubric,
        "job_description": job_description,
    })
    return ScoreCard.model_validate(result["scorecard"])