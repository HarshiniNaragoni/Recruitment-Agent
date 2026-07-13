"""
Audit log — persists agent trajectory, shortlist, scorecards, and
interview proposals as structured JSON files in the logs/ directory.

Every agent run produces one directory:
    logs/run_{thread_id}_{timestamp}/
        trajectory.json
        shortlist.json
        scorecards.json
        proposals.json
        guardrails.json

This enables full reconstructability and explainability of every
hiring decision.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.scorecard import ScoreCard
from models.trajectory import TrajectoryStep

logger = logging.getLogger(__name__)

AUDIT_DIR = Path("logs")


def _serialise(obj: Any) -> Any:
    """Recursively convert Pydantic models and datetimes to serialisable types."""
    if hasattr(obj, "model_dump"):
        return _serialise(obj.model_dump())
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialise(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def _ensure_run_dir(thread_id: str) -> Path:
    """Create and return the directory for a specific run's audit files."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_id = thread_id.replace("/", "_").replace(":", "_")
    run_dir = AUDIT_DIR / f"run_{safe_id}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_trajectory(
    thread_id: str,
    trajectory: list[TrajectoryStep],
) -> Path:
    """
    Persist the full trajectory as a JSON file.

    Args:
        thread_id: Unique run identifier for grouping audit files.
        trajectory: List of TrajectoryStep objects.

    Returns:
        Path to the saved JSON file.
    """
    run_dir = _ensure_run_dir(thread_id)
    path = run_dir / "trajectory.json"

    data = []
    for step in trajectory:
        data.append(_serialise(step))

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Audit: trajectory saved to %s (%d steps)", path, len(data))
    return path


def save_shortlist(
    thread_id: str,
    ranked_candidates: list[str],
    scorecards: dict[str, ScoreCard],
) -> Path:
    """
    Persist the final ranked shortlist with score summaries.

    Args:
        thread_id: Unique run identifier.
        ranked_candidates: Candidate names in ranked order.
        scorecards: Mapping of candidate name → ScoreCard.

    Returns:
        Path to the saved JSON file.
    """
    run_dir = _ensure_run_dir(thread_id)
    path = run_dir / "shortlist.json"

    entries = []
    for name in ranked_candidates:
        sc = scorecards.get(name)
        if sc:
            entries.append({
                "rank": len(entries) + 1,
                "candidate_name": name,
                "normalized_score": sc.normalized_score,
                "recommendation": sc.recommendation,
                "total_weighted_score": sc.total_weighted_score,
                "summary": sc.summary(),
            })

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_candidates": len(ranked_candidates),
        "shortlisted": [e for e in entries if e["recommendation"] == "interview"],
        "all_ranked": entries,
    }

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Audit: shortlist saved to %s (%d candidates)", path, len(entries))
    return path


def save_scorecards(
    thread_id: str,
    scorecards: dict[str, ScoreCard],
) -> Path:
    """
    Persist all per-candidate scorecards.

    Args:
        thread_id: Unique run identifier.
        scorecards: Mapping of candidate name → ScoreCard.

    Returns:
        Path to the saved JSON file.
    """
    run_dir = _ensure_run_dir(thread_id)
    path = run_dir / "scorecards.json"

    data = {}
    for name, sc in scorecards.items():
        data[name] = _serialise(sc)

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Audit: scorecards saved to %s (%d candidates)", path, len(data))
    return path


def save_proposals(
    thread_id: str,
    proposals: list[Any],
) -> Path:
    """
    Persist interview proposals with their approval status.

    Args:
        thread_id: Unique run identifier.
        proposals: List of InterviewProposal objects.

    Returns:
        Path to the saved JSON file.
    """
    run_dir = _ensure_run_dir(thread_id)
    path = run_dir / "proposals.json"

    data = [_serialise(p) for p in proposals]

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Audit: proposals saved to %s (%d proposals)", path, len(data))
    return path


def save_guardrails(
    thread_id: str,
    injection_flagged: bool,
    fairness_check_passed: bool | None,
    halted: bool,
    step_count: int,
) -> Path:
    """
    Persist guardrail evaluation results.

    Args:
        thread_id: Unique run identifier.
        injection_flagged: Whether prompt injection was detected.
        fairness_check_passed: Fairness validation result (None = not checked).
        halted: Whether the agent was halted.
        step_count: Number of steps taken.

    Returns:
        Path to the saved JSON file.
    """
    run_dir = _ensure_run_dir(thread_id)
    path = run_dir / "guardrails.json"

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "injection_detection": {
            "flagged": injection_flagged,
            "status": "blocked" if injection_flagged else "passed",
        },
        "fairness_check": {
            "passed": fairness_check_passed,
            "status": (
                "passed" if fairness_check_passed is True
                else "failed" if fairness_check_passed is False
                else "not_checked"
            ),
        },
        "step_cap": {
            "step_count": step_count,
            "max_steps": 25,
            "halted": halted,
        },
    }

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Audit: guardrails saved to %s", path)
    return path


def save_all(
    thread_id: str,
    trajectory: list[TrajectoryStep],
    ranked_candidates: list[str],
    scorecards: dict[str, ScoreCard],
    proposals: list[Any],
    injection_flagged: bool,
    fairness_check_passed: bool | None,
    halted: bool,
    step_count: int,
) -> dict[str, str]:
    """
    Convenience: persist all audit artefacts for a single run.

    Args:
        thread_id: Unique run identifier.
        trajectory: Full agent trajectory.
        ranked_candidates: Ranked candidate names.
        scorecards: Mapping of candidate → ScoreCard.
        proposals: List of InterviewProposal objects.
        injection_flagged: Prompt injection detection flag.
        fairness_check_passed: Fairness validation result.
        halted: Whether the agent was halted.
        step_count: Number of steps taken.

    Returns:
        Dictionary mapping artefact name → file path.
    """
    files = {}

    if trajectory:
        files["trajectory"] = str(save_trajectory(thread_id, trajectory))

    if ranked_candidates:
        files["shortlist"] = str(save_shortlist(thread_id, ranked_candidates, scorecards))

    if scorecards:
        files["scorecards"] = str(save_scorecards(thread_id, scorecards))

    if proposals:
        files["proposals"] = str(save_proposals(thread_id, proposals))

    files["guardrails"] = str(
        save_guardrails(thread_id, injection_flagged, fairness_check_passed, halted, step_count)
    )

    return files