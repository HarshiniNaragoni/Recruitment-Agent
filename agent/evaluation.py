"""
Evaluation framework for the Recruitment Agent.

Observes the final AgentState after a run completes and computes
structured metrics summarising system performance.  This module is
purely observational — it never mutates state, never calls an LLM,
and never modifies business logic.

Produced artefacts:
    - In-memory metrics dict (consumed by callers)
    - Human-readable summary string
    - ``evaluation.json`` persisted alongside existing audit files
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.state import AgentState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric computation — read-only observation of AgentState
# ---------------------------------------------------------------------------

def compute_metrics(state: AgentState) -> dict[str, Any]:
    """
    Observe the final AgentState and return a flat metrics dict.

    This function performs **no mutations**.  It reads state fields
    and trajectory timestamps to derive every metric.

    Args:
        state: The final AgentState after the graph completes.

    Returns:
        Dictionary of named metrics with JSON-serialisable values.
    """
    resume_texts: dict = state.get("resume_texts", {})
    parsed_profiles: dict = state.get("parsed_profiles", {})
    scorecards: dict = state.get("scorecards", {})
    proposals: list = state.get("interview_proposals", [])
    trajectory: list = state.get("trajectory", [])

    # --- Core counts ---
    total_resumes = len(resume_texts)
    parsed_ok = len(parsed_profiles)
    parsed_failed = max(0, total_resumes - parsed_ok)
    candidates_scored = len(scorecards)

    # --- Verification ---
    verification_passed = state.get("verification_passed")
    verification_pass_rate = (
        "100%" if verification_passed is True
        else "0%" if verification_passed is False
        else "N/A"
    )
    revision_cycles = 1 if state.get("revision_attempted", False) else 0

    # --- Shortlist ---
    shortlisted = sum(
        1 for sc in scorecards.values()
        if sc.recommendation == "interview"
    )

    # --- Interviews ---
    interviews_proposed = len(proposals)
    human_approvals = sum(1 for p in proposals if getattr(p, "approved", None) is True)
    human_rejections = sum(1 for p in proposals if getattr(p, "approved", None) is False)

    # --- Guardrails ---
    injections_detected = 1 if state.get("injection_flagged", False) else 0
    fairness_violations = 1 if state.get("fairness_check_passed") is False else 0

    # --- Steps ---
    total_steps = state.get("step_count", 0)

    # --- Execution time (from trajectory timestamps) ---
    execution_time_seconds = _compute_execution_time(trajectory)

    return {
        "total_resumes_received": total_resumes,
        "successfully_parsed": parsed_ok,
        "failed_parses": parsed_failed,
        "candidates_scored": candidates_scored,
        "verification_pass_rate": verification_pass_rate,
        "revision_cycles_executed": revision_cycles,
        "candidates_shortlisted": shortlisted,
        "interviews_proposed": interviews_proposed,
        "human_approvals": human_approvals,
        "human_rejections": human_rejections,
        "prompt_injections_detected": injections_detected,
        "fairness_violations_detected": fairness_violations,
        "total_execution_steps": total_steps,
        "total_execution_time_seconds": execution_time_seconds,
    }


def _compute_execution_time(trajectory: list) -> float:
    """
    Compute wall-clock seconds between the first and last trajectory entry.

    Args:
        trajectory: List of TrajectoryStep objects with ISO timestamps.

    Returns:
        Elapsed seconds (float), or 0.0 if fewer than 2 entries.
    """
    if len(trajectory) < 2:
        return 0.0
    try:
        first_ts = trajectory[0].timestamp
        last_ts = trajectory[-1].timestamp
        t0 = datetime.fromisoformat(first_ts.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        return round((t1 - t0).total_seconds(), 1)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Summary formatting
# ---------------------------------------------------------------------------

def format_summary(metrics: dict[str, Any]) -> str:
    """
    Render metrics as a human-readable text block.

    Args:
        metrics: Dictionary returned by :func:`compute_metrics`.

    Returns:
        Multi-line summary string.
    """
    lines = [
        "=" * 48,
        "  Recruitment Run Summary",
        "=" * 48,
        f"  Resumes received:        {metrics['total_resumes_received']}",
        f"  Successfully parsed:     {metrics['successfully_parsed']}",
        f"  Failed parses:           {metrics['failed_parses']}",
        f"  Candidates scored:       {metrics['candidates_scored']}",
        f"  Verification pass rate:  {metrics['verification_pass_rate']}",
        f"  Revision cycles:         {metrics['revision_cycles_executed']}",
        f"  Candidates shortlisted:  {metrics['candidates_shortlisted']}",
        f"  Interviews proposed:     {metrics['interviews_proposed']}",
        f"  Human approvals:         {metrics['human_approvals']}",
        f"  Human rejections:        {metrics['human_rejections']}",
        f"  Prompt injections:       {metrics['prompt_injections_detected']}",
        f"  Fairness violations:     {metrics['fairness_violations_detected']}",
        f"  Total steps:             {metrics['total_execution_steps']}",
        f"  Execution time:          {metrics['total_execution_time_seconds']}s",
        "=" * 48,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_evaluation(run_dir: Path, metrics: dict[str, Any], summary: str) -> Path:
    """
    Persist the evaluation summary as ``evaluation.json`` inside the
    existing audit run directory.

    Args:
        run_dir: The run directory already created by ``save_all``.
        metrics: Dictionary returned by :func:`compute_metrics`.
        summary: Human-readable summary from :func:`format_summary`.

    Returns:
        Path to the saved ``evaluation.json``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "evaluation.json"

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "summary": summary,
    }

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Evaluation: saved to %s", path)
    return path
