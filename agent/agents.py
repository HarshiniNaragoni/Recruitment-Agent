"""
Specialist agent specifications for the Recruitment Agent.

Maps each existing graph node to a named agent with explicit
responsibilities, inputs, outputs, tools, and state access patterns.

This is a **declarative design layer** — it does NOT execute anything,
does NOT import any node functions, and does NOT change runtime behavior.
It exists solely to document the agent decomposition and serve as a
blueprint for future multi-agent orchestration.

Each agent wraps exactly one node function. The node function remains
the single source of truth for implementation. These specs describe
the *contract* each node fulfils.

Agent topology (unchanged from current graph):

    Resume Analyst → Scoring Agent → Decision Agent → Scheduling Agent
                                                                    │
    Governance Agent (runs after every terminal path)  ←───────────┘
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AgentRole(str, Enum):
    """Unique identifier for each specialist agent."""

    RESUME_ANALYST = "resume_analyst"
    SCORING = "scoring"
    DECISION = "decision"
    SCHEDULING = "scheduling"
    GOVERNANCE = "governance"


class AccessMode(str, Enum):
    """Whether an agent field is read-only, write-only, or read-write."""

    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


class ToolType(str, Enum):
    """Whether a tool is a safe read or an action requiring approval."""

    READ_ONLY = "read_only"
    ACTION = "action"


# ---------------------------------------------------------------------------
# Tool specification
# ---------------------------------------------------------------------------

class ToolSpec(BaseModel):
    """Describes a single tool used by an agent."""

    name: str = Field(..., description="Tool function name")
    module: str = Field(..., description="Module path, e.g. 'tools.parse_resume'")
    tool_type: ToolType = Field(..., description="Read-only or action")
    description: str = Field(..., description="What the tool does")
    input_schema: dict[str, str] = Field(
        ..., description="Parameter names mapped to their types/descriptions"
    )
    output_schema: dict[str, str] = Field(
        ..., description="Return-value fields mapped to their types/descriptions"
    )


# ---------------------------------------------------------------------------
# State access specification
# ---------------------------------------------------------------------------

class StateAccess(BaseModel):
    """Describes a single field the agent reads from or writes to shared state."""

    field: str = Field(..., description="AgentState field name")
    mode: AccessMode = Field(..., description="READ, WRITE, or READ_WRITE")
    type_hint: str = Field(..., description="Python type as a string, e.g. 'dict[str, ScoreCard]'")
    description: str = Field(..., description="What this field contains")
    populated_by: Optional[str] = Field(
        None,
        description="Which agent populates this field (for WRITE fields)",
    )
    consumed_by: Optional[str] = Field(
        None,
        description="Which agent consumes this field (for READ fields)",
    )


# ---------------------------------------------------------------------------
# Agent specification
# ---------------------------------------------------------------------------

class AgentSpec(BaseModel):
    """
    Complete specification for a specialist agent.

    This is the single artifact that describes everything about an agent:
    what it does, what it reads, what it writes, which tools it calls,
    and what guarantees it provides.
    """

    role: AgentRole = Field(..., description="Unique agent identifier")
    display_name: str = Field(..., description="Human-readable name")
    description: str = Field(..., description="One-paragraph role description")
    node_function: str = Field(
        ..., description="Name of the node function in agent/nodes.py"
    )
    node_module: str = Field(
        default="agent.nodes", description="Module containing the node function"
    )

    inputs: list[StateAccess] = Field(
        default_factory=list,
        description="State fields this agent READS before executing",
    )
    outputs: list[StateAccess] = Field(
        default_factory=list,
        description="State fields this agent WRITES after executing",
    )
    tools: list[ToolSpec] = Field(
        default_factory=list,
        description="LangChain tools invoked by this agent",
    )

    preconditions: list[str] = Field(
        default_factory=list,
        description="Conditions that must be true BEFORE this agent runs",
    )
    postconditions: list[str] = Field(
        default_factory=list,
        description="Conditions guaranteed to be true AFTER this agent runs (on success)",
    )

    error_handling: str = Field(
        default="",
        description="How the agent handles failures (per-candidate skip, halt, etc.)",
    )

    trajectory_label: str = Field(
        default="",
        description="Label used in TrajectoryStep thought fields for this agent",
    )


# ===========================================================================
# Agent Specifications
# ===========================================================================

RESUME_ANALYST_SPEC = AgentSpec(
    role=AgentRole.RESUME_ANALYST,
    display_name="Resume Analyst Agent",
    description=(
        "Parses raw resume text into structured CandidateProfile objects. "
        "Iterates over all uploaded resumes, calls the parse_resume LLM tool "
        "for each one, and populates the parsed_profiles mapping. Logs a "
        "trajectory entry per candidate with extraction statistics."
    ),
    node_function="parse_node",
    inputs=[
        StateAccess(
            field="resume_texts",
            mode=AccessMode.READ,
            type_hint="dict[str, str]",
            description="Mapping of candidate name to raw resume text",
            consumed_by="resume_analyst",
        ),
    ],
    outputs=[
        StateAccess(
            field="parsed_profiles",
            mode=AccessMode.WRITE,
            type_hint="dict[str, CandidateProfile]",
            description="Mapping of candidate name to structured profile",
            populated_by="resume_analyst",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.WRITE,
            type_hint="list[TrajectoryStep]",
            description="Appended trajectory entries for each parsed candidate",
            populated_by="resume_analyst",
        ),
        StateAccess(
            field="step_count",
            mode=AccessMode.READ_WRITE,
            type_hint="int",
            description="Incremented once per candidate processed",
            populated_by="resume_analyst",
        ),
    ],
    tools=[
        ToolSpec(
            name="parse_resume",
            module="tools.parse_resume",
            tool_type=ToolType.READ_ONLY,
            description=(
                "LLM-based structured extraction from raw resume text to "
                "CandidateProfile. Sends resume to LLM with a system prompt "
                "requesting JSON matching the CandidateProfile schema."
            ),
            input_schema={
                "resume_text": "str — Raw text content of the candidate's resume",
            },
            output_schema={
                "profile": "CandidateProfile — Structured candidate profile",
                "raw_text_snippet": "str — First 500 chars for audit trail",
            },
        ),
    ],
    preconditions=[
        "resume_texts is non-empty (at least one resume uploaded)",
        "Each resume_text is a non-empty string",
    ],
    postconditions=[
        "parsed_profiles contains a CandidateProfile for each successfully parsed resume",
        "Failed parses are skipped (candidate absent from parsed_profiles) with error logged",
        "trajectory contains one TrajectoryStep per resume (success or failure)",
        "step_count incremented by the number of resumes attempted",
    ],
    error_handling=(
        "Per-candidate try/except. If parse_resume raises, that candidate is "
        "skipped (absent from parsed_profiles) and an error trajectory entry "
        "is appended. Execution continues with remaining candidates."
    ),
    trajectory_label="parsing",
)

SCORING_AGENT_SPEC = AgentSpec(
    role=AgentRole.SCORING,
    display_name="Scoring Agent",
    description=(
        "Evaluates each parsed CandidateProfile against the scoring rubric. "
        "Calls the score_candidate tool per candidate, which uses the LLM "
        "for per-criterion judgment and Python for deterministic weighted "
        "calculation. Produces ScoreCards with normalized scores and "
        "recommendations (interview/hold/reject)."
    ),
    node_function="score_node",
    inputs=[
        StateAccess(
            field="parsed_profiles",
            mode=AccessMode.READ,
            type_hint="dict[str, CandidateProfile]",
            description="Structured profiles from the Resume Analyst",
            consumed_by="scoring",
        ),
        StateAccess(
            field="rubric",
            mode=AccessMode.READ,
            type_hint="Rubric",
            description="Scoring rubric with weighted criteria",
            consumed_by="scoring",
        ),
        StateAccess(
            field="job_description",
            mode=AccessMode.READ,
            type_hint="str",
            description="Raw job description text for context-aware scoring",
            consumed_by="scoring",
        ),
    ],
    outputs=[
        StateAccess(
            field="scorecards",
            mode=AccessMode.WRITE,
            type_hint="dict[str, ScoreCard]",
            description="Mapping of candidate name to final scorecard",
            populated_by="scoring",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.WRITE,
            type_hint="list[TrajectoryStep]",
            description="Appended trajectory entries for each scored candidate",
            populated_by="scoring",
        ),
        StateAccess(
            field="step_count",
            mode=AccessMode.READ_WRITE,
            type_hint="int",
            description="Incremented once per candidate scored",
            populated_by="scoring",
        ),
    ],
    tools=[
        ToolSpec(
            name="score_candidate",
            module="tools.score_candidate",
            tool_type=ToolType.READ_ONLY,
            description=(
                "LLM evaluates each rubric criterion individually (score, "
                "evidence, reasoning). Python calculates weighted totals, "
                "normalization to 0-100, and recommendation thresholds: "
                ">=75 interview, >=60 hold, <60 reject."
            ),
            input_schema={
                "profile": "CandidateProfile — Parsed candidate profile",
                "rubric": "Rubric — Scoring rubric with criteria and weights",
                "job_description": "str — Full job description text",
            },
            output_schema={
                "scorecard": "ScoreCard — Complete evaluation with per-criterion scores",
            },
        ),
    ],
    preconditions=[
        "parsed_profiles is non-empty (at least one candidate parsed)",
        "rubric is set and validate_weights() returns True",
        "job_description is a non-empty string",
    ],
    postconditions=[
        "scorecards contains a ScoreCard for each successfully scored candidate",
        "Each ScoreCard has normalized_score in [0, 100] and recommendation in {interview, hold, reject}",
        "Failed scores are skipped (candidate absent from scorecards) with error logged",
        "trajectory contains one TrajectoryStep per candidate scored",
    ],
    error_handling=(
        "Per-candidate try/except. If score_candidate raises, that candidate "
        "is skipped and an error trajectory entry is appended. Execution "
        "continues with remaining candidates."
    ),
    trajectory_label="scoring",
)

DECISION_AGENT_SPEC = AgentSpec(
    role=AgentRole.DECISION,
    display_name="Decision Agent",
    description=(
        "Ranks all scored candidates by normalized score (descending) and "
        "identifies qualifiers whose recommendation is 'interview'. "
        "Purely deterministic — no LLM calls. Produces the ranked_candidates "
        "list that drives downstream scheduling decisions."
    ),
    node_function="decide_node",
    inputs=[
        StateAccess(
            field="scorecards",
            mode=AccessMode.READ,
            type_hint="dict[str, ScoreCard]",
            description="Scorecards from the Scoring Agent",
            consumed_by="decision",
        ),
    ],
    outputs=[
        StateAccess(
            field="ranked_candidates",
            mode=AccessMode.WRITE,
            type_hint="list[str]",
            description="Candidate names ranked by normalized_score descending",
            populated_by="decision",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.WRITE,
            type_hint="list[TrajectoryStep]",
            description="Single trajectory entry for the ranking decision",
            populated_by="decision",
        ),
        StateAccess(
            field="step_count",
            mode=AccessMode.READ_WRITE,
            type_hint="int",
            description="Incremented by 1",
            populated_by="decision",
        ),
        StateAccess(
            field="halted",
            mode=AccessMode.WRITE,
            type_hint="bool",
            description="Set to True if no scorecards exist (cannot produce shortlist)",
            populated_by="decision",
        ),
    ],
    tools=[],
    preconditions=[
        "scorecards is available (score_node completed)",
    ],
    postconditions=[
        "ranked_candidates is sorted by normalized_score descending",
        "If scorecards were empty, halted is True and ranked_candidates is empty",
        "trajectory contains one ranking summary entry",
    ],
    error_handling=(
        "If scorecards is empty, sets halted=True and returns immediately. "
        "No LLM or tool calls to fail."
    ),
    trajectory_label="ranking",
)

SCHEDULING_AGENT_SPEC = AgentSpec(
    role=AgentRole.SCHEDULING,
    display_name="Scheduling Agent",
    description=(
        "For each candidate with recommendation='interview', checks "
        "availability and creates interview proposals. Calls "
        "check_availability (read) then propose_interview (action) per "
        "qualifier. Proposals are created in pending_approval state — the "
        "graph pauses via interrupt_after for human approval before "
        "proceeding to governance."
    ),
    node_function="schedule_node",
    inputs=[
        StateAccess(
            field="ranked_candidates",
            mode=AccessMode.READ,
            type_hint="list[str]",
            description="Ranked candidate names from the Decision Agent",
            consumed_by="scheduling",
        ),
        StateAccess(
            field="scorecards",
            mode=AccessMode.READ,
            type_hint="dict[str, ScoreCard]",
            description="Scorecards for justification generation",
            consumed_by="scheduling",
        ),
    ],
    outputs=[
        StateAccess(
            field="availability_slots",
            mode=AccessMode.WRITE,
            type_hint="dict[str, list[InterviewSlot]]",
            description="Mapping of candidate name to available interview slots",
            populated_by="scheduling",
        ),
        StateAccess(
            field="interview_proposals",
            mode=AccessMode.WRITE,
            type_hint="list[InterviewProposal]",
            description="Proposals in pending_approval state awaiting human gate",
            populated_by="scheduling",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.WRITE,
            type_hint="list[TrajectoryStep]",
            description="Appended trajectory entries for availability checks and proposals",
            populated_by="scheduling",
        ),
        StateAccess(
            field="step_count",
            mode=AccessMode.READ_WRITE,
            type_hint="int",
            description="Incremented per availability check and proposal",
            populated_by="scheduling",
        ),
    ],
    tools=[
        ToolSpec(
            name="check_availability",
            module="tools.check_availability",
            tool_type=ToolType.READ_ONLY,
            description=(
                "Returns available interview slots (Mon-Fri, 10:00-11:00 UTC) "
                "for a candidate in a given week. Read-only placeholder for "
                "real calendar API integration."
            ),
            input_schema={
                "candidate_name": "str — Full name of the candidate",
                "week_start": "str — Start date in YYYY-MM-DD format",
            },
            output_schema={
                "candidate_name": "str — Candidate the slots are for",
                "slots": "list[InterviewSlot] — Available time slots",
            },
        ),
        ToolSpec(
            name="propose_interview",
            module="tools.propose_interview",
            tool_type=ToolType.ACTION,
            description=(
                "Creates an InterviewProposal in pending_approval state. "
                "Requires human approval before the interview can be confirmed. "
                "The graph pauses after this node via interrupt_after."
            ),
            input_schema={
                "candidate_name": "str — Full name of the candidate",
                "slot": "InterviewSlot — Proposed time slot",
                "justification": "str — Why this candidate was selected",
                "scorecard_summary": "str — One-line scorecard summary",
            },
            output_schema={
                "proposal": "InterviewProposal — Pending approval record",
                "message": "str — Human-readable status message",
            },
        ),
    ],
    preconditions=[
        "ranked_candidates is available (decide_node completed)",
        "At least one candidate has recommendation='interview' in scorecards",
    ],
    postconditions=[
        "availability_slots populated for each qualifier",
        "interview_proposals contains one InterviewProposal per qualifier",
        "Each proposal has status='pending_approval' (approved=None)",
        "trajectory contains entries for availability check and proposal per qualifier",
    ],
    error_handling=(
        "Per-candidate try/except. If check_availability or propose_interview "
        "raises, that candidate is skipped with an error trajectory entry. "
        "Execution continues with remaining qualifiers."
    ),
    trajectory_label="scheduling",
)

GOVERNANCE_AGENT_SPEC = AgentSpec(
    role=AgentRole.GOVERNANCE,
    display_name="Governance Agent",
    description=(
        "Runs comprehensive guardrail checks on the agent's final state. "
        "Performs prompt-injection detection (keyword scan + LLM verification), "
        "fairness validation (LLM audit of each scorecard), step-cap enforcement, "
        "completeness verification, and persists all artifacts to logs/ as "
        "structured JSON. This is the terminal node — every execution path "
        "ends here."
    ),
    node_function="guardrail_node",
    inputs=[
        StateAccess(
            field="resume_texts",
            mode=AccessMode.READ,
            type_hint="dict[str, str]",
            description="Raw resume texts for injection scanning",
            consumed_by="governance",
        ),
        StateAccess(
            field="job_description",
            mode=AccessMode.READ,
            type_hint="str",
            description="Job description text for injection scanning",
            consumed_by="governance",
        ),
        StateAccess(
            field="scorecards",
            mode=AccessMode.READ,
            type_hint="dict[str, ScoreCard]",
            description="Scorecards for fairness validation",
            consumed_by="governance",
        ),
        StateAccess(
            field="ranked_candidates",
            mode=AccessMode.READ,
            type_hint="list[str]",
            description="Ranked candidates for completeness check",
            consumed_by="governance",
        ),
        StateAccess(
            field="interview_proposals",
            mode=AccessMode.READ,
            type_hint="list[InterviewProposal]",
            description="Proposals for audit persistence",
            consumed_by="governance",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.READ_WRITE,
            type_hint="list[TrajectoryStep]",
            description="Existing trajectory plus governance-appended entries",
            populated_by="governance",
        ),
        StateAccess(
            field="injection_flagged",
            mode=AccessMode.READ_WRITE,
            type_hint="bool",
            description="True if injection detected (may already be set by parse_node)",
            populated_by="governance",
        ),
        StateAccess(
            field="fairness_check_passed",
            mode=AccessMode.READ_WRITE,
            type_hint="Optional[bool]",
            description="None=unchecked, True=passed, False=violations found",
            populated_by="governance",
        ),
        StateAccess(
            field="step_count",
            mode=AccessMode.READ_WRITE,
            type_hint="int",
            description="Current step count, checked against MAX_STEPS",
            populated_by="governance",
        ),
        StateAccess(
            field="halted",
            mode=AccessMode.READ_WRITE,
            type_hint="bool",
            description="Set to True if step cap reached",
            populated_by="governance",
        ),
    ],
    outputs=[
        StateAccess(
            field="injection_flagged",
            mode=AccessMode.WRITE,
            type_hint="bool",
            description="Updated injection detection result",
            populated_by="governance",
        ),
        StateAccess(
            field="fairness_check_passed",
            mode=AccessMode.WRITE,
            type_hint="Optional[bool]",
            description="Updated fairness validation result",
            populated_by="governance",
        ),
        StateAccess(
            field="trajectory",
            mode=AccessMode.WRITE,
            type_hint="list[TrajectoryStep]",
            description="Guardrail-specific trajectory entries appended",
            populated_by="governance",
        ),
    ],
    tools=[],  # Uses LLM directly (not via LangChain @tool), plus audit.save_all
    preconditions=[
        "resume_texts and job_description are available (inputs)",
        "scorecards may be empty (if pipeline was short-circuited by injection or no qualifiers)",
    ],
    postconditions=[
        "injection_flagged reflects keyword + LLM scan of all resumes and JD",
        "fairness_check_passed reflects LLM audit of all available scorecards",
        "If step_count >= MAX_STEPS, halted is True",
        "All audit artifacts persisted to logs/run_{thread_id}_{timestamp}/",
        "trajectory contains injection, fairness, step-cap, completeness, and audit entries",
    ],
    error_handling=(
        "LLM verification failures are logged as warnings and treated as "
        "non-deterministic (injection not escalated, fairness not flagged). "
        "Audit persistence failures are logged but do not halt execution. "
        "Step-cap check returns early with halted=True."
    ),
    trajectory_label="governance",
)


# ---------------------------------------------------------------------------
# Registry — all agents in execution order
# ---------------------------------------------------------------------------

ALL_AGENT_SPECS: list[AgentSpec] = [
    RESUME_ANALYST_SPEC,
    SCORING_AGENT_SPEC,
    DECISION_AGENT_SPEC,
    SCHEDULING_AGENT_SPEC,
    GOVERNANCE_AGENT_SPEC,
]

AGENT_SPEC_BY_ROLE: dict[AgentRole, AgentSpec] = {
    spec.role: spec for spec in ALL_AGENT_SPECS
}

AGENT_SPEC_BY_NODE: dict[str, AgentSpec] = {
    spec.node_function: spec for spec in ALL_AGENT_SPECS
}
