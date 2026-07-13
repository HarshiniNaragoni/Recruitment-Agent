# TechVest Recruitment Agent

An AI-powered multi-agent recruitment system built with **Streamlit**, **LangGraph**, **LangChain**, **OpenRouter**, and **Pydantic**.

The agent automates the initial stages of technical hiring — parsing résumés, scoring candidates against a weighted rubric, verifying scorecards, ranking them, proposing interviews, and enforcing safety guardrails — all through an interactive web dashboard. Seven specialist agents collaborate via a coordinator-driven graph, with a feedback-and-revision loop between the scoring and verification agents.

---

## Multi-Agent Architecture

The system is built on a **coordinator-driven LangGraph StateGraph**. A central Coordinator Agent inspects shared state after every specialist completes and dispatches the next agent. No agent calls another directly — all communication flows through `AgentState`.

### Agent Roster

| Agent | Node Function | Role |
|-------|---------------|------|
| **Recruitment Coordinator** | `coordinator_node` | Pure orchestrator. Inspects state, validates inputs, and dispatches the next specialist. Never executes business logic or LLM calls. |
| **Resume Analysis Agent** | `parse_node` | Parses raw résumé text into structured `CandidateProfile` objects using LLM-based extraction. |
| **Candidate Evaluation Agent** | `score_node` | Scores parsed profiles against a weighted rubric. Produces `ScoreCard` objects with per-criterion evidence. Also handles revision passes when the Verifier Agent flags issues. |
| **Verifier Agent** | `verify_node` | Validates that scorecards are logically consistent — correct recommendation, complete criteria, present evidence and reasoning. Generates structured feedback on failure. |
| **Decision Agent** | `decide_node` | Ranks candidates by normalized score and identifies interview qualifiers. Emits a warning if proceeding with unverified scorecards. |
| **Interview Scheduling Agent** | `schedule_node` | Checks availability and creates interview proposals. The graph pauses here for human approval. |
| **Governance Agent** | `guardrail_node` | Runs injection detection, fairness validation, step-cap enforcement, completeness checks, audit persistence, and evaluation summary generation. Terminal node. |

---

## System Workflow

```
                              ┌─────────────────┐
                              │      START      │
                              └────────┬────────┘
                                       │
                                       ▼
                          ┌────────────────────────┐
                          │  Recruitment Coordinator │
                          └────────────┬───────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                   ▼
          ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
          │Resume Analysis│   │   Candidate   │   │   Verifier   │
          │    Agent      │   │  Evaluation   │   │    Agent     │
          │  (parse)      │   │    Agent      │   │   (verify)   │
          └──────┬───────┘   │   (score)     │   └──────┬───────┘
                 │           └──────┬───────┘          │
                 │                  │                   │
                 │                  ▼                   │
                 │        ┌──────────────────┐          │
                 │        │  Feedback Loop   │◄─────────┘
                 │        │  (max 1 cycle)   │
                 │        └──────────────────┘
                 │                  │
                 │                  ▼
                 │        ┌──────────────────┐
                 │        │ Decision Agent   │
                 │        │    (decide)      │
                 │        └────────┬─────────┘
                 │                 │
                 │                 ▼
                 │        ┌──────────────────┐
                 │        │ Scheduling Agent  │
                 │        │   (schedule)      │──── Human Gate ────┐
                 │        └──────────────────┘                     │
                 │                                                 │
                 └─────────────────────────────────────────────────┘
                                       │
                                       ▼
                          ┌────────────────────────┐
                          │   Governance Agent      │
                          │    (guardrail)          │
                          └────────────┬───────────┘
                                       │
                                       ▼
                                  ┌────────┐
                                  │  END   │
                                  └────────┘
```

1. **Resume Upload** — A job description and résumés (`.txt` files) are uploaded through the sidebar.
2. **Resume Parsing** — Each résumé is parsed into a structured `CandidateProfile` via LLM extraction.
3. **Candidate Scoring** — Each profile is scored against a weighted rubric. The LLM evaluates criteria individually; Python calculates weighted totals and recommendations (interview ≥ 75, hold ≥ 60, reject < 60).
4. **Verification** — The Verifier Agent checks every scorecard for structural consistency: valid recommendation, correct threshold mapping, complete criteria, present evidence and reasoning.
5. **Feedback & Revision** — If verification fails, structured feedback is passed back to the Candidate Evaluation Agent, which re-scores the flagged candidates. One revision cycle is allowed maximum.
6. **Ranking & Decision** — The Decision Agent ranks candidates by normalized score and identifies interview qualifiers.
7. **Interview Proposal** — For each qualified candidate, available time slots are checked and an interview is proposed.
8. **Human Approval** — The graph pauses and waits for explicit human approval before confirming any interview.
9. **Guardrail Validation** — Injection detection (keyword + LLM), fairness validation (LLM audit), step-cap checks, and completeness verification are performed.
10. **Audit & Evaluation** — The full trajectory, scorecards, shortlist, proposals, guardrail results, and an evaluation summary are saved as JSON files in `logs/`.

---

## Feedback & Revision Loop

The system implements an iterative multi-agent workflow between the Candidate Evaluation Agent and the Verifier Agent:

```
Candidate Evaluation Agent (initial scoring)
          │
          ▼
    Verifier Agent
          │
    ┌─────┴─────┐
    │  Passed?  │
    └─────┬─────┘
     YES  │  NO
     │    │
     │    ▼
     │  Candidate Evaluation Agent (revision — re-scores flagged candidates only)
     │    │
     │    ▼
     │  Verifier Agent (re-validates)
     │    │
     │  ┌─┴──┐
     │  │OK? │
     │  └─┬──┘
     │ YES │ NO
     │ │   │
     ▼ ▼   ▼
  Decision Agent
```

- **Maximum one revision cycle** — enforced by the `revision_attempted` state flag.
- **No infinite loops** — the coordinator routes directly to the Decision Agent after a failed revision.
- **Transparency** — every revision step is logged in the trajectory for full auditability.

---

## Verifier Agent

The Verifier Agent validates scorecard integrity before the Decision Agent ranks candidates. It performs six checks per scorecard:

| # | Check | Description |
|---|-------|-------------|
| 1 | Weighted score exists | `total_weighted_score` is present and numeric |
| 2 | Valid recommendation | Recommendation is one of `interview`, `hold`, `reject` |
| 3 | Threshold consistency | Recommendation matches the score (≥ 75 interview, ≥ 60 hold, < 60 reject) |
| 4 | Complete criteria | Every rubric criterion has a corresponding score entry |
| 5 | Evidence present | Each criterion score includes non-empty evidence text |
| 6 | Reasoning present | Each criterion score includes non-empty reasoning text |

On failure, the Verifier Agent produces a **structured feedback dict** mapping candidate names to lists of issue descriptions. This feedback is consumed by the Candidate Evaluation Agent during its revision pass.

---

## Human-in-the-Loop

The graph pauses after the Interview Scheduling Agent via LangGraph's `interrupt_after=["schedule"]` mechanism. At this point:

1. Interview proposals are displayed in the dashboard with **Approve** / **Reject** buttons.
2. The operator makes a decision for each proposal.
3. The graph resumes with the updated approval state and continues to the Governance Agent.

No interview is ever confirmed without explicit human approval.

---

## Guardrails

The Governance Agent runs five safety checks on every execution:

| Check | Method | Behaviour |
|-------|--------|-----------|
| **Prompt Injection Detection** | Keyword scan + LLM verification | Scans résumés and job description for injection patterns. Flagged inputs are logged but do not halt execution. |
| **Fairness Validation** | LLM audit of each scorecard | Verifies no protected attributes influenced scoring. Violations are logged as warnings. |
| **Step-Cap Enforcement** | Counter check | Halts the pipeline if `step_count` exceeds the configured maximum (25 steps). |
| **Completeness Verification** | State inspection | Checks that all uploaded résumés were processed. Logs any missing candidates. |
| **Audit Persistence** | File I/O | Saves all artefacts to structured JSON files in `logs/`. |

---

## Evaluation Framework

The `agent/evaluation.py` module observes the final `AgentState` and computes a structured performance summary. It is purely observational — it never mutates state, calls an LLM, or modifies business logic.

### Metrics Collected

| Metric | Source |
|--------|--------|
| Total resumes received | `len(resume_texts)` |
| Successfully parsed | `len(parsed_profiles)` |
| Failed parses | `total - parsed` |
| Candidates scored | `len(scorecards)` |
| Verification pass rate | `verification_passed` flag |
| Revision cycles executed | `revision_attempted` flag |
| Candidates shortlisted | Count of `recommendation == "interview"` |
| Interviews proposed | `len(interview_proposals)` |
| Human approvals | Proposals with `approved == True` |
| Human rejections | Proposals with `approved == False` |
| Prompt injections detected | `injection_flagged` flag |
| Fairness violations detected | `fairness_check_passed is False` |
| Total execution steps | `step_count` |
| Total execution time | Derived from trajectory timestamps |

The summary is persisted as `evaluation.json` inside the audit run directory alongside existing artefacts.

---

## Audit Logging

Every agent run produces a directory under `logs/`:

```
logs/run_{thread_id}_{timestamp}/
    trajectory.json      # Full agent reasoning trajectory
    shortlist.json       # Ranked candidates with score summaries
    scorecards.json      # Per-candidate scorecards
    proposals.json       # Interview proposals with approval status
    guardrails.json      # Injection, fairness, and step-cap results
    evaluation.json      # Performance metrics and human-readable summary
```

This enables full reconstructability and explainability of every hiring decision.

---

## Project Structure

```
├── agent/                  # LangGraph agent definition
│   ├── graph.py            #   Graph wiring, coordinator node, compilation
│   ├── nodes.py            #   Specialist node functions (7 agents)
│   ├── router.py           #   Conditional routing logic
│   ├── state.py            #   AgentState TypedDict definition
│   ├── prompts.py          #   Prompt templates and guardrail constants
│   ├── audit.py            #   Audit log persistence (JSON files)
│   ├── evaluation.py       #   Evaluation framework (metrics, summary, persistence)
│   ├── agents.py           #   Declarative agent specifications (design layer)
│   ├── coordinator.py      #   Coordinator Agent blueprint (future integration)
│   └── __init__.py
│
├── tools/                  # Tool functions invoked by the agent
│   ├── parse_resume.py         # LLM-based résumé parsing
│   ├── score_candidate.py      # Rubric-based candidate scoring
│   ├── check_availability.py   # Mock interview availability
│   └── propose_interview.py    # Interview proposal creation
│
├── models/                 # Pydantic data models
│   ├── candidate.py        #   CandidateProfile, Project, Education, Experience
│   ├── interview.py        #   InterviewSlot, InterviewProposal
│   ├── rubric.py           #   Rubric, Criterion
│   ├── scorecard.py        #   ScoreCard, CriterionScore
│   ├── trajectory.py       #   TrajectoryStep
│   └── __init__.py
│
├── logs/                   # Runtime logs and per-run audit files
├── test_data/              # Sample job descriptions and résumés
│
├── app.py                  # Streamlit entry point and UI
├── llm.py                  # OpenRouter LLM factory (singleton)
├── config.py               # Configuration and environment variables
├── logging_config.py       # Logging setup (file + console)
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── README.md
```

---

## Prerequisites

- Python 3.10+
- pip or uv
- An [OpenRouter](https://openrouter.ai/keys) API key

---

## Installation

1. **Enter the project directory**

   ```bash
   cd recruitment-agent
   ```

2. **Create a virtual environment** (recommended)

   ```bash
   python -m venv .venv
   ```

   - **Windows:** `.venv\Scripts\activate`
   - **macOS / Linux:** `source .venv/bin/activate`

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and add your OpenRouter API key.

---

## Environment Variables

Set the following in your `.env` file:

```bash
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENROUTER_API_KEY` | Yes | — | Your API key from [OpenRouter](https://openrouter.ai/keys). |
| `OPENROUTER_MODEL` | No | `openai/gpt-4o-mini` | The LLM model to use for all agent reasoning. |

---

## Running the Application

```bash
streamlit run app.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

### Steps

1. Upload a job description (`.txt`) in the sidebar.
2. Upload at least 3 résumés (`.txt` files).
3. Click **Run Agent** to start the autonomous evaluation pipeline.
4. Review the ranked candidates, scorecards, and trajectory in the dashboard tabs.
5. Approve or reject interview proposals when prompted.
6. View the evaluation summary and guardrail results in the dashboard.

---

## Expected Outputs

### Dashboard Tabs

- **Ranked Candidates** — Cards showing each candidate's score, recommendation, skills, and evidence.
- **Trajectory** — Step-by-step reasoning timeline of the agent's decisions.
- **Guardrails** — Injection detection, fairness validation, and step-cap status.
- **Settings** — Model configuration and agent parameters.

### Generated Audit Files

After each run, structured JSON files are written to `logs/run_{thread_id}_{timestamp}/`:

| File | Contents |
|------|----------|
| `trajectory.json` | Ordered list of every agent step with timestamps, thoughts, tools, and decisions |
| `shortlist.json` | Ranked candidates with normalized scores and recommendations |
| `scorecards.json` | Full per-candidate scorecards with criterion-level evidence |
| `proposals.json` | Interview proposals with approval status |
| `guardrails.json` | Injection, fairness, and step-cap results |
| `evaluation.json` | Performance metrics and human-readable run summary |

---

## Technologies Used

| Layer | Library / Tool |
|-------|----------------|
| Frontend (UI) | Streamlit |
| Agent orchestration | LangGraph |
| LLM abstraction | LangChain |
| LLM provider | OpenRouter |
| Data validation | Pydantic / Pydantic Settings |
| Environment management | python-dotenv |
| Language | Python 3.10+ |

---

## Notes

- This project requires a valid OpenRouter API key. If the API quota is exhausted, LLM-based features (parsing, scoring, verification, fairness audit) will not execute until quota is restored.
- The Verifier Agent thresholds (≥ 75 interview, ≥ 60 hold, < 60 reject) are deterministic and match the `score_candidate` tool.
- The feedback-and-revision loop allows exactly one revision cycle. A second verification failure routes directly to the Decision Agent with a warning.
- The evaluation framework is observational only — it never modifies agent state or business logic.

---

## Future Work

- **Richer feedback loops** — Allow the Verifier Agent to suggest specific scoring adjustments rather than triggering a full re-score.
- **Persistent candidate database** — Store parsed profiles and scorecards across runs for longitudinal tracking.
- **Multi-rubric support** — Evaluate candidates against multiple job descriptions simultaneously.
- **Real calendar integration** — Replace mock availability with Google Calendar / Outlook API.
- **Batch processing** — Process large volumes of résumés with parallelised agent execution.
- **Custom guardrails** — Allow users to define domain-specific injection patterns and fairness criteria.
- **Evaluation dashboards** — Visualise evaluation metrics across runs to track system performance over time.
- **Coordinator Agent integration** — Replace the current graph-based orchestration with the declarative Coordinator Agent defined in `coordinator.py`.

---

## License

Internal project — TechVest.
