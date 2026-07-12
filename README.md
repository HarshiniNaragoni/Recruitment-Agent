# TechVest Recruitment Agent

An AI-powered recruitment agent built with **Streamlit**, **LangGraph**, **LangChain**, **OpenRouter**, and **Pydantic**.

The agent automates the initial stages of technical hiring — parsing résumés, scoring candidates against a weighted rubric, ranking them, proposing interviews, and enforcing safety guardrails — all through an interactive web dashboard.

---

## Features

- **Resume Parsing** — Extracts structured candidate profiles from unstructured résumé text using LLM-based parsing.
- **Candidate Scoring** — Evaluates candidates against a configurable weighted rubric with per-criterion evidence citations.
- **Candidate Ranking** — Ranks candidates by normalized score and identifies those who pass the interview threshold.
- **Interview Proposal** — Proposes interview time slots for qualified candidates using mock availability data.
- **Human-in-the-Loop Approval** — Pauses execution and requires explicit human approval before confirming interviews.
- **Prompt Injection Detection** — Scans résumés and job descriptions for malicious prompt-injection attempts using keyword matching and LLM verification.
- **Fairness Validation** — Audits each scorecard to ensure no protected attributes influenced scoring decisions.
- **Audit Logging** — Persists the full agent trajectory, scorecards, shortlist, proposals, and guardrail results as structured JSON files.
- **Decision Trajectory Visualization** — Displays the agent's step-by-step reasoning in an interactive timeline.
- **Streamlit Dashboard** — A polished web interface for uploading files, running the agent, and reviewing results.

---

## Project Structure

```
├── agent/              # LangGraph agent definition
│   ├── graph.py        #   Graph wiring and compilation
│   ├── nodes.py        #   Node functions (parse, score, decide, schedule, guardrail)
│   ├── router.py       #   Conditional routing logic
│   ├── state.py        #   AgentState TypedDict definition
│   ├── prompts.py      #   Prompt templates and guardrail constants
│   └── audit.py        #   Audit log persistence
│
├── tools/              # Tool functions invoked by the agent
│   ├── parse_resume.py      # LLM-based résumé parsing
│   ├── score_candidate.py   # Rubric-based candidate scoring
│   ├── check_availability.py  # Mock interview availability
│   └── propose_interview.py   # Interview proposal creation
│
├── models/             # Pydantic data models
│   ├── candidate.py    #   CandidateProfile, Project, Education, Experience
│   ├── interview.py    #   InterviewSlot, InterviewProposal
│   ├── rubric.py       #   Rubric, Criterion
│   ├── scorecard.py    #   ScoreCard, CriterionScore
│   └── trajectory.py   #   TrajectoryStep
│
├── logs/               # Runtime logs and per-run audit files
├── test_data/          # Sample job descriptions and résumés
│
├── app.py              # Streamlit entry point and UI
├── llm.py              # OpenRouter LLM factory
├── config.py           # Configuration and environment variables
├── logging_config.py   # Logging setup
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md
```

---

## Technology Stack

| Layer                | Library / Tool     |
|----------------------|--------------------|
| Frontend (UI)        | Streamlit          |
| Agent orchestration  | LangGraph          |
| LLM abstraction      | LangChain          |
| LLM provider         | OpenRouter         |
| Data validation      | Pydantic           |
| Environment management | python-dotenv    |
| Language             | Python             |

---

## Prerequisites

- Python 3.10+
- pip or uv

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

- `OPENROUTER_API_KEY` — **Required.** Your API key from [OpenRouter](https://openrouter.ai/keys).
- `OPENROUTER_MODEL` — Optional. The model to use (default: `openai/gpt-4o-mini`).

---

## Running the Project

```bash
streamlit run app.py
```

Open the URL printed in the terminal (usually `http://localhost:8501`).

---

## System Workflow

The agent executes the following pipeline:

```
Resume Upload
     ↓
Resume Parsing
     ↓
Candidate Scoring
     ↓
Candidate Ranking
     ↓
Interview Proposal
     ↓
Human Approval
     ↓
Guardrail Validation
     ↓
Audit Log Generation
```

1. **Resume Upload** — A job description and at least 3 résumés (`.txt` files) are uploaded through the sidebar.
2. **Resume Parsing** — Each résumé is parsed into a structured `CandidateProfile` using LLM-based extraction.
3. **Candidate Scoring** — Each profile is scored against a weighted rubric. The LLM evaluates criteria individually; Python calculates weighted scores and recommendations.
4. **Candidate Ranking** — Candidates are ranked by normalized score. Those scoring ≥ 75% receive an "interview" recommendation.
5. **Interview Proposal** — For each qualified candidate, available time slots are checked and an interview is proposed.
6. **Human Approval** — The graph pauses and waits for explicit human approval before confirming any interview.
7. **Guardrail Validation** — Injection detection (keyword + LLM), fairness validation, step-cap checks, and completeness verification are performed.
8. **Audit Log Generation** — The full trajectory, scorecards, shortlist, proposals, and guardrail results are saved as JSON files in `logs/`.

---

## Notes

This project requires a valid OpenRouter API key.

If the API quota is exhausted, LLM-based features such as resume parsing and candidate scoring will not execute until quota is restored.

---

## License

Internal project — TechVest.
