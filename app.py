"""
TechVest Recruitment Agent — Premium SaaS Dashboard UI

Connects to the LangGraph backend and displays real AgentState data.
"""

from __future__ import annotations
import logging
import re
from datetime import datetime, timezone

import streamlit as st

# Regex to strip all HTML tags
_HTML_TAG_RE = re.compile(r"<[^>]*>")

from agent.graph import get_graph
from agent.state import AgentState
from models.candidate import CandidateProfile
from models.interview import InterviewProposal
from models.rubric import Criterion, Rubric
from models.scorecard import ScoreCard, CriterionScore
from models.trajectory import TrajectoryStep

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config – MUST be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TechVest — Recruitment Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – clean, native Streamlit styling, no custom HTML layout
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>

/* ── Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ── Hide only the default menu & footer ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* ── Main background ── */
.stApp {
    background: #0B0718;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #120C24 0%, #0E0A1E 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.06);
    min-width: 320px !important;
}

section[data-testid="stSidebar"] > div {
    padding: 2rem 1.5rem !important;
}

/* ── Typography ── */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp span, .stApp label {
    color: #FFFFFF !important;
}

.stApp h1 {
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    background: linear-gradient(135deg, #FFFFFF 0%, #C4B5FD 50%, #A855F7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.stApp h2 {
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
}

/* ── Containers (glass cards) ── */
div[data-testid="stVerticalBlock"] > div[data-testid="element-container"] > div.stMarkdown,
div.stMarkdown {
    background: transparent;
}

div[data-testid="stVerticalBlock"] > div[data-testid="element-container"] {
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ── Sidebar headers (markdown) ── */
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] h3 {
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: rgba(184,181,200,0.5) !important;
    margin-bottom: 0.75rem !important;
    padding-bottom: 0.5rem !important;
    border-bottom: 1px solid rgba(255,255,255,0.05) !important;
}

section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {
    font-size: 0.85rem !important;
    color: rgba(184,181,200,0.7) !important;
    margin-bottom: 0.25rem !important;
}

/* ── Buttons ── */
div.stButton > button {
    background: linear-gradient(135deg, #7B61FF 0%, #A855F7 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    box-shadow: 0 4px 20px rgba(123, 97, 255, 0.35) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    width: 100% !important;
}

div.stButton > button:hover {
    box-shadow: 0 8px 30px rgba(123, 97, 255, 0.55) !important;
    transform: translateY(-2px);
    filter: brightness(1.1);
}

div.stButton > button:active {
    transform: translateY(0);
    box-shadow: 0 2px 12px rgba(123, 97, 255, 0.3) !important;
}

/* Secondary button style for approve/reject */
div.stButton > button[kind="secondary"] {
    background: linear-gradient(135deg, #22C55E 0%, #16A34A 100%) !important;
}

div.stButton > button[kind="secondaryForm"] {
    background: linear-gradient(135deg, #EF4444 0%, #DC2626 100%) !important;
}

/* ── File uploader ── */
div[data-testid="stFileUploader"] {
    border: 2px dashed rgba(255,255,255,0.08);
    border-radius: 18px;
    background: rgba(255,255,255,0.02);
    padding: 0.5rem;
    transition: all 0.3s ease;
}

div[data-testid="stFileUploader"]:hover {
    border-color: rgba(123, 97, 255, 0.35);
    background: rgba(123, 97, 255, 0.04);
}

div[data-testid="stFileUploader"] section {
    color: #B8B5C8 !important;
}

/* ── Tabs ── */
div[data-testid="stTabs"] {
    margin-top: 0.5rem;
}

div[data-testid="stTabs"] button[data-baseweb="tab"] {
    background: transparent !important;
    color: rgba(184,181,200,0.6) !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    transition: all 0.2s ease !important;
}

div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(123, 97, 255, 0.15) !important;
    color: #C084FC !important;
}

div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    background: rgba(255,255,255,0.05) !important;
    color: #FFFFFF !important;
}

/* ── Expander ── */
div[data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 18px !important;
    background: rgba(255,255,255,0.03) !important;
    margin-bottom: 0.75rem;
    transition: all 0.3s ease;
}

div[data-testid="stExpander"]:hover {
    border-color: rgba(255,255,255,0.10) !important;
}

div[data-testid="stExpander"] summary {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    padding: 0.75rem 1rem !important;
}

/* ── Metrics ── */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 1rem 1.25rem;
    transition: all 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    background: rgba(255,255,255,0.07);
    border-color: rgba(255,255,255,0.10);
    transform: translateY(-2px);
}

div[data-testid="stMetric"] label {
    color: rgba(184,181,200,0.7) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}

div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 1.4rem !important;
}

/* ── Progress bar ── */
div[data-testid="stProgress"] > div {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 10px !important;
    height: 8px !important;
}

div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #7B61FF, #A855F7) !important;
    border-radius: 10px !important;
}

/* ── Selectbox / Input ── */
div[data-testid="stSelectbox"] > div,
div[data-testid="stTextInput"] > div {
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    background: rgba(255,255,255,0.03) !important;
}

div[data-testid="stSelectbox"]:hover > div,
div[data-testid="stTextInput"]:hover > div {
    border-color: rgba(123, 97, 255, 0.25) !important;
}

/* ── Divider ── */
hr {
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), rgba(123,97,255,0.15), rgba(255,255,255,0.08), transparent) !important;
    height: 1px !important;
    border: none !important;
    margin: 2rem 0 !important;
}

/* ── Dataframe ── */
div[data-testid="stDataFrame"] {
    border-radius: 18px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar {
    width: 4px;
    height: 4px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: rgba(255,255,255,0.08);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(255,255,255,0.15);
}

/* ── Success / Error / Warning messages ── */
div.stAlert {
    border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
}

</style>
"""


# ===========================================================================
# Helpers
# ===========================================================================

def info_row(label: str, value: str) -> None:
    st.markdown(
        f'<div class="info-row" style="display:flex;justify-content:space-between;'
        f'align-items:center;padding:0.25rem 0;">'
        f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">{label}</span>'
        f'<span style="color:#FFFFFF;font-weight:500;font-size:0.85rem;">{value}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _strip_html(text: str) -> str:
    """Remove all HTML tags from a string, returning plain text only."""
    return _HTML_TAG_RE.sub("", text)


def _status_badge(text: str, color: str) -> str:
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;">'
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{color};box-shadow:0 0 12px {color}80;'
        f'margin-right:4px;vertical-align:middle;"></span>'
        f'<span style="color:#FFFFFF;font-weight:500;font-size:0.85rem;">{text}</span></span>'
    )


def _make_default_rubric() -> Rubric:
    """Create a default rubric for the Senior Software Engineer role."""
    return Rubric(
        job_title="Senior Software Engineer",
        criteria=[
            Criterion(
                name="Skill Match",
                description="Relevance and depth of technical skills compared to job requirements",
                weight=0.35,
                scale={0: "No relevant skills", 1: "Minimal overlap", 2: "Partial overlap",
                       3: "Good match", 4: "Strong match", 5: "Exceptional match"},
            ),
            Criterion(
                name="Experience",
                description="Years and relevance of professional experience",
                weight=0.25,
                scale={0: "No experience", 1: "< 1yr", 2: "1-3 yrs",
                       3: "3-5 yrs", 4: "5-8 yrs", 5: "8+ yrs"},
            ),
            Criterion(
                name="Education",
                description="Relevance and level of academic qualifications",
                weight=0.15,
                scale={0: "No relevant education", 1: "Some coursework", 2: "Bachelor's",
                       3: "Bachelor's in relevant field", 4: "Master's", 5: "PhD or equivalent"},
            ),
            Criterion(
                name="Projects & Portfolio",
                description="Quality and relevance of projects and open-source contributions",
                weight=0.15,
                scale={0: "No projects", 1: "Basic projects", 2: "Some relevant work",
                       3: "Solid portfolio", 4: "Strong portfolio", 5: "Exceptional impact"},
            ),
            Criterion(
                name="Communication",
                description="Clarity, structure, and articulation in résumé",
                weight=0.10,
                scale={0: "Poorly written", 1: "Unclear", 2: "Adequate",
                       3: "Good", 4: "Very clear", 5: "Exceptional"},
            ),
        ],
    )


# ===========================================================================
# UI – LAYOUT
# ===========================================================================

def main() -> None:
    # ------------------------------------------------------------------
    # Inject custom CSS
    # ------------------------------------------------------------------
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Top Header
    # ------------------------------------------------------------------
    col_logo, col_tagline = st.columns([0.65, 0.35], gap="large")

    with col_logo:
        st.markdown(
            "<h1 style='margin-bottom:0;'>"
            "TechVest Recruitment Agent</h1>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='color:rgba(184,181,200,0.8);font-size:1.05rem;margin-top:0.25rem;'>"
            "Autonomous AI Hiring Assistant</p>",
            unsafe_allow_html=True,
        )

    with col_tagline:
        st.markdown(
            "<div style='text-align:right;margin-top:1rem;'>"
            "<span style='display:inline-flex;align-items:center;gap:8px;"
            "background:rgba(255,255,255,0.05);backdrop-filter:blur(20px);"
            "border:1px solid rgba(255,255,255,0.06);border-radius:14px;"
            "padding:0.4rem 1rem;font-size:0.85rem;color:#B8B5C8;'>"
            "<span>⚡</span>"
            "<span style='color:#FFFFFF;font-weight:700;'>v0.1</span>"
            " <span style='color:rgba(184,181,200,0.5);'>·</span> Live"
            "</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        # ---- Project Information ----
        st.markdown("### 📋 Project Information")
        info_row("Client", "TechVest Corp")
        info_row("Role", "Senior Software Engineer")
        info_row("Location", "Remote · US Timezones")

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Agent Status ----
        st.markdown("### 🤖 Agent Status")

        state = st.session_state.get("agent_state")
        if state and state.get("halted"):
            status_html = _status_badge("Halted", "#EF4444")
        elif state and state.get("trajectory"):
            status_html = _status_badge("Completed", "#22C55E")
        elif state:
            status_html = _status_badge("Running", "#F59E0B")
        else:
            status_html = _status_badge("Idle", "#6B7280")

        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;'
            f'background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
            f'border:1px solid rgba(255,255,255,0.05);border-radius:18px;'
            f'padding:0.9rem 1.2rem;margin-bottom:0.75rem;">'
            f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">Status</span>'
            f'{status_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if state and state.get("injection_flagged"):
            guard_status = "⚠️ Flagged"
            guard_color = "#EF4444"
        elif state and state.get("fairness_check_passed") is False:
            guard_status = "⚠️ Warning"
            guard_color = "#F59E0B"
        elif state:
            guard_status = "✅ Passed"
            guard_color = "#22C55E"
        else:
            guard_status = "Active"
            guard_color = "#22C55E"

        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;'
            f'background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
            f'border:1px solid rgba(255,255,255,0.05);border-radius:18px;'
            f'padding:0.9rem 1.2rem;margin-bottom:0.75rem;">'
            f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">Guardrails</span>'
            f'<span style="color:#FFFFFF;font-weight:600;font-size:0.85rem;">{guard_status}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if state:
            st.markdown(
                f'<div style="display:flex;align-items:center;justify-content:space-between;'
                f'background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
                f'border:1px solid rgba(255,255,255,0.05);border-radius:18px;'
                f'padding:0.9rem 1.2rem;margin-bottom:0.75rem;">'
                f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">Steps</span>'
                f'<span style="color:#FFFFFF;font-weight:600;font-size:0.85rem;">{state.get("step_count", 0)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Upload Area ----
        st.markdown("### 📎 Upload Area")

        jd_file = st.file_uploader(
            "Job Description",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            key="jd_upload",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        resume_files = st.file_uploader(
            "Resumes",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            key="resume_upload",
            accept_multiple_files=True,
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ---- Rubric Panel ----
        st.markdown("### 📊 Rubric Panel")
        rubric = _make_default_rubric()
        for c in rubric.criteria:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;'
                f'padding:0.4rem 0;border-bottom:1px solid rgba(255,255,255,0.03);">'
                f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">{c.name}</span>'
                f'<span style="color:#FFFFFF;font-weight:600;font-size:0.85rem;">{c.weight * 100:.0f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ---- Run Agent button ----
        run_clicked = st.button("🚀 Run Agent", type="primary", key="run_agent")

        # Process the run
        if run_clicked:
            errors = _validate_inputs(jd_file, resume_files)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                _run_agent(jd_file, resume_files, rubric)

    # ------------------------------------------------------------------
    # Main Panel
    # ------------------------------------------------------------------
    state = st.session_state.get("agent_state")

    with st.columns([1])[0]:
        if state and state.get("ranked_candidates"):
            _render_ranked_candidates(state)
        elif state and state.get("parsed_profiles") and not state.get("scorecards"):
            st.info("⏳ Candidates parsed. Scoring in progress...")
        elif state and state.get("trajectory"):
            st.info("⏳ Agent is running...")
        else:
            _render_empty_state()

        # ---- Tabs ----
        st.markdown("<hr>", unsafe_allow_html=True)
        tab_titles = ["📈 Trajectory", "🛡️ Guardrails", "⚙️ Settings"]
        tab_traj, tab_guard, tab_settings = st.tabs(tab_titles)

        with tab_traj:
            _render_trajectory_tab(state)

        with tab_guard:
            _render_guardrails_tab(state)

        with tab_settings:
            _render_settings_tab()


# ===========================================================================
# Agent execution
# ===========================================================================

def _validate_inputs(jd_file, resume_files) -> list[str]:
    """Validate uploaded files. Returns list of error messages (empty = valid)."""
    errors = []
    if jd_file is None:
        errors.append("❌ Please upload a Job Description.")
    if not resume_files or len(resume_files) < 3:
        errors.append(f"❌ Please upload at least 3 résumés (found {len(resume_files or [])}).")
    return errors


def _read_file(file) -> str:
    """Read an uploaded file as text."""
    try:
        return file.read().decode("utf-8")
    except UnicodeDecodeError:
        try:
            file.seek(0)
            return file.read().decode("latin-1")
        except Exception as e:
            raise ValueError(f"Could not read {file.name}: {e}")


def _run_agent(jd_file, resume_files, rubric: Rubric) -> None:
    """Invoke the LangGraph agent with the uploaded files."""
    logger.info("Starting agent run with %d résumés", len(resume_files))

    # Read files
    jd_text = _read_file(jd_file)

    resume_texts = {}
    for f in resume_files:
        name = f.name.rsplit(".", 1)[0]
        try:
            resume_texts[name] = _read_file(f)
        except ValueError as e:
            st.error(str(e))
            return

    # Build initial state
    initial_state: AgentState = {
        "job_description": jd_text,
        "rubric": rubric,
        "resume_texts": resume_texts,
        "parsed_profiles": {},
        "scorecards": {},
        "ranked_candidates": [],
        "availability_slots": {},
        "interview_proposals": [],
        "trajectory": [],
        "injection_flagged": False,
        "fairness_check_passed": None,
        "step_count": 0,
        "halted": False,
    }

    progress_placeholder = st.empty()

    try:
        graph = get_graph()
        thread_id = f"recruitment-run-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        config = {"configurable": {"thread_id": thread_id}}

        progress_placeholder.info("🤖 Agent is processing candidates...")

        # Invoke the graph
        result = graph.invoke(initial_state, config)

        # Store state for UI rendering
        st.session_state["agent_state"] = result
        st.session_state["thread_id"] = thread_id
        st.session_state["graph_config"] = config

        progress_placeholder.success("✅ Agent evaluation complete!")

        logger.info("Agent run complete — %d steps, %d candidates processed",
                    result.get("step_count", 0), len(result.get("scorecards", {})))

    except ValueError as e:
        progress_placeholder.error(f"❌ Configuration error: {e}")
        logger.error("Agent run failed: %s", e)
    except Exception as e:
        progress_placeholder.error(f"❌ Agent execution failed: {e}")
        logger.error("Agent run failed: %s", e, exc_info=True)


# ===========================================================================
# Rendering
# ===========================================================================

def _render_empty_state() -> None:
    """Render the empty state when no agent has run yet."""
    st.markdown(
        "<div style='text-align:center;padding:4rem 2rem;'>"
        "<div style='font-size:5rem;margin-bottom:1.5rem;opacity:0.4;'>🤖</div>"
        "<h2 style='color:rgba(255,255,255,0.8);margin-bottom:0.5rem;'>"
        "Ready to Evaluate Candidates</h2>"
        "<p style='color:rgba(184,181,200,0.6);font-size:1rem;max-width:500px;margin:0 auto;'>"
        "Upload a job description and at least 3 résumés in the sidebar, "
        "then click <strong>Run Agent</strong> to start the autonomous evaluation process.</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_ranked_candidates(state: AgentState) -> None:
    """Render the ranked candidates list from real AgentState data."""
    ranked = state.get("ranked_candidates", [])
    scorecards = state.get("scorecards", {})
    proposals = state.get("interview_proposals", [])
    profiles = state.get("parsed_profiles", {})

    # Map proposal status by candidate name
    proposal_status = {}
    for p in proposals:
        proposal_status[p.candidate_name] = p.status

    # Render header
    header_html = (
        "<div style='display:flex;align-items:center;justify-content:space-between;"
        "margin-bottom:1.25rem;'>"
        f"<h2 style='margin:0;'>🏆 Ranked Candidates</h2>"
        f"<span style='display:inline-flex;align-items:center;gap:8px;"
        f"background:rgba(255,255,255,0.05);backdrop-filter:blur(20px);"
        f"border:1px solid rgba(255,255,255,0.06);border-radius:14px;"
        f"padding:0.4rem 1rem;font-size:0.85rem;color:#B8B5C8;'>"
        f"<span>👤</span> <span style='color:#FFFFFF;font-weight:700;'>{len(ranked)}</span> evaluated"
        f"</span>"
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)

    for rank, name in enumerate(ranked, 1):
        sc = scorecards.get(name)
        if sc is None:
            continue

        profile = profiles.get(name)
        skills_list = profile.skills if profile else []
        years_exp = profile.years_of_experience if profile else 0

        # Recommendation mapping
        rec_map = {
            "interview": ("Strong Hire", "rgba(34,197,94,0.12)", "#4ADE80", "rgba(34,197,94,0.15)"),
            "hold": ("Review", "rgba(245,158,11,0.12)", "#FBBF24", "rgba(245,158,11,0.15)"),
            "reject": ("Reject", "rgba(239,68,68,0.12)", "#F87171", "rgba(239,68,68,0.15)"),
        }
        rec_label, rec_bg, rec_text, rec_border = rec_map.get(
            sc.recommendation, rec_map["hold"]
        )

        # Interview status
        p_status = proposal_status.get(name, "none")
        if p_status == "confirmed":
            interview_badge = "✅ Interview Confirmed"
        elif p_status == "pending_approval":
            interview_badge = "⏳ Pending Approval"
        elif p_status == "rejected":
            interview_badge = "❌ Rejected"
        else:
            interview_badge = ""

        score = int(sc.normalized_score)

        # Build card header section
        card_header = (
            f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px;flex-shrink:0;">'
            f'<div style="color:rgba(184,181,200,0.5);font-size:0.7rem;font-weight:700;">#{rank}</div>'
            f'<div style="display:inline-flex;align-items:center;justify-content:center;'
            f'width:56px;height:56px;border-radius:50%;flex-shrink:0;'
            f'background:conic-gradient(from 0deg, #7B61FF {score}%, rgba(255,255,255,0.04) {score}%);'
            f'font-weight:800;font-size:1rem;color:#FFFFFF;'
            f'box-shadow:0 0 20px rgba(123,97,255,0.15);position:relative;">'
            f'<div style="position:absolute;inset:4px;border-radius:50%;'
            f'background:rgba(11,7,24,0.6);backdrop-filter:blur(4px);"></div>'
            f'<span style="position:relative;z-index:1;text-shadow:0 0 12px rgba(123,97,255,0.3);">'
            f'{score}</span>'
            f'</div>'
            f'</div>'
        )

        # Build candidate details section
        candidate_details = (
            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;">'
            f'<div>'
            f'<span style="font-weight:700;font-size:1.1rem;letter-spacing:-0.02em;color:#FFFFFF;">'
            f'{_strip_html(name)}'
            f'</span>'
            f'<span style="color:rgba(184,181,200,0.6);margin-left:0.75rem;font-size:0.85rem;">'
            f'{_strip_html(sc.rubric_title)}'
            f'</span>'
            f'</div>'
            f'<span style="display:inline-block;border-radius:12px;padding:0.3rem 0.85rem;'
            f'font-size:0.8rem;font-weight:700;letter-spacing:-0.01em;'
            f'background:{rec_bg};color:{rec_text};'
            f'border:1px solid {rec_border};'
            f'backdrop-filter:blur(10px);">{rec_label}</span>'
            f'</div>'
        )

        # Build skills chips section
        skills_chips = ""
        for skill in skills_list[:3]:
            skills_chips += (
                f'<span style="display:inline-block;background:rgba(123,97,255,0.12);'
                f'color:#C084FC;border-radius:8px;padding:0.2rem 0.6rem;font-size:0.75rem;'
                f'font-weight:600;border:1px solid rgba(123,97,255,0.08);'
                f'backdrop-filter:blur(10px);">{_strip_html(skill)}</span>'
            )

        interview_badge_html = ""
        if interview_badge:
            interview_badge_html = f'<span style="color:{rec_text};font-size:0.8rem;">{interview_badge}</span>'

        skills_section = (
            f'<div style="margin-top:0.6rem;display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">'
            f'{skills_chips}'
            f'<span style="color:rgba(184,181,200,0.7);font-size:0.8rem;">'
            f'Exp: {years_exp:.1f} yrs</span>'
            f'{interview_badge_html}'
            f'</div>'
        )

        # Build evidence cards separately
        evidence_cards = ""
        for cs in sc.criterion_scores:
            # Sanitize all user-generated content
            criterion_clean = _strip_html(cs.criterion_name)
            evidence_clean = _strip_html(cs.evidence)
            reasoning_clean = _strip_html(cs.reasoning)
            
            evidence_cards += (
                f'<div style="margin-bottom:10px;padding-bottom:8px;'
                f'border-bottom:1px solid rgba(255,255,255,0.05);">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span style="font-weight:600;font-size:0.8rem;color:#C084FC;">{criterion_clean}</span>'
                f'<span style="font-weight:700;font-size:0.8rem;color:#FFFFFF;">{cs.score}/5</span>'
                f'</div>'
                f'<div style="margin-top:4px;font-size:0.8rem;color:rgba(255,255,255,0.8);line-height:1.4;">'
                f'{evidence_clean}</div>'
                f'<div style="margin-top:4px;font-size:0.75rem;color:rgba(184,181,200,0.6);font-style:italic;">'
                f'{reasoning_clean}</div>'
                f'</div>'
            )

        # Build evidence section
        evidence_section = (
            f'<div style="margin-top:0.85rem;">'
            f'<div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.1em;'
            f'font-weight:700;color:rgba(184,181,200,0.5);margin-bottom:0.5rem;">'
            f'EVIDENCE & REASONING</div>'
            f'{evidence_cards}'
            f'</div>'
        )

        # Build card footer/actions section
        card_content = (
            f'<div style="flex:1;min-width:0;">'
            f'{candidate_details}'
            f'{skills_section}'
            f'{evidence_section}'
            f'</div>'
        )

        # Assemble the complete card
        card_container = (
            f'<div style="background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
            f'-webkit-backdrop-filter:blur(20px);'
            f'border:1px solid rgba(255,255,255,0.05);border-radius:22px;'
            f'padding:1.4rem;margin-bottom:1.25rem;'
            f'transition:all 0.3s cubic-bezier(0.4,0,0.2,1);'
            f'box-shadow:0 4px 20px rgba(0,0,0,0.15);"'
            f'onmouseover="this.style.background=\'rgba(255,255,255,0.07)\';'
            f'this.style.borderColor=\'rgba(123,97,255,0.20)\';'
            f'this.style.transform=\'translateY(-3px)\';'
            f'this.style.boxShadow=\'0 16px 48px rgba(0,0,0,0.3)\'"'
            f'onmouseout="this.style.background=\'rgba(255,255,255,0.04)\';'
            f'this.style.borderColor=\'rgba(255,255,255,0.05)\';'
            f'this.style.transform=\'translateY(0)\';'
            f'this.style.boxShadow=\'0 4px 20px rgba(0,0,0,0.15)\'">'
            f'<div style="display:flex;align-items:flex-start;gap:1.25rem;">'
            f'{card_header}'
            f'{card_content}'
            f'</div>'
            f'</div>'
        )

        # Render the complete card with a single st.markdown call
        st.markdown(card_container, unsafe_allow_html=True)

        # Human approval buttons for pending proposals
        if p_status == "pending_approval":
            col1, col2 = st.columns([1, 1])
            with col1:
                if st.button(f"✅ Approve Interview — {name}", key=f"approve_{name}"):
                    _handle_approval(name, True)
            with col2:
                if st.button(f"❌ Reject Interview — {name}", key=f"reject_{name}"):
                    _handle_approval(name, False)


def _handle_approval(candidate_name: str, approved: bool) -> None:
    """Handle human approval/rejection of an interview proposal."""
    state = st.session_state.get("agent_state", {})
    config = st.session_state.get("graph_config")

    if not config:
        st.error("No active agent session. Please run the agent again.")
        return

    proposals = list(state.get("interview_proposals", []))
    updated = False
    for p in proposals:
        if p.candidate_name == candidate_name:
            p.approved = approved
            p.approved_at = datetime.now(timezone.utc)
            updated = True
            logger.info("Human decision for %s: %s", candidate_name, "approved" if approved else "rejected")
            break

    if not updated:
        st.error(f"No pending proposal found for {candidate_name}.")
        return

    state["interview_proposals"] = proposals

    # Resume the graph with the updated state
    try:
        graph = get_graph()
        # Persist the approval decision into the checkpointer before resuming
        graph.update_state(config, {"interview_proposals": proposals})
        # Continue the graph execution past the interrupt
        updated_state = graph.invoke(None, config)
        st.session_state["agent_state"] = updated_state
        st.success(f"{'✅ Approved' if approved else '❌ Rejected'} interview for {candidate_name}!")
        st.rerun()
    except Exception as e:
        logger.error("Failed to resume graph after approval: %s", e)
        st.error(f"Failed to process decision: {e}")


def _render_trajectory_tab(state: AgentState | None) -> None:
    """Render the trajectory tab from real TrajectoryStep objects."""
    if not state or not state.get("trajectory"):
        st.markdown(
            "<p style='color:rgba(184,181,200,0.7);margin-bottom:1.25rem;font-size:0.9rem;'>"
            "No trajectory data available. Run the agent to see the reasoning chain."
            "</p>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        "<p style='color:rgba(184,181,200,0.7);margin-bottom:1.25rem;font-size:0.9rem;'>"
        "Agent's step-by-step reasoning trajectory for the most recent candidate evaluation."
        "</p>",
        unsafe_allow_html=True,
    )

    trajectory: list[TrajectoryStep] = state.get("trajectory", [])

    for step in trajectory:
        # Format timestamp to show only time
        ts = step.timestamp
        if "T" in ts:
            ts = ts.split("T")[1][:8]

        # Build the step description
        lines = [step.thought]
        if step.selected_tool:
            lines.append(f"🔧 Tool: {step.selected_tool}")
        if step.observation:
            lines.append(f"📊 {step.observation}")
        if step.candidate_id:
            lines.append(f"👤 Candidate: {step.candidate_id}")

        action = " → ".join(lines)

        st.markdown(
            f'<div style="display:flex;align-items:flex-start;gap:1rem;padding:0.75rem 0;'
            f'border-left:2px solid rgba(255,255,255,0.05);margin-left:0.5rem;padding-left:1.5rem;'
            f'position:relative;transition:all 0.2s ease;">'
            f'<div style="position:absolute;left:-5px;top:1rem;width:8px;height:8px;'
            f'border-radius:50%;background:#7B61FF;box-shadow:0 0 12px rgba(123,97,255,0.5);"></div>'
            f'<span style="color:rgba(184,181,200,0.5);font-size:0.7rem;white-space:nowrap;'
            f'min-width:65px;font-weight:500;">{ts}</span>'
            f'<div><span style="color:#FFFFFF;font-size:0.85rem;line-height:1.4;">{step.thought}</span>'
            f'<br><span style="color:rgba(184,181,200,0.6);font-size:0.8rem;">'
            f'Decision: {step.decision}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def _render_guardrails_tab(state: AgentState | None) -> None:
    """Render the guardrails tab from real AgentState data."""
    if not state:
        st.markdown(
            "<p style='color:rgba(184,181,200,0.7);margin-bottom:1.25rem;font-size:0.9rem;'>"
            "No guardrail data available. Run the agent to see safety and compliance checks."
            "</p>",
            unsafe_allow_html=True,
        )
        return

    injection_flagged = state.get("injection_flagged", False)
    fairness_passed = state.get("fairness_check_passed", None)
    step_count = state.get("step_count", 0)
    halted = state.get("halted", False)

    # Injection detection
    _render_guardrail_card(
        "🚫 Prompt Injection",
        "Detected" if injection_flagged else "Passed",
        "#EF4444" if injection_flagged else "#22C55E",
        "Malicious instructions detected in input" if injection_flagged
        else "No prompt injection detected in any input.",
    )

    # Fairness
    if fairness_passed is None:
        fair_status = "Not Checked"
        fair_color = "#6B7280"
        fair_desc = "Fairness validation has not been run yet."
    elif fairness_passed:
        fair_status = "Passed"
        fair_color = "#22C55E"
        fair_desc = "All scorecards use only JD-relevant criteria. No protected attributes detected."
    else:
        fair_status = "⚠️ Violations"
        fair_color = "#EF4444"
        fair_desc = "Potential bias detected in scorecard evaluation. Review recommended."

    _render_guardrail_card("⚖️ Fairness Validation", fair_status, fair_color, fair_desc)

    # Step cap
    step_status = "Halted" if halted else "Within Limit"
    step_color = "#EF4444" if halted else "#22C55E"
    step_desc = f"Agent completed {step_count} of 25 maximum steps."

    _render_guardrail_card("📋 Step Limit", step_status, step_color, step_desc)

    # Data privacy
    _render_guardrail_card(
        "🔒 Data Privacy",
        "Active",
        "#22C55E",
        "No candidate data stored beyond session lifecycle. Full audit persisted to logs/.",
    )

    # Audit
    _render_guardrail_card(
        "📁 Audit Log",
        "Persisted",
        "#22C55E",
        "Full trajectory, shortlist, and scorecards saved as structured JSON in logs/ directory.",
    )


def _render_guardrail_card(name: str, status: str, color: str, description: str) -> None:
    """Render a single guardrail card."""
    st.markdown(
        f'<div style="background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
        f'-webkit-backdrop-filter:blur(20px);'
        f'border:1px solid rgba(255,255,255,0.05);border-radius:18px;'
        f'padding:1rem 1.3rem;margin-bottom:0.75rem;transition:all 0.3s ease;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;">'
        f'<span style="font-weight:600;color:#FFFFFF;">{name}</span>'
        f'<span style="display:flex;align-items:center;gap:6px;">'
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{color};box-shadow:0 0 12px {color}80;'
        f'margin-right:4px;vertical-align:middle;"></span>'
        f'<span style="color:#FFFFFF;font-weight:500;font-size:0.85rem;">{status}</span></span>'
        f'</div>'
        f'<div style="color:rgba(184,181,200,0.6);font-size:0.8rem;margin-top:0.4rem;">{description}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_settings_tab() -> None:
    """Settings tab — configuration options."""
    st.markdown(
        "<p style='color:rgba(184,181,200,0.7);margin-bottom:1.25rem;font-size:0.9rem;'>"
        "Agent configuration and model settings."
        "</p>",
        unsafe_allow_html=True,
    )

    settings_items = [
        ("LLM Model", "OpenAI GPT-4o Mini (via OpenRouter)"),
        ("Temperature", "0.2"),
        ("Max Retries", "3"),
        ("Timeout", "60s"),
        ("Evaluation Mode", "Autonomous Agent"),
        ("Interview Threshold", "≥ 80% (based on recommendation)"),
        ("Fairness Audit", "LLM-verified"),
        ("Injection Defence", "Keyword + LLM verification"),
    ]

    rows_html = ""
    for label, value in settings_items:
        rows_html += (
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'padding:0.45rem 0;border-bottom:1px solid rgba(255,255,255,0.03);">'
            f'<span style="color:rgba(184,181,200,0.7);font-size:0.85rem;">{label}</span>'
            f'<span style="color:#FFFFFF;font-weight:600;font-size:0.85rem;">{value}</span>'
            f'</div>'
        )

    st.markdown(
        f'<div style="background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);'
        f'-webkit-backdrop-filter:blur(20px);'
        f'border:1px solid rgba(255,255,255,0.05);border-radius:18px;'
        f'padding:0.9rem 1.3rem;">{rows_html}</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    main()