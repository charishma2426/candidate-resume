"""
app.py
AI-Powered Candidate Resume Matcher — Main Streamlit Application
"""

import io
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from resume_parser import extract_text_from_file, get_candidate_name
from matcher import match_resumes, get_score_tier

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Premium Dark UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global Reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif !important;
    background: #0B0B18 !important;
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12122A 0%, #0F0F1E 100%) !important;
    border-right: 1px solid rgba(124,58,237,0.25);
}

/* ── Header Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1E1B4B 0%, #312E81 40%, #4C1D95 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(139, 92, 246, 0.3);
    box-shadow: 0 25px 60px rgba(109, 40, 217, 0.3);
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(139,92,246,0.25) 0%, transparent 70%);
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.15) 0%, transparent 70%);
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #E2E8F0, #A78BFA, #38BDF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem 0;
    position: relative; z-index: 1;
}
.hero-sub {
    font-size: 1.05rem;
    color: #94A3B8;
    margin: 0;
    font-weight: 400;
    position: relative; z-index: 1;
}

/* ── Glassmorphism Cards ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.6rem;
    margin-bottom: 1.2rem;
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 20px 50px rgba(109, 40, 217, 0.2);
    border-color: rgba(139, 92, 246, 0.35);
}

/* ── Rank Badge ── */
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 42px; height: 42px;
    border-radius: 50%;
    font-weight: 800;
    font-size: 1.1rem;
    margin-right: 0.8rem;
    flex-shrink: 0;
}
.rank-1 { background: linear-gradient(135deg, #FFD700, #FFA500); color: #1A1A2E; box-shadow: 0 0 20px rgba(255,215,0,0.5); }
.rank-2 { background: linear-gradient(135deg, #C0C0C0, #A8A8A8); color: #1A1A2E; box-shadow: 0 0 15px rgba(192,192,192,0.4); }
.rank-3 { background: linear-gradient(135deg, #CD7F32, #B8860B); color: #1A1A2E; box-shadow: 0 0 15px rgba(205,127,50,0.4); }
.rank-n { background: rgba(255,255,255,0.1); color: #94A3B8; }

/* ── Score Ring ── */
.score-display {
    text-align: center;
    padding: 0.8rem;
}
.score-number {
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1;
}
.score-label {
    font-size: 0.75rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}

/* ── Skill Pills ── */
.skill-pill {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 99px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 0.2rem 0.15rem;
}
.skill-matched {
    background: rgba(16, 185, 129, 0.15);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.3);
}
.skill-missing {
    background: rgba(239, 68, 68, 0.12);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.25);
}

/* ── Progress Bar ── */
.score-bar-wrap {
    margin: 0.4rem 0;
}
.score-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}
.score-bar-bg {
    background: rgba(255,255,255,0.07);
    border-radius: 99px;
    height: 8px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.8s ease;
}

/* ── Tier Badge ── */
.tier-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 99px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

/* ── Sidebar Sections ── */
.sidebar-section {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 1rem;
    border: 1px solid rgba(255,255,255,0.07);
}

/* ── Stat Metric ── */
.stat-metric {
    text-align: center;
    padding: 1rem;
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.07);
}
.stat-value {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #A78BFA, #38BDF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label { font-size: 0.75rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Streamlit element overrides ── */
.stTextArea textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(124,58,237,0.3) !important;
    border-radius: 12px !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextArea textarea:focus {
    border-color: rgba(139,92,246,0.7) !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.15) !important;
}
.stFileUploader {
    border: 2px dashed rgba(124,58,237,0.35) !important;
    border-radius: 14px !important;
    background: rgba(124,58,237,0.05) !important;
    padding: 1rem !important;
}
.stButton > button {
    background: linear-gradient(135deg, #7C3AED, #5B21B6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(109,40,217,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(109,40,217,0.5) !important;
}
div[data-testid="stExpander"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
}
.stAlert {
    border-radius: 12px !important;
}
h1, h2, h3 { font-family: 'Inter', sans-serif !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────

def render_score_bar(label: str, value: float, color: str):
    """Render a custom progress bar with label and percentage."""
    st.markdown(f"""
    <div class="score-bar-wrap">
        <div class="score-bar-label">
            <span>{label}</span>
            <span><strong>{value:.1f}%</strong></span>
        </div>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{value}%; background: linear-gradient(90deg, {color}99, {color});"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_skill_pills(skills: list, pill_class: str):
    """Render a row of skill pills."""
    if not skills:
        st.markdown('<span style="color:#475569;font-size:0.8rem;">None found</span>', unsafe_allow_html=True)
        return
    pills_html = "".join(
        f'<span class="skill-pill {pill_class}">{s}</span>' for s in skills
    )
    st.markdown(f'<div style="margin-top:0.4rem">{pills_html}</div>', unsafe_allow_html=True)


def build_radar_chart(result: dict) -> go.Figure:
    """Build a radar chart for a candidate's score breakdown."""
    categories = ["Overall Match", "Content Similarity", "Skill Coverage",
                  "Matched Skills", "Profile Strength"]

    matched_ratio = (len(result["matched_skills"]) / max(len(result["jd_skills"]), 1)) * 100
    profile_strength = min(len(result["resume_skills"]) * 5, 100)

    values = [
        result["overall_score"],
        result["tfidf_score"],
        result["skill_score"],
        matched_ratio,
        profile_strength,
    ]
    values_closed = values + [values[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(124, 58, 237, 0.2)",
        line=dict(color="#7C3AED", width=2),
        name=result["name"],
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(color="#64748B", size=10),
                gridcolor="rgba(255,255,255,0.07)",
                linecolor="rgba(255,255,255,0.07)",
            ),
            angularaxis=dict(
                tickfont=dict(color="#94A3B8", size=11),
                gridcolor="rgba(255,255,255,0.07)",
                linecolor="rgba(255,255,255,0.07)",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#E2E8F0"),
        margin=dict(l=30, r=30, t=30, b=30),
        height=280,
        showlegend=False,
    )
    return fig


def build_comparison_chart(results: list) -> go.Figure:
    """Build a horizontal bar chart comparing all candidates."""
    names = [r["name"] for r in results]
    scores = [r["overall_score"] for r in results]
    colors = []
    for s in scores:
        _, color = get_score_tier(s)
        colors.append(color)

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(0,0,0,0)", width=0),
        ),
        text=[f"{s:.1f}%" for s in scores],
        textposition="outside",
        textfont=dict(color="#94A3B8", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#E2E8F0"),
        xaxis=dict(
            range=[0, 110],
            tickfont=dict(color="#64748B"),
            gridcolor="rgba(255,255,255,0.05)",
            showline=False,
        ),
        yaxis=dict(
            tickfont=dict(color="#94A3B8", size=12),
            categoryorder="total ascending",
        ),
        margin=dict(l=10, r=60, t=10, b=10),
        height=max(60 * len(results), 200),
    )
    return fig


def results_to_dataframe(results: list) -> pd.DataFrame:
    """Convert match results to a downloadable DataFrame."""
    rows = []
    for r in results:
        rows.append({
            "Rank": r["rank"],
            "Candidate": r["name"],
            "Overall Score (%)": r["overall_score"],
            "Content Similarity (%)": r["tfidf_score"],
            "Skill Match (%)": r["skill_score"],
            "Matched Skills": ", ".join(r["matched_skills"]),
            "Missing Skills": ", ".join(r["missing_skills"]),
            "All Resume Skills": ", ".join(r["resume_skills"]),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-size:2.8rem; margin-bottom:0.5rem;">🎯</div>
        <div style="font-size:1.15rem; font-weight:700; color:#A78BFA;">AI Resume Matcher</div>
        <div style="font-size:0.75rem; color:#475569; margin-top:0.25rem;">Powered by TF-IDF + NLP</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📋 Job Description")
    jd_text = st.text_area(
        label="Job Description",
        placeholder="Paste the full job description here...\n\nInclude required skills, responsibilities, qualifications, and any specific requirements.",
        height=280,
        label_visibility="collapsed",
        key="jd_input",
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("### 📄 Upload Resumes")
    uploaded_files = st.file_uploader(
        label="Upload Resumes",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload PDF or TXT resume files. You can upload multiple at once.",
        key="resume_upload",
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    analyze_btn = st.button("🚀 Analyze Resumes", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem; color:#475569; line-height:1.6;">
        <strong style="color:#64748B;">How it works:</strong><br>
        1. Paste a job description<br>
        2. Upload candidate resumes (PDF/TXT)<br>
        3. Click Analyze to rank candidates<br><br>
        <strong style="color:#64748B;">Scoring weights:</strong><br>
        • 55% — Content Similarity (TF-IDF)<br>
        • 45% — Skill Keyword Match
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🎯 AI-Powered Resume Matcher</div>
    <p class="hero-sub">
        Intelligently rank and score candidates using NLP & machine learning.
        Upload resumes, paste a job description, and instantly find your best fit.
    </p>
</div>
""", unsafe_allow_html=True)


# ── State: Run Analysis ──
if analyze_btn:
    # Validation
    if not jd_text or not jd_text.strip():
        st.warning("⚠️ Please enter a job description in the sidebar before analyzing.")
        st.stop()

    if not uploaded_files:
        st.warning("⚠️ Please upload at least one resume (PDF or TXT) before analyzing.")
        st.stop()

    # Parse resumes
    resumes = []
    parse_errors = []
    with st.spinner("📄 Parsing resumes..."):
        for f in uploaded_files:
            try:
                text = extract_text_from_file(f)
                if len(text.strip()) < 50:
                    parse_errors.append(f"⚠️ '{f.name}' appears to be empty or unreadable.")
                    continue
                name = get_candidate_name(f.name)
                resumes.append({"name": name, "text": text, "filename": f.name})
            except Exception as e:
                parse_errors.append(f"❌ '{f.name}': {str(e)}")

    for err in parse_errors:
        st.error(err)

    if not resumes:
        st.error("No valid resumes could be parsed. Please check your files.")
        st.stop()

    # Run matching
    with st.spinner("🤖 Analyzing candidates with AI..."):
        results = match_resumes(jd_text, resumes)

    if not results:
        st.error("Matching failed. Please try again with different inputs.")
        st.stop()

    # Store in session state
    st.session_state["results"] = results
    st.session_state["jd_text"] = jd_text


# ── Display Results ──
if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]

    # ── Summary Stats ──
    avg_score = sum(r["overall_score"] for r in results) / len(results)
    top_score = results[0]["overall_score"]
    total_jd_skills = len(results[0]["jd_skills"]) if results else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-metric">
            <div class="stat-value">{len(results)}</div>
            <div class="stat-label">Candidates</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-metric">
            <div class="stat-value">{top_score:.0f}%</div>
            <div class="stat-label">Top Score</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-metric">
            <div class="stat-value">{avg_score:.0f}%</div>
            <div class="stat-label">Avg Score</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="stat-metric">
            <div class="stat-value">{total_jd_skills}</div>
            <div class="stat-label">JD Skills</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Comparison Chart ──
    st.markdown("### 📊 Candidate Comparison")
    comp_fig = build_comparison_chart(results)
    st.plotly_chart(comp_fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # ── Individual Candidate Cards ──
    st.markdown("### 🏆 Ranked Candidates")

    for result in results:
        rank = result["rank"]
        tier_label, tier_color = get_score_tier(result["overall_score"])

        # Rank badge class
        if rank == 1:
            badge_cls = "rank-1"
        elif rank == 2:
            badge_cls = "rank-2"
        elif rank == 3:
            badge_cls = "rank-3"
        else:
            badge_cls = "rank-n"

        with st.container():
            st.markdown(f"""
            <div class="glass-card">
                <div style="display:flex; align-items:center; margin-bottom:1rem;">
                    <div class="rank-badge {badge_cls}">#{rank}</div>
                    <div style="flex:1;">
                        <div style="font-size:1.2rem; font-weight:700; color:#E2E8F0;">{result['name']}</div>
                        <span class="tier-badge" style="background: {tier_color}22; color:{tier_color}; border: 1px solid {tier_color}44;">
                            {tier_label}
                        </span>
                    </div>
                    <div class="score-display">
                        <div class="score-number" style="color:{tier_color};">{result['overall_score']:.1f}%</div>
                        <div class="score-label">Overall Match</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Expandable details
            with st.expander(f"📋 View Details — {result['name']}", expanded=(rank == 1)):
                detail_col1, detail_col2 = st.columns([1, 1])

                with detail_col1:
                    st.markdown("**📈 Score Breakdown**")
                    render_score_bar("Overall Match", result["overall_score"], tier_color)
                    render_score_bar("Content Similarity (TF-IDF)", result["tfidf_score"], "#38BDF8")
                    render_score_bar("Skill Coverage", result["skill_score"], "#A78BFA")

                    matched_pct = (len(result["matched_skills"]) / max(len(result["jd_skills"]), 1)) * 100
                    render_score_bar("JD Skills Matched", matched_pct, "#10B981")

                    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
                    st.markdown("**✅ Matched Skills**")
                    render_skill_pills(result["matched_skills"], "skill-matched")

                    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
                    st.markdown("**❌ Missing Skills**")
                    render_skill_pills(result["missing_skills"], "skill-missing")

                with detail_col2:
                    st.markdown("**🕸️ Skill Radar**")
                    radar_fig = build_radar_chart(result)
                    st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})

                    st.markdown("**📚 All Resume Skills Detected**")
                    render_skill_pills(result["resume_skills"], "skill-matched")

    # ── Export Section ──
    st.markdown("---")
    st.markdown("### 📥 Export Results")

    export_col1, export_col2 = st.columns([1, 2])
    with export_col1:
        df = results_to_dataframe(results)
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Download CSV Report",
            data=csv_buffer.getvalue(),
            file_name="resume_match_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with export_col2:
        st.markdown(f"""
        <div style="padding:0.8rem 1rem; background:rgba(255,255,255,0.04); border-radius:10px;
                    border:1px solid rgba(255,255,255,0.07); font-size:0.85rem; color:#94A3B8; line-height:1.7;">
            📊 <strong style="color:#E2E8F0;">{len(results)} candidates</strong> analyzed &nbsp;|&nbsp;
            🏆 Top: <strong style="color:#A78BFA;">{results[0]['name']}</strong> ({results[0]['overall_score']:.1f}%) &nbsp;|&nbsp;
            📋 <strong style="color:#E2E8F0;">{total_jd_skills}</strong> skills from JD
        </div>
        """, unsafe_allow_html=True)

else:
    # ── Empty State ──
    st.markdown("""
    <div style="text-align:center; padding: 5rem 2rem;">
        <div style="font-size:5rem; margin-bottom:1.5rem;">📂</div>
        <div style="font-size:1.4rem; font-weight:600; color:#94A3B8; margin-bottom:0.8rem;">
            Ready to Match Candidates
        </div>
        <div style="font-size:0.95rem; color:#475569; max-width:480px; margin:0 auto; line-height:1.7;">
            Paste a <strong style="color:#A78BFA;">job description</strong> in the sidebar,
            upload <strong style="color:#38BDF8;">candidate resumes</strong> (PDF or TXT),
            then hit <strong style="color:#7C3AED;">Analyze Resumes</strong> to rank your candidates instantly.
        </div>
        <div style="margin-top:2.5rem; display:flex; justify-content:center; gap:2rem; flex-wrap:wrap;">
            <div style="text-align:center;">
                <div style="font-size:1.8rem;">🤖</div>
                <div style="font-size:0.8rem; color:#475569; margin-top:0.4rem;">AI Scoring</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:1.8rem;">📊</div>
                <div style="font-size:0.8rem; color:#475569; margin-top:0.4rem;">Visual Analytics</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:1.8rem;">🎯</div>
                <div style="font-size:0.8rem; color:#475569; margin-top:0.4rem;">Skill Matching</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:1.8rem;">⬇️</div>
                <div style="font-size:0.8rem; color:#475569; margin-top:0.4rem;">CSV Export</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
