import html
import os

import streamlit as st
from dotenv import load_dotenv

from analyzer import analyze_resume, check_resume_signals, extract_text_from_pdf

load_dotenv(".env")
load_dotenv("backend/.env")

st.set_page_config(
    page_title="AI Resume Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 1.75rem;
    }
    .card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
    }
    .pill-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.5rem;
    }
    .pill-match {
        background: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .pill-miss {
        background: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .role-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
    }
    .role-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.3rem;
    }
    .role-title {
        font-weight: 600;
        font-size: 1rem;
        color: #111827;
    }
    .fit-badge {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        white-space: nowrap;
    }
    .role-reason {
        font-size: 0.9rem;
        color: #4b5563;
        margin: 0;
    }
    .section-heading {
        font-size: 1.15rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
        color: #111827;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Optional minimal sidebar for API key override
env_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
with st.sidebar:
    st.subheader("Settings")
    custom_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="Uses .env key if left blank",
    )
    if env_api_key or custom_api_key:
        st.success("Gemini API key configured")
    else:
        st.warning("No Gemini API key detected")

st.markdown('<div class="hero-title">AI Resume Scanner</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Upload your PDF resume and paste a job description to get your ATS score, missing skills, matching roles, and AI-powered improvement tips.</div>',
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1, 1.3], gap="large")

with col_left:
    uploaded_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
        help="Upload a text-based PDF resume.",
    )

with col_right:
    job_description = st.text_area(
        "Target Job Description",
        height=175,
        placeholder="Paste the job description here (e.g., required skills, experience, responsibilities)...",
    )

analyze_clicked = st.button("Analyze Resume", type="primary", use_container_width=True)

if analyze_clicked:
    if not uploaded_file:
        st.warning("Please upload a PDF resume first.")
        st.stop()
    if not job_description.strip():
        st.warning("Please paste a job description to compare against.")
        st.stop()

    with st.spinner("Analyzing resume with Gemini AI..."):
        try:
            pdf_bytes = uploaded_file.read()
            resume_text, page_count = extract_text_from_pdf(pdf_bytes)
            if not resume_text.strip():
                st.error(
                    "Could not extract text from this PDF. Please upload a text-based PDF (not a scanned image)."
                )
                st.stop()

            signals = check_resume_signals(resume_text, page_count)
            result = analyze_resume(
                resume_text=resume_text,
                job_description=job_description,
                signals=signals,
                api_key=custom_api_key or None,
            )
            st.session_state["analysis_result"] = result
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()

result = st.session_state.get("analysis_result")

if result:
    st.divider()

    # 1. Overall Hybrid ATS Score & Breakdown (ML + AI)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall ATS Score", f"{result.ats_score}%")
    m2.metric("ML Similarity (TF-IDF)", f"{result.ml_similarity_score}%")
    m3.metric("Skills Match (AI)", f"{result.skills_match_score}%")
    m4.metric("Formatting & ATS", f"{result.formatting_score}%")

    st.progress(result.ats_score / 100)
    st.caption(result.score_summary)

    # 2. Skills Gap Analysis
    st.markdown('<div class="section-heading">Skills Analysis</div>', unsafe_allow_html=True)
    sk_col1, sk_col2 = st.columns(2, gap="medium")

    with sk_col1:
        matched_html = "".join(
            f'<span class="pill-match">{html.escape(s)}</span>' for s in result.matched_skills
        ) or '<span style="color:#6b7280;font-size:0.9rem;">No matching skills detected.</span>'
        st.markdown(
            f"""
            <div class="card">
                <strong>Matched Skills ({len(result.matched_skills)})</strong>
                <div class="pill-wrap">{matched_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sk_col2:
        missing_html = "".join(
            f'<span class="pill-miss">{html.escape(s)}</span>' for s in result.missing_skills
        ) or '<span style="color:#065f46;font-size:0.9rem;">No critical skills missing!</span>'
        st.markdown(
            f"""
            <div class="card">
                <strong>Missing Skills ({len(result.missing_skills)})</strong>
                <div class="pill-wrap">{missing_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Recommended Job Positions
    st.markdown('<div class="section-heading">Recommended Job Positions</div>', unsafe_allow_html=True)
    roles_html = "".join(
        f"""
        <div class="role-card">
            <div class="role-header">
                <span class="role-title">{html.escape(role.title)}</span>
                <span class="fit-badge">{html.escape(role.fit_level)}</span>
            </div>
            <p class="role-reason">{html.escape(role.reason)}</p>
        </div>
        """
        for role in result.recommended_roles
    )
    st.markdown(roles_html, unsafe_allow_html=True)

    # 4. Personalized Improvement Suggestions
    st.markdown(
        '<div class="section-heading">Personalized Improvement Plan</div>',
        unsafe_allow_html=True,
    )
    imp_col1, imp_col2 = st.columns(2, gap="medium")

    with imp_col1:
        with st.container(border=True):
            st.markdown("**Projects to Build for Missing Skills**")
            if result.project_recommendations:
                for item in result.project_recommendations:
                    st.markdown(f"- {item}")
            else:
                st.write("Your current projects already align well with the job description.")

    with imp_col2:
        with st.container(border=True):
            st.markdown("**ATS & Resume Format Improvements**")
            if result.ats_improvements:
                for tip in result.ats_improvements:
                    st.markdown(f"- {tip}")
            else:
                st.write("Your resume structure and ATS signals look solid.")
