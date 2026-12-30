import io
import os
import re
from typing import List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables from project root .env or backend/.env
load_dotenv(".env")
load_dotenv("backend/.env")


class RecommendedRole(BaseModel):
    title: str = Field(description="Recommended job title relevant to the candidate's resume.")
    fit_level: str = Field(description="Fit level: 'Strong Fit', 'Good Fit', or 'Moderate Fit'.")
    reason: str = Field(description="Concise 1-sentence reason why this role fits the candidate.")


class GeminiResumeAnalysis(BaseModel):
    ats_score: int = Field(
        ge=0, le=100, description="Overall ATS match score (0-100) between resume and job description."
    )
    skills_match_score: int = Field(
        ge=0, le=100, description="Score (0-100) for technical and domain skill alignment with the JD."
    )
    formatting_score: int = Field(
        ge=0, le=100, description="Score (0-100) for resume structure, clarity, links, and ATS friendliness."
    )
    score_summary: str = Field(
        description="Brief 1-2 sentence summary explaining the overall ATS score."
    )
    matched_skills: List[str] = Field(
        description="Key skills from the job description found in the candidate's resume."
    )
    missing_skills: List[str] = Field(
        description="Important skills required or preferred in the job description that are missing from the resume."
    )
    recommended_roles: List[RecommendedRole] = Field(
        description="3 to 5 suitable job positions tailored to the candidate's resume."
    )
    project_recommendations: List[str] = Field(
        description="Specific, practical project ideas to build missing JD skills (e.g., building a Spring Boot REST API if Spring Boot is missing)."
    )
    ats_improvements: List[str] = Field(
        description="Personalized, actionable suggestions to improve the resume's ATS score (e.g., adding GitHub/LinkedIn links, formatting fixes, quantifying achievements)."
    )


class ResumeAnalysis(GeminiResumeAnalysis):
    ml_similarity_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Deterministic TF-IDF + Cosine Similarity score (0-100) computed by scikit-learn.",
    )


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract text and page count from an uploaded PDF file."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())
    return "\n\n".join(pages_text), len(reader.pages)


def check_resume_signals(resume_text: str, page_count: int) -> dict:
    """Detect basic ATS-relevant signals such as GitHub, LinkedIn, email, and length."""
    lower = resume_text.lower()
    has_github = bool(re.search(r"github\.com/|github", lower))
    has_linkedin = bool(re.search(r"linkedin\.com/|linkedin", lower))
    has_email = bool(re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", resume_text))
    word_count = len(resume_text.split())
    return {
        "has_github": has_github,
        "has_linkedin": has_linkedin,
        "has_email": has_email,
        "page_count": page_count,
        "word_count": word_count,
    }


def _clean_for_ml(text: str) -> str:
    """Normalize text for TF-IDF vectorization."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_ml_similarity(resume_text: str, job_description: str) -> dict:
    """Compute TF-IDF cosine similarity and top JD keyword overlap using scikit-learn."""
    clean_resume = _clean_for_ml(resume_text)
    clean_jd = _clean_for_ml(job_description)

    if not clean_resume or not clean_jd:
        return {"ml_similarity_score": 0, "matched_terms": [], "missing_terms": []}

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
    tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])

    raw_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    ml_score = max(0, min(100, round(raw_sim * 100)))

    feature_names = vectorizer.get_feature_names_out()
    resume_vec = tfidf_matrix[0].toarray().ravel()
    jd_vec = tfidf_matrix[1].toarray().ravel()

    # Rank top terms in the JD by TF-IDF weight
    top_jd_indices = jd_vec.argsort()[::-1][:15]
    matched_terms = []
    missing_terms = []
    for idx in top_jd_indices:
        if jd_vec[idx] <= 0:
            continue
        term = str(feature_names[idx])
        if resume_vec[idx] > 0:
            matched_terms.append(term)
        else:
            missing_terms.append(term)

    return {
        "ml_similarity_score": ml_score,
        "matched_terms": matched_terms[:8],
        "missing_terms": missing_terms[:8],
    }


def analyze_resume(
    resume_text: str,
    job_description: str,
    signals: dict,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> ResumeAnalysis:
    """Run hybrid ML (TF-IDF + Cosine Similarity) and Gemini LLM analysis."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it to .env or enter it in the sidebar."
        )

    resolved_model = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

    # 1. Machine Learning Layer (TF-IDF + Cosine Similarity)
    ml_metrics = compute_ml_similarity(resume_text, job_description)
    ml_score = ml_metrics["ml_similarity_score"]

    # 2. Generative AI Layer (Gemini LLM)
    client = genai.Client(api_key=resolved_key)

    prompt = f"""You are an expert Technical Recruiter and ATS (Applicant Tracking System) Specialist.
Analyze the candidate's resume against the provided Job Description and return a structured evaluation.

### Automated ML & ATS Signals:
- TF-IDF Cosine Similarity (scikit-learn): {ml_score}%
- Top JD Keywords Found: {', '.join(ml_metrics['matched_terms']) or 'None'}
- Top JD Keywords Missing: {', '.join(ml_metrics['missing_terms']) or 'None'}
- Page Count: {signals.get('page_count')}
- Word Count: {signals.get('word_count')}
- GitHub Link Present: {signals.get('has_github')}
- LinkedIn Link Present: {signals.get('has_linkedin')}
- Email Present: {signals.get('has_email')}

### Instructions:
1. **Overall ATS Score (0-100)**: Evaluate semantic skill overlap, experience relevance, and ATS formatting.
2. **Matched & Missing Skills**: Extract concrete technical/domain skills from the JD and clearly separate what is present vs. missing in the resume.
3. **Recommended Job Positions**: Suggest 3-5 job titles that genuinely fit the candidate's current resume profile.
4. **Project Recommendations**: For important missing skills in the JD (for example, if the JD asks for Spring Boot, Docker, React, AWS, etc., and the resume lacks it), recommend specific, realistic projects the candidate can build and add to their resume.
5. **ATS & Resume Improvements**: Give concrete, personalized tips to raise their ATS score. Explicitly address missing links (e.g., adding a GitHub link or LinkedIn link if missing), formatting/structure issues, weak action verbs, or missing quantifiable metrics.

### Job Description:
{job_description.strip()}

### Candidate Resume:
{resume_text.strip()}
"""

    response = client.models.generate_content(
        model=resolved_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeminiResumeAnalysis,
            temperature=0.2,
        ),
    )

    parsed = (
        response.parsed
        if response.parsed is not None
        else GeminiResumeAnalysis.model_validate_json(response.text)
    )

    # Combine ML TF-IDF Cosine Similarity (30%) + AI Semantic Score (70%) for Hybrid ATS Score
    hybrid_ats_score = max(0, min(100, round(0.30 * ml_score + 0.70 * parsed.ats_score)))
    data = parsed.model_dump()
    data["ats_score"] = hybrid_ats_score
    data["ml_similarity_score"] = ml_score
    return ResumeAnalysis(**data)
