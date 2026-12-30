# AI & ML Resume Scanner

An intelligent **Hybrid ML + Generative AI** recruitment and ATS (Applicant Tracking System) web application built with **Python**, **Streamlit**, **Scikit-learn**, and the **Google Gemini API**.

It analyzes PDF resumes against target job descriptions to compute a hybrid ATS match score, detect missing skills, recommend suitable job roles, and generate personalized project and resume improvements.

---

## Features

- **PDF Resume Parsing:** Extracts text and page count from uploaded PDF resumes using `pypdf`.
- **Hybrid ML + AI ATS Scoring:** Combines deterministic **TF-IDF + Cosine Similarity** (`scikit-learn`, 30%) with **Google Gemini** semantic evaluation (70%) for an overall ATS score (`0–100%`).
- **Skills Gap Analysis:** Clearly separates matched skills vs. missing skills required by the job description.
- **Job Role Recommendations:** Suggests relevant job titles tailored to the candidate's current resume profile.
- **Personalized AI Improvement Plan:**
  - Recommends practical projects to bridge missing JD skills (e.g., building a Spring Boot REST API if Spring Boot is missing).
  - Flags ATS and formatting gaps (e.g., missing GitHub/LinkedIn links, structure, and quantifiable impact).
- **Clean Streamlit UI:** Simple, uncluttered web interface with structured JSON validation via `Pydantic`.

---

## Tech Stack

- **Frontend:** Streamlit
- **Machine Learning (NLP):** Scikit-learn (`TfidfVectorizer` with unigrams/bigrams, `cosine_similarity`)
- **Generative AI:** Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`)
- **Schema Validation:** Pydantic
- **PDF Processing:** pypdf
- **Environment Management:** python-dotenv

---

## Project Structure

```text
.
├── app.py               # Streamlit web interface
├── analyzer.py          # PDF extraction, ML TF-IDF similarity, and Gemini LLM analysis
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── .gitignore           # Excludes .env, virtual environments, and cache files
└── README.md            # Project documentation
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your Gemini API key
Create a `.env` file from the template:
```bash
cp .env.example .env
```
Edit `.env` and add your API key from [Google AI Studio](https://aistudio.google.com/apikey):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 5. Run the application
```bash
streamlit run app.py
```

---

## How the Hybrid Scoring Works

1. **Deterministic ATS Checks:** Detects key resume signals (GitHub link, LinkedIn link, email, page count, word count).
2. **ML Similarity (`scikit-learn`):** Vectorizes the cleaned resume and job description using TF-IDF (`ngram_range=(1, 2)`) and computes Cosine Similarity.
3. **LLM Semantic Analysis (`Gemini`):** Evaluates context, experience alignment, missing skills, fitting roles, and improvement suggestions using a strict Pydantic `response_schema`.
4. **Final Score:** Weighted combination of `30% ML TF-IDF Similarity + 70% AI Semantic Score`.
