# Job-Match & Resume Gap Agent

Given a resume and a target job description, this tool scores semantic
fit using embeddings + FAISS similarity search, identifies keywords/skills
present in the JD but missing from the resume, and asks an LLM for
honest, specific suggestions on how to better align the resume — without
fabricating skills or experience the candidate doesn't have.

## Why this is different from a keyword-matcher
Simple ATS-style tools do exact keyword matching. This uses embeddings to
catch **semantic** overlap (e.g. "built ML pipelines" matching a JD asking
for "MLOps experience") and an LLM to turn gaps into concrete, grounded
rewrite suggestions — with an explicit rule against inventing content.

## Architecture
```
Resume (PDF/DOCX) + Job Description (text)
      │
      ├── extract_text()        → raw resume text
      ├── score_fit()           → FAISS similarity score (resume vs JD chunks)
      ├── find_gaps()           → keyword diff (JD ∩ resume vs JD - resume)
      └── suggest_edits()       → LLM suggestions, grounded in JD's missing terms
      │
      ▼
Streamlit UI (fit score + matched/missing keywords + suggestions)
```

## Setup
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here

cd app
streamlit run ui.py
```

## Usage (CLI)
```bash
python app/matcher.py path/to/resume.pdf path/to/job_description.txt
```

## Notes / next steps
- The keyword extractor (`_extract_candidate_keywords`) is a lightweight
  regex heuristic — swap in a proper skills taxonomy or NER model
  (e.g. spaCy with a custom entity ruler) for more accurate gap detection.
- `score_fit` uses a simple distance-to-similarity heuristic — for a more
  principled score, use cosine similarity directly on whole-document
  embeddings rather than chunk-level FAISS search.
- Could be extended to batch-score a resume against multiple JDs and
  rank which roles are the best fit.
