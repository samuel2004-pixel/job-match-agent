"""
Job-Match & Resume Gap Agent
-----------------------------
Takes a resume (PDF/docx) and a job description, embeds both, scores
their semantic fit via FAISS similarity search over the JD's requirement
chunks, identifies missing skills/keywords, and asks an LLM to suggest
specific resume rewrites to close the gap.
"""

import re
from dataclasses import dataclass
from typing import List

import fitz  # PyMuPDF, for PDF parsing
import docx
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


# ---------------------------------------------------------------------------
# File parsing
# ---------------------------------------------------------------------------

def extract_text(path: str) -> str:
    """Extract raw text from a PDF or DOCX resume."""
    if path.lower().endswith(".pdf"):
        doc = fitz.open(path)
        return "\n".join(page.get_text() for page in doc)
    elif path.lower().endswith(".docx"):
        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs)
    else:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    fit_score: float           # 0-1, cosine similarity based
    matched_requirements: List[str]
    missing_keywords: List[str]
    suggestions: str


COMMON_SKILL_PATTERN = re.compile(
    r"\b([A-Z][a-zA-Z0-9+.#]{1,20}(?:\s[A-Z][a-zA-Z0-9+.#]{1,20})?)\b"
)


def _extract_candidate_keywords(text: str) -> set:
    """Very lightweight keyword extraction (capitalized tech-looking tokens).
    Replace with a proper NER/skills-taxonomy model for production use."""
    return {m.strip() for m in COMMON_SKILL_PATTERN.findall(text) if len(m) > 1}


def score_fit(resume_text: str, jd_text: str) -> float:
    """Compute a semantic similarity score between resume and JD using embeddings."""
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    jd_chunks = splitter.split_text(jd_text)

    vectorstore = FAISS.from_texts(jd_chunks, embeddings)
    # Query the JD index with the resume text and average top-k similarity scores
    results = vectorstore.similarity_search_with_score(resume_text[:2000], k=min(5, len(jd_chunks)))
    if not results:
        return 0.0
    # FAISS returns L2 distance; convert to a rough 0-1 "closer is better" score
    distances = [score for _, score in results]
    avg_distance = sum(distances) / len(distances)
    fit_score = max(0.0, 1 - (avg_distance / 2))  # heuristic normalization
    return round(fit_score, 2)


def find_gaps(resume_text: str, jd_text: str) -> List[str]:
    """Return JD keywords that don't appear (even loosely) in the resume."""
    resume_keywords = _extract_candidate_keywords(resume_text)
    jd_keywords = _extract_candidate_keywords(jd_text)
    resume_lower = {k.lower() for k in resume_keywords}
    missing = [k for k in jd_keywords if k.lower() not in resume_lower]
    return sorted(set(missing))


SUGGESTION_PROMPT = ChatPromptTemplate.from_template("""
You are a resume coach. Given a candidate's resume and a target job
description, suggest specific, honest edits to improve alignment.

Rules:
- Only suggest rewording or reframing EXISTING resume content to better
  match the JD's language.
- Only suggest adding a skill/keyword if it's plausible the candidate
  already has it based on their listed experience — otherwise, suggest
  they gain it, don't fabricate it into the resume.
- Never invent metrics, tools, or experience the resume doesn't support.

Resume:
{resume}

Job Description:
{jd}

Missing keywords found in JD but not resume:
{missing}

Give 4-6 concrete, specific suggestions.
""")


def suggest_edits(resume_text: str, jd_text: str, missing_keywords: List[str]) -> str:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    chain = SUGGESTION_PROMPT | llm
    result = chain.invoke({
        "resume": resume_text[:4000],
        "jd": jd_text[:3000],
        "missing": ", ".join(missing_keywords[:25]) or "None found",
    })
    return result.content


def analyze_match(resume_path: str, jd_text: str) -> MatchResult:
    resume_text = extract_text(resume_path)
    score = score_fit(resume_text, jd_text)
    missing = find_gaps(resume_text, jd_text)
    suggestions = suggest_edits(resume_text, jd_text, missing)

    resume_keywords = _extract_candidate_keywords(resume_text)
    jd_keywords = _extract_candidate_keywords(jd_text)
    matched = sorted(resume_keywords & jd_keywords)

    return MatchResult(
        fit_score=score,
        matched_requirements=matched,
        missing_keywords=missing,
        suggestions=suggestions,
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python matcher.py <resume_path> <jd_text_file>")
        sys.exit(1)
    resume_path, jd_path = sys.argv[1], sys.argv[2]
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    result = analyze_match(resume_path, jd_text)
    print(f"Fit score: {result.fit_score}")
    print(f"Matched: {result.matched_requirements}")
    print(f"Missing: {result.missing_keywords}")
    print(f"\nSuggestions:\n{result.suggestions}")
