"""Streamlit front-end for the Job-Match & Resume Gap Agent."""

import os
import streamlit as st
from matcher import analyze_match

st.set_page_config(page_title="Job-Match Agent", layout="wide")
st.title("🎯 Job-Match & Resume Gap Agent")
st.caption("Upload your resume and paste a job description to see your fit.")

resume_file = st.file_uploader("Upload resume", type=["pdf", "docx"])
jd_text = st.text_area("Paste the job description", height=250)

if resume_file and jd_text.strip() and st.button("Analyze Fit"):
    os.makedirs("tmp", exist_ok=True)
    tmp_path = f"tmp/{resume_file.name}"
    with open(tmp_path, "wb") as f:
        f.write(resume_file.getbuffer())

    with st.spinner("Analyzing match..."):
        result = analyze_match(tmp_path, jd_text)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Fit Score", f"{result.fit_score * 100:.0f}%")
        st.subheader("✅ Matched Keywords")
        st.write(", ".join(result.matched_requirements) or "None detected")
    with col2:
        st.subheader("⚠️ Missing Keywords")
        st.write(", ".join(result.missing_keywords) or "None — good coverage!")

    st.subheader("✍️ Suggested Edits")
    st.write(result.suggestions)
