# ATS Resume Scorer & Optimizer (Lite Hackathon Version)

## Overview
ATS Resume Scorer & Optimizer is a lightweight AI-powered web application built for the Jobingen Hackathon Problem Statement 01.

It helps students understand why their resume may get rejected by Applicant Tracking Systems (ATS) before applying for jobs.

The system accepts:
- A resume in PDF format
- A target job description

And generates:
- ATS match score (0–100)
- Matched keywords
- Missing keywords
- Top 5 high-priority missing keywords
- Resume section analysis
- ATS formatting issues
- Weakest section detection
- AI-based rewritten weakest section
- AI optimization suggestions
- Downloadable ATS report

---

## Problem Statement Alignment
This project addresses the hackathon requirement of helping students optimize resumes before job applications by analyzing keyword alignment, structure, formatting, and section strength.

---

## Features
- PDF resume parsing
- ATS score calculation
- Keyword match analysis
- Top 5 missing keyword ranking
- Resume section detection
- ATS formatting issue detection
- Weakest section identification
- AI-powered weakest section rewrite
- AI resume optimization suggestions
- Lightweight local RAG-style retrieval using:
  - Local Indian job descriptions
  - ATS rule files
- Downloadable ATS report

---

## Tech Stack
- Python
- Streamlit
- pdfplumber
- scikit-learn
- Google Gemini 2.0 Flash
- Local lightweight RAG retrieval (TF-IDF based)

---

## Project Structure
```text
ats-resume-scorer/
│
├── app.py
├── utils.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
├── data/
│   ├── job_descriptions/
│   └── ats_rules/