# Candidate Resume Matcher

An automated tool designed to parse candidate resumes and match them against job descriptions using Natural Language Processing (NLP) and similarity matching techniques.

---

## 📌 Features

* **Resume Parsing:** Extracts key text, contact information, skills, and experience from candidate resumes (PDF/DOCX).
* **Job Matching:** Calculates relevance scores between candidate profiles and job requirements.
* **Interactive UI:** Provides a user-friendly web interface (built with Streamlit/Flask) to upload resumes and view match results.

---

## 📁 Repository Structure

```text
├── app.py              # Main application entry point / UI interface
├── matcher.py          # Logic for resume-to-job matching & scoring
├── resume_parser.py    # Functions to extract text and keywords from resumes
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
