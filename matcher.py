"""
matcher.py
Core AI-powered resume matching logic using TF-IDF and keyword extraction.
"""

import re
import math
from typing import List, Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────
# Common tech skill keywords for extraction
# ─────────────────────────────────────────────
SKILL_KEYWORDS = {
    # Programming Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "r", "go", "rust",
    "kotlin", "swift", "php", "ruby", "scala", "matlab", "sql", "bash", "shell",

    # Web & Frontend
    "html", "css", "react", "angular", "vue", "next.js", "svelte", "tailwind",
    "bootstrap", "jquery", "webpack", "vite", "node.js", "express",

    # Data & ML
    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "keras", "pytorch",
    "transformers", "huggingface", "xgboost", "lightgbm", "catboost",
    "matplotlib", "seaborn", "plotly", "opencv", "nltk", "spacy",

    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "github actions", "ci/cd", "linux", "git", "github", "gitlab",

    # Databases
    "mysql", "postgresql", "mongodb", "redis", "cassandra", "sqlite", "elasticsearch",
    "oracle", "dynamodb", "neo4j", "firebase",

    # Concepts & Methodologies
    "machine learning", "deep learning", "nlp", "computer vision", "data science",
    "data engineering", "etl", "api", "rest", "graphql", "microservices",
    "agile", "scrum", "oop", "functional programming", "tdd", "devops", "mlops",

    # Tools
    "spark", "hadoop", "kafka", "airflow", "dbt", "tableau", "power bi",
    "excel", "jira", "confluence", "postman", "figma",

    # Soft skills (domain-relevant)
    "leadership", "communication", "teamwork", "problem solving", "project management",
    "critical thinking", "collaboration", "mentoring",
}


def extract_skills(text: str) -> set:
    """
    Extract skill keywords from text using pattern matching against the skill dictionary.

    Args:
        text: Input text (resume or JD)

    Returns:
        Set of matched skill strings (lowercase)
    """
    text_lower = text.lower()
    found = set()

    for skill in SKILL_KEYWORDS:
        # Use word-boundary-aware matching
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.add(skill)

    return found


def compute_tfidf_similarity(jd_text: str, resume_texts: List[str]) -> List[float]:
    """
    Compute TF-IDF cosine similarity between the job description and each resume.

    Args:
        jd_text: Job description text
        resume_texts: List of resume texts

    Returns:
        List of similarity scores (0.0 to 1.0), one per resume
    """
    if not resume_texts:
        return []

    corpus = [jd_text] + resume_texts

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        # Fallback if corpus is too sparse
        return [0.0] * len(resume_texts)

    jd_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vector, resume_vectors)[0]
    return similarities.tolist()


def compute_keyword_overlap_score(jd_skills: set, resume_skills: set) -> float:
    """
    Compute Jaccard-like overlap score between JD skills and resume skills.

    Args:
        jd_skills: Skills extracted from job description
        resume_skills: Skills extracted from resume

    Returns:
        Score between 0.0 and 1.0
    """
    if not jd_skills:
        return 0.0

    matched = jd_skills & resume_skills
    score = len(matched) / len(jd_skills)
    return score


def match_resumes(jd_text: str, resumes: List[Dict]) -> List[Dict]:
    """
    Main matching function. Scores and ranks resumes against a job description.

    Args:
        jd_text: Job description text
        resumes: List of dicts with keys: {'name': str, 'text': str}

    Returns:
        List of result dicts, sorted by score descending:
        {
            'name': str,
            'overall_score': float (0–100),
            'tfidf_score': float (0–100),
            'skill_score': float (0–100),
            'matched_skills': list[str],
            'missing_skills': list[str],
            'resume_skills': list[str],
        }
    """
    if not resumes or not jd_text.strip():
        return []

    jd_skills = extract_skills(jd_text)
    resume_texts = [r["text"] for r in resumes]

    # Compute TF-IDF similarity scores
    tfidf_scores = compute_tfidf_similarity(jd_text, resume_texts)

    results = []
    for i, resume in enumerate(resumes):
        resume_skills = extract_skills(resume["text"])
        matched_skills = sorted(jd_skills & resume_skills)
        missing_skills = sorted(jd_skills - resume_skills)

        tfidf_score = tfidf_scores[i] if i < len(tfidf_scores) else 0.0
        skill_score = compute_keyword_overlap_score(jd_skills, resume_skills)

        # Weighted composite score: 55% TF-IDF + 45% skill overlap
        overall = 0.55 * tfidf_score + 0.45 * skill_score

        # Normalize to 0–100 with a soft boost to make scores more intuitive
        tfidf_pct = round(min(tfidf_score * 100 * 1.5, 100), 1)
        skill_pct = round(skill_score * 100, 1)
        overall_pct = round(min(overall * 100 * 1.5, 100), 1)

        results.append({
            "name": resume["name"],
            "overall_score": overall_pct,
            "tfidf_score": tfidf_pct,
            "skill_score": skill_pct,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "resume_skills": sorted(resume_skills),
            "jd_skills": sorted(jd_skills),
        })

    # Sort by overall score descending
    results.sort(key=lambda x: x["overall_score"], reverse=True)

    # Assign rank
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return results


def get_score_tier(score: float) -> Tuple[str, str]:
    """
    Return a tier label and color hex for a given overall score.

    Args:
        score: Score 0–100

    Returns:
        Tuple of (tier_label, color_hex)
    """
    if score >= 80:
        return ("Excellent Match", "#10B981")    # green
    elif score >= 60:
        return ("Good Match", "#3B82F6")          # blue
    elif score >= 40:
        return ("Moderate Match", "#F59E0B")      # amber
    else:
        return ("Low Match", "#EF4444")            # red
