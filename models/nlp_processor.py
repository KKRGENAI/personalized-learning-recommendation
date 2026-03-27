"""
NLP Processor — uses SpaCy to:
  1. Extract keywords from student interest text.
  2. Compute similarity between student interests and course descriptions.
  3. Analyse sentiment of course feedback.

KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import re
import spacy
import numpy as np
from config import SPACY_MODEL, SIMILARITY_THRESHOLD, MAX_KEYWORDS


# ─── Load SpaCy Model (once, at import time) ─────────────────────────────────

def load_nlp():
    """Load the SpaCy model; download it automatically if missing."""
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        print(f"[KKR GenAI] Downloading SpaCy model '{SPACY_MODEL}'…")
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "spacy", "download", SPACY_MODEL], check=True)
        return spacy.load(SPACY_MODEL)


nlp = load_nlp()


# ─── 1. Keyword Extraction ────────────────────────────────────────────────────

def extract_keywords(text: str, max_kw: int = MAX_KEYWORDS) -> list:
    """
    Extract meaningful keywords (nouns, proper nouns, adjectives) from text.

    Example
    -------
    Input : "I love Python machine learning and deep learning models"
    Output: ['Python', 'machine', 'learning', 'deep', 'models']
    """
    doc = nlp(text.lower())
    keywords = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and token.pos_ in ("NOUN", "PROPN", "ADJ")
    ]
    # Remove duplicates while preserving order
    seen = set()
    unique_kw = []
    for kw in keywords:
        if kw not in seen:
            seen.add(kw)
            unique_kw.append(kw)
    return unique_kw[:max_kw]


# ─── 2. Semantic Similarity ───────────────────────────────────────────────────

def compute_similarity(text_a: str, text_b: str) -> float:
    """
    Compute cosine similarity between two text strings using SpaCy vectors.

    Returns a float in [0.0, 1.0].

    Example
    -------
    compute_similarity("machine learning AI", "deep learning neural networks")
    → 0.82
    """
    doc_a = nlp(text_a)
    doc_b = nlp(text_b)
    if doc_a.vector_norm == 0 or doc_b.vector_norm == 0:
        # Fall back to Jaccard similarity when vectors are zero (rare)
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)
    return float(doc_a.similarity(doc_b))


def rank_courses_by_nlp(
    student_interests: list,
    courses_df,
    completed_ids: list,
    top_n: int = 5,
) -> list:
    """
    Rank courses by semantic similarity to the student's interests.

    Parameters
    ----------
    student_interests : list of interest strings  e.g. ["Python", "Machine Learning"]
    courses_df        : pd.DataFrame with columns [course_id, title, description, skills_covered]
    completed_ids     : list of course_ids already done by the student
    top_n             : how many courses to return

    Returns
    -------
    List of dicts: [{"course_id": …, "title": …, "similarity": …}, …]
    """
    interest_text = " ".join(student_interests)
    results = []

    for _, row in courses_df.iterrows():
        if row["course_id"] in completed_ids:
            continue

        # Build course text: title + description + skills
        skills_text = (
            " ".join(row["skills_covered"])
            if isinstance(row["skills_covered"], list)
            else str(row["skills_covered"])
        )
        course_text = f"{row['title']} {row['description']} {skills_text}"

        similarity = compute_similarity(interest_text, course_text)
        if similarity >= SIMILARITY_THRESHOLD:
            results.append({
                "course_id" : row["course_id"],
                "title"     : row["title"],
                "similarity": round(similarity, 3),
                "category"  : row["category"],
                "difficulty": row["difficulty"],
            })

    # Sort by similarity descending
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_n]


# ─── 3. Sentiment Analysis ────────────────────────────────────────────────────

POSITIVE_WORDS = {
    "excellent", "amazing", "great", "good", "helpful", "useful", "clear",
    "perfect", "awesome", "fantastic", "love", "best", "easy", "practical",
    "superpower", "highlight", "outstanding", "recommended", "solid",
}

NEGATIVE_WORDS = {
    "bad", "poor", "difficult", "hard", "boring", "confusing", "slow",
    "struggle", "missing", "incomplete", "disappointing", "complicated",
}


def analyse_sentiment(text: str) -> dict:
    """
    Simple rule-based sentiment analysis using SpaCy tokenisation.

    Returns
    -------
    {
        "sentiment" : "positive" | "negative" | "neutral",
        "score"     : float in [-1.0, 1.0],
        "keywords"  : list of matched sentiment words
    }

    Example
    -------
    analyse_sentiment("The course was excellent and very helpful!")
    → {"sentiment": "positive", "score": 0.67, "keywords": ["excellent", "helpful"]}
    """
    doc = nlp(text.lower())
    tokens = {token.lemma_ for token in doc if not token.is_stop and not token.is_punct}

    pos_hits = tokens & POSITIVE_WORDS
    neg_hits = tokens & NEGATIVE_WORDS

    score = (len(pos_hits) - len(neg_hits)) / max(len(tokens), 1)
    score = max(-1.0, min(1.0, score))  # clamp to [-1, 1]

    if score > 0.05:
        sentiment = "positive"
    elif score < -0.05:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "sentiment": sentiment,
        "score"    : round(score, 3),
        "keywords" : list(pos_hits | neg_hits),
    }


def analyse_all_feedback(feedback_df) -> list:
    """
    Run sentiment analysis on every row in the feedback DataFrame.
    Returns a list of dicts with the original feedback + sentiment info.
    """
    results = []
    for _, row in feedback_df.iterrows():
        result = analyse_sentiment(row["feedback_text"])
        results.append({
            "feedback_id"   : row["feedback_id"],
            "student_id"    : row["student_id"],
            "course_id"     : row["course_id"],
            "feedback_text" : row["feedback_text"],
            "predicted_sentiment": result["sentiment"],
            "actual_sentiment"   : row["sentiment"],
            "sentiment_score"    : result["score"],
            "matched_keywords"   : result["keywords"],
        })
    return results
