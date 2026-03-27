"""
Recommendation Engine — combines Collaborative Filtering + NLP signals
into a single ranked list of personalised course suggestions.

How it works
------------
1. NLP Score   : How well does the course match the student's stated interests?
2. CF Score    : How similar is this course to courses liked by similar students?
3. Performance : Students with higher scores get slightly harder courses.
4. Popularity  : Highly-rated courses get a small boost.
5. Fairness    : Ensure at least one course from a different category is included.

Final Score = 0.40 × NLP + 0.35 × CF + 0.15 × Popularity + 0.10 × Performance

KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import pandas as pd
import numpy as np
from utils.data_loader      import (load_students, load_courses,
                                     load_interactions, get_student_by_id,
                                     get_student_history)
from utils.preprocessor     import (filter_courses_by_difficulty,
                                     exclude_completed_courses,
                                     flatten_interests,
                                     compute_performance_tier,
                                     normalize_scores)
from models.nlp_processor   import rank_courses_by_nlp
from models.collaborative_filter import popularity_based_fallback
from config import TOP_N_RECOMMENDATIONS, DIFFICULTY_ORDER


# ─── Weight constants (must sum to 1.0) ──────────────────────────────────────
W_NLP        = 0.40
W_CF         = 0.35
W_POPULARITY = 0.15
W_PERFORMANCE= 0.10


def _build_cf_scores(student_id: str, interactions: pd.DataFrame) -> dict:
    """
    Lightweight CF proxy: use item-based similarity.
    For each candidate course, count how many students who rated the
    student's completed courses also rated the candidate highly.
    Returns {course_id: score} normalised to [0, 1].
    """
    history = get_student_history(student_id)
    if history.empty:
        return {}

    liked_courses = history[history["rating"] >= 4]["course_id"].tolist()
    if not liked_courses:
        return {}

    # Students who also liked those courses
    similar_students = interactions[
        (interactions["course_id"].isin(liked_courses)) &
        (interactions["rating"] >= 4) &
        (interactions["student_id"] != student_id)
    ]["student_id"].unique()

    # What did those similar students rate highly?
    candidate_ratings = interactions[
        (interactions["student_id"].isin(similar_students)) &
        (interactions["rating"] >= 4) &
        (~interactions["course_id"].isin(liked_courses))
    ]

    if candidate_ratings.empty:
        return {}

    cf_counts = (
        candidate_ratings.groupby("course_id")["rating"]
        .mean()
        .reset_index()
        .rename(columns={"rating": "cf_score"})
    )
    # Normalise to [0, 1]
    cf_counts["cf_score"] = normalize_scores(cf_counts["cf_score"])
    return dict(zip(cf_counts["course_id"], cf_counts["cf_score"]))


def _build_popularity_scores(interactions: pd.DataFrame) -> dict:
    """Average rating per course, normalised to [0, 1]."""
    pop = (
        interactions.groupby("course_id")["rating"]
        .mean()
        .reset_index()
        .rename(columns={"rating": "pop_score"})
    )
    pop["pop_score"] = normalize_scores(pop["pop_score"])
    return dict(zip(pop["course_id"], pop["pop_score"]))


def get_recommendations(student_id: str, top_n: int = TOP_N_RECOMMENDATIONS) -> dict:
    """
    Main entry point: return personalised course recommendations for a student.

    Parameters
    ----------
    student_id : str   e.g. "S001"
    top_n      : int   number of courses to return (default from config)

    Returns
    -------
    {
      "student"         : {student profile},
      "recommendations" : [
          {
            "rank"        : 1,
            "course_id"   : "ML101",
            "title"       : "Machine Learning Fundamentals",
            "category"    : "AI/ML",
            "difficulty"  : "intermediate",
            "rating"      : 4.9,
            "duration_hrs": 40,
            "final_score" : 0.87,
            "nlp_score"   : 0.85,
            "cf_score"    : 0.90,
            "reason"      : "Matches your interest in Machine Learning …"
          },
          …
      ],
      "performance_tier": "high" | "medium" | "low",
      "message"         : "…"
    }
    """
    # ── Load data ──────────────────────────────────────────────────────────────
    students     = load_students()
    courses      = load_courses()
    interactions = load_interactions()

    student = get_student_by_id(student_id)
    if not student:
        return {"error": f"Student '{student_id}' not found."}

    # ── Pre-filter courses ─────────────────────────────────────────────────────
    completed_ids    = student.get("completed_courses", [])
    performance_tier = compute_performance_tier(student.get("performance_score", 70))

    # Allow slightly harder courses for high performers
    effective_level  = student["skill_level"]
    if performance_tier == "high" and effective_level != "advanced":
        level_up = {v: k for k, v in DIFFICULTY_ORDER.items()}
        effective_level = level_up.get(DIFFICULTY_ORDER[effective_level] + 1, effective_level)

    filtered = filter_courses_by_difficulty(courses, effective_level)
    filtered = exclude_completed_courses(filtered, completed_ids)

    if filtered.empty:
        filtered = exclude_completed_courses(courses, completed_ids)

    # ── NLP scores ────────────────────────────────────────────────────────────
    interests = student.get("interests", [])
    if isinstance(interests, str):
        interests = [i.strip() for i in interests.split(",")]

    nlp_results = rank_courses_by_nlp(interests, filtered, completed_ids, top_n=50)
    nlp_map     = {r["course_id"]: r["similarity"] for r in nlp_results}

    # ── CF scores ─────────────────────────────────────────────────────────────
    cf_map         = _build_cf_scores(student_id, interactions)
    popularity_map = _build_popularity_scores(interactions)

    # ── Build candidate pool and compute final scores ─────────────────────────
    candidate_ids = list(
        set(nlp_map.keys()) | set(cf_map.keys()) | set(filtered["course_id"])
    )
    # Limit to courses still in filtered set
    filtered_ids = set(filtered["course_id"])
    candidate_ids = [cid for cid in candidate_ids if cid in filtered_ids]

    scored = []
    for cid in candidate_ids:
        nlp_s  = nlp_map.get(cid, 0.0)
        cf_s   = cf_map.get(cid, 0.0)
        pop_s  = popularity_map.get(cid, 0.0)
        perf_s = 1.0 if performance_tier == "high" else (0.6 if performance_tier == "medium" else 0.3)

        final = W_NLP * nlp_s + W_CF * cf_s + W_POPULARITY * pop_s + W_PERFORMANCE * perf_s

        course_row = courses[courses["course_id"] == cid]
        if course_row.empty:
            continue
        cr = course_row.iloc[0]

        scored.append({
            "course_id"   : cid,
            "title"       : cr["title"],
            "category"    : cr["category"],
            "difficulty"  : cr["difficulty"],
            "rating"      : float(cr["rating"]),
            "duration_hrs": int(cr["duration_hours"]),
            "instructor"  : cr["instructor"],
            "final_score" : round(final, 4),
            "nlp_score"   : round(nlp_s, 4),
            "cf_score"    : round(cf_s, 4),
            "pop_score"   : round(pop_s, 4),
        })

    # Sort by final score
    scored.sort(key=lambda x: x["final_score"], reverse=True)

    # ── Fairness: inject diversity ─────────────────────────────────────────────
    # Ensure the top-N list doesn't repeat the same category more than twice
    seen_categories = {}
    diverse = []
    leftover = []

    for item in scored:
        cat = item["category"]
        count = seen_categories.get(cat, 0)
        if count < 2:
            diverse.append(item)
            seen_categories[cat] = count + 1
        else:
            leftover.append(item)

        if len(diverse) == top_n:
            break

    # If we still need more, pull from leftover
    while len(diverse) < top_n and leftover:
        diverse.append(leftover.pop(0))

    # ── Generate human-readable reasons ────────────────────────────────────────
    for rank, item in enumerate(diverse, start=1):
        item["rank"] = rank
        matched_interests = [i for i in interests if i.lower() in item["title"].lower()
                             or i.lower() in item["category"].lower()]
        if matched_interests:
            reason = f"Matches your interest in {', '.join(matched_interests[:2])}."
        elif item["cf_score"] > 0.5:
            reason = "Highly rated by students with a similar learning path."
        elif item["pop_score"] > 0.7:
            reason = f"One of the most popular {item['category']} courses on the platform."
        else:
            reason = f"Recommended to expand your {item['difficulty']}-level {item['category']} skills."

        if performance_tier == "high":
            reason += " Your strong performance makes you ready for this."
        item["reason"] = reason

    # ── Build final response ────────────────────────────────────────────────────
    tier_msg = {
        "high"  : "You're excelling! We've included some advanced challenges for you.",
        "medium": "You're making great progress. Keep pushing forward!",
        "low"   : "Everyone starts somewhere. These beginner-friendly picks will build your confidence.",
    }

    return {
        "student"         : student,
        "recommendations" : diverse[:top_n],
        "performance_tier": performance_tier,
        "message"         : tier_msg.get(performance_tier, ""),
    }
