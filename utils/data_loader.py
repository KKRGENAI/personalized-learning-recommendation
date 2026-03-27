"""
Data Loader — reads CSVs and returns clean Pandas DataFrames.
KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import pandas as pd
from config import STUDENTS_CSV, COURSES_CSV, INTERACTIONS_CSV, FEEDBACK_CSV


def load_students() -> pd.DataFrame:
    """Load student profiles from CSV."""
    df = pd.read_csv(STUDENTS_CSV)
    # Convert comma-separated interests to a Python list
    df["interests"] = df["interests"].apply(lambda x: [i.strip() for i in x.split(",")])
    df["completed_courses"] = df["completed_courses"].apply(
        lambda x: [c.strip() for c in x.split(",")] if pd.notna(x) else []
    )
    return df


def load_courses() -> pd.DataFrame:
    """Load course catalogue from CSV."""
    df = pd.read_csv(COURSES_CSV)
    df["skills_covered"] = df["skills_covered"].apply(lambda x: [s.strip() for s in x.split(",")])
    df["prerequisites"] = df["prerequisites"].apply(
        lambda x: [] if x == "None" else [p.strip() for p in x.split(",")]
    )
    return df


def load_interactions() -> pd.DataFrame:
    """Load student–course interaction history."""
    df = pd.read_csv(INTERACTIONS_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df["completed"] = df["completed"].astype(bool)
    return df


def load_feedback() -> pd.DataFrame:
    """Load student feedback / reviews."""
    df = pd.read_csv(FEEDBACK_CSV)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_student_by_id(student_id: str) -> dict:
    """Return a single student record as a dictionary."""
    students = load_students()
    row = students[students["student_id"] == student_id]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def get_course_by_id(course_id: str) -> dict:
    """Return a single course record as a dictionary."""
    courses = load_courses()
    row = courses[courses["course_id"] == course_id]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def get_student_history(student_id: str) -> pd.DataFrame:
    """Return all interaction records for a specific student."""
    interactions = load_interactions()
    return interactions[interactions["student_id"] == student_id].copy()


def get_course_ratings_summary() -> pd.DataFrame:
    """Compute average quiz and assignment scores per course."""
    interactions = load_interactions()
    summary = (
        interactions.groupby("course_id")
        .agg(
            avg_quiz_score=("quiz_score", "mean"),
            avg_assignment_score=("assignment_score", "mean"),
            total_enrollments=("student_id", "count"),
            completion_rate=("completed", "mean"),
        )
        .reset_index()
    )
    summary["completion_rate"] = (summary["completion_rate"] * 100).round(1)
    return summary
