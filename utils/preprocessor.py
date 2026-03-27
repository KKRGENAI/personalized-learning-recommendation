"""
Data Preprocessor — cleans and prepares data for the recommendation models.
KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import numpy as np
import pandas as pd
from config import DIFFICULTY_ORDER


def encode_difficulty(df: pd.DataFrame, col: str = "difficulty") -> pd.DataFrame:
    """Map difficulty strings to numeric values (beginner=1, intermediate=2, advanced=3)."""
    df = df.copy()
    df[col + "_encoded"] = df[col].map(DIFFICULTY_ORDER).fillna(0).astype(int)
    return df


def normalize_scores(series: pd.Series) -> pd.Series:
    """Min-max normalize a numeric series to [0, 1]."""
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def build_user_item_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    """
    Create a user–item rating matrix.
    Rows = students, Columns = courses, Values = ratings (NaN if not rated).
    """
    matrix = interactions.pivot_table(
        index="student_id",
        columns="course_id",
        values="rating",
        aggfunc="mean",
    )
    return matrix


def get_student_skill_level_score(student_row: dict) -> int:
    """Convert a student's skill_level string to a numeric score."""
    return DIFFICULTY_ORDER.get(student_row.get("skill_level", "beginner"), 1)


def filter_courses_by_difficulty(
    courses: pd.DataFrame, student_level: str
) -> pd.DataFrame:
    """
    Keep courses at or one step above the student's current level.
    Example: intermediate student → intermediate + advanced courses.
    """
    level_num = DIFFICULTY_ORDER.get(student_level, 1)
    allowed_levels = {k for k, v in DIFFICULTY_ORDER.items() if v in [level_num, level_num + 1]}
    return courses[courses["difficulty"].isin(allowed_levels)].copy()


def exclude_completed_courses(courses: pd.DataFrame, completed_ids: list) -> pd.DataFrame:
    """Remove courses the student has already completed."""
    return courses[~courses["course_id"].isin(completed_ids)].copy()


def flatten_interests(interests) -> str:
    """Convert a list of interests to a single space-separated string for NLP."""
    if isinstance(interests, list):
        return " ".join(interests)
    return str(interests)


def compute_performance_tier(score: float) -> str:
    """Classify a performance score into a tier label."""
    if score >= 85:
        return "high"
    elif score >= 65:
        return "medium"
    return "low"
