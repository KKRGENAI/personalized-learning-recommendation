"""
train_model.py — Run this script ONCE to train and save the
Collaborative Filtering model before starting the Flask app.

Usage
-----
    python train_model.py

What it does
------------
1. Loads interaction data from data/interactions.csv
2. Trains a two-tower TensorFlow Recommenders model
3. Saves the retrieval index to saved_models/retrieval_index/
4. Runs sentiment analysis on all feedback and prints a summary

KKR GenAI Innovations — https://kkrgenaiinnovations.com/
"""

import os
import sys

print("=" * 60)
print("  KKR GenAI Innovations — Learning Recommender Training")
print("  https://kkrgenaiinnovations.com/")
print("=" * 60)

# ── Step 1: Load data ─────────────────────────────────────────────────────────
print("\n[1/4] Loading datasets…")
from utils.data_loader import load_students, load_courses, load_interactions, load_feedback
from utils.preprocessor import build_user_item_matrix

students     = load_students()
courses      = load_courses()
interactions = load_interactions()
feedback     = load_feedback()

print(f"  ✔  Students     : {len(students)}")
print(f"  ✔  Courses      : {len(courses)}")
print(f"  ✔  Interactions : {len(interactions)}")
print(f"  ✔  Feedback     : {len(feedback)}")

# ── Step 2: Collaborative filtering ──────────────────────────────────────────
print("\n[2/4] Training Collaborative Filtering model…")
try:
    import tensorflow as tf
    print(f"  TensorFlow version : {tf.__version__}")

    from models.collaborative_filter import train_collaborative_filter
    model, index = train_collaborative_filter(interactions, courses)
    print("  ✔  Model trained and saved to saved_models/retrieval_index/")

    # Quick smoke test
    from models.collaborative_filter import get_cf_recommendations
    test_recs = get_cf_recommendations("S001", index, top_n=3)
    print(f"  ✔  Sample CF recs for S001: {test_recs}")

except ImportError as e:
    print(f"  ⚠  TensorFlow / TF-Recommenders not installed: {e}")
    print("     Collaborative filtering will use the popularity-based fallback.")
    index = None

# ── Step 3: NLP processing ────────────────────────────────────────────────────
print("\n[3/4] Running NLP interest matching (SpaCy)…")
from models.nlp_processor import rank_courses_by_nlp, extract_keywords, analyse_sentiment

sample_student  = students[students["student_id"] == "S001"].iloc[0]
interests       = sample_student["interests"]
completed_ids   = sample_student["completed_courses"]

print(f"  Student: {sample_student['name']}")
print(f"  Interests: {interests}")

kw = extract_keywords(" ".join(interests))
print(f"  Extracted keywords: {kw}")

nlp_recs = rank_courses_by_nlp(interests, courses, completed_ids, top_n=3)
print("  Top NLP matches:")
for r in nlp_recs:
    print(f"    {r['rank'] if 'rank' in r else '-'}. {r['title']} (similarity: {r['similarity']})")

# ── Step 4: Sentiment on feedback ─────────────────────────────────────────────
print("\n[4/4] Analysing feedback sentiment…")
from models.nlp_processor import analyse_all_feedback

results = analyse_all_feedback(feedback)
correct = sum(1 for r in results if r["predicted_sentiment"] == r["actual_sentiment"])
accuracy = round(correct / len(results) * 100, 1)

print(f"  Accuracy : {accuracy}%  ({correct}/{len(results)} matched)")
print("\n  Sample results:")
for r in results[:5]:
    match = "✔" if r["predicted_sentiment"] == r["actual_sentiment"] else "✗"
    print(f"  {match} [{r['feedback_id']}] Predicted: {r['predicted_sentiment']:10s} | Actual: {r['actual_sentiment']}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Training Complete! You can now run the Flask app:")
print("     python app.py")
print("  Then open http://127.0.0.1:5000 in your browser.")
print("=" * 60)
