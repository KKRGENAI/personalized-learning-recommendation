"""
sample_output.py — Run this to see example recommendations printed in the terminal.
No browser needed. Perfect for testing quickly.

Usage
-----
    python sample_output.py

KKR GenAI Innovations — https://kkrgenaiinnovations.com/
"""

from utils.data_loader import load_students
from models.recommendation_engine import get_recommendations
from models.nlp_processor import analyse_sentiment

DIVIDER = "─" * 65


def print_recommendations(student_id: str):
    result = get_recommendations(student_id)

    if "error" in result:
        print(f"ERROR: {result['error']}")
        return

    s   = result["student"]
    tier = result["performance_tier"]

    print(f"\n{'=' * 65}")
    print(f"  STUDENT  : {s['name']}  ({s['student_id']})")
    print(f"  LEVEL    : {s['skill_level'].capitalize()}")
    print(f"  SCORE    : {s['performance_score']}")
    print(f"  TIER     : {tier.upper()}")
    print(f"  MESSAGE  : {result['message']}")
    print(f"{'=' * 65}")
    print(f"  TOP {len(result['recommendations'])} PERSONALISED RECOMMENDATIONS")
    print(DIVIDER)

    for rec in result["recommendations"]:
        print(f"  #{rec['rank']}  {rec['title']}")
        print(f"       Category   : {rec['category']}")
        print(f"       Difficulty : {rec['difficulty']}")
        print(f"       Rating     : {rec['rating']} ★")
        print(f"       Duration   : {rec['duration_hrs']} hours")
        print(f"       NLP Score  : {int(rec['nlp_score'] * 100)}%")
        print(f"       CF  Score  : {int(rec['cf_score'] * 100)}%")
        print(f"       Final Score: {int(rec['final_score'] * 100)}%")
        print(f"       Reason     : {rec['reason']}")
        print(DIVIDER)


def print_sentiment_demo():
    test_feedbacks = [
        "This course was absolutely amazing! I learned so much and the instructor was excellent.",
        "The content was okay but the pace was too fast. I struggled to keep up.",
        "Average course. Not bad, not great. Could use more examples.",
        "Terrible course. Very confusing and the exercises were unhelpful.",
        "I loved every minute of this course! Best investment I've made in my learning.",
    ]

    print(f"\n{'=' * 65}")
    print("  SENTIMENT ANALYSIS DEMO")
    print(DIVIDER)

    for text in test_feedbacks:
        result = analyse_sentiment(text)
        icon = {"positive": "😊", "negative": "😞", "neutral": "😐"}.get(result["sentiment"], "")
        print(f"  Text     : \"{text[:55]}{'…' if len(text)>55 else ''}\"")
        print(f"  Sentiment: {result['sentiment'].upper():10s} {icon}  |  Score: {result['score']:+.2f}")
        print(f"  Keywords : {', '.join(result['keywords']) or 'none'}")
        print(DIVIDER)


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  KKR GenAI Innovations — Learning Recommender Sample Output")
    print("  https://kkrgenaiinnovations.com/")
    print("=" * 65)

    students = load_students()
    sample_ids = ["S001", "S003", "S005", "S010"]

    for sid in sample_ids:
        student = students[students["student_id"] == sid].iloc[0]
        print(f"\nGenerating recommendations for: {student['name']} ({sid})…")
        print_recommendations(sid)

    print_sentiment_demo()

    print("\n✔  All done! Run 'python app.py' to launch the web interface.")
