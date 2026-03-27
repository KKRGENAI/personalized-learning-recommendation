"""
Flask Web Application — Personalised Learning Recommendation System
KKR GenAI Innovations — https://kkrgenaiinnovations.com/

Routes
------
GET  /                    → Home / landing page
GET  /dashboard/<id>      → Student dashboard with stats
GET  /recommendations/<id>→ Personalised course recommendations
POST /feedback            → Submit course feedback
GET  /api/recommend/<id>  → JSON API endpoint
GET  /api/students        → List all students (JSON)
GET  /api/courses         → List all courses (JSON)
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
from utils.data_loader       import (load_students, load_courses,
                                      load_interactions, load_feedback,
                                      get_student_by_id, get_student_history,
                                      get_course_ratings_summary)
from models.recommendation_engine import get_recommendations
from models.nlp_processor    import analyse_sentiment
from config import (SECRET_KEY, DEBUG, HOST, PORT,
                    COMPANY_NAME, COMPANY_WEBSITE, SOCIAL_LINKS,
                    COMPANY_EMAIL, COMPANY_WHATSAPP)
import pandas as pd
import csv
import os
from datetime import datetime
from config import FEEDBACK_CSV

app = Flask(__name__)
app.secret_key = SECRET_KEY

# ─── Context processor: inject branding into every template ──────────────────
@app.context_processor
def inject_globals():
    return {
        "company_name"   : COMPANY_NAME,
        "company_website": COMPANY_WEBSITE,
        "social_links"   : SOCIAL_LINKS,
        "company_email"  : COMPANY_EMAIL,
        "company_whatsapp": COMPANY_WHATSAPP,
        "current_year"   : datetime.now().year,
    }


# ─── Home Page ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    students = load_students()
    courses  = load_courses()
    interactions = load_interactions()

    stats = {
        "total_students"  : len(students),
        "total_courses"   : len(courses),
        "total_interactions": len(interactions),
        "avg_rating"      : round(interactions["rating"].mean(), 2),
    }
    return render_template("index.html", stats=stats, students=students.to_dict("records"))


# ─── Student Dashboard ────────────────────────────────────────────────────────
@app.route("/dashboard/<student_id>")
def dashboard(student_id):
    student = get_student_by_id(student_id)
    if not student:
        return render_template("404.html", message=f"Student '{student_id}' not found."), 404

    history = get_student_history(student_id)
    courses = load_courses()

    # Enrich history with course titles
    course_map   = dict(zip(courses["course_id"], courses["title"]))
    category_map = dict(zip(courses["course_id"], courses["category"]))

    history_records = history.to_dict("records")
    for rec in history_records:
        rec["course_title"]    = course_map.get(rec["course_id"], rec["course_id"])
        rec["course_category"] = category_map.get(rec["course_id"], "Unknown")

    completed_count  = int(history["completed"].sum())
    avg_quiz         = round(history["quiz_score"].mean(), 1) if not history.empty else 0
    avg_assignment   = round(history["assignment_score"].mean(), 1) if not history.empty else 0
    total_hours      = round(history["time_spent_hours"].sum(), 1)

    return render_template(
        "dashboard.html",
        student         = student,
        history         = history_records,
        completed_count = completed_count,
        avg_quiz        = avg_quiz,
        avg_assignment  = avg_assignment,
        total_hours     = total_hours,
    )


# ─── Recommendations Page ─────────────────────────────────────────────────────
@app.route("/recommendations/<student_id>")
def recommendations(student_id):
    result = get_recommendations(student_id)
    if "error" in result:
        return render_template("404.html", message=result["error"]), 404
    return render_template("recommendations.html", result=result)


# ─── Feedback Form ────────────────────────────────────────────────────────────
@app.route("/feedback", methods=["GET", "POST"])
def feedback():
    students = load_students()
    courses  = load_courses()

    if request.method == "POST":
        student_id    = request.form.get("student_id")
        course_id     = request.form.get("course_id")
        feedback_text = request.form.get("feedback_text", "").strip()
        helpful_rating= request.form.get("helpful_rating", 3)

        # Run sentiment analysis
        sentiment_result = analyse_sentiment(feedback_text)

        # Append to feedback CSV
        feedback_df = load_feedback()
        new_id = f"F{len(feedback_df) + 1:03d}"
        new_row = {
            "feedback_id"   : new_id,
            "student_id"    : student_id,
            "course_id"     : course_id,
            "feedback_text" : feedback_text,
            "sentiment"     : sentiment_result["sentiment"],
            "helpful_rating": helpful_rating,
            "date"          : datetime.now().strftime("%Y-%m-%d"),
        }
        with open(FEEDBACK_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(new_row.keys()))
            writer.writerow(new_row)

        return render_template(
            "feedback.html",
            submitted        = True,
            sentiment_result = sentiment_result,
            feedback_text    = feedback_text,
            students         = students.to_dict("records"),
            courses          = courses.to_dict("records"),
        )

    return render_template(
        "feedback.html",
        submitted = False,
        students  = students.to_dict("records"),
        courses   = courses.to_dict("records"),
    )


# ─── JSON API Endpoints ───────────────────────────────────────────────────────

@app.route("/api/recommend/<student_id>")
def api_recommend(student_id):
    """Return recommendations as JSON — useful for frontend integrations."""
    result = get_recommendations(student_id)
    return jsonify(result)


@app.route("/api/students")
def api_students():
    students = load_students()
    # Convert lists back to strings for JSON
    records = students.to_dict("records")
    for r in records:
        r["interests"]          = r["interests"] if isinstance(r["interests"], list) else r["interests"]
        r["completed_courses"]  = r["completed_courses"] if isinstance(r["completed_courses"], list) else []
    return jsonify({"students": records, "total": len(records)})


@app.route("/api/courses")
def api_courses():
    courses = load_courses()
    return jsonify({"courses": courses.to_dict("records"), "total": len(courses)})


@app.route("/api/stats")
def api_stats():
    interactions = load_interactions()
    summary = get_course_ratings_summary()
    return jsonify({
        "total_interactions": len(interactions),
        "avg_platform_rating": round(interactions["rating"].mean(), 2),
        "course_summary": summary.to_dict("records"),
    })


# ─── 404 Handler ─────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html", message="Page not found."), 404


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=DEBUG)
