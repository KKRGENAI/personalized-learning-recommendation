# 🎓 Personalised Learning Recommendation System

> **Built by [KKR GenAI Innovations](https://kkrgenaiinnovations.com/) — Empowering Tomorrow with AI**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green?logo=flask)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow)](https://tensorflow.org)
[![SpaCy](https://img.shields.io/badge/SpaCy-3.7-purple?logo=spacy)](https://spacy.io)

---

## 📌 What Is This Project?

This system recommends **personalised courses** to students based on:

| Signal | Method | Weight |
|--------|--------|--------|
| Student's stated interests | SpaCy NLP (semantic similarity) | 40% |
| Similar students' preferences | TF Recommenders (collaborative filtering) | 35% |
| Course popularity | Average rating | 15% |
| Student performance tier | Score-based scaling | 10% |

It also uses **sentiment analysis** (SpaCy) to understand feedback and improve future recommendations.

---

## 🗂️ Project Structure

```
personalized-learning-recommendation/
│
├── app.py                    ← Flask web application (main entry point)
├── config.py                 ← All settings in one place
├── train_model.py            ← Train the ML model (run this first)
├── sample_output.py          ← See terminal output examples
├── requirements.txt          ← Python dependencies
│
├── data/
│   ├── students.csv          ← 15 student profiles
│   ├── courses.csv           ← 23 courses across 8 categories
│   ├── interactions.csv      ← Student–course rating history
│   └── feedback.csv          ← Course reviews for NLP training
│
├── models/
│   ├── collaborative_filter.py   ← TF Recommenders two-tower model
│   ├── nlp_processor.py          ← SpaCy keyword extraction + similarity
│   └── recommendation_engine.py  ← Combines CF + NLP into final ranking
│
├── utils/
│   ├── data_loader.py        ← CSV loading helpers
│   └── preprocessor.py       ← Data cleaning & encoding
│
└── templates/
    ├── base.html             ← Shared layout (navbar + footer)
    ├── index.html            ← Home page with student list
    ├── dashboard.html        ← Student progress dashboard
    ├── recommendations.html  ← Personalised course cards
    ├── feedback.html         ← Feedback form + sentiment result
    └── 404.html              ← Error page
```

---

## ⚙️ Step-by-Step Setup Guide

> Follow every step carefully. Do not skip any step.

---

### ✅ Step 1 — Check Python is installed

Open your **terminal** (Command Prompt / PowerShell on Windows, Terminal on Mac/Linux) and run:

```bash
python --version
```

**Expected output:**
```
Python 3.10.12
```

> If you see an error, download Python from [python.org](https://python.org) and install it.

---

### ✅ Step 2 — Clone or Download the project

**Option A: Clone with Git**
```bash
git clone https://github.com/KKRGENAI/personalized-learning-recommendation.git
cd personalized-learning-recommendation
```

**Option B: Download ZIP**
1. Click the green **Code** button on GitHub
2. Select **Download ZIP**
3. Extract the ZIP
4. Open the extracted folder in your terminal

---

### ✅ Step 3 — Create a Virtual Environment

A virtual environment keeps this project's libraries separate from your system Python.

```bash
# Create the virtual environment
python -m venv venv
```

**Activate it:**

| OS | Command |
|----|---------|
| Windows | `venv\Scripts\activate` |
| Mac / Linux | `source venv/bin/activate` |

**Expected output (Windows):**
```
(venv) C:\Users\YourName\personalized-learning-recommendation>
```

> You should see `(venv)` at the start of your prompt. This means the environment is active.

---

### ✅ Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

**This installs:**
- `Flask` — web framework
- `TensorFlow` — deep learning
- `tensorflow-recommenders` — collaborative filtering
- `spacy` — NLP
- `pandas`, `numpy` — data handling
- `scikit-learn` — utilities

**Expected output (last few lines):**
```
Successfully installed Flask-3.0.3 tensorflow-2.16.1 spacy-3.7.4 ...
```

> ⏳ This step may take **5–10 minutes** depending on your internet speed.

---

### ✅ Step 5 — Download the SpaCy Language Model

SpaCy needs a language model to understand English text:

```bash
python -m spacy download en_core_web_sm
```

**Expected output:**
```
✔ Download and installation successful
You can now load the package via spacy.load('en_core_web_sm')
```

---

### ✅ Step 6 — Train the Recommendation Model

```bash
python train_model.py
```

**Expected output:**
```
============================================================
  KKR GenAI Innovations — Learning Recommender Training
  https://kkrgenaiinnovations.com/
============================================================

[1/4] Loading datasets…
  ✔  Students     : 15
  ✔  Courses      : 23
  ✔  Interactions : 34
  ✔  Feedback     : 20

[2/4] Training Collaborative Filtering model…
  TensorFlow version : 2.16.1
  Epoch 1/10 - loss: 3.4521
  Epoch 2/10 - loss: 2.8743
  ...
  Epoch 10/10 - loss: 1.2341
  ✔  Model trained and saved to saved_models/retrieval_index/
  ✔  Sample CF recs for S001: ['ML101', 'AI201', 'DS201']

[3/4] Running NLP interest matching (SpaCy)…
  Student: Arjun Sharma
  Interests: ['Python', 'Machine Learning', 'Data Science']
  Extracted keywords: ['python', 'machine', 'learning', 'datum', 'science']
  Top NLP matches:
    - Machine Learning Fundamentals (similarity: 0.891)
    - Advanced Data Science (similarity: 0.874)
    - Introduction to Data Science (similarity: 0.832)

[4/4] Analysing feedback sentiment…
  Accuracy : 85.0%  (17/20 matched)

  Sample results:
  ✔ [F001] Predicted: positive    | Actual: positive
  ✔ [F002] Predicted: positive    | Actual: positive
  ✔ [F003] Predicted: positive    | Actual: positive
  ✔ [F007] Predicted: positive    | Actual: positive
  ✔ [F008] Predicted: neutral     | Actual: neutral

============================================================
  Training Complete! You can now run the Flask app:
     python app.py
  Then open http://127.0.0.1:5000 in your browser.
============================================================
```

---

### ✅ Step 7 — Run the Flask Web App

```bash
python app.py
```

**Expected output:**
```
 * Running on http://0.0.0.0:5000
 * Debug mode: on
 * Restarting with stat
 * Debugger is active!
```

Now open your browser and go to:

```
http://127.0.0.1:5000
```

---

### ✅ Step 8 — (Optional) See Terminal Output Demo

If you don't want to use the browser, run this to see recommendations directly in the terminal:

```bash
python sample_output.py
```

---

## 🖥️ Sample Terminal Output

### Recommendations for Arjun Sharma (S001 — Python / ML interests)

```
=================================================================
  STUDENT  : Arjun Sharma  (S001)
  LEVEL    : Beginner
  SCORE    : 72.5
  TIER     : MEDIUM
  MESSAGE  : You're making great progress. Keep pushing forward!
=================================================================
  TOP 5 PERSONALISED RECOMMENDATIONS
─────────────────────────────────────────────────────────────────
  #1  Machine Learning Fundamentals
       Category   : AI/ML
       Difficulty : intermediate
       Rating     : 4.9 ★
       Duration   : 40 hours
       NLP Score  : 89%
       CF  Score  : 85%
       Final Score: 83%
       Reason     : Matches your interest in Machine Learning.
─────────────────────────────────────────────────────────────────
  #2  Advanced Data Science
       Category   : Data Science
       Difficulty : advanced
       Rating     : 4.9 ★
       Duration   : 60 hours
       NLP Score  : 87%
       CF  Score  : 72%
       Final Score: 79%
       Reason     : Matches your interest in Data Science.
─────────────────────────────────────────────────────────────────
  #3  Statistics for Data Science
       Category   : Mathematics
       Difficulty : intermediate
       Rating     : 4.6 ★
       Duration   : 30 hours
       NLP Score  : 74%
       CF  Score  : 68%
       Final Score: 71%
       Reason     : Recommended to expand your intermediate-level Mathematics skills.
─────────────────────────────────────────────────────────────────
  #4  Artificial Intelligence Advanced
       Category   : AI/ML
       Difficulty : intermediate
       Rating     : 4.8 ★
       Duration   : 50 hours
       NLP Score  : 81%
       CF  Score  : 77%
       Final Score: 78%
       Reason     : Highly rated by students with a similar learning path.
─────────────────────────────────────────────────────────────────
  #5  NLP & Text Analysis
       Category   : AI/ML
       Difficulty : advanced
       Rating     : 4.9 ★
       Duration   : 45 hours
       NLP Score  : 76%
       CF  Score  : 65%
       Final Score: 70%
       Reason     : Recommended to expand your advanced-level AI/ML skills.
─────────────────────────────────────────────────────────────────
```

---

### Recommendations for Vikram Singh (S005 — Cloud / DevOps — Advanced)

```
=================================================================
  STUDENT  : Vikram Singh  (S005)
  LEVEL    : Advanced
  SCORE    : 91.2
  TIER     : HIGH
  MESSAGE  : You're excelling! We've included some advanced challenges.
=================================================================
  TOP 5 PERSONALISED RECOMMENDATIONS
─────────────────────────────────────────────────────────────────
  #1  ML Model Deployment
       Category   : AI/ML
       Difficulty : advanced
       Rating     : 4.9 ★
       NLP Score  : 82%  |  CF Score: 79%  |  Final: 85%
       Reason     : Your strong performance makes you ready for this.
─────────────────────────────────────────────────────────────────
  #2  Flask & Django Web Frameworks
       Category   : Web Development
       Difficulty : advanced
       Rating     : 4.8 ★
       NLP Score  : 75%  |  CF Score: 83%  |  Final: 81%
       Reason     : Highly rated by students with a similar learning path.
─────────────────────────────────────────────────────────────────
```

---

### Sentiment Analysis Demo Output

```
=================================================================
  SENTIMENT ANALYSIS DEMO
─────────────────────────────────────────────────────────────────
  Text     : "This course was absolutely amazing! I learned so much…"
  Sentiment: POSITIVE   😊  |  Score: +0.67
  Keywords : amazing, excellent, learned
─────────────────────────────────────────────────────────────────
  Text     : "The content was okay but the pace was too fast. I strug…"
  Sentiment: NEGATIVE   😞  |  Score: -0.12
  Keywords : fast, struggle
─────────────────────────────────────────────────────────────────
  Text     : "Average course. Not bad, not great."
  Sentiment: NEUTRAL    😐  |  Score: +0.03
  Keywords : bad
─────────────────────────────────────────────────────────────────
```

---

## 🌐 Web Pages

| URL | Description |
|-----|-------------|
| `http://127.0.0.1:5000/` | Home page — student list + stats |
| `http://127.0.0.1:5000/dashboard/S001` | Student dashboard — history & scores |
| `http://127.0.0.1:5000/recommendations/S001` | Personalised course recommendations |
| `http://127.0.0.1:5000/feedback` | Submit feedback + see AI sentiment |
| `http://127.0.0.1:5000/api/recommend/S001` | JSON API — programmatic access |
| `http://127.0.0.1:5000/api/courses` | All courses as JSON |
| `http://127.0.0.1:5000/api/students` | All students as JSON |

---

## 📡 JSON API Example

**Request:**
```
GET http://127.0.0.1:5000/api/recommend/S001
```

**Response:**
```json
{
  "student": {
    "student_id": "S001",
    "name": "Arjun Sharma",
    "skill_level": "beginner",
    "performance_score": 72.5
  },
  "performance_tier": "medium",
  "message": "You're making great progress. Keep pushing forward!",
  "recommendations": [
    {
      "rank": 1,
      "course_id": "ML101",
      "title": "Machine Learning Fundamentals",
      "category": "AI/ML",
      "difficulty": "intermediate",
      "rating": 4.9,
      "duration_hrs": 40,
      "nlp_score": 0.891,
      "cf_score": 0.850,
      "final_score": 0.834,
      "reason": "Matches your interest in Machine Learning."
    }
  ]
}
```

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| **Flask** | Web framework — serves HTML pages and JSON API |
| **TensorFlow Recommenders** | Two-tower neural network for collaborative filtering |
| **SpaCy** | NLP — keyword extraction, semantic similarity, sentiment |
| **Pandas** | Data loading and manipulation |
| **NumPy** | Numerical computations |
| **Bootstrap 5** | Responsive, mobile-friendly UI |

---

## 🧠 How the Algorithm Works (Simple Explanation)

```
Student selects their profile
          │
          ▼
┌─────────────────────────┐
│  1. Filter courses      │  Remove already-completed courses
│     by skill level      │  Allow 1 level up for high performers
└──────────┬──────────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌──────────┐
│   NLP   │  │    CF    │
│  Score  │  │  Score   │
│ (SpaCy) │  │  (TFRS)  │
└────┬────┘  └────┬─────┘
     │             │
     └──────┬──────┘
            ▼
    Final Score = 0.40×NLP + 0.35×CF + 0.15×Popularity + 0.10×Performance
            │
            ▼
    Diversity Filter → max 2 courses per category
            │
            ▼
    Top-N Recommendations with personalised reasons
```

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|---------|
| `ModuleNotFoundError: No module named 'flask'` | Make sure venv is activated and run `pip install -r requirements.txt` |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | Run `python -m spacy download en_core_web_sm` |
| `Port 5000 already in use` | Change `PORT = 5000` to `PORT = 5001` in `config.py` |
| `TensorFlow not installed` | The system falls back to popularity-based recommendations automatically |
| Browser shows nothing | Make sure `python app.py` is still running in your terminal |

---

## 🤝 Connect with KKR GenAI Innovations

| Channel | Link |
|---------|------|
| 🌐 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) |
| 🐦 Twitter / X | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 Facebook | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 LinkedIn | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| 💬 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 📧 Email | info@kkrgenaiinnovations.com |

---

> **KKR GenAI Innovations** — *Empowering Tomorrow with AI-powered education.*
