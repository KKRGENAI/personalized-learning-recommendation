"""
Configuration settings for Personalized Learning Recommendation System
KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import os

# ─── Company Branding ────────────────────────────────────────────────────────
COMPANY_NAME     = "KKR GenAI Innovations"
COMPANY_WEBSITE  = "https://kkrgenaiinnovations.com/"
COMPANY_EMAIL    = "info@kkrgenaiinnovations.com"
COMPANY_PHONE    = "+91 6300591685"
COMPANY_WHATSAPP = "+1 470-861-6312"

SOCIAL_LINKS = {
    "twitter"  : "https://x.com/kkr_genai_",
    "facebook" : "https://www.facebook.com/kkrgenaiinnovations",
    "instagram": "https://www.instagram.com/kkrgenaiinnovations/",
    "linkedin" : "https://www.linkedin.com/company/kkr-genai-innovations/about/",
}

# ─── Flask Settings ───────────────────────────────────────────────────────────
SECRET_KEY  = os.environ.get("SECRET_KEY", "kkrgenai-learning-secret-2024")
DEBUG       = os.environ.get("DEBUG", "True") == "True"
HOST        = "0.0.0.0"
PORT        = int(os.environ.get("PORT", 5000))

# ─── Data Paths ───────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data")
MODELS_DIR       = os.path.join(BASE_DIR, "saved_models")
STUDENTS_CSV     = os.path.join(DATA_DIR, "students.csv")
COURSES_CSV      = os.path.join(DATA_DIR, "courses.csv")
INTERACTIONS_CSV = os.path.join(DATA_DIR, "interactions.csv")
FEEDBACK_CSV     = os.path.join(DATA_DIR, "feedback.csv")

# ─── Recommendation Settings ─────────────────────────────────────────────────
TOP_N_RECOMMENDATIONS = 5       # Number of recommendations to show
MIN_RATING_THRESHOLD  = 3.5     # Minimum rating for a course to be recommended
EMBEDDING_DIM         = 32      # Embedding dimension for collaborative filtering
EPOCHS                = 10      # Training epochs for the recommendation model
BATCH_SIZE            = 64      # Batch size during model training
LEARNING_RATE         = 0.001   # Learning rate for Adam optimizer

# ─── NLP Settings ─────────────────────────────────────────────────────────────
SPACY_MODEL              = "en_core_web_sm"   # SpaCy language model
SIMILARITY_THRESHOLD     = 0.6               # Minimum cosine similarity score
MAX_KEYWORDS             = 10                # Max keywords to extract per student
SENTIMENT_POSITIVE_LABEL = "positive"
SENTIMENT_NEGATIVE_LABEL = "negative"

# ─── Difficulty Levels ────────────────────────────────────────────────────────
DIFFICULTY_ORDER = {"beginner": 1, "intermediate": 2, "advanced": 3}
