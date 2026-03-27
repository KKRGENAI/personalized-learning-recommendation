"""
Collaborative Filtering Model using TensorFlow Recommenders (TFRS).

What this does:
  - Learns "embeddings" (numerical fingerprints) for each student and course.
  - Students who rated similar courses get similar embeddings.
  - We then find courses whose embedding is close to the student's embedding.

KKR GenAI Innovations - https://kkrgenaiinnovations.com/
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs
from config import EMBEDDING_DIM, EPOCHS, BATCH_SIZE, LEARNING_RATE, MODELS_DIR


# ─── Step 1: Define the Retrieval Model ──────────────────────────────────────

class StudentTower(tf.keras.Model):
    """Embedding layer for students."""
    def __init__(self, student_ids, embedding_dim):
        super().__init__()
        self.embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=student_ids, mask_token=None),
            tf.keras.layers.Embedding(len(student_ids) + 1, embedding_dim),
        ])

    def call(self, student_id):
        return self.embedding(student_id)


class CourseTower(tf.keras.Model):
    """Embedding layer for courses."""
    def __init__(self, course_ids, embedding_dim):
        super().__init__()
        self.embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=course_ids, mask_token=None),
            tf.keras.layers.Embedding(len(course_ids) + 1, embedding_dim),
        ])

    def call(self, course_id):
        return self.embedding(course_id)


class LearningRecommenderModel(tfrs.Model):
    """
    Two-tower retrieval model:
      - One tower for the student.
      - One tower for the course.
      - Task: maximize similarity for courses a student has rated highly.
    """

    def __init__(self, student_ids, course_ids, courses_dataset, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.student_tower = StudentTower(student_ids, embedding_dim)
        self.course_tower  = CourseTower(course_ids, embedding_dim)

        # Retrieval task: rank all courses for a given student
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=courses_dataset.batch(128).map(self.course_tower)
            )
        )

    def compute_loss(self, features, training=False):
        student_emb = self.student_tower(features["student_id"])
        course_emb  = self.course_tower(features["course_id"])
        return self.task(student_emb, course_emb)


# ─── Step 2: Train the Model ─────────────────────────────────────────────────

def train_collaborative_filter(interactions: pd.DataFrame, courses: pd.DataFrame):
    """
    Train the two-tower retrieval model.

    Parameters
    ----------
    interactions : pd.DataFrame  (student_id, course_id, rating …)
    courses      : pd.DataFrame  (course_id, title …)

    Returns
    -------
    model   : trained LearningRecommenderModel
    index   : BruteForce retrieval index for serving predictions
    """
    # Filter interactions with positive ratings (≥ 4 = the student liked it)
    positive = interactions[interactions["rating"] >= 4].copy()

    student_ids = list(positive["student_id"].unique())
    course_ids  = list(courses["course_id"].unique())

    # Build a TF Dataset of (student_id, course_id) pairs
    tf_dataset = tf.data.Dataset.from_tensor_slices({
        "student_id": positive["student_id"].values,
        "course_id" : positive["course_id"].values,
    })

    # Dataset of all course ids (used inside the retrieval task)
    courses_dataset = tf.data.Dataset.from_tensor_slices(courses["course_id"].values)

    # Shuffle and batch
    train_ds = tf_dataset.shuffle(1000).batch(BATCH_SIZE).cache()

    # Build & compile the model
    model = LearningRecommenderModel(student_ids, course_ids, courses_dataset)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE))

    print("\n[KKR GenAI] Training Collaborative Filtering Model…")
    model.fit(train_ds, epochs=EPOCHS, verbose=1)

    # Build a brute-force retrieval index (fast look-up at inference time)
    index = tfrs.layers.factorized_top_k.BruteForce(model.student_tower)
    index.index_from_dataset(
        courses_dataset.batch(100).map(
            lambda cid: (cid, model.course_tower(cid))
        )
    )

    # Save the index
    os.makedirs(MODELS_DIR, exist_ok=True)
    tf.saved_model.save(index, os.path.join(MODELS_DIR, "retrieval_index"))
    print("[KKR GenAI] Model saved to saved_models/retrieval_index")

    return model, index


# ─── Step 3: Get Recommendations ─────────────────────────────────────────────

def get_cf_recommendations(student_id: str, index, top_n: int = 5) -> list:
    """
    Use the trained index to retrieve the top-N courses for a student.

    Parameters
    ----------
    student_id : str      e.g. "S001"
    index      : BruteForce retrieval index (from train_collaborative_filter)
    top_n      : int      number of courses to return

    Returns
    -------
    list of course_id strings
    """
    _, course_ids = index(tf.constant([student_id]))
    top_courses = [cid.decode("utf-8") for cid in course_ids[0, :top_n].numpy()]
    return top_courses


# ─── Step 4: Fallback (no TF Recommenders) ───────────────────────────────────

def popularity_based_fallback(
    interactions: pd.DataFrame,
    completed_ids: list,
    top_n: int = 5,
) -> list:
    """
    Simple popularity-based fallback: return the most-rated courses
    that the student hasn't already completed.
    Used when the collaborative filter has no history for a new student.
    """
    popular = (
        interactions[interactions["rating"] >= 4]
        .groupby("course_id")["rating"]
        .count()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"rating": "count"})
    )
    recommendations = [
        cid for cid in popular["course_id"] if cid not in completed_ids
    ]
    return recommendations[:top_n]
