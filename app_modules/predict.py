"""
Loading the three trained pipelines and combining their predictions.

Used by the chatbot app and by train_models.py (for the majority-vote
evaluation), so both use the same voting rule.
"""

import json
import os
from collections import Counter

import joblib

from app_modules.text_processing import preprocess

# Display name -> saved file. Order is the order shown in the chatbot.
MODEL_FILES = {
    "Bag of Words": "bow_multinomial_nb.joblib",
    "TF-IDF": "tfidf_multinomial_nb.joblib",
    "Naive Bayes (Bernoulli)": "bernoulli_nb.joblib",
}

LOW_CONFIDENCE = 0.60


def load_models(model_dir="models"):
    models = {}
    for name, filename in MODEL_FILES.items():
        path = os.path.join(model_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run `python train_models.py` first."
            )
        models[name] = joblib.load(path)
    return models


def load_model_info(model_dir="models"):
    path = os.path.join(model_dir, "model_info.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def majority_vote(predictions):
    """
    predictions: list of (label, confidence) from the three models.
    Majority label wins. If all three disagree, the most confident model wins.
    """
    counts = Counter(label for label, _ in predictions)
    label, votes = counts.most_common(1)[0]
    if votes >= 2:
        return label, votes
    best = max(predictions, key=lambda p: p[1])
    return best[0], 1


def predict_review(text, models):
    """Run one review through all three models."""
    processed = preprocess(text)
    results = []
    for name, pipe in models.items():
        proba = pipe.predict_proba([processed])[0]
        classes = list(pipe.classes_)
        best = int(proba.argmax())
        results.append({
            "model": name,
            "label": classes[best],
            "confidence": float(proba[best]),
            "probabilities": {c: float(p) for c, p in zip(classes, proba)},
        })
    final, votes = majority_vote([(r["label"], r["confidence"]) for r in results])
    return {
        "processed_text": processed,
        "results": results,
        "final_label": final,
        "votes": votes,
    }
