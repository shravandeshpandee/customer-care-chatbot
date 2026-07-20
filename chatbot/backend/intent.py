import os
os.environ["HF_HUB_OFFLINE"] = "1"

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

# ======================================================
# Load Model + Classifier
# ======================================================

model = SentenceTransformer("all-MiniLM-L6-v2")

clf = joblib.load("scripts/intent_classifier.joblib")


# ======================================================
# Intent Prediction
# ======================================================
#
# Same return signature as the old centroid-voting version —
# (best_intent, confidence, intent_scores) — so main.py doesn't
# need any changes. Confidence here is a genuine class probability
# from the classifier rather than a normalized vote-sum, so the
# UNKNOWN_INTENT_THRESHOLD / TOPIC_SWITCH_THRESHOLD values in
# main.py will likely need to be re-tuned against real numbers.

def predict_intent(query):

    q_emb = model.encode([query]).astype("float32")
    q_emb = normalize(q_emb)

    probs = clf.predict_proba(q_emb)[0]
    classes = clf.classes_

    order = np.argsort(probs)[::-1]

    intent_scores = [
        {"intent": classes[i], "score": round(float(probs[i]), 4)}
        for i in order
    ]

    best_intent = classes[order[0]]
    confidence = float(probs[order[0]])

    return best_intent, confidence, intent_scores