import re
import pandas as pd
import numpy as np
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import normalize

# ======================================================
# Load Dataset
# ======================================================

CSV_PATH = "../dataset/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(CSV_PATH)

df = df.dropna(subset=["instruction", "intent"])


# ======================================================
# Strip Bitext Template Placeholders
# ======================================================
#
# Bitext's instruction text contains literal template tokens like
# "{{Order Number}}", "{{Email}}", "{{Person Name}}" — these are
# slot-filling placeholders meant to represent where a real value
# would go, not text a real user would ever type. Left in place,
# the classifier learns to associate the literal "{{...}}" pattern
# with certain intents (e.g. track_order, since most of its examples
# contain "{{Order Number}}"), which real user queries never contain
# — causing confident misclassification on realistic phrasing that
# doesn't happen to mention an ID. Stripping them makes training
# text match what users actually type.

def clean_text(text):
    text = re.sub(r'\{\{.*?\}\}', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


df["instruction"] = df["instruction"].apply(clean_text)

queries = df["instruction"].tolist()
labels = df["intent"].tolist()

print(f"Loaded {len(queries)} labeled queries across {len(set(labels))} intents.\n")

# ======================================================
# Load Embedding Model
# ======================================================

print("Loading SentenceTransformer...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.\n")

# ======================================================
# Encode All Queries
# ======================================================

print("Encoding queries (this may take a few minutes)...")
embeddings = model.encode(
    queries,
    convert_to_numpy=True,
    show_progress_bar=True,
    batch_size=64
)

# Unit-normalize, consistent with the rest of the pipeline (cosine
# geometry rather than raw embedding scale).
embeddings = normalize(embeddings)

# ======================================================
# Train / Test Split
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    embeddings,
    labels,
    test_size=0.15,
    random_state=42,
    stratify=labels
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size : {len(X_test)}\n")

# ======================================================
# Train Classifier
# ======================================================

print("Training logistic regression classifier...")

clf = LogisticRegression(
    max_iter=2000,
    C=1.0
)

clf.fit(X_train, y_train)

# ======================================================
# Evaluate
# ======================================================

print("\nEvaluating on held-out test set...\n")

y_pred = clf.predict(X_test)

print(f"Overall test accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("=" * 60)
print("Per-intent report (watch track_order / cancel_order / change_order)")
print("=" * 60)
print(classification_report(y_test, y_pred))

# ======================================================
# Save
# ======================================================

joblib.dump(clf, "intent_classifier.joblib")

print("=" * 60)
print("Saved intent_classifier.joblib")
print("=" * 60)