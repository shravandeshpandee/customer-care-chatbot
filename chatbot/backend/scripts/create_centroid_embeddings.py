import pandas as pd
import numpy as np
import json

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

# ======================================================
# Load Dataset
# ======================================================

CSV_PATH = "../dataset/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(CSV_PATH)

# ======================================================
# Load Embedding Model
# ======================================================

print("Loading SentenceTransformer...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded.\n")

# ======================================================
# Storage
# ======================================================

all_centroids = []
centroid_labels = []

# ======================================================
# Build Multi-Centroid Embeddings
# ======================================================

for intent in sorted(df["intent"].unique()):

    print(f"Processing : {intent}")

    queries = (
        df[df["intent"] == intent]["instruction"]
        .dropna()
        .tolist()
    )

    # Encode all queries
    embeddings = model.encode(
        queries,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Normalize embeddings
    embeddings = normalize(embeddings)

    n = len(queries)

    # -----------------------------
    # Dynamic cluster selection
    # -----------------------------

    if n < 300:
        k = 3
    elif n < 700:
        k = 4
    else:
        k = 5

    k = min(k, len(queries))

    print(f"Queries : {n}")
    print(f"Clusters: {k}")

    # -----------------------------
    # KMeans
    # -----------------------------

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(embeddings)

    centroids = kmeans.cluster_centers_

    # Normalize centroid vectors
    centroids = normalize(centroids)

    # Save each centroid separately
    for centroid in centroids:
        all_centroids.append(centroid.astype(np.float32))
        centroid_labels.append(intent)

    print()

# ======================================================
# Save
# ======================================================

all_centroids = np.array(all_centroids)

np.save("intent_centroids.npy", all_centroids)

with open("centroid_labels.json", "w") as f:
    json.dump(centroid_labels, f, indent=4)

print("=" * 50)
print("Finished Successfully")
print("=" * 50)

print("Centroid Shape :", all_centroids.shape)
print("Labels :", len(centroid_labels))