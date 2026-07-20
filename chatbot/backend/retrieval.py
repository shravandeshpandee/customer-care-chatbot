import faiss
import json
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer

import os
os.environ["HF_HUB_OFFLINE"] = "1"

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("faiss_index.bin")

with open("metadata.json") as f:
    documents = json.load(f)

# ======================================================
# Build Per-Intent / Per-Source Partitions (one-time, at startup)
# ======================================================
#
# Instead of searching the entire ~27K-document FAISS index on every
# request and then discarding everything that doesn't match the
# detected intent (which can miss rare docs — e.g. only 3 policy
# docs per intent among 27K total), we reconstruct every vector out
# of the index once, group them by (intent, source), and store each
# group as its own small numpy matrix. At query time we only ever
# compare against the handful-to-thousand vectors that could
# possibly be relevant, which is both correct and fast.

print("Building per-intent retrieval partitions...")

# Some FAISS index types (e.g. IVF) need an explicit direct map
# before individual vectors can be reconstructed. Flat indices
# don't need this, so we call it defensively and ignore failure.
try:
    index.make_direct_map()
except Exception:
    pass

_dim = index.d
_all_vectors = np.zeros((index.ntotal, _dim), dtype="float32")

for i in range(index.ntotal):
    _all_vectors[i] = index.reconstruct(i)

# Ensure everything is unit-normalized so a plain dot product gives
# cosine similarity, regardless of how the original index was built.
faiss.normalize_L2(_all_vectors)

_partitions = defaultdict(lambda: defaultdict(lambda: {"vectors": [], "docs": []}))

for i, doc in enumerate(documents):
    intent = doc.get("intent")
    source = doc.get("source")

    if source not in ("policy", "bitext"):
        continue

    _partitions[intent][source]["vectors"].append(_all_vectors[i])
    _partitions[intent][source]["docs"].append(doc)

for intent, sources in _partitions.items():
    for source, data in sources.items():
        data["vectors"] = np.vstack(data["vectors"]).astype("float32")

print(f"Partitions built for {len(_partitions)} intents.")


# ======================================================
# Search
# ======================================================

def _top_matches(intent, source, q_vec, target):
    data = _partitions.get(intent, {}).get(source)

    if not data or len(data["docs"]) == 0:
        return []

    scores = data["vectors"] @ q_vec
    top_idx = np.argsort(scores)[::-1][:target]

    return [data["docs"][i] for i in top_idx]


def search(query, intent, policy_target=2, bitext_target=2):
    q_embedding = model.encode([query]).astype("float32")
    faiss.normalize_L2(q_embedding)
    q_vec = q_embedding[0]

    policy_docs = _top_matches(intent, "policy", q_vec, policy_target)
    bitext_docs = _top_matches(intent, "bitext", q_vec, bitext_target)

    return policy_docs + bitext_docs