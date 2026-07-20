import json
from collections import defaultdict

with open("metadata.json") as f:
    documents = json.load(f)

coverage = defaultdict(lambda: {"policy": 0, "bitext": 0})

for doc in documents:
    intent = doc.get("intent", "MISSING_INTENT_FIELD")
    source = doc.get("source", "MISSING_SOURCE_FIELD")
    if source in ("policy", "bitext"):
        coverage[intent][source] += 1
    else:
        coverage[intent][source] = coverage[intent].get(source, 0) + 1

print(f"{'intent':30s} {'policy':>8s} {'bitext':>8s}")
print("-" * 50)

missing_policy = []

for intent in sorted(coverage.keys()):
    counts = coverage[intent]
    p = counts.get("policy", 0)
    b = counts.get("bitext", 0)
    print(f"{intent:30s} {p:>8d} {b:>8d}")
    if p == 0:
        missing_policy.append(intent)

print("\n" + "=" * 50)
print(f"Total documents: {len(documents)}")
print(f"Total intents represented: {len(coverage)}")

if missing_policy:
    print(f"\nIntents with ZERO policy docs ({len(missing_policy)}):")
    for intent in missing_policy:
        print(f"  - {intent}")
else:
    print("\nEvery intent has at least one policy doc.")