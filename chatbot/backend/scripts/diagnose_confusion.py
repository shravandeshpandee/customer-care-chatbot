import pandas as pd

CSV_PATH = "../dataset/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"

df = pd.read_csv(CSV_PATH)

# Look for "where is" style phrasing inside place_order examples —
# if any of these exist, the dataset itself may have some mislabeled
# or overlapping examples for these two intents.
where_is_in_place_order = df[
    (df["intent"] == "place_order") &
    (df["instruction"].str.contains("where is|track|status", case=False, na=False))
]

print(f"place_order examples that sound like tracking/status queries: {len(where_is_in_place_order)}")
if len(where_is_in_place_order) > 0:
    print(where_is_in_place_order["instruction"].head(10).to_string())

print()

# Sample what place_order queries typically actually look like
print("Random sample of place_order instructions:")
print(df[df["intent"] == "place_order"]["instruction"].sample(10, random_state=1).to_string())

print()

# Sample what track_order queries typically actually look like
print("Random sample of track_order instructions:")
print(df[df["intent"] == "track_order"]["instruction"].sample(10, random_state=1).to_string())

print()

# Check for near-exact duplicates / very similar phrasing across the
# whole dataset (crude check: exact duplicate instructions after
# lowercasing) — high numbers here support the "templated data
# inflates random-split accuracy" theory.
normalized = df["instruction"].str.lower().str.strip()
dup_count = normalized.duplicated().sum()
print(f"Exact duplicate instructions (after lowercasing): {dup_count} out of {len(df)}")