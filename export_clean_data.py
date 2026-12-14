"""Export the cleaned data that train.py uses into two CSV files.

The steps here match train.py:
1. Combine Fake.csv and True.csv.
2. Remove duplicate title + text rows.
3. Combine title and body, then apply clean_text.
4. Drop rows with fewer than 10 words.
5. Split by label and save one file per class.
"""

import pandas as pd

from preprocessing import combine_and_clean


fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true], ignore_index=True)

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# Duplicate removal must happen before the label split,
# because train.py also removes duplicates on the combined data.
data = data.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)

data["content"] = [
    combine_and_clean(title, body)
    for title, body in zip(data["title"], data["text"])
]

data = data[data["content"].str.split().str.len() >= 10].reset_index(drop=True)

fake_clean = data[data["label"] == 0][["content"]].reset_index(drop=True)
true_clean = data[data["label"] == 1][["content"]].reset_index(drop=True)

fake_clean.to_csv("dataset/fake_only_content.csv", index=False)
true_clean.to_csv("dataset/true_only_content.csv", index=False)

print("Saved dataset/fake_only_content.csv:", len(fake_clean), "rows")
print("Saved dataset/true_only_content.csv:", len(true_clean), "rows")
print("Total rows:", len(data))
