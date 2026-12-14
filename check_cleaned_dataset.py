"""Print the row counts of the cleaned data.

The steps match train.py: remove duplicates on title + text first, then
combine and clean the text, then drop rows with fewer than 10 words.
"""

import pandas as pd

from preprocessing import combine_and_clean


fake_df = pd.read_csv("dataset/Fake.csv")
true_df = pd.read_csv("dataset/True.csv")

fake_df["label"] = 0
true_df["label"] = 1

df = pd.concat([fake_df, true_df], ignore_index=True)
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# Remove duplicates the same way train.py does
print("Rows before duplicate removal:", len(df))
df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
print("Rows after duplicate removal:", len(df))

df["content"] = [
    combine_and_clean(title, text)
    for title, text in zip(df["title"], df["text"])
]

df = df[df["content"].str.split().str.len() >= 10].reset_index(drop=True)

print("Final total:", len(df))
print("Real (1):", (df["label"] == 1).sum())
print("Fake (0):", (df["label"] == 0).sum())
