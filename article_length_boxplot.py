"""Create article_length_boxplot.png.

The box plot compares the word count of fake and real articles.
The word count is title words plus body words in the raw data.
"""

import matplotlib.pyplot as plt
import pandas as pd


fake = pd.read_csv("dataset/Fake.csv", usecols=["title", "text"])
true = pd.read_csv("dataset/True.csv", usecols=["title", "text"])


def word_counts(df: pd.DataFrame) -> pd.Series:
    title = df["title"].fillna("")
    body = df["text"].fillna("")
    return (title + " " + body).str.split().str.len()


fake_words = word_counts(fake)
true_words = word_counts(true)

print("Fake articles:", len(fake_words), "median words:", int(fake_words.median()))
print("Real articles:", len(true_words), "median words:", int(true_words.median()))

fig, ax = plt.subplots(figsize=(8, 5))

# Black background
fig.patch.set_facecolor("black")
ax.set_facecolor("black")

box = ax.boxplot(
    [fake_words, true_words],
    tick_labels=["Fake News", "Real News"],
    widths=0.45,
    patch_artist=True,
    medianprops={"color": "white", "linewidth": 2},
    whiskerprops={"color": "white"},
    capprops={"color": "white"},
    flierprops={
        "marker": "o",
        "markerfacecolor": "white",
        "markeredgecolor": "white",
        "markersize": 3,
        "alpha": 0.3,
    },
)

for patch in box["boxes"]:
    patch.set_facecolor("#4DA6FF")
    patch.set_edgecolor("white")

# Title and labels
ax.set_title(
    "Article Length Comparison",
    color="white",
    fontsize=16,
    fontweight="bold",
    pad=15,
)
ax.set_xlabel("News Type", color="white", fontsize=12)
ax.set_ylabel("Number of Words", color="white", fontsize=12)

# Tick labels
ax.tick_params(axis="x", colors="white", labelsize=11)
ax.tick_params(axis="y", colors="white", labelsize=11)

# Grid
ax.grid(axis="y", linestyle="--", alpha=0.25, color="white")

# Borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("white")
ax.spines["bottom"].set_color("white")

# Leave room above the longest whisker
ax.set_ylim(0, max(fake_words.max(), true_words.max()) * 1.1)

plt.tight_layout()

plt.savefig(
    "article_length_boxplot.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="black",
)

plt.show()
