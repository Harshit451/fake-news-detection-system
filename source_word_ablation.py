"""Measure how much of the accuracy comes from source (publisher) words.

Three runs with the same data, split and settings as train.py:
1. Baseline: no change.
2. No "reuters": remove the word reuters from every text.
3. No source words: remove a list of publisher names and website boilerplate.

Nothing is saved. The model files on disk stay the same.
"""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from preprocessing import (
    SOURCE_WORDS,
    TOPIC_WORDS as TOPIC,
    combine_and_clean,
)


def load_data() -> pd.DataFrame:
    fake = pd.read_csv("dataset/Fake.csv")
    true = pd.read_csv("dataset/True.csv")
    fake["label"] = 0
    true["label"] = 1

    data = pd.concat([fake, true], ignore_index=True)
    data["title"] = data["title"].fillna("")
    data["text"] = data["text"].fillna("")
    data = data.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
    data["content"] = [
        combine_and_clean(title, body)
        for title, body in zip(data["title"], data["text"])
    ]
    data = data[data["content"].str.split().str.len() >= 10].reset_index(drop=True)
    return data


def strip_words(text: str, words) -> str:
    pattern = r"\b(?:" + "|".join(words) + r")\b"
    return re.sub(pattern, " ", text)


def prepare(content, labels, words=None):
    """Remove the words, then apply the same 10-word rule as train.py."""
    if words:
        content = content.map(lambda t: strip_words(t, words))
    keep = content.str.split().str.len() >= 10
    return content[keep].reset_index(drop=True), labels[keep].reset_index(drop=True)


def run(content, labels, name: str) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        content, labels, test_size=0.2, random_state=42, stratify=labels
    )
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        min_df=3,
        ngram_range=(1, 2),
        max_features=20000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=2.0)
    model.fit(X_train_tfidf, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test_tfidf))
    print(
        f"{name:28s} accuracy {accuracy * 100:6.2f} %   "
        f"rows {len(content)}   features {X_train_tfidf.shape[1]}"
    )
    return {"name": name, "accuracy": accuracy, "model": model, "vectorizer": vectorizer}


def main():
    data = load_data()
    content = data["content"]
    labels = data["label"]
    print("rows:", len(data))
    print()

    # How often each source word appears
    print("Share of articles that contain the word (fake / real):")
    for word in ["reuters", "featured", "video", "image", "via", "twitter", "ap"]:
        pattern = r"\b" + word + r"\b"
        fake_share = content[labels == 0].str.contains(pattern).mean()
        real_share = content[labels == 1].str.contains(pattern).mean()
        print(f"  {word:10s} fake {fake_share:6.1%}   real {real_share:6.1%}")
    print()

    baseline = run(*prepare(content, labels), "Baseline")

    no_reuters = run(*prepare(content, labels, ["reuters"]), "No 'reuters'")

    no_source = run(*prepare(content, labels, SOURCE_WORDS), "No source words")

    no_topic = run(
        *prepare(content, labels, SOURCE_WORDS + TOPIC),
        "No source + no topic words",
    )

    print()
    print("Drop in accuracy:")
    print(f"  removing 'reuters'     {baseline['accuracy'] * 100 - no_reuters['accuracy'] * 100:+.2f} points")
    print(f"  removing all source words {baseline['accuracy'] * 100 - no_source['accuracy'] * 100:+.2f} points")
    print(f"  removing source + topic words {baseline['accuracy'] * 100 - no_topic['accuracy'] * 100:+.2f} points")

    # Which features carry the most weight in the baseline model
    vectorizer = baseline["vectorizer"]
    model = baseline["model"]
    names = np.array(vectorizer.get_feature_names_out())
    coef = model.coef_[0]

    print()
    print("15 strongest features in the baseline model (positive = real, negative = fake):")
    order = np.argsort(-np.abs(coef))[:15]
    for i in order:
        print(f"  {names[i]:28s} {coef[i]:+.3f}")

    # Weight that the source words get
    def has_source_word(feature: str) -> bool:
        return any(token in SOURCE_WORDS for token in feature.split())

    mask = np.array([has_source_word(f) for f in names])
    total_weight = np.abs(coef).sum()
    source_weight = np.abs(coef[mask]).sum()
    print()
    print(f"Source-word features: {mask.sum()} of {len(names)}")
    print(f"Share of total model weight on source words: {source_weight / total_weight:.1%}")


if __name__ == "__main__":
    main()
