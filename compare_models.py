"""Train several algorithms on the same features and compare them.

Every model uses the same cleaned data, the same TF-IDF features and the same
80/20 split with random_state=42, so the numbers can be compared.
Nothing is saved. The app keeps using the Logistic Regression model.
"""

import time

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocessing import combine_and_clean


fake_news = pd.read_csv("dataset/Fake.csv")
true_news = pd.read_csv("dataset/True.csv")

fake_news["label"] = 0
true_news["label"] = 1

data = pd.concat([fake_news, true_news], ignore_index=True)
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")
data = data.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
data["content"] = [
    combine_and_clean(title, body) for title, body in zip(data["title"], data["text"])
]
data = data[data["content"].str.split().str.len() >= 10].reset_index(drop=True)

print("Rows:", len(data))

X_train, X_test, y_train, y_test = train_test_split(
    data["content"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=3,
    ngram_range=(1, 2),
    max_features=20000,
)

start = time.time()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("TF-IDF ready in", round(time.time() - start, 1), "s, features:", X_train_tfidf.shape[1])

models = [
    ("Logistic Regression (C=2.0)", LogisticRegression(max_iter=1000, C=2.0)),
    ("Multinomial Naive Bayes", MultinomialNB()),
    ("Linear SVC", LinearSVC()),
    ("SGD Classifier (hinge)", SGDClassifier(loss="hinge", max_iter=1000, random_state=42)),
    (
        "Passive Aggressive (SGD)",
        SGDClassifier(
            loss="hinge",
            penalty=None,
            learning_rate="pa1",
            eta0=1.0,
            max_iter=1000,
            random_state=42,
        ),
    ),
    ("Decision Tree", DecisionTreeClassifier(random_state=42)),
    ("Random Forest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
]

rows = []

for name, model in models:
    fit_start = time.time()
    model.fit(X_train_tfidf, y_train)
    fit_seconds = time.time() - fit_start

    y_pred = model.predict(X_test_tfidf)

    rows.append(
        {
            "Model": name,
            "Accuracy %": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Fake precision": round(precision_score(y_test, y_pred, pos_label=0), 3),
            "Fake recall": round(recall_score(y_test, y_pred, pos_label=0), 3),
            "Fake F1": round(f1_score(y_test, y_pred, pos_label=0), 3),
            "Real precision": round(precision_score(y_test, y_pred, pos_label=1), 3),
            "Real recall": round(recall_score(y_test, y_pred, pos_label=1), 3),
            "Real F1": round(f1_score(y_test, y_pred, pos_label=1), 3),
            "Macro F1": round(f1_score(y_test, y_pred, average="macro"), 3),
            "Train time s": round(fit_seconds, 1),
        }
    )
    print(f"{name:30s} done in {fit_seconds:6.1f} s   accuracy {rows[-1]['Accuracy %']:5.2f} %")

results = pd.DataFrame(rows)

print()
print("=== Model comparison (same TF-IDF features, same 80/20 split) ===")
print(results.to_string(index=False))

results.to_csv("model_comparison.csv", index=False)
print()
print("Saved model_comparison.csv")
