"""Train the second model, with source words and topic words removed.

All steps are the same as train.py. The only difference is that the words in
SOURCE_WORDS and TOPIC_WORDS are deleted from the text before the TF-IDF step.
The files are saved with the _stripped suffix, so the first model is untouched.
"""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from preprocessing import SOURCE_WORDS, TOPIC_WORDS, combine_and_clean, remove_words


REMOVE = SOURCE_WORDS + TOPIC_WORDS


fake_news = pd.read_csv("dataset/Fake.csv")
true_news = pd.read_csv("dataset/True.csv")

fake_news["label"] = 0
true_news["label"] = 1

data = pd.concat([fake_news, true_news], ignore_index=True)

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

data = data.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)

# Clean the text, then delete the source words and the topic words
data["content"] = [
    remove_words(combine_and_clean(title, body), REMOVE)
    for title, body in zip(data["title"], data["text"])
]

data = data[data["content"].str.split().str.len() >= 10].reset_index(drop=True)

print("Total clean records:", len(data))
print(data["label"].value_counts())

X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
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

y_pred = model.predict(X_test_tfidf)

print("\n==============================")
print("STRIPPED MODEL PERFORMANCE")
print("==============================")
print(f"Removed {len(REMOVE)} words before the TF-IDF step.")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/fake_news_model_stripped.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer_stripped.pkl")

print("\nStripped model and vectorizer saved successfully!")
