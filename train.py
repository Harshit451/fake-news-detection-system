import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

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
    combine_and_clean(t, b) for t, b in zip(data["title"], data["text"])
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
print("MODEL PERFORMANCE")
print("==============================")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nUpdated model and vectorizer saved successfully!")
