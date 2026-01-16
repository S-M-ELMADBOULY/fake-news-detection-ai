import os
import joblib
import pandas as pd

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data.load_data import load_dataset
from src.preprocessing.text_cleaning import clean_text


def train_pipeline(
    fake_csv: str = "data/Fake.csv",
    true_csv: str = "data/True.csv",
    out_dir: str = "models_saved",
):
    df = load_dataset(fake_csv, true_csv)

    stop_words = set(stopwords.words("english"))
    df["text_clean"] = df["text"].apply(lambda t: clean_text(t, stop_words))

    X = df["text_clean"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "fake_news_model.pkl"))
    joblib.dump(vectorizer, os.path.join(out_dir, "tfidf_vectorizer.pkl"))

    return acc, report, cm
