import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


BASIC_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "while",
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "as",
    "by",
    "at",
    "from",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "you",
    "your",
    "we",
    "our",
    "they",
    "their",
    "he",
    "his",
    "she",
    "her",
    "them",
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "not",
    "no",
    "do",
    "does",
    "did",
    "doing",
    "can",
    "could",
    "should",
    "would",
    "will",
    "just",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    words = [w for w in words if w not in BASIC_STOPWORDS]
    return " ".join(words)


def main():
    df_fake = pd.read_csv("data/Fake.csv")
    df_fake["label"] = 0
    df_real = pd.read_csv("data/True.csv")
    df_real["label"] = 1

    df = pd.concat([df_fake, df_real], ignore_index=True)
    df = df[["title", "text", "label"]]
    df["text_clean"] = df["text"].apply(clean_text)

    X = df["text_clean"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM (LinearSVC)": LinearSVC(),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="binary", pos_label=1
        )

        rows.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision (Real=1)": round(prec, 4),
                "Recall (Real=1)": round(rec, 4),
                "F1 (Real=1)": round(f1, 4),
            }
        )

    results = pd.DataFrame(rows).sort_values(by="Accuracy", ascending=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
