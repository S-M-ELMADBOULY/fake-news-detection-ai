import nltk
from src.models.train import train_pipeline


def main():
    nltk.download("stopwords")
    acc, report, cm = train_pipeline()

    print("Training finished ✅")
    print("Accuracy:", acc)
    print("\nClassification Report:\n", report)
    print("\nConfusion Matrix:\n", cm)


if __name__ == "__main__":
    main()
