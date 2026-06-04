import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "gender_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "gender_model.pkl")


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("vectorizer", CountVectorizer(analyzer="char", ngram_range=(2, 4))),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def main() -> None:
    df = load_dataset(DATA_PATH)
    X = df["name"]
    y = df["gender"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
