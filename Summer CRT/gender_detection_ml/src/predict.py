import argparse
import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "gender_model.pkl")


def load_model(path: str):
    return joblib.load(path)


def predict(model, names):
    return model.predict(names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict gender from first names")
    parser.add_argument("names", nargs="+", help="One or more names to predict")
    args = parser.parse_args()

    model = load_model(MODEL_PATH)
    predictions = predict(model, args.names)

    for name, gender in zip(args.names, predictions):
        print(f"{name}: {gender}")


if __name__ == "__main__":
    main()
