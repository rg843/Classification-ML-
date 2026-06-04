import os
from flask import Flask, render_template, request
import joblib

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model", "gender_model.pkl")

app = Flask(__name__)


def load_model(path: str):
    return joblib.load(path)


model = load_model(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    names = ""

    if request.method == "POST":
        names = request.form.get("names", "").strip()
        if names:
            inputs = [name.strip() for name in names.split(",") if name.strip()]
            if inputs:
                prediction = list(zip(inputs, model.predict(inputs)))

    return render_template("index.html", prediction=prediction, names=names)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
