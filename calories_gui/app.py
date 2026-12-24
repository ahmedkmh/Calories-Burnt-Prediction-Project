"""FIREFLOW: calories burnt prediction with the tuned SVR from the notebook.

Start:  python app.py      then open http://127.0.0.1:5000
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
model = joblib.load(BASE / "model" / "best_model.joblib")
scaler = joblib.load(BASE / "model" / "scaler.joblib")
columns = joblib.load(BASE / "model" / "feature_columns.joblib")
settings = json.loads((BASE / "model" / "settings.json").read_text(encoding="utf-8"))

# name used by the page -> column in the dataset
FIELDS = {"age": "Age", "height": "Height", "weight": "Weight",
          "duration": "Duration", "hr": "Heart_Rate", "temp": "Body_Temp"}
NUMERIC = list(FIELDS.values())

# Average error (MAE, kcal) on the test data, from the notebook: before and after tuning
COMPARISON = [
    ["SVR", 2.3376, 0.3023],
    ["XGBoost", 2.5749, 0.8059],
    ["LightGBM", 1.2834, 0.7944],
    ["Polynomial Regression", 2.2481, None],
    ["Decision Tree", 3.4147, 3.3477],
    ["Linear Regression", 8.4498, None],
]

app = Flask(__name__)


def read_inputs():
    """Returns the workout as {column: value}. Raises ValueError if something is wrong."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Send the workout as JSON.")
    if data.get("gender") not in ("male", "female"):
        raise ValueError("gender must be male or female.")
    workout = {"Gender_male": int(data["gender"] == "male")}
    for key, col in FIELDS.items():
        low, high = settings["ranges"][col]
        try:
            value = float(data.get(key))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number.") from None
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be from {low:g} to {high:g}.")
        workout[col] = value
    return workout


def predict_many(workouts):
    """Same steps as the notebook: limit outliers, scale, predict."""
    df = pd.DataFrame(workouts)
    for col in NUMERIC:
        df[col] = df[col].astype(float).clip(*settings["clip_limits"][col])
    df[NUMERIC] = scaler.transform(df[NUMERIC])
    return np.maximum(model.predict(df[columns]), 0)


@app.errorhandler(ValueError)
def bad_input(error):
    return jsonify(error=str(error)), 400


@app.get("/")
def index():
    return send_from_directory(BASE / "templates", "index.html")


@app.get("/info")
def info():
    keys = ["train_rows", "test_rows", "mae", "rmse", "r2", "average_calories",
            "usual", "importance", "examples"]
    return jsonify(
        model=f"{type(model).__name__} (tuned)",
        ranges={key: settings["ranges"][col] for key, col in FIELDS.items()},
        comparison=COMPARISON,
        **{k: settings[k] for k in keys},
    )


@app.post("/predict")
def predict():
    calories = float(predict_many([read_inputs()])[0])
    return jsonify(calories=calories, fat=calories / 7.7)  # about 7700 kcal per kg of body fat


@app.post("/explore")
def explore():
    """What the model predicts when one or two inputs change and the rest stay the same."""
    workout = read_inputs()
    ranges = settings["ranges"]
    minutes = np.linspace(*ranges["Duration"], 30)
    beats = np.linspace(*ranges["Heart_Rate"], 24)
    temps = np.linspace(*ranges["Body_Temp"], 45)

    surface = [{**workout, "Duration": m, "Heart_Rate": b} for b in beats for m in minutes]
    path = [{**workout, "Duration": m} for m in minutes]
    by_hr = [{**workout, "Heart_Rate": b} for b in beats]
    by_temp = [{**workout, "Body_Temp": t} for t in temps]
    z = predict_many(surface + path + by_hr + by_temp + [workout])

    parts = np.split(z, np.cumsum([len(surface), len(path), len(by_hr), len(by_temp)]))
    return jsonify(
        minutes=minutes.tolist(), beats=beats.tolist(), temps=temps.tolist(),
        surface=parts[0].reshape(len(beats), len(minutes)).tolist(),
        path=parts[1].tolist(), by_hr=parts[2].tolist(), by_temp=parts[3].tolist(),
        calories=float(parts[4][0]),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
