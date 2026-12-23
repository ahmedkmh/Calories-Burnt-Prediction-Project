"""Calories burnt prediction website.

Start it with:   python app.py
Then open:       http://127.0.0.1:5000
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_DIR = Path(__file__).resolve().parent / "model"

model = joblib.load(MODEL_DIR / "best_model.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")
columns = joblib.load(MODEL_DIR / "feature_columns.joblib")
settings = json.loads((MODEL_DIR / "settings.json").read_text(encoding="utf-8"))

NUMERIC = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

# label, unit, lowest and highest value the form accepts, slider step
FIELDS = {
    "Age": ("Age", "years", 10, 100, 1),
    "Height": ("Height", "cm", 100, 250, 1),
    "Weight": ("Weight", "kg", 25, 250, 1),
    "Duration": ("Duration", "min", 1, 180, 1),
    "Heart_Rate": ("Heart rate", "bpm", 40, 220, 1),
    "Body_Temp": ("Body temperature", "°C", 35, 43, 0.1),
}

# Test scores from the notebook: (MAE before tuning, MAE after, R2 of the final version)
MODEL_COMPARISON = [
    ("SVR", 2.3376, 0.3023, 0.99996),
    ("XGBoost", 2.5749, 0.8059, 0.9997),
    ("LightGBM", 1.2834, 0.7944, 0.9997),
    ("Polynomial Regression", 2.2481, None, 0.9977),
    ("Decision Tree", 3.4147, 3.3477, 0.9936),
    ("Linear Regression", 8.4498, None, 0.9673),
]

app = Flask(__name__)


def read_input(data):
    """Check the form. Returns (values, errors)."""
    values, errors = {}, {}
    gender = str(data.get("Gender") or "").strip().lower()
    if gender in ("male", "female"):
        values["Gender"] = gender
    else:
        errors["Gender"] = "Choose male or female."

    for name, (label, unit, low, high, _) in FIELDS.items():
        try:
            number = float(data.get(name))
        except (TypeError, ValueError):
            errors[name] = f"Enter a number in {unit}."
            continue
        if not math.isfinite(number) or not low <= number <= high:
            errors[name] = f"Enter a value from {low} to {high} {unit}."
        else:
            values[name] = number
    return values, errors


def predict(values):
    """Same steps as the notebook: limit outliers, scale, encode gender, predict."""
    row = pd.DataFrame([[values[c] for c in NUMERIC]], columns=NUMERIC, dtype=float)
    for col in NUMERIC:
        row[col] = row[col].clip(*settings["clip_limits"][col])
    row[NUMERIC] = scaler.transform(row[NUMERIC])
    row["Gender_male"] = 1 if values["Gender"] == "male" else 0
    return max(0.0, float(model.predict(row[columns])[0]))


def find_warnings(values):
    """Tell the user when the model is guessing outside what it learned from."""
    warnings = []
    for name, (label, unit, *_) in FIELDS.items():
        low, high = settings["seen_range"][name]
        if low <= values[name] <= high:
            continue
        text = f"{label}: the model only learned from {low:g} to {high:g} {unit}."
        if name == "Duration" and values[name] > high:
            text += " For longer workouts this estimate is probably too low."
        warnings.append(text)

    minutes = str(round(values["Duration"]))
    for name, (low, high) in settings["usual_for_duration"].get(minutes, {}).items():
        seen_low, seen_high = settings["seen_range"][name]
        if seen_low <= values[name] <= seen_high and not low <= values[name] <= high:
            label, unit = FIELDS[name][:2]
            warnings.append(
                f"{label}: {values[name]:g} {unit} is unusual for {minutes} min. "
                f"Workouts that long had {low:g} to {high:g} {unit}."
            )
    return warnings


@app.get("/")
def home():
    page_data = {
        "seen": settings["seen_range"],
        "usual": settings["usual_for_duration"],
        "counts": settings["calorie_counts"],
        "examples": settings["examples"],
    }
    return render_template(
        "index.html",
        fields=FIELDS,
        seen=settings["seen_range"],
        rows=settings["rows"],
        scores=settings["scores"],
        comparison=MODEL_COMPARISON,
        largest_error=max(m[1] for m in MODEL_COMPARISON),
        page_data=page_data,
    )


@app.post("/predict")
def predict_route():
    data = request.get_json(silent=True)
    values, errors = read_input(data if isinstance(data, dict) else {})
    if errors:
        return jsonify(errors=errors), 400
    calories = predict(values)
    counts = settings["calorie_counts"]
    below = sum(n for kcal, n in enumerate(counts) if kcal < calories)
    return jsonify(
        calories=round(calories, 1),
        percent_below=round(100 * below / sum(counts)),
        warnings=find_warnings(values),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
