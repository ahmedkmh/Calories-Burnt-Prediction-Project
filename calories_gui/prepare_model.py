"""Collects everything the website needs into the "model" folder.

Run it again whenever the notebook is re-run and saves a new model:
    python prepare_model.py

It expects these files in the main project folder (one level up):
    calories.csv, best_model.joblib, scaler.joblib, feature_columns.joblib
"""
import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "model"
OUT.mkdir(exist_ok=True)

NUMERIC = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

# 1. Copy the files that the notebook saved
for name in ["best_model.joblib", "scaler.joblib", "feature_columns.joblib"]:
    shutil.copyfile(PROJECT / name, OUT / name)
model = joblib.load(OUT / "best_model.joblib")
scaler = joblib.load(OUT / "scaler.joblib")
columns = joblib.load(OUT / "feature_columns.joblib")

# 2. Same cleaning as the notebook
df = pd.read_csv(PROJECT / "calories.csv").drop_duplicates().dropna()
df["Gender"] = df["Gender"].str.strip().str.lower()
raw = df.copy()

# 3. Outlier limits (the notebook uses them but does not save them)
clip_limits = {}
for col in NUMERIC:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    clip_limits[col] = [float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)]
    df[col] = df[col].clip(*clip_limits[col])

# 4. Same split as the notebook, to check the model on the test data
_, test = train_test_split(df, test_size=0.2, random_state=42)
X_test = test[NUMERIC].copy()
X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])
X_test["Gender_male"] = (test["Gender"] == "male").astype(int)
pred = model.predict(X_test[columns])
scores = {
    "MAE": float(mean_absolute_error(test["Calories"], pred)),
    "RMSE": float(root_mean_squared_error(test["Calories"], pred)),
    "R2": float(r2_score(test["Calories"], pred)),
}

# 5. Heart rate and body temperature seen for each workout length (1 to 30 min)
usual = {}
for minutes, group in raw.groupby("Duration"):
    usual[str(int(minutes))] = {
        col: [float(group[col].min()), float(group[col].max())]
        for col in ["Heart_Rate", "Body_Temp"]
    }

# 6. Example workouts, taken only from test data the model was not trained on
examples = raw.loc[test.index].sample(60, random_state=1)

settings = {
    "model_name": type(model).__name__,
    "rows": len(raw),
    "clip_limits": clip_limits,
    "seen_range": {c: [float(raw[c].min()), float(raw[c].max())] for c in NUMERIC},
    "usual_for_duration": usual,
    "scores": scores,
    # number of workouts for each calorie value 0, 1, 2, ...
    "calorie_counts": [
        int((raw["Calories"].round() == k).sum())
        for k in range(int(raw["Calories"].max()) + 1)
    ],
    "examples": examples[["Gender"] + NUMERIC + ["Calories"]].to_dict("records"),
}
(OUT / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")

print("Model:", model)
print("Test scores:", {k: round(v, 5) for k, v in scores.items()})
print("Saved to", OUT)
