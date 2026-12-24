"""Copies the notebook's saved model here and collects what the website needs.

Run it again after re-running the notebook:   python prepare_model.py
"""
import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
OUT = BASE / "model"
OUT.mkdir(exist_ok=True)
NUMERIC = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

# 1. The files the notebook saved
for name in ["best_model.joblib", "scaler.joblib", "feature_columns.joblib"]:
    shutil.copyfile(PROJECT / name, OUT / name)
model = joblib.load(OUT / "best_model.joblib")
scaler = joblib.load(OUT / "scaler.joblib")
columns = joblib.load(OUT / "feature_columns.joblib")

# 2. Same cleaning and outlier limits as the notebook
raw = pd.read_csv(PROJECT / "calories.csv").drop_duplicates().dropna()
raw["Gender"] = raw["Gender"].str.strip().str.lower()
df = raw.copy()
clip_limits = {}
for col in NUMERIC:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    clip_limits[col] = [float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)]
    df[col] = df[col].clip(*clip_limits[col])

# 3. Same split as the notebook, to score the model on the test data
train, test = train_test_split(df, test_size=0.2, random_state=42)
X_test = pd.DataFrame(scaler.transform(test[NUMERIC]), columns=NUMERIC)
X_test["Gender_male"] = (test["Gender"] == "male").astype(int).values
X_test = X_test[columns]
y_test = test["Calories"].values
pred = model.predict(X_test)

# 4. Importance: how much the error grows when one input is shuffled.
#    (An SVR has no feature_importances_ like the tree models.)
print("Measuring feature importance, this can take a minute...")
importance = permutation_importance(
    model, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=5, random_state=42
)

# 5. Heart rate and body temperature seen for each workout length
usual = {
    str(int(minutes)): {
        c: [float(g[c].min()), float(g[c].max())] for c in ["Heart_Rate", "Body_Temp"]
    }
    for minutes, g in raw.groupby("Duration")
}

settings = {
    "train_rows": len(train),
    "test_rows": len(test),
    "mae": float(mean_absolute_error(y_test, pred)),
    "rmse": float(root_mean_squared_error(y_test, pred)),
    "r2": float(r2_score(y_test, pred)),
    "average_calories": float(raw["Calories"].mean()),
    "clip_limits": clip_limits,
    "ranges": {c: [float(raw[c].min()), float(raw[c].max())] for c in NUMERIC},
    "usual": usual,
    "importance": dict(zip(columns, importance.importances_mean.tolist())),
    # test workouts, which the model was not trained on
    "examples": raw.loc[test.index]
    .sample(60, random_state=1)[["Gender"] + NUMERIC + ["Calories"]]
    .to_dict("records"),
}
(OUT / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
print("Model:", model)
print(f"MAE {settings['mae']:.4f}  RMSE {settings['rmse']:.4f}  R2 {settings['r2']:.5f}")
