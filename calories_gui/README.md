# Calories Burnt Prediction: website

A web page that uses the tuned SVR model from the notebook.

## Run it

Open a terminal in this folder (`calories_gui`), then:

    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000 in your browser. Press Ctrl+C in the terminal to stop.
Opening `templates/index.html` directly will not work, because the page needs the server.

## Files

- `app.py`: the server. Checks the form, prepares the values like the notebook does, predicts.
- `prepare_model.py`: copies the saved model here and stores the outlier limits. Already run.
- `templates/index.html`, `static/style.css`, `static/script.js`: the page.
- `model/`: the saved model, the scaler and the settings.

## If you re-run the notebook

Run `python prepare_model.py`, then restart `app.py`. If the scores changed, also update
`MODEL_COMPARISON` in `app.py`. If the notebook used another scikit-learn version, update
it in `requirements.txt`.

## What happens to the input

1. Outliers are limited with the IQR limits from the notebook.
2. The six numbers are scaled with the saved `StandardScaler`.
3. Gender becomes `Gender_male` (1 or 0).
4. The SVR predicts the calories.

## Limits of the model

The data has workouts of 1 to 30 minutes only. Beyond that the prediction stops rising, so the
page shows a warning.
