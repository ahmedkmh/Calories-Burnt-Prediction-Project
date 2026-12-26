# Calories Burnt Prediction

A machine learning project that predicts how many calories a person burns during a workout. It includes a notebook that trains and compares the models, and a small website for trying the best one.

made for the Machine Learning Course at Helwan National University, Faculty of Computers and Information Technology, Fall 2026/2027.

## Contributors:-
<!-- readme: contributors -start -->
<table>
	<tbody>
		<tr>
            <td align="center">
                <a href="https://github.com/ahmedkmh">
                    <img src="https://avatars.githubusercontent.com/u/121353760?v=4" width="100;" alt="ahmedkmh"/>
                    <br />
                    <sub><b>Ahmed Khalid Mohamed</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/AhmedHatem5">
                    <img src="https://avatars.githubusercontent.com/u/219888962?v=4" width="100;" alt="AhmedHatem5"/>
                    <br />
                    <sub><b>AhmedHatem5</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/01093447208mmmm-cloud">
                    <img src="https://avatars.githubusercontent.com/u/282688269?v=4" width="100;" alt="01093447208mmmm-cloud"/>
                    <br />
                    <sub><b>01093447208mmmm-cloud</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/abohmedpc1">
                    <img src="https://avatars.githubusercontent.com/u/225380390?v=4" width="100;" alt="abohmedpc1"/>
                    <br />
                    <sub><b>Abohmed</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/ahmedibrahim2006-web">
                    <img src="https://avatars.githubusercontent.com/u/194137565?v=4" width="100;" alt="ahmedibrahim2006-web"/>
                    <br />
                    <sub><b>Ahmed Ibrahim</b></sub>
                </a>
            </td>
            <td align="center">
                <a href="https://github.com/ahmed12312345-netizen">
                    <img src="https://avatars.githubusercontent.com/u/179490831?v=4" width="100;" alt="ahmed12312345-netizen"/>
                    <br />
                    <sub><b>Ahmed Safina</b></sub>
                </a>
            </td>
		</tr>
		<tr>
            <td align="center">
                <a href="https://github.com/nanonady">
                    <img src="https://avatars.githubusercontent.com/u/209986607?v=4" width="100;" alt="nanonady"/>
                    <br />
                    <sub><b>nanonady</b></sub>
                </a>
            </td>
		</tr>
	<tbody>
</table>
<!-- readme: contributors -end -->

## Data

`calories.csv` has 15,000 workouts, split into 80% for training and 20% for testing.

- **Inputs:** gender, age, height, weight, workout duration, heart rate and body temperature
- **Target:** calories burned(kcal)

## Results

Scores on the 3,000 test workouts, using the best version of each model:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **SVR (tuned)** | **0.30** | **0.41** | **0.99996** |
| XGBoost (tuned) | 0.81 | 1.09 | 0.9997 |
| LightGBM (tuned) | 0.79 | 1.15 | 0.9997 |
| Polynomial Regression (degree 2) | 2.25 | 3.03 | 0.9977 |
| Decision Tree (tuned) | 3.35 | 5.07 | 0.9936 |
| Linear Regression | 8.45 | 11.49 | 0.9673 |

The website uses the tuned SVR.

## Run the website

You need Python 3.10 to 3.13.

```
cd calories_gui
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Project files

- `calories_prediction_tuned.ipynb`: data cleaning, training, tuning and comparison
- `calories.csv`: the dataset
- `calories_gui/`: the website (Flask, HTML, CSS and JavaScript)TML, CSS and JavaScript)
