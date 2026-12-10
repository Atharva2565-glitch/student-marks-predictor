# Student Marks Predictor

My **first AI/ML project** — a Python machine-learning pipeline that predicts a student's final marks from everyday study habits, compares four regression models honestly, and ships with charts, a CLI predictor and tests.

![Model comparison chart — RMSE per model, Linear Regression highlighted as best](docs/model-comparison.png)

## Results (500 students, 80/20 train-test split)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Linear Regression** | **2.6846** | **3.2897** | **0.8593** |
| Ridge | 2.6860 | 3.2899 | 0.8593 |
| Random Forest | 3.0412 | 3.7533 | 0.8169 |
| Decision Tree | 4.2990 | 5.2539 | 0.6412 |

Linear Regression wins — a useful lesson: when the relationship is (mostly) linear, the simple model beats fancy ones. The tree-based models don't overfit as badly as expected, but lag behind. Full machine-readable results: [`results/metrics.json`](results/metrics.json).

![Actual vs predicted marks scatter plot for the best model](docs/actual-vs-predicted.png)

## What the model learns

Features per student: `study_hours`, `attendance`, `prev_marks`, `sleep_hours`, `screen_time` → target: `marks` (0–100).

Random Forest feature importance agrees with intuition — study hours and previous marks dominate:

![Feature importance bar chart](docs/feature-importance.png)

## Dataset note (honest labelling)

`data/students.csv` is **synthetic**, generated from a realistic formula + noise with a fixed seed (`src/data.py`, fully reproducible). This keeps the repo runnable end-to-end with zero downloads. The pipeline only depends on the column names, so swapping in a real student dataset later needs no code changes.

## Run it

```bash
git clone https://github.com/Atharva2565-glitch/student-marks-predictor.git
cd student-marks-predictor
pip install -r requirements.txt

python src/train.py        # trains 4 models, prints comparison, saves charts + metrics.json

# Predict for one student:
python src/predict.py --study-hours 6 --attendance 85 --prev-marks 70 --sleep-hours 7 --screen-time 2
# -> Predicted marks: 69.3 / 100  (Average)

# Or answer prompts interactively:
python src/predict.py --interactive

# Tests (stdlib unittest — nothing extra to install):
python -m unittest discover -s tests -v
```

The predictor re-runs the comparison, refits the winning model type on all data, then prints the prediction with a grade band (Excellent/Good/Average/Below average/Needs support) and one improvement tip based on the weakest habit.

## Project structure

```
src/
  data.py      # seeded synthetic dataset generation + CSV loading
  model.py     # 4 regressors (scaler pipelines for linear models), metrics, prediction
  train.py     # comparison table + 3 charts + results/metrics.json
  predict.py   # CLI predictor (flags or --interactive)
data/students.csv
docs/          # charts used above
results/metrics.json
tests/test_predictor.py   # dataset, training and prediction tests (8 tests)
```

## Tech

Python · scikit-learn · pandas · NumPy · Matplotlib

## Author

**Atharva Suryawanshi** — BCA student & developer
Portfolio: https://atharva2565-glitch.github.io/code-with-atharva-portfolio/

## License

MIT — see [LICENSE](LICENSE).
