"""Model training, evaluation and prediction.

Four regressors are compared on the same train/test split:
Linear Regression and Ridge (inside a StandardScaler pipeline), a
Decision Tree, and a Random Forest. The winner is picked by RMSE.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from data import FEATURES, TARGET


def make_models() -> dict:
    return {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=3, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }


def train_and_compare(df: pd.DataFrame, test_size: float = 0.2):
    """Train all models; return (results, fitted_models, split_info).

    results: list of dicts {name, mae, rmse, r2, best}
    split_info: dict with X_test, y_test, predictions per model (for charts)
    """
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    fitted = {}
    predictions = {}
    results = []
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        predictions[name] = pred
        results.append(
            {
                "name": name,
                "mae": round(float(mean_absolute_error(y_test, pred)), 4),
                "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 4),
                "r2": round(float(r2_score(y_test, pred)), 4),
                "best": False,
            }
        )

    best = min(results, key=lambda r: r["rmse"])
    best["best"] = True
    split_info = {
        "X_test": X_test,
        "y_test": y_test,
        "predictions": predictions,
        "best_name": best["name"],
    }
    return results, fitted, split_info


def train_best_on_full_data(df: pd.DataFrame):
    """Pick the winning model type via the comparison, refit it on 100%
    of the data, and return it (used for prediction)."""
    _, _, split = train_and_compare(df)
    model = make_models()[split["best_name"]]
    model.fit(df[FEATURES], df[TARGET])
    return model


def linear_weights(model):
    """Extract intercept + per-feature weights in ORIGINAL feature units.

    Works for a bare LinearRegression and for a
    Pipeline(StandardScaler -> LinearRegression):
        prediction = intercept + sum(weight[f] * x[f])
    This lets the static web demo run the exact trained model in
    JavaScript. Returns None for non-linear models (trees/forests),
    which have no equivalent closed-form weights.
    """
    scaler = None
    reg = model
    if hasattr(model, "named_steps"):
        scaler = model.named_steps["scaler"]
        reg = model.named_steps["model"]
    if not isinstance(reg, LinearRegression):
        return None
    if scaler is not None:
        scale = scaler.scale_
        mean = scaler.mean_
    else:
        scale = [1.0] * len(FEATURES)
        mean = [0.0] * len(FEATURES)
    weights = reg.coef_ / scale
    intercept = float(reg.intercept_ - sum(reg.coef_ * mean / scale))
    return {
        "intercept": intercept,
        "coefficients": {f: float(w) for f, w in zip(FEATURES, weights)},
    }


def predict_marks(model, study_hours, attendance, prev_marks, sleep_hours, screen_time) -> float:
    """Predict marks for one student; clipped to a realistic 0-100 range."""
    row = pd.DataFrame(
        [
            {
                "study_hours": study_hours,
                "attendance": attendance,
                "prev_marks": prev_marks,
                "sleep_hours": sleep_hours,
                "screen_time": screen_time,
            }
        ]
    )[FEATURES]
    prediction = float(model.predict(row)[0])
    return round(max(0.0, min(100.0, prediction)), 1)
