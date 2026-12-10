"""Tests for the marks predictor pipeline (stdlib unittest, no pytest needed).

Run from the project root:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import FEATURES, TARGET, generate_dataset
from model import linear_weights, make_models, predict_marks, train_and_compare, train_best_on_full_data


class TestDataset(unittest.TestCase):
    def test_shape_and_columns(self):
        df = generate_dataset(n=120, seed=7)
        self.assertEqual(len(df), 120)
        for col in FEATURES + [TARGET]:
            self.assertIn(col, df.columns)

    def test_ranges(self):
        df = generate_dataset(n=200, seed=7)
        self.assertTrue(df["marks"].between(0, 100).all())
        self.assertTrue(df["study_hours"].between(0.5, 10.0).all())
        self.assertTrue(df["attendance"].between(45, 100).all())
        self.assertTrue(df["screen_time"].between(0, 7.0).all())

    def test_reproducible_with_seed(self):
        a = generate_dataset(n=50, seed=42)
        b = generate_dataset(n=50, seed=42)
        self.assertTrue(a.equals(b))


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset(n=400, seed=42)
        cls.results, cls.fitted, cls.split = train_and_compare(cls.df)

    def test_all_models_evaluated(self):
        names = {r["name"] for r in self.results}
        self.assertEqual(
            names, {"Linear Regression", "Ridge", "Decision Tree", "Random Forest"}
        )
        for r in self.results:
            self.assertGreaterEqual(r["rmse"], 0)
            self.assertLessEqual(r["r2"], 1.0)

    def test_exactly_one_best(self):
        self.assertEqual(sum(1 for r in self.results if r["best"]), 1)

    def test_models_learn_signal(self):
        # The generated target has real signal, so a decent model must
        # explain a good chunk of the variance.
        r2s = [r["r2"] for r in self.results]
        self.assertGreater(max(r2s), 0.6)


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset(n=500, seed=42)
        cls.model = train_best_on_full_data(cls.df)

    def test_prediction_in_range(self):
        p = predict_marks(self.model, 5, 82, 65, 7, 2.8)
        self.assertTrue(0 <= p <= 100)

    def test_more_study_means_more_marks(self):
        low = predict_marks(self.model, 1, 82, 65, 7, 2.8)
        high = predict_marks(self.model, 9, 82, 65, 7, 2.8)
        self.assertGreater(high, low)


class TestLinearWeightsExport(unittest.TestCase):
    def test_exported_weights_match_pipeline(self):
        # The web demo runs these weights in JavaScript, so they must
        # reproduce the sklearn pipeline's predictions exactly.
        df = generate_dataset(n=300, seed=42)
        model = make_models()["Linear Regression"]
        model.fit(df[FEATURES], df[TARGET])
        weights = linear_weights(model)
        self.assertIsNotNone(weights)
        for _, row in df.head(10).iterrows():
            manual = weights["intercept"] + sum(
                weights["coefficients"][f] * row[f] for f in FEATURES
            )
            expected = float(model.predict(row[FEATURES].to_frame().T)[0])
            self.assertAlmostEqual(manual, expected, places=6)

    def test_nonlinear_model_has_no_weights(self):
        self.assertIsNone(linear_weights(make_models()["Random Forest"]))


if __name__ == "__main__":
    unittest.main()
