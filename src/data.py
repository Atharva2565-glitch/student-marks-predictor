"""Dataset generation and loading.

The project ships with a clearly-labelled *synthetic* dataset generated
from a simple, realistic formula + noise (seeded, so it is fully
reproducible). This keeps the repo self-contained — no downloads needed.
Swap `generate_dataset` for a real CSV later and the rest of the pipeline
(train/predict/charts) keeps working unchanged.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "students.csv"

FEATURES = ["study_hours", "attendance", "prev_marks", "sleep_hours", "screen_time"]
TARGET = "marks"


def generate_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    study_hours = np.clip(rng.normal(5.0, 2.0, n), 0.5, 10.0)
    attendance = np.clip(rng.normal(82, 10, n), 45, 100)
    prev_marks = np.clip(rng.normal(65, 15, n), 25, 98)
    sleep_hours = np.clip(rng.normal(7.0, 1.2, n), 4.0, 10.0)
    screen_time = np.clip(rng.normal(2.8, 1.5, n), 0.0, 7.0)

    # Ground-truth-ish formula: prior performance and study drive the
    # result most, attendance/sleep help a little, screen time hurts.
    marks = (
        0.35 * prev_marks
        + 3.2 * study_hours
        + 0.25 * attendance
        + 1.1 * sleep_hours
        - 1.8 * screen_time
        + rng.normal(0, 3.5, n)
    )
    marks = np.clip(marks, 5, 100)

    df = pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 1),
            "attendance": np.round(attendance, 1),
            "prev_marks": np.round(prev_marks, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "screen_time": np.round(screen_time, 1),
            "marks": np.round(marks, 1),
        }
    )
    return df


def load_dataset(path: Path = DEFAULT_DATA_PATH, n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Load the CSV if present; otherwise generate + save it, then load."""
    if not Path(path).exists():
        df = generate_dataset(n=n, seed=seed)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)
