"""Predict a student's marks from study habits — CLI tool.

Non-interactive (flags with sensible defaults):
    python src/predict.py --study-hours 6 --attendance 85 --prev-marks 70 --sleep-hours 7 --screen-time 2

Interactive:
    python src/predict.py --interactive

The predictor re-runs the model comparison, refits the winning model
type on the full dataset each run (500 rows, about a second), and
prints the predicted marks, a grade band, and one improvement tip
based on the weakest input.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_dataset
from model import predict_marks, train_best_on_full_data


def grade_band(marks: float) -> str:
    if marks >= 85:
        return "Excellent"
    if marks >= 70:
        return "Good"
    if marks >= 55:
        return "Average"
    if marks >= 40:
        return "Below average"
    return "Needs support"


def tip(study_hours, attendance, sleep_hours, screen_time) -> str:
    if study_hours < 3:
        return "Study a bit more every day — even 1 extra focused hour moves the prediction a lot."
    if attendance < 75:
        return "Your attendance is low; attending more classes is the fastest way to raise marks."
    if sleep_hours < 6.5:
        return "You are sleeping less than 6.5h — better sleep improves memory and exam performance."
    if screen_time > 4:
        return "Screen time above 4h/day is dragging the prediction down — swap some of it for revision."
    return "Habits look balanced — keep it up and revisit difficult topics weekly."


def ask_float(prompt, lo, hi, default):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw)
            if lo <= value <= hi:
                return value
            print(f"  Please enter between {lo} and {hi}.")
        except ValueError:
            print("  Please enter a number.")


def main():
    parser = argparse.ArgumentParser(description="Predict student marks from study habits")
    parser.add_argument("--study-hours", type=float, default=5.0, help="study hours per day (0.5-10)")
    parser.add_argument("--attendance", type=float, default=82.0, help="attendance percentage (45-100)")
    parser.add_argument("--prev-marks", type=float, default=65.0, help="previous exam marks (25-98)")
    parser.add_argument("--sleep-hours", type=float, default=7.0, help="sleep hours per night (4-10)")
    parser.add_argument("--screen-time", type=float, default=2.8, help="screen time hours per day (0-7)")
    parser.add_argument("--interactive", action="store_true", help="prompt for each input")
    args = parser.parse_args()

    if args.interactive:
        print("Enter the student's daily habits (press Enter for the default):")
        args.study_hours = ask_float("Study hours/day", 0.5, 10.0, args.study_hours)
        args.attendance = ask_float("Attendance %", 45, 100, args.attendance)
        args.prev_marks = ask_float("Previous exam marks", 25, 98, args.prev_marks)
        args.sleep_hours = ask_float("Sleep hours/night", 4.0, 10.0, args.sleep_hours)
        args.screen_time = ask_float("Screen time/day (hours)", 0.0, 7.0, args.screen_time)

    df = load_dataset()
    model = train_best_on_full_data(df)
    predicted = predict_marks(
        model,
        study_hours=args.study_hours,
        attendance=args.attendance,
        prev_marks=args.prev_marks,
        sleep_hours=args.sleep_hours,
        screen_time=args.screen_time,
    )

    print(f"\nPredicted marks: {predicted:.1f} / 100  ({grade_band(predicted)})")
    print(f"Tip: {tip(args.study_hours, args.attendance, args.sleep_hours, args.screen_time)}")


if __name__ == "__main__":
    main()
