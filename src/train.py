"""Train all models, print the comparison table, and save charts/metrics.

Run from the project root:
    python src/train.py

Outputs:
    docs/model-comparison.png      RMSE bar chart per model
    docs/actual-vs-predicted.png   best model: predicted vs actual marks
    docs/feature-importance.png    Random Forest feature importances
    results/metrics.json           machine-readable results
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import FEATURES, TARGET, load_dataset
from model import linear_weights, make_models, train_and_compare

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS = PROJECT_ROOT / "docs"
RESULTS = PROJECT_ROOT / "results"

BG = "#111827"
ORANGE = "#f04b22"
CYAN = "#22d3ee"
GREY = "#9aa4b2"


def style_ax(ax, title, xlabel=None, ylabel=None):
    ax.set_axisbelow(True)
    ax.set_facecolor(BG)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color=GREY)
    if ylabel:
        ax.set_ylabel(ylabel, color=GREY)
    ax.tick_params(colors=GREY)
    ax.grid(True, color="#2a3446", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color("#2a3446")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


def main():
    df = load_dataset()
    print(f"Dataset: {len(df)} students, features = {', '.join(FEATURES)}\n")

    results, fitted, split = train_and_compare(df)

    print(f"{'Model':<20} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
    print("-" * 48)
    for r in results:
        marker = "  <- best" if r["best"] else ""
        print(f"{r['name']:<20} {r['mae']:>8} {r['rmse']:>8} {r['r2']:>8}{marker}")

    best_name = split["best_name"]
    y_test = split["y_test"].to_numpy()
    best_pred = split["predictions"][best_name]

    # 1) Model comparison (RMSE)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor(BG)
    names = [r["name"] for r in results]
    rmses = [r["rmse"] for r in results]
    colors = [ORANGE if r["best"] else CYAN for r in results]
    bars = ax.bar(names, rmses, color=colors, width=0.62)
    for bar, value in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}",
                ha="center", color="white", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(rmses) * 1.2)
    style_ax(ax, "Model comparison — RMSE (lower is better)", ylabel="RMSE (marks)")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    save(fig, DOCS / "model-comparison.png")

    # 2) Actual vs predicted (best model)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    fig.patch.set_facecolor(BG)
    ax.scatter(y_test, best_pred, s=26, color=ORANGE, alpha=0.75, edgecolors="none")
    lo = min(y_test.min(), best_pred.min()) - 3
    hi = max(y_test.max(), best_pred.max()) + 3
    ax.plot([lo, hi], [lo, hi], color=CYAN, linewidth=2, linestyle="--",
            label="Perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(facecolor=BG, labelcolor="white")
    style_ax(ax, f"Actual vs predicted marks ({best_name})",
             xlabel="Actual marks", ylabel="Predicted marks")
    save(fig, DOCS / "actual-vs-predicted.png")

    # 3) Feature importance (Random Forest)
    rf = fitted["Random Forest"]
    importances = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    fig.patch.set_facecolor(BG)
    bars = ax.barh([f for f, _ in importances], [v for _, v in importances],
                   color=ORANGE, height=0.6)
    for bar, (_, value) in zip(bars, importances):
        ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2, f"{value:.2f}",
                va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(v for _, v in importances) * 1.18)
    style_ax(ax, "Feature importance (Random Forest)", xlabel="Importance")
    save(fig, DOCS / "feature-importance.png")

    # Export the winning model for the static web demo (web/model.json).
    # Only a linear winner can be exported this way; with the current
    # dataset that is Linear Regression, so the browser runs the exact
    # trained model: marks = intercept + sum(weight * feature).
    full_model = make_models()[best_name]
    full_model.fit(df[FEATURES], df[TARGET])
    weights = linear_weights(full_model)
    if weights:
        web_model = {
            "model_name": best_name,
            "trained_on_rows": int(len(df)),
            "intercept": weights["intercept"],
            "coefficients": weights["coefficients"],
            "feature_means": {f: float(df[f].mean()) for f in FEATURES},
            "target_mean": float(df[TARGET].mean()),
        }
        web_dir = PROJECT_ROOT / "web"
        web_dir.mkdir(parents=True, exist_ok=True)
        (web_dir / "model.json").write_text(json.dumps(web_model, indent=2), encoding="utf-8")
        print(f"saved web/model.json ({best_name} weights for the web demo)")
    else:
        print(f"note: {best_name} has no linear weights to export for the web demo")

    metrics = {
        "dataset_rows": int(len(df)),
        "features": FEATURES,
        "best_model": best_name,
        "models": results,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved results/metrics.json (best: {best_name})")


if __name__ == "__main__":
    main()
