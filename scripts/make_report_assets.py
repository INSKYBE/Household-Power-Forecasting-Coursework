from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_ORDER = ["lstm", "transformer", "conv_transformer"]
MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "conv_transformer": "Conv-Transformer",
}
COLORS = {
    "ground_truth": "#111111",
    "lstm": "#1f77b4",
    "transformer": "#d62728",
    "conv_transformer": "#2ca02c",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        }
    )


def plot_prediction(horizon: int, figures_dir: Path) -> None:
    path = ROOT / "results" / f"predictions_h{horizon}.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.plot(df["date"], df["ground_truth"], color=COLORS["ground_truth"], linewidth=2.0, label="Ground Truth")
    for model in MODEL_ORDER:
        if model in df.columns:
            ax.plot(df["date"], df[model], color=COLORS[model], linewidth=1.6, alpha=0.9, label=MODEL_LABELS[model])
    ax.set_title(f"Daily Active Power Forecasting: {horizon}-day Horizon")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily aggregated active power")
    ax.legend(ncol=2, frameon=False)
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    fig.savefig(figures_dir / f"prediction_h{horizon}.png", bbox_inches="tight")
    plt.close(fig)


def plot_metrics_table(figures_dir: Path) -> None:
    summary = pd.read_csv(ROOT / "results" / "summary.csv")
    summary["model_label"] = summary["model"].map(MODEL_LABELS)
    rows = []
    for _, row in summary.sort_values(["horizon", "mse_mean"]).iterrows():
        rows.append(
            [
                int(row["horizon"]),
                row["model_label"],
                f"{row['mse_mean']:.2f} +/- {row['mse_std']:.2f}",
                f"{row['mae_mean']:.2f} +/- {row['mae_std']:.2f}",
            ]
        )

    fig, ax = plt.subplots(figsize=(8.8, 2.8))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Horizon", "Model", "MSE mean +/- std", "MAE mean +/- std"],
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.45)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#b8b8b8")
        if row == 0:
            cell.set_facecolor("#e9eef5")
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f7f7f7")
    ax.set_title("Five-run Test Metrics", pad=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "metrics_table.png", bbox_inches="tight")
    plt.close(fig)


def plot_daily_overview(figures_dir: Path) -> None:
    daily = pd.read_csv(ROOT / "data" / "processed" / "daily_power.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    ax.plot(daily["date"], daily["global_active_power"], color="#315a89", linewidth=1.0)
    ax.axvline(pd.Timestamp("2009-11-27"), color="#b23b3b", linestyle="--", linewidth=1.4, label="Test split")
    ax.set_title("Daily Aggregated Active Power From UCI Household Data")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily aggregated active power")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    fig.savefig(figures_dir / "daily_power_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_diagram(figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 2.5))
    ax.axis("off")
    boxes = [
        ("90-day\nmultivariate input", 0.06),
        ("Local Conv1d\nfeature extractor", 0.27),
        ("Gated fusion\nwith raw projection", 0.49),
        ("Transformer\nencoder", 0.69),
        ("Direct multi-step\nforecast head", 0.88),
    ]
    for text, x in boxes:
        ax.text(
            x,
            0.52,
            text,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.06", facecolor="#f4f7fb", edgecolor="#6482a4"),
        )
    for x0, x1 in zip([0.14, 0.35, 0.57, 0.77], [0.20, 0.42, 0.62, 0.81], strict=True):
        ax.annotate("", xy=(x1, 0.52), xytext=(x0, 0.52), arrowprops=dict(arrowstyle="->", lw=1.6, color="#555555"))
    ax.set_title("Proposed Conv-Transformer Forecasting Architecture", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_diagram.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    figures_dir = ROOT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_daily_overview(figures_dir)
    plot_model_diagram(figures_dir)
    plot_metrics_table(figures_dir)
    for horizon in (90, 365):
        prediction_path = ROOT / "results" / f"predictions_h{horizon}.csv"
        if prediction_path.exists():
            plot_prediction(horizon, figures_dir)
    print(f"Saved report assets to {figures_dir}")


if __name__ == "__main__":
    main()
