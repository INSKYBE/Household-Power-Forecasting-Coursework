from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import feature_columns, load_processed
from src.metrics import mae, mse, summarize_metrics
from src.models import build_model
from src.windowing import aggregate_curve, build_splits

MODEL_NAMES = ["lstm", "transformer", "conv_transformer"]
MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "conv_transformer": "Conv-Transformer",
}
DEFAULT_SEEDS = [13, 29, 43, 71, 101]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run household power forecasting experiments.")
    parser.add_argument("--horizons", type=int, nargs="+", default=[90, 365])
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--input-length", type=int, default=90)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--quick", action="store_true", help="Run a reduced debug experiment.")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    criterion = nn.MSELoss()
    losses: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            losses.append(float(criterion(pred, y).detach().cpu()))
    return float(np.mean(losses))


def predict(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(torch.from_numpy(x), batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(batch.to(device)).detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_once(
    model_name: str,
    horizon: int,
    seed: int,
    train_windows,
    val_windows,
    test_windows,
    scaler,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    set_seed(seed)
    model = build_model(model_name, n_features=train_windows.x.shape[-1], horizon=horizon).to(device)
    train_loader = make_loader(train_windows.x, train_windows.y, args.batch_size, shuffle=True)
    val_loader = make_loader(val_windows.x, val_windows.y, args.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_loss = evaluate_loss(model, val_loader, device)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    model.load_state_dict(best_state)
    pred_scaled = predict(model, test_windows.x, args.batch_size, device)
    truth = scaler.inverse_target(test_windows.y)
    pred = scaler.inverse_target(pred_scaled)
    return {
        "prediction": pred,
        "truth": truth,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "mse": mse(truth, pred),
        "mae": mae(truth, pred),
    }


def main() -> None:
    args = parse_args()
    if args.quick:
        args.horizons = [90]
        args.runs = 1
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 2)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    daily, train_df, test_df = load_processed()
    target_col = "global_active_power"
    cols = feature_columns(train_df)

    print(f"Device: {device}")
    print(f"Daily rows: {len(daily)} | Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"Features: {len(cols)} | Target: {target_col}")

    metrics_rows: list[dict[str, object]] = []
    run_config = {
        "input_length": args.input_length,
        "horizons": args.horizons,
        "models": args.models,
        "runs": args.runs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "seeds": DEFAULT_SEEDS[: args.runs],
        "train_start": str(train_df.index.min().date()),
        "train_end": str(train_df.index.max().date()),
        "test_start": str(test_df.index.min().date()),
        "test_end": str(test_df.index.max().date()),
    }

    for horizon in args.horizons:
        print(f"\n=== Horizon {horizon} days ===")
        train_windows, val_windows, test_windows, scaler = build_splits(
            train_df,
            test_df,
            cols,
            target_col,
            input_length=args.input_length,
            horizon=horizon,
        )
        horizon_curve: pd.DataFrame | None = None

        for model_name in args.models:
            print(f"-- {MODEL_LABELS[model_name]}")
            model_predictions: list[np.ndarray] = []
            truth_reference: np.ndarray | None = None
            for run_id, seed in enumerate(DEFAULT_SEEDS[: args.runs], start=1):
                start = time.time()
                result = train_once(
                    model_name,
                    horizon,
                    seed,
                    train_windows,
                    val_windows,
                    test_windows,
                    scaler,
                    args,
                    device,
                )
                elapsed = time.time() - start
                model_predictions.append(result["prediction"])
                truth_reference = result["truth"]
                metrics_rows.append(
                    {
                        "horizon": horizon,
                        "model": model_name,
                        "model_label": MODEL_LABELS[model_name],
                        "run": run_id,
                        "seed": seed,
                        "mse": result["mse"],
                        "mae": result["mae"],
                        "best_val_loss": result["best_val_loss"],
                        "best_epoch": result["best_epoch"],
                        "seconds": elapsed,
                    }
                )
                print(
                    f"   run {run_id}/{args.runs} seed={seed} "
                    f"MSE={result['mse']:.3f} MAE={result['mae']:.3f} "
                    f"epoch={result['best_epoch']} time={elapsed:.1f}s"
                )

            mean_prediction = np.mean(np.stack(model_predictions), axis=0)
            assert truth_reference is not None
            curve = aggregate_curve(test_windows.dates, truth_reference, mean_prediction)
            curve = curve.rename(columns={"prediction": model_name, "truth": "ground_truth"})
            if horizon_curve is None:
                horizon_curve = curve[["date", "ground_truth", model_name]]
            else:
                horizon_curve = horizon_curve.merge(curve[["date", model_name]], on="date", how="left")

        assert horizon_curve is not None
        horizon_curve.to_csv(results_dir / f"predictions_h{horizon}.csv", index=False)

    metrics = pd.DataFrame(metrics_rows)
    summary = summarize_metrics(metrics)
    metrics.to_csv(results_dir / "metrics.csv", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    with open(results_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nSaved outputs under {results_dir}")


if __name__ == "__main__":
    main()
