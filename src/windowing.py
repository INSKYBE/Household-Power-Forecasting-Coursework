from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class StandardScaler:
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    target_index: int = 0

    def fit(self, values: np.ndarray, target_index: int = 0) -> "StandardScaler":
        self.feature_mean = values.mean(axis=0)
        self.feature_std = values.std(axis=0)
        self.feature_std = np.where(self.feature_std < 1e-8, 1.0, self.feature_std)
        self.target_index = target_index
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Scaler has not been fitted.")
        return (values - self.feature_mean) / self.feature_std

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Scaler has not been fitted.")
        return values * self.feature_std[self.target_index] + self.feature_mean[self.target_index]

    def to_dict(self) -> dict[str, object]:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Scaler has not been fitted.")
        return {
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "target_index": self.target_index,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "StandardScaler":
        return cls(
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float32),
            feature_std=np.asarray(payload["feature_std"], dtype=np.float32),
            target_index=int(payload["target_index"]),
        )


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    dates: np.ndarray


def make_windows(
    frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    input_length: int,
    horizon: int,
) -> WindowSet:
    features = frame[feature_cols].to_numpy(dtype=np.float32)
    target = frame[target_col].to_numpy(dtype=np.float32)
    dates = frame.index.to_numpy()
    max_start = len(frame) - input_length - horizon + 1
    if max_start <= 0:
        raise ValueError(
            f"Not enough rows ({len(frame)}) for input_length={input_length} and horizon={horizon}."
        )

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    date_list: list[np.ndarray] = []
    for start in range(max_start):
        mid = start + input_length
        end = mid + horizon
        x_list.append(features[start:mid])
        y_list.append(target[mid:end])
        date_list.append(dates[mid:end])
    return WindowSet(
        x=np.stack(x_list).astype(np.float32),
        y=np.stack(y_list).astype(np.float32),
        dates=np.stack(date_list),
    )


def build_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    input_length: int,
    horizon: int,
    val_fraction: float = 0.15,
) -> tuple[WindowSet, WindowSet, WindowSet, StandardScaler]:
    target_index = feature_cols.index(target_col)
    scaler = StandardScaler().fit(train_df[feature_cols].to_numpy(dtype=np.float32), target_index)

    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    train_scaled[feature_cols] = scaler.transform(train_df[feature_cols].to_numpy(dtype=np.float32))
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float32))

    all_train_windows = make_windows(train_scaled, feature_cols, target_col, input_length, horizon)
    n_val = max(1, int(len(all_train_windows.x) * val_fraction))
    n_train = len(all_train_windows.x) - n_val
    if n_train < 1:
        raise ValueError("Training split is empty after validation split.")

    train_windows = WindowSet(
        x=all_train_windows.x[:n_train],
        y=all_train_windows.y[:n_train],
        dates=all_train_windows.dates[:n_train],
    )
    val_windows = WindowSet(
        x=all_train_windows.x[n_train:],
        y=all_train_windows.y[n_train:],
        dates=all_train_windows.dates[n_train:],
    )

    context = pd.concat([train_scaled.tail(input_length), test_scaled], axis=0)
    test_windows = make_windows(context, feature_cols, target_col, input_length, horizon)
    return train_windows, val_windows, test_windows, scaler


def aggregate_curve(dates: np.ndarray, truth: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for date_row, truth_row, pred_row in zip(dates, truth, pred, strict=True):
        for date, y_true, y_pred in zip(date_row, truth_row, pred_row, strict=True):
            records.append({"date": pd.Timestamp(date), "truth": float(y_true), "prediction": float(y_pred)})
    frame = pd.DataFrame.from_records(records)
    return (
        frame.groupby("date", as_index=False)
        .agg(truth=("truth", "mean"), prediction=("prediction", "mean"))
        .sort_values("date")
    )
