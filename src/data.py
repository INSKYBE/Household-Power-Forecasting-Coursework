from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
RAW_ZIP_NAME = "household_power_consumption.zip"
RAW_TXT_NAME = "household_power_consumption.txt"
DEFAULT_SPLIT_DATE = "2009-11-27"

POWER_COLUMNS = [
    "global_active_power",
    "global_reactive_power",
    "voltage",
    "global_intensity",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
]

SUM_COLUMNS = [
    "global_active_power",
    "global_reactive_power",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
    "sub_metering_remainder",
]

MEAN_COLUMNS = ["voltage", "global_intensity"]


def download_dataset(raw_dir: str | Path = "data/raw") -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / RAW_ZIP_NAME
    if not zip_path.exists():
        print(f"Downloading UCI dataset to {zip_path} ...")
        urlretrieve(DATA_URL, zip_path)
    return zip_path


def extract_dataset(zip_path: str | Path, raw_dir: str | Path = "data/raw") -> Path:
    zip_path = Path(zip_path)
    raw_dir = Path(raw_dir)
    txt_path = raw_dir / RAW_TXT_NAME
    if not txt_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(RAW_TXT_NAME, raw_dir)
    return txt_path


def load_minute_data(txt_path: str | Path) -> pd.DataFrame:
    txt_path = Path(txt_path)
    df = pd.read_csv(
        txt_path,
        sep=";",
        na_values="?",
        low_memory=False,
    )
    df.columns = [col.strip().lower() for col in df.columns]
    dt = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.drop(columns=["date", "time"])
    for col in POWER_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.index = dt
    df = df.loc[df.index.notna()].sort_index()
    df = df[~df.index.duplicated(keep="first")]

    df[POWER_COLUMNS] = (
        df[POWER_COLUMNS]
        .interpolate(method="time", limit_direction="both")
        .ffill()
        .bfill()
    )
    df["sub_metering_remainder"] = (
        df["global_active_power"] * 1000.0 / 60.0
        - (df["sub_metering_1"] + df["sub_metering_2"] + df["sub_metering_3"])
    )
    return df


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    daily_sum = df[SUM_COLUMNS].resample("D").sum(min_count=1)
    daily_mean = df[MEAN_COLUMNS].resample("D").mean()
    daily = pd.concat([daily_sum, daily_mean], axis=1)
    daily = daily.dropna(subset=["global_active_power"]).copy()

    day_of_week = daily.index.dayofweek.to_numpy()
    day_of_year = daily.index.dayofyear.to_numpy()
    daily["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    daily["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    daily["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    daily["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    daily.index.name = "date"
    return daily


def prepare_data(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    split_date: str = DEFAULT_SPLIT_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    zip_path = download_dataset(raw_dir)
    txt_path = extract_dataset(zip_path, raw_dir)
    minute_df = load_minute_data(txt_path)
    daily = aggregate_daily(minute_df)

    split_ts = pd.Timestamp(split_date)
    train = daily.loc[daily.index < split_ts].copy()
    test = daily.loc[daily.index >= split_ts].copy()

    daily.to_csv(processed_dir / "daily_power.csv")
    train.to_csv(processed_dir / "train.csv")
    test.to_csv(processed_dir / "test.csv")
    return daily, train, test


def load_processed(
    processed_dir: str | Path = "data/processed",
    auto_prepare: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    daily_path = processed_dir / "daily_power.csv"
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    if auto_prepare and not (daily_path.exists() and train_path.exists() and test_path.exists()):
        return prepare_data(processed_dir=processed_dir)

    daily = pd.read_csv(daily_path, parse_dates=["date"], index_col="date")
    train = pd.read_csv(train_path, parse_dates=["date"], index_col="date")
    test = pd.read_csv(test_path, parse_dates=["date"], index_col="date")
    return daily, train, test


def feature_columns(df: pd.DataFrame) -> list[str]:
    return list(df.columns)
