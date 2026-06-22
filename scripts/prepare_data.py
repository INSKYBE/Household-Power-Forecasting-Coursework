from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import prepare_data


def main() -> None:
    daily, train, test = prepare_data()
    print(f"Daily rows: {len(daily)}")
    print(f"Train rows: {len(train)} ({train.index.min().date()} to {train.index.max().date()})")
    print(f"Test rows: {len(test)} ({test.index.min().date()} to {test.index.max().date()})")


if __name__ == "__main__":
    main()
