from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_BAR_COLUMNS = [
    "timestamp",
    "symbol",
    "timeframe",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
]

SOURCE_RENAME = {
    "mid_open": "open",
    "mid_high": "high",
    "mid_low": "low",
    "mid_close": "close",
}


def normalize_symbol(symbol: str) -> str:
    return symbol.replace("-", "").replace("/", "").upper()


def source_csv_path(source_root: Path, symbol_lower: str, timeframe: str) -> Path:
    return source_root / f"data_{timeframe}" / symbol_lower / f"{symbol_lower}_all_{timeframe}.csv"


def read_source_bars(path: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns=SOURCE_RENAME)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["symbol"] = normalize_symbol(symbol)
    df["timeframe"] = timeframe
    df["source"] = str(path)
    keep = REQUIRED_BAR_COLUMNS + [c for c in ["spread", "spread_mean", "hour", "session"] if c in df.columns]
    df = df[keep].sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp", "symbol", "timeframe"], keep="last")
    return df.reset_index(drop=True)
