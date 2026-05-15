from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import read_source_bars, source_csv_path, normalize_symbol
from agent_trading_lab.common.timeframes import timeframe_to_timedelta


def summarize_source_csv(path: Path, symbol: str, timeframe: str) -> dict:
    if not path.exists():
        return {
            "symbol": normalize_symbol(symbol),
            "timeframe": timeframe,
            "path": str(path),
            "exists": False,
        }
    df = read_source_bars(path, symbol, timeframe)
    expected = timeframe_to_timedelta(timeframe)
    diffs = df["timestamp"].diff().dropna()
    gaps = diffs[diffs > expected * 1.5]
    bad_ohlc = ((df["high"] < df["low"]) | (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)).sum()
    return {
        "symbol": normalize_symbol(symbol),
        "source_symbol": symbol,
        "timeframe": timeframe,
        "path": str(path),
        "exists": True,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "first_timestamp": df["timestamp"].min().isoformat(),
        "last_timestamp": df["timestamp"].max().isoformat(),
        "duplicate_timestamp_rows": int(df.duplicated(["timestamp", "symbol", "timeframe"]).sum()),
        "null_cells": int(df.isna().sum().sum()),
        "bad_ohlc_rows": int(bad_ohlc),
        "gap_count": int(len(gaps)),
        "max_gap": str(diffs.max()) if not diffs.empty else None,
        "size_bytes": int(path.stat().st_size),
    }


def build_market_catalog(config: dict) -> dict:
    source = config["source"]["market_csv"]
    source_root = Path(source["root"])
    entries = []
    for timeframe in source["timeframes"]:
        for symbol in source["symbols"]:
            path = source_csv_path(source_root, symbol, timeframe)
            entries.append(summarize_source_csv(path, symbol, timeframe))
    return {
        "project": config["project"],
        "source_root": str(source_root),
        "read_only_source": bool(source.get("read_only", True)),
        "entries": entries,
    }


def write_market_catalog(config: dict) -> Path:
    catalog = build_market_catalog(config)
    out = resolve_project_path(config["outputs"]["catalog_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return out
