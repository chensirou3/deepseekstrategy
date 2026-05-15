from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.common.timeframes import timeframe_to_timedelta
from agent_trading_lab.data.clean_market import processed_bars_path


def validate_bars_file(path: Path, symbol: str, timeframe: str) -> dict:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    expected = timeframe_to_timedelta(timeframe)
    diffs = df["timestamp"].sort_values().diff().dropna()
    gaps = diffs[diffs > expected * 1.5]
    bad_ohlc = ((df["high"] < df["low"]) | (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)).sum()
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "path": str(path),
        "rows": int(len(df)),
        "first_timestamp": df["timestamp"].min().isoformat(),
        "last_timestamp": df["timestamp"].max().isoformat(),
        "duplicate_timestamp_rows": int(df.duplicated(["timestamp", "symbol", "timeframe"]).sum()),
        "null_cells": int(df.isna().sum().sum()),
        "bad_ohlc_rows": int(bad_ohlc),
        "gap_count": int(len(gaps)),
        "gap_flag_rows": int(df["is_gap_from_previous"].sum()) if "is_gap_from_previous" in df.columns else int(len(gaps)),
        "max_gap": str(diffs.max()) if not diffs.empty else None,
    }


def validate_processed_market(config: dict) -> Path:
    reports = []
    source = config["source"]["market_csv"]
    for timeframe in source["timeframes"]:
        for source_symbol in source["symbols"]:
            symbol = normalize_symbol(source_symbol)
            path = processed_bars_path(config, symbol, timeframe)
            reports.append(validate_bars_file(path, symbol, timeframe))
    out_dir = resolve_project_path(config["outputs"]["quality_report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "market_quality_report.json"
    out.write_text(json.dumps({"reports": reports}, indent=2), encoding="utf-8")
    return out
