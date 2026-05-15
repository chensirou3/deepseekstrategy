from __future__ import annotations

from pathlib import Path
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import read_source_bars, source_csv_path, normalize_symbol
from agent_trading_lab.common.timeframes import timeframe_to_timedelta


def processed_bars_path(config: dict, symbol: str, timeframe: str) -> Path:
    base = resolve_project_path(config["outputs"]["processed_dir"])
    return base / f"timeframe={timeframe}" / f"symbol={symbol}" / "bars.parquet"


def add_gap_metadata(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    expected = timeframe_to_timedelta(timeframe)
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    gap = out["timestamp"].diff()
    out["gap_from_previous_seconds"] = gap.dt.total_seconds().fillna(0).astype("int64")
    out["is_gap_from_previous"] = gap > expected * 1.5
    out["tradable_after_gap"] = ~out["is_gap_from_previous"]
    return out


def clean_market_bars(config: dict) -> list[Path]:
    source = config["source"]["market_csv"]
    source_root = Path(source["root"])
    outputs = []
    for timeframe in source["timeframes"]:
        for source_symbol in source["symbols"]:
            symbol = normalize_symbol(source_symbol)
            src = source_csv_path(source_root, source_symbol, timeframe)
            if not src.exists():
                raise FileNotFoundError(src)
            df = read_source_bars(src, source_symbol, timeframe)
            df = add_gap_metadata(df, timeframe)
            out = processed_bars_path(config, symbol, timeframe)
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            outputs.append(out)
    return outputs
