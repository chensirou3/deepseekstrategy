from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.data.clean_market import processed_bars_path


def label_path(config: dict, symbol: str, timeframe: str) -> Path:
    base = resolve_project_path(config["outputs"].get("labels_dir", "data/labels/future_returns"))
    return base / f"timeframe={timeframe}" / f"symbol={symbol}" / "labels.parquet"


def _future_rolling(series: pd.Series, horizon: int, method: str) -> pd.Series:
    shifted = series.shift(-1)
    rev = shifted.iloc[::-1]
    if method == "max":
        rolled = rev.rolling(window=horizon, min_periods=1).max()
    elif method == "min":
        rolled = rev.rolling(window=horizon, min_periods=1).min()
    else:
        raise ValueError(method)
    return rolled.iloc[::-1].reindex(series.index)


def build_future_return_labels(df: pd.DataFrame, horizons: list[int], threshold_bps: float, mfe_mae_horizon: int) -> pd.DataFrame:
    out = df[["timestamp", "symbol", "timeframe", "close"]].copy()
    threshold = threshold_bps / 10000.0
    close = df["close"]
    high = df["high"]
    low = df["low"]
    for h in horizons:
        future_return = close.shift(-h) / close - 1
        out[f"future_return_{h}"] = future_return
        out[f"future_direction_{h}"] = pd.Series(
            np.select([future_return > threshold, future_return < -threshold], ["up", "down"], default="flat"),
            index=out.index,
        )
        out.loc[future_return.isna(), f"future_direction_{h}"] = None
    future_high = _future_rolling(high, mfe_mae_horizon, "max")
    future_low = _future_rolling(low, mfe_mae_horizon, "min")
    out[f"mfe_long_{mfe_mae_horizon}"] = future_high / close - 1
    out[f"mae_long_{mfe_mae_horizon}"] = future_low / close - 1
    out[f"mfe_short_{mfe_mae_horizon}"] = 1 - future_low / close
    out[f"mae_short_{mfe_mae_horizon}"] = 1 - future_high / close
    if "is_gap_from_previous" in df.columns:
        out["is_gap_from_previous"] = df["is_gap_from_previous"]
    if "tradable_after_gap" in df.columns:
        out["tradable_after_gap"] = df["tradable_after_gap"]
    return out


def generate_future_return_labels(config: dict) -> list[Path]:
    source = config["source"]["market_csv"]
    label_cfg = config.get("labels", {})
    horizons = [int(x) for x in label_cfg.get("horizons", [1, 3, 6, 12, 24])]
    threshold_bps = float(label_cfg.get("threshold_bps", 10.0))
    mfe_mae_horizon = int(label_cfg.get("mfe_mae_horizon", 12))
    outputs: list[Path] = []
    for timeframe in source["timeframes"]:
        for source_symbol in source["symbols"]:
            symbol = normalize_symbol(source_symbol)
            bars = pd.read_parquet(processed_bars_path(config, symbol, timeframe)).sort_values("timestamp")
            labels = build_future_return_labels(bars, horizons, threshold_bps, mfe_mae_horizon)
            out = label_path(config, symbol, timeframe)
            out.parent.mkdir(parents=True, exist_ok=True)
            labels.to_parquet(out, index=False)
            outputs.append(out)
    return outputs
